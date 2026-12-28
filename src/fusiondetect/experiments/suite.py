"""The experiments that answer the three questions in DESIGN.md.

  1. quality with each modality (and each pair) missing      -> run_matrix (dropout matrix)
  2. does the system *know* a modality failed                -> run_gate_eval, and the
                                                                confident-false-positive columns
                                                                of the corruption matrix
  3. how fast does it recover when the sensor comes back     -> run_recovery

Every condition is a seeded scenario over held-out test scenes, so every number replays exactly.
Results are written as JSON and Markdown under ``<run_dir>/results``.
"""

from __future__ import annotations

import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np

from fusiondetect.config import MODALITIES
from fusiondetect.data.synthetic import synthetic_split
from fusiondetect.eval.conditions import Flicker, Outage, Steady
from fusiondetect.eval.metrics import _in_range
from fusiondetect.eval.runner import FrameRecord, per_frame_f1, run_condition, score
from fusiondetect.health.gate import HealthGate
from fusiondetect.model.detector import Detector, load_checkpoint

MODEL_ORDER = ("camera", "lidar", "radar", "naive", "robust", "gated")
FUSION_MODELS = ("naive", "robust", "gated")
EVAL_FRAMES = range(1, 40, 2)
CORRUPTIONS = ("camera_blank", "camera_glare", "camera_blur", "lidar_rain", "radar_clutter",
               "camera_desync", "lidar_desync", "radar_desync")
DROPOUT = {"camera": "camera_dropout", "lidar": "lidar_dropout", "radar": "radar_dropout"}


def load_models(run_dir: Path, names=MODEL_ORDER) -> dict[str, Detector]:
    out = {}
    for n in names:
        p = run_dir / f"{n}.pt"
        if p.exists():
            out[n] = load_checkpoint(p)
    if not out:
        raise FileNotFoundError(f"no checkpoints in {run_dir}; run `fusiondetect train` first")
    return out


def _gate(models: dict[str, Detector]) -> HealthGate:
    return next(iter(models.values())).gate


def _results_dir(run_dir: Path) -> Path:
    d = run_dir / "results"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _confident_errors(records: list[FrameRecord], model: str, threshold: float = 0.5) -> dict[str, float]:
    """High-confidence detections per frame that match nothing: 'confidently consuming garbage'."""
    fp = tp = 0
    for r in records:
        gt = [b for b in r.gt if _in_range(b)]
        taken = np.zeros(len(gt), dtype=bool)
        for p in sorted(r.preds[model], key=lambda b: -b.score):
            if p.score < threshold or not _in_range(p):
                continue
            best, bd = -1, 2.0
            for j, g in enumerate(gt):
                if not taken[j] and g.label == p.label:
                    d = float(np.hypot(*(p.center[:2] - g.center[:2])))
                    if d < bd:
                        best, bd = j, d
            if best >= 0:
                taken[best] = True
                tp += 1
            else:
                fp += 1
    n = max(1, len(records))
    return {"confident_fp_per_frame": fp / n, "confident_tp_per_frame": tp / n}


def _table(rows: dict[str, dict[str, float]], cols: list[str], key: str, title: str) -> str:
    lines = [f"### {title}", "", "| condition | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for cond, vals in rows.items():
        cells = []
        for c in cols:
            v = vals.get(c, {}).get(key) if isinstance(vals.get(c), dict) else None
            cells.append("–" if v is None else f"{v:.3f}")
        lines.append(f"| {cond} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- 0. healthy evaluation
def run_evaluate(run_dir: Path, num_scenes: int = 24, workers: int = 8, seed: int = 0) -> dict:
    models = load_models(run_dir)
    cfg = next(iter(models.values())).cfg
    scenes = synthetic_split("test", num_scenes)
    recs = run_condition(models, scenes, Steady(seed=seed), _gate(models), cfg, EVAL_FRAMES, workers=workers)
    res = {n: score(recs, n, cfg.classes).summary() for n in models}
    (_results_dir(run_dir) / "evaluate.json").write_text(json.dumps(res, indent=1))
    return res


# --------------------------------------------------------------------------- 1. dropout matrix
def run_matrix(run_dir: Path, num_scenes: int = 24, workers: int = 8, seed: int = 0) -> dict:
    models = load_models(run_dir)
    cfg = next(iter(models.values())).cfg
    gate = _gate(models)
    scenes = synthetic_split("test", num_scenes)
    conditions: list[Steady] = [Steady(seed=seed)]
    for k in (1, 2):
        for removed in combinations(MODALITIES, k):
            conditions.append(Steady(tuple(DROPOUT[m] for m in removed), seed=seed))
    conditions += [Steady((c,), 0.7, seed) for c in CORRUPTIONS]
    out: dict[str, dict] = {}
    for cond in conditions:
        t0 = time.time()
        recs = run_condition(models, scenes, cond, gate, cfg, EVAL_FRAMES, workers=workers)
        out[cond.name] = {}
        for n in models:
            m = score(recs, n, cfg.classes).summary()
            m.update(_confident_errors(recs, n))
            out[cond.name][n] = m
        print(f"[matrix] {cond.name:40s} " + "  ".join(f"{n}={out[cond.name][n]['mAP']:.3f}" for n in models)
              + f"  ({time.time() - t0:.0f}s)", flush=True)
    d = _results_dir(run_dir)
    (d / "matrix.json").write_text(json.dumps(out, indent=1))
    names = [n for n in MODEL_ORDER if n in models]
    dropout_rows = {k: v for k, v in out.items() if k == "healthy" or "dropout" in k}
    corrupt_rows = {k: v for k, v in out.items() if k == "healthy" or "dropout" not in k}
    md = (_table(dropout_rows, names, "mAP", "Dropout matrix: mAP with modalities removed")
          + "\n" + _table(dropout_rows, names, "NDS", "Dropout matrix: NDS")
          + "\n" + _table(corrupt_rows, names, "mAP", "Corruption matrix: mAP with a sensor present but degraded")
          + "\n" + _table(corrupt_rows, names, "confident_fp_per_frame",
                          "Confident false positives per frame (score >= 0.5, no GT within 2 m)"))
    (d / "matrix.md").write_text(md)
    return out


# --------------------------------------------------------------------------- 2. health gate accuracy
SEVERITIES = (0.1, 0.3, 0.5, 0.7, 0.9)


def run_gate_eval(run_dir: Path, num_scenes: int = 24, workers: int = 8, seed: int = 0) -> dict:
    models = load_models(run_dir, ("gated",))
    cfg = next(iter(models.values())).cfg
    gate = _gate(models)
    scenes = synthetic_split("test", num_scenes)
    frames = range(1, 40)
    healthy = run_condition({}, scenes, Steady(seed=seed), gate, cfg, frames, workers=workers)
    conf = np.array([[r.raw_confidence[m] for m in MODALITIES] for r in healthy])
    out: dict = {"false_alarm_rate": {m: float((conf[:, i] < 0.5).mean()) for i, m in enumerate(MODALITIES)},
                 "healthy_frames": len(healthy), "detection_rate": {}, "cross_alarm_rate": {}}
    kinds = [k for k in CORRUPTIONS] + list(DROPOUT.values())
    for kind in kinds:
        out["detection_rate"][kind] = {}
        cross = []
        for sev in SEVERITIES:
            recs = run_condition({}, scenes, Steady((kind,), sev, seed), gate, cfg, frames, workers=workers)
            target = kind.split("_")[0]
            labelled = [r for r in recs if target in r.faults]
            hit = [r.raw_confidence[target] < 0.5 for r in labelled]
            out["detection_rate"][kind][str(sev)] = float(np.mean(hit)) if hit else None
            # alarms raised on the *other*, healthy modalities while this one is faulted
            cross += [r.raw_confidence[m] < 0.5 for r in recs for m in MODALITIES if m != target]
        out["cross_alarm_rate"][kind] = float(np.mean(cross))
        print(f"[gate] {kind:16s} " + " ".join(f"{s}:{v:.2f}" for s, v in out['detection_rate'][kind].items()
                                                 if v is not None), flush=True)
    d = _results_dir(run_dir)
    (d / "gate.json").write_text(json.dumps(out, indent=1))
    lines = ["### Health gate: detection rate by severity (raw per-frame confidence < 0.5)", "",
             "| fault | " + " | ".join(f"sev {s}" for s in SEVERITIES) + " | alarms on healthy modalities |",
             "|---" * (len(SEVERITIES) + 2) + "|"]
    for k, v in out["detection_rate"].items():
        lines.append(f"| {k} | " + " | ".join("–" if v[str(s)] is None else f"{v[str(s)]:.2f}" for s in SEVERITIES)
                     + f" | {out['cross_alarm_rate'][k]:.3f} |")
    lines += ["", f"False alarm rate on healthy data ({len(healthy)} frames): "
              + ", ".join(f"{m} {v:.3f}" for m, v in out["false_alarm_rate"].items())]
    (d / "gate.md").write_text("\n".join(lines) + "\n")
    return out


# --------------------------------------------------------------------------- 3. recovery
RECOVERY_FAULTS = ("camera_dropout", "camera_blank", "lidar_dropout", "lidar_rain", "radar_clutter")
ONSET, DURATION = 10, 10
RATES = (1.0, 0.34, 0.15)


def _curve(records: list[FrameRecord], model: str, n_frames: int) -> np.ndarray:
    f1 = per_frame_f1(records, model)
    idx = np.array([r.frame_index for r in records])
    return np.array([f1[idx == t].mean() for t in range(n_frames)])


def _recovered_at(curve: np.ndarray, ref: np.ndarray, start: int, frac: float = 0.95) -> int | None:
    for t in range(start, len(curve)):
        if curve[t] >= frac * ref[t]:
            return t - start
    return None


def run_recovery(run_dir: Path, num_scenes: int = 24, workers: int = 8, seed: int = 0) -> dict:
    models = load_models(run_dir, FUSION_MODELS)
    cfg = next(iter(models.values())).cfg
    gate = _gate(models)
    scenes = synthetic_split("test", num_scenes)
    n = len(scenes[0])
    ret = ONSET + DURATION
    out: dict = {"onset": ONSET, "duration": DURATION, "return_frame": ret, "faults": {}, "hysteresis": {}}
    healthy = run_condition(models, scenes, Steady(seed=seed), gate, cfg, range(n), workers=workers)
    ref = {m: _curve(healthy, m, n) for m in models}
    for kind in RECOVERY_FAULTS:
        target = kind.split("_")[0]
        recs = run_condition(models, scenes, Outage(kind, ONSET, DURATION, 0.9, seed), gate, cfg, range(n),
                             workers=workers)
        conf = np.array([[r.confidence[target] for r in recs if r.frame_index == t] for t in range(n)])
        gate_rec = [next((t - ret for t in range(ret, n) if conf[t, s] >= 0.5), None) for s in range(conf.shape[1])]
        entry = {"gate_confidence_curve": conf.mean(1).round(3).tolist(),
                 "gate_recovery_frames_mean": float(np.mean([g for g in gate_rec if g is not None]))
                 if any(g is not None for g in gate_rec) else None,
                 "models": {}}
        for m in models:
            cur = _curve(recs, m, n)
            entry["models"][m] = {
                "f1_curve": cur.round(3).tolist(),
                "f1_during_outage": float(cur[ONSET:ret].mean()),
                "f1_healthy_same_frames": float(ref[m][ONSET:ret].mean()),
                "recovery_frames": _recovered_at(cur, ref[m], ret),
            }
        out["faults"][kind] = entry
        print(f"[recovery] {kind:16s} gate {entry['gate_recovery_frames_mean']} "
              + " ".join(f"{m}:{v['recovery_frames']}/{v['f1_during_outage']:.2f}" for m, v in entry["models"].items()),
              flush=True)
    # hysteresis trade-off on the full model: faster recovery vs trusting a flickering sensor
    gated = {"gated": models["gated"]} if "gated" in models else {}
    for rate in RATES if gated else ():
        row = {}
        for kind in ("lidar_rain", "camera_blank"):
            o = run_condition(gated, scenes, Outage(kind, ONSET, DURATION, 0.9, seed), gate, cfg, range(n),
                              workers=workers, recovery_rate=rate)
            f = run_condition(gated, scenes, Flicker(kind, ONSET, 2 * DURATION, 0.9, seed), gate, cfg, range(n),
                              workers=workers, recovery_rate=rate)
            row[kind] = {
                "recovery_frames": _recovered_at(_curve(o, "gated", n), ref["gated"], ret),
                "f1_during_flicker": float(_curve(f, "gated", n)[ONSET:ONSET + 2 * DURATION].mean()),
            }
        out["hysteresis"][str(rate)] = row
        print(f"[recovery] rate {rate}: {row}", flush=True)
    d = _results_dir(run_dir)
    (d / "recovery.json").write_text(json.dumps(out, indent=1))
    lines = [f"### Recovery after a {DURATION}-frame outage (10 Hz; sensor returns at frame {ret})", "",
             "frames until per-frame F1 is back within 95% of the healthy run; F1 during the outage in brackets", "",
             "| fault | gate (frames) | " + " | ".join(models) + " |", "|---" * (len(models) + 2) + "|"]
    for k, e in out["faults"].items():
        g = e["gate_recovery_frames_mean"]
        lines.append(f"| {k} | {'–' if g is None else f'{g:.1f}'} | " + " | ".join(
            f"{'never' if v['recovery_frames'] is None else v['recovery_frames']} ({v['f1_during_outage']:.2f})"
            for v in e["models"].values()) + " |")
    if out["hysteresis"]:
        lines += ["", "### Gate hysteresis trade-off (gated model)", "",
                  "| recovery rate / frame | rain: recovery frames | rain: F1 under flicker | "
                  "blank: recovery frames | blank: F1 under flicker |", "|---|---|---|---|---|"]
        for rate, row in out["hysteresis"].items():
            lines.append(f"| {rate} | {row['lidar_rain']['recovery_frames']} | "
                         f"{row['lidar_rain']['f1_during_flicker']:.3f} | {row['camera_blank']['recovery_frames']} | "
                         f"{row['camera_blank']['f1_during_flicker']:.3f} |")
    (d / "recovery.md").write_text("\n".join(lines) + "\n")
    return out
