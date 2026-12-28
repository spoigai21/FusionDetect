"""Latency and accuracy per backend and precision, on the machine it runs on.

Every row names the device it was measured on. Backends that are not available here (TensorRT
without an NVIDIA GPU) are reported as skipped, never estimated.
"""

from __future__ import annotations

import copy
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from fusiondetect.data.synthetic import synthetic_split
from fusiondetect.eval.conditions import Steady
from fusiondetect.eval.metrics import evaluate
from fusiondetect.eval.runner import run_condition, score
from fusiondetect.model.detector import Detector, load_checkpoint
from fusiondetect.model.preprocess import INPUT_NAMES


def device_name(kind: str) -> str:
    if kind == "cuda":
        return torch.cuda.get_device_name(0)
    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                              text=True).stdout.strip()
    except OSError:
        chip = platform.processor()
    return f"{chip or platform.processor()} ({'GPU via MPS' if kind == 'mps' else 'CPU'})"


class _TorchHalf:
    def __init__(self, model, device):
        self.model = copy.deepcopy(model).to(device).half().eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, batch):
        t = {k: torch.from_numpy(batch[k]).to(self.device).half() for k in INPUT_NAMES}
        return tuple(o.float().cpu().numpy() for o in self.model(**t))


def _variants(run_dir: Path, variant: str) -> list[tuple[str, str, str, callable]]:
    """(name, precision, device kind, factory -> Detector)."""
    ck = run_dir / f"{variant}.pt"
    out = []

    def torch_det(dev):
        return lambda: load_checkpoint(ck, dev)

    def half(dev):
        def f():
            d = load_checkpoint(ck, dev)
            d.backend = _TorchHalf(d.model, dev)
            return d
        return f

    def ort(path, providers):
        def f():
            from fusiondetect.deploy.backends import OnnxRuntimeBackend

            d = load_checkpoint(ck, "cpu")
            d.backend = OnnxRuntimeBackend(str(path), providers)
            return d
        return f

    def trt(path):
        def f():
            from fusiondetect.deploy.tensorrt import TensorRTBackend

            d = load_checkpoint(ck, "cuda")
            d.backend = TensorRTBackend(path)
            return d
        return f

    if torch.cuda.is_available():
        out += [("torch-cuda", "fp32", "cuda", torch_det("cuda")), ("torch-cuda", "fp16", "cuda", half("cuda"))]
        from fusiondetect.deploy.tensorrt import tensorrt_available

        if tensorrt_available():
            for prec in ("fp32", "fp16", "int8"):
                eng = run_dir / f"{variant}.{prec}.engine"
                if eng.exists():
                    out.append(("tensorrt", prec, "cuda", trt(eng)))
    if torch.backends.mps.is_available():
        out += [("torch-mps", "fp32", "mps", torch_det("mps")), ("torch-mps", "fp16", "mps", half("mps"))]
    out.append(("torch-cpu", "fp32", "cpu", torch_det("cpu")))
    for prec, suffix in (("fp32", ".onnx"), ("fp16", ".fp16.onnx"), ("int8", ".int8.onnx")):
        p = run_dir / f"{variant}{suffix}"
        if p.exists():
            out.append(("onnxruntime-cpu", prec, "cpu", ort(p, ["CPUExecutionProvider"])))
    return out


def _latency(det: Detector, batch: dict[str, np.ndarray], iters: int) -> dict[str, float]:
    one = {k: v[:1] for k, v in batch.items()}
    for _ in range(5):
        det.run_network(one)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        det.run_network(one)
        ts.append((time.perf_counter() - t0) * 1e3)
    return {"network_ms_median": float(np.median(ts)), "network_ms_p95": float(np.percentile(ts, 95))}


def _agreement(ref: list, recs: list, classes) -> float:
    """mAP of a backend's detections scored against the reference backend's confident detections:
    1.0 means reduced precision changed nothing a user would see. Unlike mAP against ground truth
    it stays informative when the model itself is weak (nuScenes-mini)."""
    gts = [[b for b in r.preds["m"] if b.score >= 0.3] for r in ref]
    return evaluate(gts, [r.preds["m"] for r in recs], classes).mAP


def run_bench(run_dir: Path, variant: str = "gated", num_scenes: int = 8, iterations: int = 50,
              workers: int = 8, scenes: list | None = None) -> dict:
    """``scenes``: held-out scenes to measure on (e.g. nuScenes val); synthetic test scenes when omitted."""
    from fusiondetect.service.pipeline import FusionDetectService

    base = load_checkpoint(run_dir / f"{variant}.pt", "cpu")
    cfg, gate = base.cfg, base.gate
    scenes = list(scenes[:num_scenes]) if scenes else synthetic_split("test", num_scenes)
    ncam = base.spec.num_cameras
    frames = range(1, 40, 4)
    conds = [Steady(), Steady(("lidar_rain",), 0.7)]
    batch = None
    rows = []
    row_recs: list[dict[str, list]] = []
    skipped = []
    for name, prec, kind, factory in _variants(run_dir, variant):
        try:
            det = factory()
        except Exception as e:  # a backend that cannot load here is reported, not hidden
            skipped.append({"backend": name, "precision": prec, "reason": f"{type(e).__name__}: {e}"[:300]})
            continue
        if batch is None:
            s = scenes[0]
            f = s.frame(5)
            batch = {k: v[None] for k, v in det.inputs(f, gate.assess(f, s.frame(4).radar)).items()}
        try:
            lat = _latency(det, batch, iterations)
            acc, kept = {}, {}
            for c in conds:
                recs = run_condition({"m": det}, scenes, c, gate, cfg, frames, ncam, workers=workers, batch_size=8)
                acc[c.name] = score(recs, "m", cfg.classes).mAP
                kept[c.name] = recs
        except Exception as e:
            skipped.append({"backend": name, "precision": prec, "reason": f"{type(e).__name__}: {e}"[:300]})
            continue
        row = {"backend": name, "precision": prec, "device": device_name(kind), **lat,
               **{f"mAP_{k}": round(v, 4) for k, v in acc.items()}}
        rows.append(row)
        row_recs.append(kept)
        print(json.dumps(row), flush=True)
    ref = next((i for i, r in enumerate(rows) if r["backend"] == "torch-cpu"), 0)
    for r, kept in zip(rows, row_recs, strict=True):
        for c in conds:
            r[f"agreement_{c.name}"] = round(_agreement(row_recs[ref][c.name], kept[c.name], cfg.classes), 4)
    for name, prec in (("tensorrt", "fp32"), ("tensorrt", "fp16"), ("tensorrt", "int8")):
        if not any(r["backend"] == name and r["precision"] == prec for r in rows):
            skipped.append({"backend": name, "precision": prec,
                            "reason": "no NVIDIA GPU / TensorRT on this machine, or engine not built"})
    # end to end through the service: gate + preprocess + network + decode, one stream
    svc = FusionDetectService(load_checkpoint(run_dir / f"{variant}.pt"))
    stages: dict[str, list[float]] = {}
    stream = scenes[1 % len(scenes)]
    for i in range(len(stream)):
        res = svc.process(stream.frame(i))
        for k, v in res.latency_ms.items():
            stages.setdefault(k, []).append(v)
    e2e = {k: round(float(np.median(v[3:])), 3) for k, v in stages.items()}
    e2e["frames_per_second"] = round(1000.0 / e2e["total_ms"], 2)
    e2e["device"] = device_name(svc.detector.device.type)
    out = {"variant": variant, "data": scenes[0].__class__.__name__, "num_cameras": ncam,
           "image_hw": list(cfg.image_hw), "agreement_reference": f"{rows[ref]['backend']} {rows[ref]['precision']}",
           "rows": rows, "skipped": skipped, "end_to_end": e2e}
    d = run_dir / "results"
    d.mkdir(parents=True, exist_ok=True)
    (d / "bench.json").write_text(json.dumps(out, indent=1))
    lines = [f"### Inference lane: latency (batch 1) and accuracy per backend ({out['data']}, {ncam} cameras at "
             f"{cfg.image_hw[0]}x{cfg.image_hw[1]})", "",
             "| backend | precision | device | network ms (median) | p95 | mAP healthy | mAP lidar_rain "
             "| agreement healthy | agreement lidar_rain |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['backend']} | {r['precision']} | {r['device']} | {r['network_ms_median']:.2f} | "
                     f"{r['network_ms_p95']:.2f} | {r.get('mAP_healthy', float('nan')):.3f} | "
                     f"{r.get('mAP_lidar_rain', float('nan')):.3f} | {r['agreement_healthy']:.3f} | "
                     f"{r['agreement_lidar_rain']:.3f} |")
    lines += ["", f"Agreement: mAP of each backend scored against the confident (score >= 0.3) detections of "
              f"{out['agreement_reference']}; 1.000 means reduced precision changed nothing."]
    lines += ["", "End to end, one stream, " + e2e["device"] + ": "
              + ", ".join(f"{k} {v}" for k, v in e2e.items() if k != "device")]
    if skipped:
        lines += ["", "Not measured here:"] + [f"- {s['backend']} {s['precision']}: {s['reason']}" for s in skipped]
    (d / "bench.md").write_text("\n".join(lines) + "\n")
    return out
