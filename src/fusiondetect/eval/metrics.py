"""nuScenes detection metrics: mAP over centre-distance thresholds, TP errors, and NDS.

This follows the nuScenes devkit's ``DetectionEval`` algorithm (greedy matching by BEV centre
distance, 101-point interpolated precision with min_recall = min_precision = 0.1, TP errors as
cumulative means over recall, NDS = (5 mAP + sum(1 - min(1, mTP))) / 10). It exists so the same
evaluator runs on synthetic data and in CI. For numbers to compare with published nuScenes
results, use :mod:`fusiondetect.eval.nuscenes_eval`, which calls the official devkit.

FusionDetect predicts no attributes, so mAAE is fixed at its worst value 1.0: the NDS reported
here is a lower bound on what the devkit would compute with attribute prediction.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from fusiondetect.data.frames import Box3D

DIST_THS = (0.5, 1.0, 2.0, 4.0)
TP_DIST = 2.0
MIN_RECALL = 0.1
MIN_PRECISION = 0.1
CLASS_RANGE = {"car": 50.0, "truck": 50.0, "bus": 50.0, "trailer": 50.0, "construction_vehicle": 50.0,
               "pedestrian": 40.0, "motorcycle": 40.0, "bicycle": 40.0, "traffic_cone": 30.0, "barrier": 30.0}
TP_METRICS = ("trans_err", "scale_err", "orient_err", "vel_err", "attr_err")


def _in_range(b: Box3D) -> bool:
    return float(np.hypot(b.center[0], b.center[1])) <= CLASS_RANGE.get(b.label, 50.0)


def _scale_iou(a: Box3D, b: Box3D) -> float:
    """IoU of the two boxes after aligning centre and orientation (nuScenes 'scale' error)."""
    inter = float(np.prod(np.minimum(a.size, b.size)))
    return inter / (float(np.prod(a.size)) + float(np.prod(b.size)) - inter)


def _yaw_diff(a: float, b: float) -> float:
    d = (a - b + np.pi) % (2 * np.pi) - np.pi
    return abs(float(d))


@dataclass
class ClassResult:
    ap: dict[float, float]
    tp: dict[str, float]
    num_gt: int


@dataclass
class DetectionMetrics:
    mAP: float
    NDS: float
    tp: dict[str, float]
    per_class: dict[str, ClassResult] = field(default_factory=dict)

    def summary(self) -> dict:
        return {
            "mAP": round(self.mAP, 4),
            "NDS": round(self.NDS, 4),
            **{f"m{k[:-4].upper()}E": round(v, 4) for k, v in self.tp.items()},
            "per_class_AP": {c: round(float(np.mean(list(r.ap.values()))), 4) for c, r in self.per_class.items()},
        }


def _accumulate(gts: Sequence[list[Box3D]], preds: Sequence[list[Box3D]], label: str, dist_th: float):
    gt_by_frame = [[b for b in g if b.label == label] for g in gts]
    npos = sum(len(g) for g in gt_by_frame)
    flat = [(p.score, fi, p) for fi, ps in enumerate(preds) for p in ps if p.label == label]
    flat.sort(key=lambda t: -t[0])
    taken = [np.zeros(len(g), dtype=bool) for g in gt_by_frame]
    tp, fp, conf, errs = [], [], [], {k: [] for k in TP_METRICS}
    for score, fi, p in flat:
        g = gt_by_frame[fi]
        best, best_d = -1, np.inf
        for j, gb in enumerate(g):
            if taken[fi][j]:
                continue
            d = float(np.hypot(*(p.center[:2] - gb.center[:2])))
            if d < best_d:
                best, best_d = j, d
        if best >= 0 and best_d < dist_th:
            taken[fi][best] = True
            gb = g[best]
            tp.append(1)
            fp.append(0)
            errs["trans_err"].append(best_d)
            errs["scale_err"].append(1.0 - _scale_iou(p, gb))
            errs["orient_err"].append(_yaw_diff(p.yaw, gb.yaw))
            errs["vel_err"].append(float(np.linalg.norm(p.velocity - gb.velocity)))
            errs["attr_err"].append(1.0)
        else:
            tp.append(0)
            fp.append(1)
        conf.append(score)
    return npos, np.array(tp), np.array(fp), np.array(conf), {k: np.array(v) for k, v in errs.items()}


def _ap(npos, tp, fp) -> tuple[float, np.ndarray, np.ndarray]:
    rec_interp = np.linspace(0, 1, 101)
    if npos == 0 or len(tp) == 0:
        return 0.0, rec_interp, np.zeros(101)
    ctp, cfp = np.cumsum(tp), np.cumsum(fp)
    prec = ctp / np.maximum(ctp + cfp, 1)
    rec = ctp / npos
    prec_i = np.interp(rec_interp, rec, prec, right=0)
    p = prec_i[round(100 * MIN_RECALL) + 1:] - MIN_PRECISION
    p[p < 0] = 0
    return float(np.mean(p)) / (1.0 - MIN_PRECISION), rec_interp, rec


def _tp_metric(npos, tp, errs: np.ndarray) -> float:
    if npos == 0 or tp.sum() == 0:
        return 1.0
    ctp = np.cumsum(tp)
    rec = ctp / npos
    m = tp.astype(bool)
    rec_tp = rec[m]
    cummean = np.cumsum(errs) / np.arange(1, len(errs) + 1)
    rec_interp = np.linspace(0, 1, 101)
    first = round(100 * MIN_RECALL) + 1
    last = int(np.floor(rec_tp.max() * 100))
    if last < first:
        return 1.0
    vals = np.interp(rec_interp, rec_tp, cummean)
    return float(np.mean(vals[first: last + 1]))


def evaluate(gts: Sequence[list[Box3D]], preds: Sequence[list[Box3D]], classes: Sequence[str]) -> DetectionMetrics:
    gts = [[b for b in g if _in_range(b)] for g in gts]
    preds = [[b for b in p if _in_range(b)] for p in preds]
    per_class: dict[str, ClassResult] = {}
    for c in classes:
        aps = {}
        tp_res = {}
        for th in DIST_THS:
            npos, tp, fp, conf, errs = _accumulate(gts, preds, c, th)
            aps[th] = _ap(npos, tp, fp)[0]
            if th == TP_DIST:
                tp_res = {k: _tp_metric(npos, tp, errs[k]) for k in TP_METRICS}
                if npos > 0:
                    tp_res["attr_err"] = 1.0  # no attribute prediction: worst case, see module docstring
        per_class[c] = ClassResult(aps, tp_res, npos)
    present = [c for c in classes if per_class[c].num_gt > 0]
    mAP = float(np.mean([np.mean(list(per_class[c].ap.values())) for c in present])) if present else 0.0
    tp = {k: float(np.mean([per_class[c].tp[k] for c in present])) if present else 1.0 for k in TP_METRICS}
    nds = (5 * mAP + sum(1 - min(1.0, v) for v in tp.values())) / 10.0
    return DetectionMetrics(mAP, nds, tp, per_class)


def frame_f1(gt: list[Box3D], pred: list[Box3D], score_threshold: float = 0.3, dist: float = 2.0) -> float:
    """A per-frame operating-point score (class-aware F1 at 2 m) for time series like recovery."""
    gt = [b for b in gt if _in_range(b)]
    pred = sorted([b for b in pred if b.score >= score_threshold and _in_range(b)], key=lambda b: -b.score)
    if not gt and not pred:
        return 1.0
    taken = np.zeros(len(gt), dtype=bool)
    tp = 0
    for p in pred:
        best, best_d = -1, dist
        for j, g in enumerate(gt):
            if taken[j] or g.label != p.label:
                continue
            d = float(np.hypot(*(p.center[:2] - g.center[:2])))
            if d < best_d:
                best, best_d = j, d
        if best >= 0:
            taken[best] = True
            tp += 1
    return 2 * tp / max(1, len(gt) + len(pred))
