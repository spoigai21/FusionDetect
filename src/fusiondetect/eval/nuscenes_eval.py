"""Official nuScenes evaluation: write a devkit submission and run ``DetectionEval``.

Use this, not :mod:`fusiondetect.eval.metrics`, for any number compared to published results.
Boxes are moved from the reference ego frame back to the global frame using the ego pose stored
in each frame's ``meta``. FusionDetect predicts no attributes, so each class gets the conventional
default attribute (the same convention common open-source baselines use).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from fusiondetect.data.frames import Box3D, MultiSensorFrame
from fusiondetect.data.nuscenes import DEFAULT_ATTRIBUTE


def to_submission(frames: list[MultiSensorFrame], preds: list[list[Box3D]], max_per_sample: int = 500) -> dict:
    from pyquaternion import Quaternion

    results: dict[str, list[dict]] = {}
    for f, boxes in zip(frames, preds, strict=True):
        T = np.array(f.meta["ego_to_global"])
        q_ego = Quaternion(matrix=T[:3, :3])
        rows = []
        for b in sorted(boxes, key=lambda b: -b.score)[:max_per_sample]:
            c = T[:3, :3] @ b.center + T[:3, 3]
            q = q_ego * Quaternion(axis=[0, 0, 1], angle=b.yaw)
            v = T[:3, :3] @ np.array([b.velocity[0], b.velocity[1], 0.0])
            rows.append({
                "sample_token": f.meta["sample_token"], "translation": c.tolist(), "size": b.size.tolist(),
                "rotation": list(q.elements), "velocity": v[:2].tolist(), "detection_name": b.label,
                "detection_score": float(b.score), "attribute_name": DEFAULT_ATTRIBUTE.get(b.label, ""),
            })
        results[f.meta["sample_token"]] = rows
    meta = {"use_camera": True, "use_lidar": True, "use_radar": True, "use_map": False, "use_external": False}
    return {"meta": meta, "results": results}


def evaluate_nuscenes(nusc, frames, preds, out_dir: str | Path, eval_set: str = "val") -> dict:
    from nuscenes.eval.common.config import config_factory
    from nuscenes.eval.detection.evaluate import DetectionEval

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "submission.json"
    path.write_text(json.dumps(to_submission(frames, preds)))
    ev = DetectionEval(nusc, config_factory("detection_cvpr_2019"), str(path), eval_set, str(out), verbose=False)
    return ev.main(plot_examples=0, render_curves=False)
