"""Run many detectors over one sensor condition, sharing the expensive data preparation.

A condition is a function scene -> Scenario. Each scene is replayed frame by frame through a
stateful HealthMonitor (as the service would), in worker processes; network inputs are built once
and fed to every detector, so comparisons across models see byte-identical inputs.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from fusiondetect.config import MODALITIES, ModelConfig
from fusiondetect.data.frames import Box3D, MultiSensorFrame
from fusiondetect.data.synthetic import SyntheticScene
from fusiondetect.eval.metrics import DetectionMetrics, evaluate, frame_f1
from fusiondetect.faults import Scenario
from fusiondetect.health.gate import HealthGate, HealthMonitor
from fusiondetect.model.detector import Detector
from fusiondetect.model.preprocess import prepare_inputs

ScenarioFn = Callable[[SyntheticScene], Scenario]


@dataclass
class FrameRecord:
    scene: int
    frame_index: int
    gt: list[Box3D]
    faults: dict[str, str]
    confidence: dict[str, float]  # monitored (smoothed) gate confidence
    raw_confidence: dict[str, float]
    preds: dict[str, list[Box3D]] = field(default_factory=dict)
    frame: MultiSensorFrame | None = None  # kept only when asked (nuScenes submissions need meta)


class _SceneReplay(Dataset):
    def __init__(self, scenes, scenario_fn, gate, cfg, num_cameras, eval_frames, recovery_rate, need_inputs=True,
                 keep_frames=False):
        self.scenes, self.scenario_fn, self.gate, self.cfg = scenes, scenario_fn, gate, cfg
        self.need_inputs = need_inputs
        self.keep_frames = keep_frames
        self.num_cameras, self.eval_frames, self.recovery_rate = num_cameras, eval_frames, recovery_rate

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, i):
        scene = self.scenes[i]
        scen = self.scenario_fn(scene)
        mon = HealthMonitor(self.gate, self.recovery_rate)
        out = []
        for fi in range(len(scene)):
            frame = scen.apply(scene, fi)
            rep = mon.update(frame)
            if self.eval_frames is not None and fi not in self.eval_frames:
                continue
            inputs = {}
            if self.need_inputs:
                with_gate = prepare_inputs(frame, rep, self.cfg, self.num_cameras, use_gate=True)
                avail = prepare_inputs(frame, rep, self.cfg, self.num_cameras, use_gate=False)
                inputs = {**with_gate, "gate_avail": avail["gate"], "cam_weight_avail": avail["cam_weight"]}
            rec = FrameRecord(i, fi, frame.boxes, dict(frame.faults), dict(rep.confidence),
                              dict(rep.details["raw_confidence"]))
            if self.keep_frames:
                rec.frame = MultiSensorFrame(frame.timestamp_us, None, None, None, scene_id=frame.scene_id,
                                             frame_index=fi, meta=frame.meta)
            out.append((inputs, rec))
        return out


def _flatten(batch):
    return [x for scene in batch for x in scene]


def run_condition(detectors: dict[str, Detector], scenes: Sequence[SyntheticScene], scenario_fn: ScenarioFn,
                  gate: HealthGate, cfg: ModelConfig, eval_frames: Sequence[int] | None = None,
                  num_cameras: int = 4, workers: int = 8, batch_size: int = 16,
                  recovery_rate: float = 0.34, score_threshold: float = 0.05,
                  keep_frames: bool = False) -> list[FrameRecord]:
    # None means every frame of every scene; scenes need not be the same length (nuScenes ones are not)
    eval_frames = set(eval_frames) if eval_frames is not None else None
    ds = _SceneReplay(list(scenes), scenario_fn, gate, cfg, num_cameras, eval_frames, recovery_rate,
                      need_inputs=bool(detectors), keep_frames=keep_frames)
    loader = DataLoader(ds, batch_size=1, num_workers=workers, collate_fn=_flatten)
    records: list[FrameRecord] = []
    pending: list[tuple[dict, FrameRecord]] = []

    def flush():
        if not pending:
            return
        for name, det in detectors.items():
            if det.spec.use_gate:
                keys = {"gate": "gate", "cam_weight": "cam_weight"}
            else:
                keys = {"gate": "gate_avail", "cam_weight": "cam_weight_avail"}
            batch = {}
            for k in ("camera", "cam_grid", "cam_weight", "lidar", "radar", "gate"):
                batch[k] = np.stack([p[0][keys.get(k, k)] for p in pending])
            for rec, boxes in zip((p[1] for p in pending), det.predict_batch(batch, score_threshold), strict=True):
                rec.preds[name] = boxes
        records.extend(p[1] for p in pending)
        pending.clear()

    with torch.inference_mode():
        for scene_items in loader:
            pending.extend(scene_items)
            if len(pending) >= batch_size:
                flush()
        flush()
    return records


def score(records: Sequence[FrameRecord], model: str, classes: Sequence[str]) -> DetectionMetrics:
    return evaluate([r.gt for r in records], [r.preds[model] for r in records], classes)


def per_frame_f1(records: Sequence[FrameRecord], model: str) -> np.ndarray:
    return np.array([frame_f1(r.gt, r.preds[model]) for r in records])


def gate_vectors(records: Sequence[FrameRecord], raw: bool = True) -> np.ndarray:
    return np.array([[(r.raw_confidence if raw else r.confidence)[m] for m in MODALITIES] for r in records])
