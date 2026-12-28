"""Checkpoints and the inference wrapper shared by the evaluator, the experiments and the service."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from fusiondetect.config import GridConfig, ModelConfig
from fusiondetect.data.frames import Box3D, MultiSensorFrame
from fusiondetect.health.gate import GateCalibration, HealthGate, HealthReport
from fusiondetect.model.network import FusionDetectNet
from fusiondetect.model.preprocess import INPUT_NAMES, collate, decode, prepare_inputs


@dataclass
class ModelSpec:
    name: str
    modalities: tuple[str, ...]
    fusion: str = "gated"
    use_gate: bool = True  # feed health confidence (True) or bare availability (False)
    num_cameras: int = 4


def default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_checkpoint(path: str | Path, model: FusionDetectNet, spec: ModelSpec, gate: HealthGate,
                    extra: dict | None = None) -> None:
    cfg = model.cfg
    torch.save({
        "state_dict": model.state_dict(),
        "spec": asdict(spec),
        "cfg": {**asdict(cfg), "grid": asdict(cfg.grid)},
        "gate_calibration": gate.cal.to_json(),
        "extra": extra or {},
    }, path)


def load_checkpoint(path: str | Path, device: torch.device | str | None = None) -> Detector:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    c = dict(ck["cfg"])
    c["grid"] = GridConfig(**c["grid"])
    for k in ("classes", "image_hw", "camera_sample_heights"):
        c[k] = tuple(c[k])
    cfg = ModelConfig(**c)
    s = dict(ck["spec"])
    s["modalities"] = tuple(s["modalities"])
    spec = ModelSpec(**s)
    model = FusionDetectNet(cfg, spec.modalities, spec.fusion)
    model.load_state_dict(ck["state_dict"])
    gate = HealthGate(GateCalibration.from_json(ck["gate_calibration"]))
    det = Detector(model, spec, gate, device or default_device())
    det.extra = ck.get("extra", {})
    return det


class Detector:
    """Frames in, boxes out. The network backend is swappable (PyTorch, ONNX Runtime, TensorRT)."""

    def __init__(self, model: FusionDetectNet, spec: ModelSpec, gate: HealthGate,
                 device: torch.device | str = "cpu"):
        self.model = model.eval().to(device)
        self.cfg = model.cfg
        self.spec = spec
        self.gate = gate
        self.device = torch.device(device)
        self.backend = None  # callable(inputs: dict[str, np.ndarray]) -> (heat_logits, reg, attr)
        self.extra: dict = {}

    def inputs(self, frame: MultiSensorFrame, health: HealthReport | None) -> dict[str, np.ndarray]:
        return prepare_inputs(frame, health, self.cfg, self.spec.num_cameras, self.spec.use_gate)

    @torch.no_grad()
    def run_network(self, batch: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.backend is not None:
            return self.backend(batch)
        t = {k: torch.from_numpy(batch[k]).to(self.device) for k in INPUT_NAMES}
        heat, reg, attr = self.model(**t)
        return heat.float().cpu().numpy(), reg.float().cpu().numpy(), attr.float().cpu().numpy()

    def predict_batch(self, batch: dict[str, np.ndarray], score_threshold: float = 0.05) -> list[list[Box3D]]:
        heat, reg, attr = self.run_network(batch)
        prob = 1.0 / (1.0 + np.exp(-heat))
        return [decode(prob[i], reg[i], attr[i], self.cfg, score_threshold) for i in range(len(prob))]

    def predict(self, frames: Sequence[MultiSensorFrame], health: Sequence[HealthReport | None],
                score_threshold: float = 0.05) -> list[list[Box3D]]:
        batch = collate([self.inputs(f, h) for f, h in zip(frames, health, strict=True)])
        return self.predict_batch(batch, score_threshold)

    def timed_predict(self, frame: MultiSensorFrame, health: HealthReport | None) -> tuple[list[Box3D], dict]:
        t0 = time.perf_counter()
        batch = collate([self.inputs(frame, health)])
        t1 = time.perf_counter()
        heat, reg, attr = self.run_network(batch)
        t2 = time.perf_counter()
        prob = 1.0 / (1.0 + np.exp(-heat))
        boxes = decode(prob[0], reg[0], attr[0], self.cfg)
        t3 = time.perf_counter()
        return boxes, {"preprocess_ms": (t1 - t0) * 1e3, "network_ms": (t2 - t1) * 1e3,
                       "decode_ms": (t3 - t2) * 1e3}
