"""The service core: a stateful, per-vehicle pipeline from sensor frames to traced detections.

    frame -> HealthMonitor (fail fast, recover deliberately) -> preprocess -> network -> decode

Each result carries the boxes, per-box modality attribution, the health report that weighted the
fusion, and a per-stage latency breakdown, so any output can be explained after the fact.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np

from fusiondetect.config import MODALITIES
from fusiondetect.data.frames import Box3D, MultiSensorFrame
from fusiondetect.health.gate import HealthMonitor, HealthReport
from fusiondetect.model.detector import Detector, load_checkpoint


@dataclass
class DetectionResult:
    timestamp_us: int
    boxes: list[Box3D]
    health: HealthReport
    latency_ms: dict[str, float]

    def mean_attribution(self, min_score: float = 0.3) -> dict[str, float]:
        bs = [b for b in self.boxes if b.score >= min_score and b.attribution]
        if not bs:
            return {m: 0.0 for m in MODALITIES}
        w = np.array([b.score for b in bs])
        return {m: round(float(np.average([b.attribution[m] for b in bs], weights=w)), 4) for m in MODALITIES}

    def to_dict(self, min_score: float = 0.1) -> dict:
        return {
            "timestamp_us": self.timestamp_us,
            "detections": [b.to_dict() for b in self.boxes if b.score >= min_score],
            "health": self.health.to_dict(),
            "degraded": [m for m, bad in self.health.degraded().items() if bad],
            "attribution_mean": self.mean_attribution(),
            "latency_ms": {k: round(v, 3) for k, v in self.latency_ms.items()},
        }


class FusionDetectService:
    def __init__(self, detector: Detector, recovery_rate: float = 0.34):
        self.detector = detector
        self.monitor = HealthMonitor(detector.gate, recovery_rate)
        self._lock = threading.Lock()

    @classmethod
    def from_checkpoint(cls, path: str, backend: str = "torch", engine: str | None = None,
                        device: str | None = None) -> FusionDetectService:
        det = load_checkpoint(path, device)
        if backend == "onnx":
            from fusiondetect.deploy.backends import OnnxRuntimeBackend

            det.backend = OnnxRuntimeBackend(engine or str(path).replace(".pt", ".onnx"))
        elif backend == "tensorrt":
            from fusiondetect.deploy.tensorrt import TensorRTBackend

            det.backend = TensorRTBackend(engine or str(path).replace(".pt", ".fp16.engine"))
        return cls(det)

    def reset(self) -> None:
        with self._lock:
            self.monitor.reset()

    def process(self, frame: MultiSensorFrame) -> DetectionResult:
        with self._lock:
            t0 = time.perf_counter()
            health = self.monitor.update(frame)
            t1 = time.perf_counter()
            boxes, lat = self.detector.timed_predict(frame, health)
            lat = {"health_gate_ms": (t1 - t0) * 1e3, **lat, "total_ms": (time.perf_counter() - t0) * 1e3}
            return DetectionResult(frame.timestamp_us, boxes, health, lat)
