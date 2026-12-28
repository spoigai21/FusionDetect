"""The data contract: what goes into FusionDetect and what comes out.

All geometry is in the ego frame at the reference (LiDAR) timestamp: x forward, y left, z up.
A sensor that is absent is represented by ``None``, never by an empty placeholder, so "missing"
and "present but empty" stay distinguishable all the way to the health gate.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np


@dataclass
class CameraFrame:
    name: str
    image: np.ndarray  # (H, W, 3) uint8
    intrinsic: np.ndarray  # (3, 3)
    cam_to_ego: np.ndarray  # (4, 4)
    timestamp_us: int


@dataclass
class LidarFrame:
    points: np.ndarray  # (N, 4) float32: x, y, z, intensity in [0, 1]
    timestamp_us: int


@dataclass
class RadarFrame:
    points: np.ndarray  # (N, 6) float32: x, y, z, rcs (dBsm), vx, vy (ego-motion compensated)
    timestamp_us: int


@dataclass
class Box3D:
    center: np.ndarray  # (3,) x, y, z of box centre
    size: np.ndarray  # (3,) w, l, h
    yaw: float
    velocity: np.ndarray  # (2,) vx, vy
    label: str
    score: float = 1.0
    track_id: int = -1
    attribution: dict[str, float] | None = None  # modality -> share of fused evidence

    def to_dict(self) -> dict:
        d = {
            "center": [float(v) for v in self.center],
            "size": [float(v) for v in self.size],
            "yaw": float(self.yaw),
            "velocity": [float(v) for v in self.velocity],
            "label": self.label,
            "score": float(self.score),
        }
        if self.attribution is not None:
            d["attribution"] = {k: round(float(v), 4) for k, v in self.attribution.items()}
        return d


@dataclass
class MultiSensorFrame:
    """One synchronised sample. ``timestamp_us`` is the reference (LiDAR sweep) time."""

    timestamp_us: int
    cameras: list[CameraFrame] | None
    lidar: LidarFrame | None
    radar: RadarFrame | None
    boxes: list[Box3D] = field(default_factory=list)  # ground truth, empty at inference
    scene_id: str = ""
    frame_index: int = 0
    # which faults were injected into this frame, for scoring the health gate
    faults: dict[str, str] = field(default_factory=dict)
    # dataset bookkeeping, e.g. nuScenes sample token and ego pose for writing submissions
    meta: dict = field(default_factory=dict)

    def copy(self) -> MultiSensorFrame:
        cams = None
        if self.cameras is not None:
            cams = [replace(c, image=c.image.copy()) for c in self.cameras]
        lidar = None if self.lidar is None else replace(self.lidar, points=self.lidar.points.copy())
        radar = None if self.radar is None else replace(self.radar, points=self.radar.points.copy())
        return replace(self, cameras=cams, lidar=lidar, radar=radar, faults=dict(self.faults))


def boxes_to_array(boxes: list[Box3D]) -> np.ndarray:
    """(N, 9): x, y, z, w, l, h, yaw, vx, vy."""
    if not boxes:
        return np.zeros((0, 9), dtype=np.float32)
    return np.stack(
        [np.concatenate([b.center, b.size, [b.yaw], b.velocity]).astype(np.float32) for b in boxes]
    )
