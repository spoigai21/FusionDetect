"""Sensor failure simulator.

Each fault is a pure function of (frame, severity, rng[, history]). Randomness only comes from an
rng seeded by (scenario seed, frame index, fault kind), so a scenario replays bit-for-bit: the
same discipline as a deterministic network simulator, applied to sensors.

The ``faults`` dict on the returned frame records which modality was corrupted and how. That is
the label the health gate is scored against; the gate itself never reads it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import gaussian_filter

from fusiondetect.data.frames import MultiSensorFrame

History = Callable[[int], MultiSensorFrame]  # frames_back -> earlier *clean* frame


def camera_blank(frame: MultiSensorFrame, severity: float, rng: np.random.Generator, **_) -> MultiSensorFrame:
    """A dead or covered camera: constant dark image with a little sensor noise."""
    if frame.cameras is None:
        return frame
    for c in frame.cameras:
        c.image = np.clip(rng.normal(8, 3, c.image.shape), 0, 255).astype(np.uint8)
    frame.faults["camera"] = "blank"
    return frame


def camera_glare(frame: MultiSensorFrame, severity: float, rng: np.random.Generator, **_) -> MultiSensorFrame:
    """Low sun: a saturated blob plus veiling glare that washes out contrast."""
    if frame.cameras is None:
        return frame
    for c in frame.cameras:
        h, w, _ = c.image.shape
        cy, cx = rng.uniform(0.1, 0.6) * h, rng.uniform(0.2, 0.8) * w
        yy, xx = np.mgrid[0:h, 0:w]
        rad = (0.25 + 0.6 * severity) * w
        blob = np.exp(-(((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * rad**2)))
        img = c.image.astype(np.float32)
        veil = 255.0 * (0.4 + 0.6 * severity)
        img = img * (1 - 0.8 * severity) + veil * (0.6 * severity) + 400.0 * severity * blob[..., None]
        c.image = np.clip(img, 0, 255).astype(np.uint8)
    frame.faults["camera"] = "glare"
    return frame


def camera_blur(frame: MultiSensorFrame, severity: float, rng: np.random.Generator, **_) -> MultiSensorFrame:
    """Water or dirt on the lens."""
    if frame.cameras is None:
        return frame
    sigma = 1.5 + 5.0 * severity
    for c in frame.cameras:
        c.image = gaussian_filter(c.image.astype(np.float32), sigma=(sigma, sigma, 0)).astype(np.uint8)
    frame.faults["camera"] = "blur"
    return frame


def camera_dropout(frame: MultiSensorFrame, severity: float, rng: np.random.Generator, **_) -> MultiSensorFrame:
    """Cable or driver failure: no camera data arrives at all."""
    frame.cameras = None
    frame.faults["camera"] = "dropout"
    return frame


def lidar_rain(frame: MultiSensorFrame, severity: float, rng: np.random.Generator, **_) -> MultiSensorFrame:
    """Heavy rain: range-dependent absorption plus near-field spray returns."""
    if frame.lidar is None:
        return frame
    pts = frame.lidar.points
    r = np.linalg.norm(pts[:, :2], axis=1)
    p_drop = np.clip(0.35 + 0.6 * severity, 0, 0.97) * (0.5 + 0.5 * np.minimum(r / 40.0, 1.0))
    kept = pts[rng.random(len(pts)) > p_drop]
    n_spray = int(400 + 2500 * severity)
    rr = rng.exponential(2.5, n_spray) + 0.8
    th = rng.uniform(-math.pi, math.pi, n_spray)
    spray = np.stack(
        [rr * np.cos(th), rr * np.sin(th), rng.uniform(0.0, 2.5, n_spray), rng.uniform(0, 0.08, n_spray)], axis=1
    ).astype(np.float32)
    frame.lidar = replace(frame.lidar, points=np.concatenate([kept, spray]))
    frame.faults["lidar"] = "rain"
    return frame


def lidar_dropout(frame: MultiSensorFrame, severity: float, rng: np.random.Generator, **_) -> MultiSensorFrame:
    frame.lidar = None
    frame.faults["lidar"] = "dropout"
    return frame


def radar_clutter(frame: MultiSensorFrame, severity: float, rng: np.random.Generator, **_) -> MultiSensorFrame:
    """Multipath near a guardrail: many spurious returns with plausible-looking velocities."""
    if frame.radar is None:
        return frame
    n = int(40 + 200 * severity)
    # clutter concentrated along a line, like a guardrail, plus scattered ghosts
    side = rng.choice([-1, 1])
    along = rng.uniform(-50, 50, n)
    off = side * rng.uniform(2.0, 8.0) + rng.normal(0, 1.5, n)
    if rng.random() < 0.5:
        x, y = along, off
    else:
        x, y = off, along
    scatter = rng.random(n) < 0.4
    x[scatter] = rng.uniform(-60, 60, scatter.sum())
    y[scatter] = rng.uniform(-60, 60, scatter.sum())
    v = rng.normal(0, 6.0, (n, 2))
    ghosts = np.stack([x, y, np.full(n, 0.5), rng.uniform(-5, 20, n), v[:, 0], v[:, 1]], axis=1)
    frame.radar = replace(frame.radar, points=np.concatenate([frame.radar.points, ghosts.astype(np.float32)]))
    frame.faults["radar"] = "clutter"
    return frame


def radar_dropout(frame: MultiSensorFrame, severity: float, rng: np.random.Generator, **_) -> MultiSensorFrame:
    frame.radar = None
    frame.faults["radar"] = "dropout"
    return frame


def _desync(modality: str):
    def fn(frame: MultiSensorFrame, severity: float, rng: np.random.Generator, history: History | None = None,
           **_) -> MultiSensorFrame:
        """A stalled driver keeps publishing a stale buffer: data and timestamp from k frames ago."""
        if history is None:
            return frame
        k = max(1, int(round(1 + 4 * severity)))
        old = history(k)
        if old.timestamp_us == frame.timestamp_us:  # no older buffer exists yet: nothing is stale
            return frame
        if modality == "camera":
            frame.cameras = None if old.cameras is None else [replace(c, image=c.image.copy()) for c in old.cameras]
        elif modality == "lidar":
            frame.lidar = old.lidar
        else:
            frame.radar = old.radar
        frame.faults[modality] = "desync"
        return frame

    return fn


FAULTS: dict[str, tuple[str, Callable]] = {
    "camera_blank": ("camera", camera_blank),
    "camera_glare": ("camera", camera_glare),
    "camera_blur": ("camera", camera_blur),
    "camera_dropout": ("camera", camera_dropout),
    "camera_desync": ("camera", _desync("camera")),
    "lidar_rain": ("lidar", lidar_rain),
    "lidar_dropout": ("lidar", lidar_dropout),
    "lidar_desync": ("lidar", _desync("lidar")),
    "radar_clutter": ("radar", radar_clutter),
    "radar_dropout": ("radar", radar_dropout),
    "radar_desync": ("radar", _desync("radar")),
}
FAULT_KINDS = tuple(FAULTS)


@dataclass(frozen=True)
class FaultEvent:
    kind: str
    onset: int  # first affected frame index
    duration: int  # number of frames affected
    severity: float = 0.7

    def active(self, frame_index: int) -> bool:
        return self.onset <= frame_index < self.onset + self.duration


def apply_fault(kind: str, frame: MultiSensorFrame, severity: float, seed: int,
                history: History | None = None) -> MultiSensorFrame:
    """Apply one fault deterministically; returns a modified copy."""
    if kind not in FAULTS:
        raise ValueError(f"unknown fault {kind!r}; known: {', '.join(FAULT_KINDS)}")
    rng = np.random.default_rng((seed, frame.frame_index, FAULT_KINDS.index(kind)))
    return FAULTS[kind][1](frame.copy(), severity, rng, history=history)
