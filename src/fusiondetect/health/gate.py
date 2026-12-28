"""The health gate: per-modality confidence from signal statistics, never from the detector.

Keeping the gate independent of the detector is the point. A detector fed garbage will often be
confidently wrong, so its own scores cannot tell you a sensor has failed. The gate instead asks
whether each signal still *looks like* a healthy instance of that sensor:

  camera  sharpness (variance of the Laplacian on a denoised image), contrast, saturated and black
          pixel fractions, scored per camera. Images darker than NIGHT_BRIGHTNESS on average are
          scored against references fitted on night images when calibration saw any, so a healthy
          night camera is not mistaken for a failing day camera
  LiDAR   point density per range ring against the calibrated expectation, plus isolated
          near-field above-ground returns (rain spray)
  radar   return count against expectation, temporal consistency (the fraction of returns that
          have a neighbour in the previous sweep), and incoherent movers: returns with ego-motion
          compensated speed above 1.5 m/s that no return within 4 m agrees with on velocity.
          Static structure reads near zero and a real moving object gives agreeing returns, so
          multipath ghosts with arbitrary Doppler stand out even when the total count does not
  all     timestamp skew against the reference clock (a stalled driver republishing stale data)

Every statistic is turned into a [0, 1] score against robust healthy references (median and MAD)
fitted by :meth:`HealthGate.calibrate`. A modality's confidence is the product of its scores.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.ndimage import laplace, uniform_filter
from scipy.spatial import cKDTree

from fusiondetect.config import MODALITIES
from fusiondetect.data.frames import CameraFrame, LidarFrame, MultiSensorFrame, RadarFrame

LIDAR_RINGS = (0.0, 5.0, 10.0, 20.0, 35.0, 60.0)
NIGHT_BRIGHTNESS = 80.0  # mean grey level (0-255) below which a camera image is scored as night
MIN_NIGHT_IMAGES = 30  # fewer night images than this in calibration: no night reference


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


def camera_stats(cam: CameraFrame) -> dict[str, float]:
    g = cam.image.astype(np.float32).mean(axis=2)
    g = uniform_filter(g, size=3)  # suppress pixel noise so sharpness measures scene structure
    return {
        "log_sharpness": float(np.log(np.var(laplace(g)) + 1e-3)),
        "contrast": float(g.std()),
        "saturated": float((g > 245).mean()),
        "dark": float((g < 20).mean()),
        "brightness": float(g.mean()),
    }


def lidar_stats(lidar: LidarFrame) -> dict[str, float]:
    p = lidar.points
    r = np.linalg.norm(p[:, :2], axis=1)
    counts = np.histogram(r, bins=LIDAR_RINGS)[0]
    d = {f"log_ring{i}": float(np.log1p(c)) for i, c in enumerate(counts)}
    # rain spray is volumetric: near-field returns with no neighbour close by. A real surface
    # (a car parked next to the ego vehicle) gives densely neighboured returns instead.
    near = p[(r < 4.0) & (p[:, 2] > 0.3), :3]
    isolated = 0
    if len(near) > 1:
        dist, _ = cKDTree(near).query(near, k=2)
        isolated = int((dist[:, 1] > 0.25).sum())
    d["log_spray"] = float(np.log1p(isolated))
    return d


RADAR_MOVING_MPS = 1.5
RADAR_NEIGHBOUR_M = 4.0
RADAR_AGREE_MPS = 1.5


def _incoherent_movers(p: np.ndarray) -> int:
    moving = np.flatnonzero(np.linalg.norm(p[:, 4:6], axis=1) > RADAR_MOVING_MPS)
    if len(moving) == 0:
        return 0
    tree = cKDTree(p[:, :2])
    count = 0
    for j, nb in zip(moving, tree.query_ball_point(p[moving, :2], RADAR_NEIGHBOUR_M), strict=True):
        agree = np.linalg.norm(p[nb, 4:6] - p[j, 4:6], axis=1) < RADAR_AGREE_MPS
        count += int(agree.sum() <= 1)  # only itself
    return count


def radar_stats(radar: RadarFrame, prev: RadarFrame | None) -> dict[str, float]:
    p = radar.points
    d = {"log_count": float(np.log1p(len(p))), "log_incoherent": float(np.log1p(_incoherent_movers(p)))}
    if prev is None or len(p) == 0 or len(prev.points) == 0:
        d["consistency"] = float("nan")
    else:
        diff = p[:, None, :2] - prev.points[None, :, :2]
        nearest = np.sqrt((diff**2).sum(-1)).min(axis=1)
        d["consistency"] = float((nearest < 2.0).mean())
    return d


@dataclass
class RobustRef:
    median: float
    mad: float

    @classmethod
    def fit(cls, values: list[float], floor: float) -> RobustRef:
        v = np.asarray([x for x in values if np.isfinite(x)], dtype=np.float64)
        if len(v) == 0:
            return cls(0.0, floor)
        med = float(np.median(v))
        return cls(med, max(floor, float(1.4826 * np.median(np.abs(v - med)))))

    def z(self, x: float) -> float:
        return (x - self.median) / self.mad


@dataclass
class GateCalibration:
    camera: dict[str, RobustRef] = field(default_factory=dict)
    lidar: dict[str, RobustRef] = field(default_factory=dict)
    radar: dict[str, RobustRef] = field(default_factory=dict)
    camera_night: dict[str, RobustRef] = field(default_factory=dict)  # empty: no night reference

    _GROUPS = (*MODALITIES, "camera_night")

    def to_json(self) -> str:
        return json.dumps({m: {k: asdict(v) for k, v in getattr(self, m).items()} for m in self._GROUPS})

    @classmethod
    def from_json(cls, s: str) -> GateCalibration:
        d = json.loads(s)
        return cls(**{m: {k: RobustRef(**v) for k, v in d.get(m, {}).items()} for m in cls._GROUPS})


@dataclass
class HealthReport:
    confidence: dict[str, float]  # modality -> [0, 1]
    camera_confidence: list[float]  # per camera
    details: dict[str, dict[str, float]]

    def degraded(self, threshold: float = 0.5) -> dict[str, bool]:
        return {m: c < threshold for m, c in self.confidence.items()}

    def to_dict(self) -> dict:
        return {
            "confidence": {k: round(v, 4) for k, v in self.confidence.items()},
            "camera_confidence": [round(v, 4) for v in self.camera_confidence],
            "details": self.details,
        }


class HealthGate:
    """Stateless per-frame assessment. Use :class:`HealthMonitor` for a stream."""

    sync_tolerance_us = 20_000
    sync_zero_us = 80_000

    def __init__(self, calibration: GateCalibration | None = None):
        self.cal = calibration

    # ------------------------------------------------------------------ calibration
    @classmethod
    def calibrate(cls, frames: list[MultiSensorFrame]) -> HealthGate:
        cam_v: dict[str, list[float]] = {}
        night_v: dict[str, list[float]] = {}
        lid_v: dict[str, list[float]] = {}
        rad_v: dict[str, list[float]] = {}
        prev = None
        for f in frames:
            for c in f.cameras or []:
                st = camera_stats(c)
                target = night_v if st["brightness"] < NIGHT_BRIGHTNESS else cam_v
                for k, v in st.items():
                    target.setdefault(k, []).append(v)
            if f.lidar is not None:
                for k, v in lidar_stats(f.lidar).items():
                    lid_v.setdefault(k, []).append(v)
            if f.radar is not None:
                same_scene = prev is not None and prev[0] == f.scene_id
                for k, v in radar_stats(f.radar, prev[1] if same_scene else None).items():
                    rad_v.setdefault(k, []).append(v)
                prev = (f.scene_id, f.radar)
        floors = {"log_sharpness": 0.15, "contrast": 2.0, "log_count": 0.15, "consistency": 0.05,
                  "log_incoherent": 0.3}
        if len(night_v.get("brightness", [])) < MIN_NIGHT_IMAGES or not cam_v:
            # too few night images for their own reference (or nothing else): one shared reference
            for k, v in night_v.items():
                cam_v.setdefault(k, []).extend(v)
            night_v = {}
        cal = GateCalibration(
            camera={k: RobustRef.fit(v, floors.get(k, 0.01)) for k, v in cam_v.items()},
            camera_night={k: RobustRef.fit(v, floors.get(k, 0.05 if k == "dark" else 0.01))
                          for k, v in night_v.items()},
            lidar={k: RobustRef.fit(v, 1.0 if k == "log_spray" else 0.1) for k, v in lid_v.items()},
            radar={k: RobustRef.fit(v, floors.get(k, 0.05)) for k, v in rad_v.items()},
        )
        return cls(cal)

    # ------------------------------------------------------------------ scoring
    def _sync(self, ts: int, ref: int) -> float:
        skew = abs(ts - ref)
        if skew <= self.sync_tolerance_us:
            return 1.0
        return max(0.0, 1.0 - (skew - self.sync_tolerance_us) / (self.sync_zero_us - self.sync_tolerance_us))

    def _camera(self, cam: CameraFrame) -> tuple[float, dict[str, float]]:
        s = camera_stats(cam)
        night = bool(self.cal.camera_night) and s["brightness"] < NIGHT_BRIGHTNESS
        c = self.cal.camera_night if night else self.cal.camera
        # one-sided: a camera is sick when it gets blurrier / flatter than healthy, never sharper
        sharp = _sigmoid(1.5 * (c["log_sharpness"].z(s["log_sharpness"]) + 4.0))
        contrast = _sigmoid(1.5 * (c["contrast"].z(s["contrast"]) + 4.0))
        overexposed = 1.0 - min(1.0, max(0.0, (s["saturated"] - 0.05) / 0.25))
        if night:  # darkness is normal at night: penalise only darker than healthy night images
            underexposed = _sigmoid(-1.5 * (c["dark"].z(s["dark"]) - 4.0))
        else:
            underexposed = 1.0 - min(1.0, max(0.0, (s["dark"] - 0.3) / 0.4))
        exposure = overexposed * underexposed
        return sharp * contrast * exposure, {**s, "night": float(night), "score_sharp": sharp,
                                             "score_contrast": contrast, "score_exposure": exposure}

    def _lidar(self, lidar: LidarFrame) -> tuple[float, dict[str, float]]:
        s = lidar_stats(lidar)
        c = self.cal.lidar
        # density deficit in the mid/far rings (absorption, occlusion of the window, dead lasers)
        deficits = [min(0.0, c[f"log_ring{i}"].z(s[f"log_ring{i}"])) for i in range(1, len(LIDAR_RINGS) - 1)]
        density = _sigmoid(1.2 * (float(np.mean(deficits)) + 4.0))
        spray = _sigmoid(-1.5 * (c["log_spray"].z(s["log_spray"]) - 4.0))
        return density * spray, {**s, "score_density": density, "score_spray": spray}

    def _radar(self, radar: RadarFrame, prev: RadarFrame | None) -> tuple[float, dict[str, float]]:
        s = radar_stats(radar, prev)
        c = self.cal.radar
        count = _sigmoid(-1.5 * (abs(c["log_count"].z(s["log_count"])) - 4.0))
        cons = 1.0 if not np.isfinite(s["consistency"]) else _sigmoid(
            1.5 * (c["consistency"].z(s["consistency"]) + 4.0)
        )
        # one-sided: ghosts add incoherent movers; a calibration from before this statistic skips it
        incoh = 1.0
        if "log_incoherent" in c:
            incoh = _sigmoid(-1.5 * (c["log_incoherent"].z(s["log_incoherent"]) - 4.0))
        return count * cons * incoh, {**s, "score_count": count, "score_consistency": cons,
                                      "score_incoherent": incoh}

    def assess(self, frame: MultiSensorFrame, prev_radar: RadarFrame | None = None) -> HealthReport:
        if self.cal is None:
            raise RuntimeError("HealthGate is not calibrated; call HealthGate.calibrate(healthy_frames)")
        ref = frame.timestamp_us
        details: dict[str, dict[str, float]] = {}
        conf: dict[str, float] = {}
        cam_conf: list[float] = []
        if frame.cameras:
            for cam in frame.cameras:
                sc, d = self._camera(cam)
                sc *= self._sync(cam.timestamp_us, ref)
                cam_conf.append(sc)
                details[cam.name] = d
            conf["camera"] = float(np.mean(cam_conf))
        else:
            conf["camera"] = 0.0
        if frame.lidar is not None:
            sc, details["lidar"] = self._lidar(frame.lidar)
            conf["lidar"] = sc * self._sync(frame.lidar.timestamp_us, ref)
        else:
            conf["lidar"] = 0.0
        if frame.radar is not None:
            sc, details["radar"] = self._radar(frame.radar, prev_radar)
            conf["radar"] = sc * self._sync(frame.radar.timestamp_us, ref)
        else:
            conf["radar"] = 0.0
        return HealthReport(conf, cam_conf, details)


class HealthMonitor:
    """Stateful wrapper for a stream: fail fast, recover deliberately.

    Confidence drops to the raw value immediately, but may only rise by ``recovery_rate`` per frame.
    That asymmetry stops a flickering sensor from being trusted on its one good frame, at the cost
    of a few frames of recovery latency after a genuine return. The recovery experiment measures
    exactly that cost.
    """

    def __init__(self, gate: HealthGate, recovery_rate: float = 0.34):
        self.gate = gate
        self.recovery_rate = recovery_rate
        self.reset()

    def reset(self) -> None:
        self._state: dict[str, float] | None = None
        self._cam_state: list[float] | None = None
        self._prev_radar: RadarFrame | None = None

    def _step(self, prev: float, raw: float) -> float:
        return raw if raw <= prev else min(raw, prev + self.recovery_rate)

    def update(self, frame: MultiSensorFrame) -> HealthReport:
        raw = self.gate.assess(frame, self._prev_radar)
        self._prev_radar = frame.radar
        if self._state is None:
            self._state = dict(raw.confidence)
        else:
            self._state = {m: self._step(self._state[m], raw.confidence[m]) for m in MODALITIES}
        if self._cam_state is None or len(self._cam_state) != len(raw.camera_confidence):
            self._cam_state = list(raw.camera_confidence)
        else:
            self._cam_state = [self._step(p, r) for p, r in zip(self._cam_state, raw.camera_confidence, strict=True)]
        details = dict(raw.details)
        details["raw_confidence"] = dict(raw.confidence)
        return HealthReport(dict(self._state), list(self._cam_state), details)
