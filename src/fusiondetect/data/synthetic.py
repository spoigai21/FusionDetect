"""A seeded, physically consistent synthetic driving scene with camera, LiDAR and radar.

Why this exists: nuScenes is ~300 GB and needs a CUDA box to train on in any reasonable time.
The synthetic world lets every part of the pipeline (training, the failure simulator, the health
gate, the dropout matrix, recovery timing, export) run end to end on a laptop and in CI, with
ground truth that is exact. It is *not* a substitute for nuScenes numbers, and results produced on
it are always labelled as synthetic.

What is modelled, deliberately:
  * LiDAR is ray cast (32 beams, -30..+10 deg elevation, like the nuScenes HDL-32E) against the
    ground, the objects and static walls, so occlusion and 1/r^2 density fall-off are real.
  * Radar returns are sparse, laterally noisy, carry only the radial component of velocity, have
    class-dependent RCS, and include static clutter from walls plus random false alarms.
  * Four 100-degree pinhole cameras cover 360 degrees; objects are rendered as shaded boxes with
    random paint colours, so class must be inferred from shape and size, not colour.
  * Objects move at constant velocity; the ego vehicle is parked (no ego motion).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from fusiondetect.data.frames import Box3D, CameraFrame, LidarFrame, MultiSensorFrame, RadarFrame

DT_US = 100_000  # 10 Hz
LIDAR_ORIGIN = np.array([0.0, 0.0, 1.8])
CAMERA_HEIGHT = 1.5
CAMERA_YAWS_DEG = (0.0, 90.0, 180.0, 270.0)
CAMERA_NAMES = ("CAM_FRONT", "CAM_LEFT", "CAM_BACK", "CAM_RIGHT")
CAMERA_HFOV_DEG = 100.0

# class: (w, l, h) mean, relative size jitter, max speed m/s, radar returns lambda, rcs range dBsm
CLASS_SPECS = {
    "car": ((1.9, 4.6, 1.6), 0.08, 12.0, 2.5, (5.0, 15.0)),
    "truck": ((2.6, 8.5, 3.3), 0.12, 9.0, 3.5, (15.0, 25.0)),
    "pedestrian": ((0.7, 0.7, 1.75), 0.08, 1.6, 0.7, (-8.0, -1.0)),
    "bicycle": ((0.6, 1.8, 1.3), 0.08, 6.0, 0.9, (-3.0, 4.0)),
}
CLASS_PROBS = {"car": 0.5, "truck": 0.12, "pedestrian": 0.25, "bicycle": 0.13}
INTENSITY = {"car": 0.55, "truck": 0.45, "pedestrian": 0.25, "bicycle": 0.35, "wall": 0.2}


@dataclass
class _Obj:
    label: str
    center0: np.ndarray  # (3,) at t = 0
    size: np.ndarray  # w, l, h
    yaw: float
    velocity: np.ndarray  # (2,)
    colour: tuple[int, int, int]
    track_id: int

    def center(self, t: float) -> np.ndarray:
        c = self.center0.copy()
        c[:2] += self.velocity * t
        return c


def _camera_calib(yaw_deg: float, hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    h, w = hw
    f = (w / 2) / math.tan(math.radians(CAMERA_HFOV_DEG / 2))
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)
    y = math.radians(yaw_deg)
    fwd = np.array([math.cos(y), math.sin(y), 0.0])
    right = np.array([math.sin(y), -math.cos(y), 0.0])
    down = np.array([0.0, 0.0, -1.0])
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = right, down, fwd  # camera axes x right, y down, z forward
    T[:3, 3] = [0.0, 0.0, CAMERA_HEIGHT]
    return K, T


def _box_corners(center: np.ndarray, size: np.ndarray, yaw: float) -> np.ndarray:
    w, l, h = size
    x = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * l / 2
    y = np.array([1, -1, -1, 1, 1, -1, -1, 1]) * w / 2
    z = np.array([-1, -1, -1, -1, 1, 1, 1, 1]) * h / 2
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([c * x - s * y + center[0], s * x + c * y + center[1], z + center[2]], axis=1)


# faces as corner indices (counter-clockwise seen from outside) and their outward normal in box frame
_FACES = (
    ((0, 1, 5, 4), (1, 0, 0)),
    ((2, 3, 7, 6), (-1, 0, 0)),
    ((3, 0, 4, 7), (0, 1, 0)),
    ((1, 2, 6, 5), (0, -1, 0)),
    ((4, 5, 6, 7), (0, 0, 1)),
)


class SyntheticScene:
    """A deterministic scene. ``frame(i)`` always returns the same data for the same seed."""

    def __init__(self, seed: int, num_frames: int = 40, image_hw: tuple[int, int] = (96, 160)):
        self.seed = seed
        self.num_frames = num_frames
        self.image_hw = image_hw
        rng = np.random.default_rng(seed)
        self.brightness = float(rng.uniform(0.75, 1.15))
        self.ground_tone = int(rng.integers(70, 110))
        self.objects = self._spawn(rng)
        self.walls = self._walls(rng)
        self.cam_calibs = [_camera_calib(y, image_hw) for y in CAMERA_YAWS_DEG]
        el = np.radians(np.linspace(-30.0, 10.0, 32))
        az = np.radians(np.arange(0.0, 360.0, 0.5))
        E, A = np.meshgrid(el, az, indexing="ij")
        self._ray_dirs = np.stack(
            [np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], axis=-1
        ).reshape(-1, 3)

    # ---------------------------------------------------------------- scene layout
    def _spawn(self, rng: np.random.Generator) -> list[_Obj]:
        labels = list(CLASS_PROBS)
        probs = np.array([CLASS_PROBS[k] for k in labels])
        n = int(rng.integers(10, 26))
        objs: list[_Obj] = []
        tries = 0
        while len(objs) < n and tries < 500:
            tries += 1
            label = labels[rng.choice(len(labels), p=probs)]
            mean, jit, vmax, _, _ = CLASS_SPECS[label]
            size = np.array(mean) * (1 + rng.normal(0, jit, 3))
            r = rng.uniform(4.0, 48.0)
            th = rng.uniform(-math.pi, math.pi)
            xy = np.array([r * math.cos(th), r * math.sin(th)])
            if any(np.linalg.norm(xy - o.center0[:2]) < (max(size[:2]) + max(o.size[:2])) / 2 + 0.5 for o in objs):
                continue
            # road-like structure: vehicles mostly aligned with x or y axis
            if label in ("car", "truck", "bicycle") and rng.random() < 0.8:
                yaw = float(rng.choice([0, math.pi / 2, math.pi, -math.pi / 2]) + rng.normal(0, 0.08))
            else:
                yaw = float(rng.uniform(-math.pi, math.pi))
            speed = 0.0 if rng.random() < 0.35 else float(rng.uniform(0.2, 1.0) * vmax)
            vel = speed * np.array([math.cos(yaw), math.sin(yaw)])
            col = tuple(int(v) for v in rng.integers(40, 230, 3))
            objs.append(_Obj(label, np.array([xy[0], xy[1], size[2] / 2]), size, yaw, vel, col, len(objs)))
        return objs

    def _walls(self, rng: np.random.Generator) -> list[tuple[np.ndarray, np.ndarray, float]]:
        """Unlabelled static structure: long walls beyond the object annulus, plus poles and
        barriers among the objects. They return LiDAR points, radar clutter and image pixels but
        are never ground truth, so the detector has to learn what is *not* an object."""
        walls = []
        for _ in range(int(rng.integers(2, 6))):
            side = rng.choice([-1, 1])
            along_x = rng.random() < 0.5
            off = side * rng.uniform(50.0, 58.0)
            length = rng.uniform(10, 40)
            pos = rng.uniform(-40, 40)
            h = rng.uniform(1.0, 4.0)
            c = np.array([pos, off, h / 2]) if along_x else np.array([off, pos, h / 2])
            walls.append((c, np.array([0.4, length, h]), 0.0 if along_x else math.pi / 2))
        n_static = int(rng.integers(3, 10))
        tries = 0
        while n_static > 0 and tries < 300:
            tries += 1
            r, th = rng.uniform(4.0, 48.0), rng.uniform(-math.pi, math.pi)
            xy = np.array([r * math.cos(th), r * math.sin(th)])
            if rng.random() < 0.5:  # pole
                size = np.array([0.3, 0.3, rng.uniform(2.5, 5.0)])
            else:  # barrier
                size = np.array([0.4, rng.uniform(1.5, 6.0), rng.uniform(0.6, 1.1)])
            if any(np.linalg.norm(xy - o.center0[:2]) < (max(size[:2]) + max(o.size[:2])) / 2 + 0.5
                   for o in self.objects):
                continue
            walls.append((np.array([xy[0], xy[1], size[2] / 2]), size, float(rng.uniform(0, math.pi))))
            n_static -= 1
        return walls

    # ---------------------------------------------------------------- state
    def boxes(self, frame_index: int) -> list[Box3D]:
        t = frame_index * DT_US / 1e6
        return [
            Box3D(o.center(t), o.size.copy(), o.yaw, o.velocity.copy(), o.label, 1.0, o.track_id)
            for o in self.objects
        ]

    def frame(self, frame_index: int) -> MultiSensorFrame:
        ts = frame_index * DT_US
        lidar, hits = self.lidar(frame_index)
        return MultiSensorFrame(
            timestamp_us=ts,
            cameras=self.cameras(frame_index),
            lidar=lidar,
            radar=self.radar(frame_index, hits),
            boxes=[b for b, h in zip(self.boxes(frame_index), hits, strict=True) if h > 0],
            scene_id=f"synthetic-{self.seed}",
            frame_index=frame_index,
        )

    def __len__(self) -> int:
        return self.num_frames

    def __iter__(self):
        for i in range(self.num_frames):
            yield self.frame(i)

    # ---------------------------------------------------------------- LiDAR
    def _solids(self, t: float):
        for o in self.objects:
            yield o.center(t), o.size, o.yaw, o.label, o.track_id
        for c, s, y in self.walls:
            yield c, s, y, "wall", -1

    def lidar(self, frame_index: int) -> tuple[LidarFrame, np.ndarray]:
        """Ray cast; returns the sweep and per-object hit counts (used for visibility)."""
        t = frame_index * DT_US / 1e6
        rng = np.random.default_rng((self.seed, frame_index, 1))
        d = self._ray_dirs
        o = LIDAR_ORIGIN
        best = np.full(len(d), np.inf)
        who = np.full(len(d), -2, dtype=np.int64)  # -2 nothing, -1 wall, >=0 object id
        inten = np.zeros(len(d))
        with np.errstate(divide="ignore", invalid="ignore"):
            tg = np.where(d[:, 2] < -1e-6, -o[2] / d[:, 2], np.inf)
        best = np.minimum(best, tg)
        inten[np.isfinite(tg)] = 0.12
        for center, size, yaw, label, tid in self._solids(t):
            c, s = math.cos(-yaw), math.sin(-yaw)
            rel = o - center
            lo = np.array([c * rel[0] - s * rel[1], s * rel[0] + c * rel[1], rel[2]])
            ld = np.stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1], d[:, 2]], axis=1)
            half = np.array([size[1], size[0], size[2]]) / 2  # box frame: x along length
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (-half - lo) / ld
                t2 = (half - lo) / ld
            tmin = np.nanmax(np.minimum(t1, t2), axis=1)
            tmax = np.nanmin(np.maximum(t1, t2), axis=1)
            hit = (tmax >= tmin) & (tmin > 0) & (tmin < best)
            best[hit] = tmin[hit]
            who[hit] = tid
            inten[hit] = INTENSITY[label]
        valid = np.isfinite(best) & (best < 75.0)
        rngs = best[valid] + rng.normal(0, 0.02, valid.sum())
        pts = o + d[valid] * rngs[:, None]
        it = np.clip(inten[valid] + rng.normal(0, 0.04, valid.sum()), 0, 1)
        keep = rng.random(len(pts)) > 0.05  # natural dropouts (dark/specular surfaces)
        pts, it, owner = pts[keep], it[keep], who[valid][keep]
        hits = np.bincount(owner[owner >= 0], minlength=len(self.objects))
        cloud = np.concatenate([pts, it[:, None]], axis=1).astype(np.float32)
        return LidarFrame(cloud, frame_index * DT_US), hits

    # ---------------------------------------------------------------- radar
    def radar(self, frame_index: int, hits: np.ndarray | None = None) -> RadarFrame:
        t = frame_index * DT_US / 1e6
        rng = np.random.default_rng((self.seed, frame_index, 2))
        if hits is None:
            hits = self.lidar(frame_index)[1]
        rows = []
        for o, h in zip(self.objects, hits, strict=True):
            if h == 0:
                continue
            c = o.center(t)
            r = float(np.linalg.norm(c[:2]))
            if r > 70:
                continue
            _, _, _, lam, (rcs_lo, rcs_hi) = CLASS_SPECS[o.label]
            for _ in range(rng.poisson(lam)):
                # return from the near side of the object, noisy laterally (radar azimuth is coarse)
                los = c[:2] / max(r, 1e-3)
                p = c[:2] - los * min(o.size[:2]) / 2
                perp = np.array([-los[1], los[0]])
                p = p + perp * rng.normal(0, 0.15 + 0.01 * r) + los * rng.normal(0, 0.15)
                vr = float(np.dot(o.velocity, los)) + rng.normal(0, 0.1)
                rows.append([p[0], p[1], 0.5, rng.uniform(rcs_lo, rcs_hi), vr * los[0], vr * los[1]])
        for wc, ws, wy in self.walls:  # static clutter from walls
            for _ in range(rng.poisson(2.0)):
                u = rng.uniform(-0.5, 0.5) * ws[1]
                p = wc[:2] + u * np.array([math.cos(wy), math.sin(wy)])
                if np.linalg.norm(p) < 70:
                    rows.append([p[0], p[1], 0.5, rng.uniform(0, 12), 0.0, 0.0])
        for _ in range(rng.poisson(2.0)):  # false alarms
            r, th = rng.uniform(5, 70), rng.uniform(-math.pi, math.pi)
            rows.append([r * math.cos(th), r * math.sin(th), 0.5, rng.uniform(-10, 5), 0.0, 0.0])
        pts = np.array(rows, dtype=np.float32).reshape(-1, 6)
        return RadarFrame(pts, frame_index * DT_US)

    # ---------------------------------------------------------------- cameras
    def cameras(self, frame_index: int) -> list[CameraFrame]:
        t = frame_index * DT_US / 1e6
        rng = np.random.default_rng((self.seed, frame_index, 3))
        out = []
        for name, (K, T) in zip(CAMERA_NAMES, self.cam_calibs, strict=True):
            img = self._render(K, T, t, rng)
            out.append(CameraFrame(name, img, K.copy(), T.copy(), frame_index * DT_US))
        return out

    def _render(self, K: np.ndarray, T: np.ndarray, t: float, rng: np.random.Generator) -> np.ndarray:
        h, w = self.image_hw
        horizon = int(K[1, 2])
        img = np.zeros((h, w, 3), dtype=np.float32)
        sky = np.linspace(200, 150, horizon)[:, None, None] * np.array([0.8, 0.9, 1.0])
        img[:horizon] = sky
        ground_rows = np.arange(h - horizon)[:, None, None]
        img[horizon:] = self.ground_tone + ground_rows * 0.4
        pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(pil)
        ego_to_cam = np.linalg.inv(T)
        solids = []
        for center, size, yaw, label, tid in self._solids(t):
            col = (120, 115, 110) if label == "wall" else self.objects[tid].colour
            solids.append((center, size, yaw, col))
        cam_centers = [(ego_to_cam[:3, :3] @ s[0] + ego_to_cam[:3, 3]) for s in solids]
        order = np.argsort([-np.linalg.norm(c) for c in cam_centers])
        light = np.array([0.4, 0.3, 0.85])
        light /= np.linalg.norm(light)
        for i in order:
            center, size, yaw, col = solids[i]
            corners = _box_corners(center, size, yaw)
            cc = corners @ ego_to_cam[:3, :3].T + ego_to_cam[:3, 3]
            if (cc[:, 2] < 0.3).all():
                continue
            cy, sy = math.cos(yaw), math.sin(yaw)
            R = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
            for idx, n_local in _FACES:
                face = cc[list(idx)]
                if (face[:, 2] < 0.3).any():
                    continue
                n = R @ np.array(n_local, dtype=float)
                n_cam = ego_to_cam[:3, :3] @ n
                if np.dot(n_cam, face.mean(0)) >= 0:  # back-face cull
                    continue
                uv = face @ K.T
                uv = uv[:, :2] / uv[:, 2:3]
                if (np.abs(uv) > 4 * w).any():
                    continue
                shade = 0.45 + 0.55 * max(0.0, float(np.dot(n, light)))
                fill = tuple(int(min(255, c * shade)) for c in col)
                draw.polygon([tuple(p) for p in uv], fill=fill)
        img = np.asarray(pil).astype(np.float32) * self.brightness
        img += rng.normal(0, 4.0, img.shape)
        return np.clip(img, 0, 255).astype(np.uint8)


def synthetic_split(split: str, num_scenes: int, num_frames: int = 40, image_hw=(96, 160)) -> list[SyntheticScene]:
    """Disjoint seed ranges per split so train and evaluation never share a scene."""
    base = {"train": 0, "val": 1_000_000, "test": 2_000_000}[split]
    return [SyntheticScene(base + i, num_frames, image_hw) for i in range(num_scenes)]
