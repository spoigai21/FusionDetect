"""Turn a MultiSensorFrame (+ health report) into fixed-shape network inputs, and back.

Voxelisation and camera-to-BEV sampling grids are computed here in NumPy, outside the network,
so the exported ONNX / TensorRT engine is a pure dense tensor program with static shapes (the same
split production PointPillars deployments make). The camera geometry is an *input*, not a
constant, so the same engine serves any rig calibration.
"""

from __future__ import annotations

import numpy as np

from fusiondetect.config import MODALITIES, REG_CHANNELS, ModelConfig
from fusiondetect.data.frames import Box3D, MultiSensorFrame
from fusiondetect.health.gate import HealthReport

INPUT_NAMES = ("camera", "cam_grid", "cam_weight", "lidar", "radar", "gate")
OUTPUT_NAMES = ("heatmap", "reg", "attribution")


def _cell_index(xy: np.ndarray, cfg: ModelConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    g = cfg.grid
    ix = np.floor((xy[:, 0] - g.x_min) / g.cell).astype(np.int64)
    iy = np.floor((xy[:, 1] - g.y_min) / g.cell).astype(np.int64)
    ok = (ix >= 0) & (ix < g.nx) & (iy >= 0) & (iy < g.ny)
    return ix, iy, ok


def rasterize_lidar(points: np.ndarray | None, cfg: ModelConfig) -> np.ndarray:
    g = cfg.grid
    out = np.zeros((cfg.lidar_channels, g.nx, g.ny), dtype=np.float32)
    if points is None or len(points) == 0:
        return out
    p = points[(points[:, 2] > g.z_min) & (points[:, 2] < g.z_max)]
    ix, iy, ok = _cell_index(p, cfg)
    p, ix, iy = p[ok], ix[ok], iy[ok]
    flat = ix * g.ny + iy
    n = g.nx * g.ny
    cnt = np.bincount(flat, minlength=n).astype(np.float32)
    zsum = np.bincount(flat, weights=p[:, 2], minlength=n)
    isum = np.bincount(flat, weights=p[:, 3], minlength=n)
    zmax = np.full(n, g.z_min, dtype=np.float32)
    np.maximum.at(zmax, flat, p[:, 2])
    nz = np.maximum(cnt, 1)
    occ = cnt > 0
    out[0] = np.log1p(cnt).reshape(g.nx, g.ny)
    out[1] = np.where(occ, zmax, 0).reshape(g.nx, g.ny)
    out[2] = (zsum / nz).reshape(g.nx, g.ny)
    out[3] = (isum / nz).reshape(g.nx, g.ny)
    hs = cfg.lidar_height_slices
    zb = np.clip(((p[:, 2] - g.z_min) / (g.z_max - g.z_min) * hs).astype(np.int64), 0, hs - 1)
    sl = np.bincount(zb * n + flat, minlength=hs * n).reshape(hs, g.nx, g.ny)
    out[4:] = np.log1p(sl)
    return out


def rasterize_radar(points: np.ndarray | None, cfg: ModelConfig) -> np.ndarray:
    g = cfg.grid
    out = np.zeros((cfg.radar_channels, g.nx, g.ny), dtype=np.float32)
    if points is None or len(points) == 0:
        return out
    ix, iy, ok = _cell_index(points, cfg)
    p, ix, iy = points[ok], ix[ok], iy[ok]
    flat = ix * g.ny + iy
    n = g.nx * g.ny
    cnt = np.bincount(flat, minlength=n).astype(np.float32)
    nz = np.maximum(cnt, 1)
    rcs_max = np.full(n, -30.0, dtype=np.float32)
    np.maximum.at(rcs_max, flat, p[:, 3])
    out[0] = np.log1p(cnt).reshape(g.nx, g.ny)
    out[1] = (np.bincount(flat, weights=p[:, 3], minlength=n) / nz / 10.0).reshape(g.nx, g.ny)
    out[2] = np.where(cnt > 0, rcs_max / 10.0, 0).reshape(g.nx, g.ny)
    out[3] = (np.bincount(flat, weights=p[:, 4], minlength=n) / nz / 5.0).reshape(g.nx, g.ny)
    out[4] = (np.bincount(flat, weights=p[:, 5], minlength=n) / nz / 5.0).reshape(g.nx, g.ny)
    return out


def bev_cell_centers(cfg: ModelConfig) -> np.ndarray:
    g = cfg.grid
    xs = g.x_min + (np.arange(g.nx) + 0.5) * g.cell
    ys = g.y_min + (np.arange(g.ny) + 0.5) * g.cell
    return np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1)  # (nx, ny, 2)


def camera_grids(frame: MultiSensorFrame, cfg: ModelConfig, num_cameras: int) -> tuple[np.ndarray, np.ndarray]:
    """Per camera, where each (height, BEV cell) lands in the image, in grid_sample coordinates.

    Returns grid (Ncam, Z*nx, ny, 2) and validity (Ncam, Z, nx, ny).
    """
    g = cfg.grid
    Z = len(cfg.camera_sample_heights)
    H, W = cfg.image_hw
    grid = np.full((num_cameras, Z, g.nx, g.ny, 2), -2.0, dtype=np.float32)
    valid = np.zeros((num_cameras, Z, g.nx, g.ny), dtype=np.float32)
    if not frame.cameras:
        return grid.reshape(num_cameras, Z * g.nx, g.ny, 2), valid
    xy = bev_cell_centers(cfg)
    for ci, cam in enumerate(frame.cameras[:num_cameras]):
        h0, w0 = cam.image.shape[:2]
        K = cam.intrinsic.copy()
        K[0] *= W / w0
        K[1] *= H / h0
        ego_to_cam = np.linalg.inv(cam.cam_to_ego)
        for zi, z in enumerate(cfg.camera_sample_heights):
            pts = np.concatenate([xy, np.full(xy.shape[:2] + (1,), z)], axis=-1).reshape(-1, 3)
            pc = pts @ ego_to_cam[:3, :3].T + ego_to_cam[:3, 3]
            depth = pc[:, 2]
            uv = pc @ K.T
            with np.errstate(divide="ignore", invalid="ignore"):
                u = uv[:, 0] / uv[:, 2]
                v = uv[:, 1] / uv[:, 2]
            ok = (depth > 0.5) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            gu = np.where(ok, (u + 0.5) / W * 2 - 1, -2.0)
            gv = np.where(ok, (v + 0.5) / H * 2 - 1, -2.0)
            grid[ci, zi] = np.stack([gu, gv], axis=-1).reshape(g.nx, g.ny, 2)
            valid[ci, zi] = ok.reshape(g.nx, g.ny)
    return grid.reshape(num_cameras, Z * g.nx, g.ny, 2), valid


def resize_image(img: np.ndarray, hw: tuple[int, int]) -> np.ndarray:
    if img.shape[:2] == hw:
        return img
    from PIL import Image

    return np.asarray(Image.fromarray(img).resize((hw[1], hw[0]), Image.BILINEAR))


def prepare_inputs(frame: MultiSensorFrame, health: HealthReport | None, cfg: ModelConfig,
                   num_cameras: int, use_gate: bool = True) -> dict[str, np.ndarray]:
    """Network inputs for one frame (no batch dim).

    ``gate`` is the per-modality health confidence when ``use_gate`` is set, otherwise a plain
    availability flag (1 if the sensor delivered data, 0 if it is absent): the ablation that shows
    what the gate adds over knowing only that a sensor is missing.
    """
    H, W = cfg.image_hw
    cam = np.zeros((num_cameras, 3, H, W), dtype=np.float32)
    present = {"camera": frame.cameras is not None, "lidar": frame.lidar is not None,
               "radar": frame.radar is not None}
    if frame.cameras:
        for i, c in enumerate(frame.cameras[:num_cameras]):
            cam[i] = resize_image(c.image, (H, W)).transpose(2, 0, 1).astype(np.float32) / 255.0 - 0.5
    grid, valid = camera_grids(frame, cfg, num_cameras)
    if use_gate and health is not None:
        gate = np.array([health.confidence[m] if present[m] else 0.0 for m in MODALITIES], dtype=np.float32)
        per_cam = np.zeros(num_cameras, dtype=np.float32)
        per_cam[: len(health.camera_confidence)] = health.camera_confidence[:num_cameras]
    else:
        gate = np.array([float(present[m]) for m in MODALITIES], dtype=np.float32)
        per_cam = np.full(num_cameras, float(present["camera"]), dtype=np.float32)
    cam_weight = valid * per_cam[:, None, None, None]
    return {
        "camera": cam,
        "cam_grid": grid,
        "cam_weight": cam_weight.astype(np.float32),
        "lidar": rasterize_lidar(frame.lidar.points if frame.lidar else None, cfg),
        "radar": rasterize_radar(frame.radar.points if frame.radar else None, cfg),
        "gate": gate,
    }


def collate(samples: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.stack([s[k] for s in samples]) for k in samples[0]}


# --------------------------------------------------------------------------- targets
def build_targets(boxes: list[Box3D], cfg: ModelConfig, max_objs: int = 128) -> dict[str, np.ndarray]:
    g = cfg.grid
    K = cfg.num_classes
    heat = np.zeros((K, g.nx, g.ny), dtype=np.float32)
    reg = np.zeros((max_objs, REG_CHANNELS), dtype=np.float32)
    idx = np.zeros(max_objs, dtype=np.int64)
    mask = np.zeros(max_objs, dtype=np.float32)
    xs = np.arange(g.nx)[:, None]
    ys = np.arange(g.ny)[None, :]
    n = 0
    for b in boxes:
        if b.label not in cfg.classes or n >= max_objs:
            continue
        fx = (b.center[0] - g.x_min) / g.cell
        fy = (b.center[1] - g.y_min) / g.cell
        ix, iy = int(np.floor(fx)), int(np.floor(fy))
        if not (0 <= ix < g.nx and 0 <= iy < g.ny):
            continue
        k = cfg.classes.index(b.label)
        w, l = b.size[0] / g.cell, b.size[1] / g.cell
        radius = max(1.0, 0.25 * float(np.hypot(w, l)))
        gauss = np.exp(-((xs - ix) ** 2 + (ys - iy) ** 2) / (2 * (radius / 1.5) ** 2))
        np.maximum(heat[k], gauss, out=heat[k])
        reg[n] = [fx - ix, fy - iy, b.center[2], *np.log(b.size), np.sin(b.yaw), np.cos(b.yaw), *b.velocity]
        idx[n] = ix * g.ny + iy
        mask[n] = 1.0
        n += 1
    return {"heatmap": heat, "reg": reg, "index": idx, "mask": mask}


# --------------------------------------------------------------------------- decoding
def _maxpool3(x: np.ndarray) -> np.ndarray:
    p = np.pad(x, ((0, 0), (1, 1), (1, 1)), constant_values=-np.inf)
    out = x.copy()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            out = np.maximum(out, p[:, 1 + dx: 1 + dx + x.shape[1], 1 + dy: 1 + dy + x.shape[2]])
    return out


def decode(heatmap: np.ndarray, reg: np.ndarray, attribution: np.ndarray, cfg: ModelConfig,
           score_threshold: float = 0.05) -> list[Box3D]:
    """One frame: heatmap (K, nx, ny) of probabilities, reg (10, nx, ny), attribution (3, nx, ny)."""
    g = cfg.grid
    peaks = (heatmap == _maxpool3(heatmap)) & (heatmap >= score_threshold)
    k, ix, iy = np.nonzero(peaks)
    scores = heatmap[k, ix, iy]
    order = np.argsort(-scores)[: cfg.max_detections]
    out = []
    for j in order:
        r = reg[:, ix[j], iy[j]]
        x = g.x_min + (ix[j] + r[0]) * g.cell
        y = g.y_min + (iy[j] + r[1]) * g.cell
        size = np.exp(np.clip(r[3:6], -3, 3))
        a = attribution[:, ix[j], iy[j]]
        out.append(Box3D(
            center=np.array([x, y, r[2]], dtype=np.float32),
            size=size.astype(np.float32),
            yaw=float(np.arctan2(r[6], r[7])),
            velocity=r[8:10].astype(np.float32),
            label=cfg.classes[k[j]],
            score=float(scores[j]),
            attribution={m: float(a[i]) for i, m in enumerate(MODALITIES)},
        ))
    return out
