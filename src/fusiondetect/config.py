"""Shared geometry and model configuration.

Everything that must agree between the data pipeline, the model, the evaluator and the exported
engines lives here, so there is exactly one place that defines the BEV grid.
"""

from __future__ import annotations

from dataclasses import dataclass, field

MODALITIES: tuple[str, ...] = ("camera", "lidar", "radar")


@dataclass(frozen=True)
class GridConfig:
    """Bird's-eye-view grid in the ego frame (x forward, y left, z up), metres."""

    x_min: float = -51.2
    x_max: float = 51.2
    y_min: float = -51.2
    y_max: float = 51.2
    z_min: float = -3.0
    z_max: float = 3.0
    cell: float = 0.8

    @property
    def nx(self) -> int:
        return int(round((self.x_max - self.x_min) / self.cell))

    @property
    def ny(self) -> int:
        return int(round((self.y_max - self.y_min) / self.cell))


@dataclass(frozen=True)
class ModelConfig:
    classes: tuple[str, ...] = ("car", "truck", "pedestrian", "bicycle")
    grid: GridConfig = field(default_factory=GridConfig)
    feat_channels: int = 64
    # LiDAR raster: log count, max z, mean z, mean intensity + height slices
    lidar_height_slices: int = 6
    # radar raster: log count, mean rcs, max rcs, mean vx, mean vy
    radar_channels: int = 5
    # camera image size fed to the network (per camera)
    image_hw: tuple[int, int] = (96, 160)
    # heights (m, ego frame) at which BEV cells are projected into the images
    camera_sample_heights: tuple[float, ...] = (0.0, 0.8, 1.6)
    max_detections: int = 100

    @property
    def lidar_channels(self) -> int:
        return 4 + self.lidar_height_slices

    @property
    def num_classes(self) -> int:
        return len(self.classes)


# regression head layout: dx, dy, z, log w, log l, log h, sin yaw, cos yaw, vx, vy
REG_CHANNELS = 10
