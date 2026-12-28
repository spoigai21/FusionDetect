"""nuScenes loader: synchronised camera + LiDAR + radar samples in the FusionDetect frame contract.

Requires ``pip install fusiondetect[nuscenes]`` and the dataset on disk. Every sensor is moved into
the ego frame *at the LiDAR timestamp* (the reference clock), going through the global frame with
each sensor's own ego pose, which is what nuScenes requires because sensors fire at different times.

  cameras  6 x CAM_*, intrinsics and camera->reference-ego transforms
  LiDAR    LIDAR_TOP, single sweep, intensity scaled to [0, 1]
  radar    5 x RADAR_*, ego-motion compensated velocities (vx_comp, vy_comp), merged
  boxes    annotations with >= 1 LiDAR or radar point, mapped to the 10 detection classes

Status: written against the devkit API (v1.1.x) but not yet run against the dataset in this
repository's CI, which has no copy of nuScenes. Treat the first real run as the test.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from fusiondetect.data.frames import Box3D, CameraFrame, LidarFrame, MultiSensorFrame, RadarFrame

CAMERAS = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT")
RADARS = ("RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT", "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT")
DETECTION_CLASSES = ("car", "truck", "bus", "trailer", "construction_vehicle", "pedestrian", "motorcycle",
                     "bicycle", "traffic_cone", "barrier")
DEFAULT_ATTRIBUTE = {"car": "vehicle.parked", "truck": "vehicle.parked", "bus": "vehicle.moving",
                     "trailer": "vehicle.parked", "construction_vehicle": "vehicle.parked",
                     "pedestrian": "pedestrian.moving", "motorcycle": "cycle.without_rider",
                     "bicycle": "cycle.without_rider", "traffic_cone": "", "barrier": ""}


def _pose(rec: dict) -> np.ndarray:
    from pyquaternion import Quaternion

    T = np.eye(4)
    T[:3, :3] = Quaternion(rec["rotation"]).rotation_matrix
    T[:3, 3] = rec["translation"]
    return T


class NuScenesScene:
    """One nuScenes scene as a frame source (keyframes only, 2 Hz)."""

    def __init__(self, nusc, scene_token: str, image_hw: tuple[int, int] | None = None):
        self.nusc = nusc
        self.scene = nusc.get("scene", scene_token)
        self.seed = int(hashlib.sha1(scene_token.encode()).hexdigest()[:8], 16)
        self.image_hw = image_hw
        tokens = []
        t = self.scene["first_sample_token"]
        while t:
            tokens.append(t)
            t = nusc.get("sample", t)["next"]
        self.sample_tokens = tokens

    def __len__(self) -> int:
        return len(self.sample_tokens)

    def _sensor_to_ref(self, sd: dict, ref_ego_inv: np.ndarray) -> np.ndarray:
        cs = self.nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
        ego = self.nusc.get("ego_pose", sd["ego_pose_token"])
        return ref_ego_inv @ _pose(ego) @ _pose(cs)

    def frame(self, i: int) -> MultiSensorFrame:
        from nuscenes.eval.detection.utils import category_to_detection_name
        from nuscenes.utils.data_classes import LidarPointCloud, RadarPointCloud
        from PIL import Image
        from pyquaternion import Quaternion

        nusc = self.nusc
        sample = nusc.get("sample", self.sample_tokens[i])
        lidar_sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
        ref_ego = _pose(nusc.get("ego_pose", lidar_sd["ego_pose_token"]))
        ref_inv = np.linalg.inv(ref_ego)
        root = Path(nusc.dataroot)

        pc = LidarPointCloud.from_file(str(root / lidar_sd["filename"])).points  # (4, N)
        T = self._sensor_to_ref(lidar_sd, ref_inv)
        xyz = (T[:3, :3] @ pc[:3]).T + T[:3, 3]
        lidar = LidarFrame(np.concatenate([xyz, pc[3:4].T / 255.0], 1).astype(np.float32), lidar_sd["timestamp"])

        radar_pts = []
        radar_ts = []
        for ch in RADARS:
            sd = nusc.get("sample_data", sample["data"][ch])
            rp = RadarPointCloud.from_file(str(root / sd["filename"])).points  # (18, N)
            T = self._sensor_to_ref(sd, ref_inv)
            xyz = (T[:3, :3] @ rp[:3]).T + T[:3, 3]
            v = np.stack([rp[8], rp[9], np.zeros(rp.shape[1])])
            v = (T[:3, :3] @ v).T[:, :2]
            radar_pts.append(np.concatenate([xyz, rp[5:6].T, v], 1))
            radar_ts.append(sd["timestamp"])
        radar = RadarFrame(np.concatenate(radar_pts).astype(np.float32), int(np.median(radar_ts)))

        cams = []
        for ch in CAMERAS:
            sd = nusc.get("sample_data", sample["data"][ch])
            cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
            img = Image.open(root / sd["filename"]).convert("RGB")
            K = np.array(cs["camera_intrinsic"], dtype=np.float64)
            if self.image_hw is not None:
                h, w = self.image_hw
                K[0] *= w / img.width
                K[1] *= h / img.height
                img = img.resize((w, h), Image.BILINEAR)
            cams.append(CameraFrame(ch, np.asarray(img), K, self._sensor_to_ref(sd, ref_inv), sd["timestamp"]))

        boxes = []
        q_inv = Quaternion(matrix=ref_ego[:3, :3]).inverse
        for ann_token in sample["anns"]:
            ann = nusc.get("sample_annotation", ann_token)
            name = category_to_detection_name(ann["category_name"])
            if name is None or ann["num_lidar_pts"] + ann["num_radar_pts"] == 0:
                continue
            box = nusc.get_box(ann_token)
            vel = nusc.box_velocity(ann_token)
            vel = np.nan_to_num(q_inv.rotate(np.nan_to_num(vel)))[:2]
            box.translate(-ref_ego[:3, 3])
            box.rotate(q_inv)
            boxes.append(Box3D(box.center.astype(np.float32), box.wlh.astype(np.float32),
                               float(box.orientation.yaw_pitch_roll[0]), vel.astype(np.float32), name))
        return MultiSensorFrame(
            timestamp_us=lidar_sd["timestamp"], cameras=cams, lidar=lidar, radar=radar, boxes=boxes,
            scene_id=self.scene["name"], frame_index=i,
            meta={"sample_token": sample["token"], "ego_to_global": ref_ego.tolist()},
        )


def resolve_split(version: str, split: str) -> str:
    """Map ``train`` / ``val`` to ``mini_train`` / ``mini_val`` for v1.0-mini, whose splits are named so."""
    if "mini" in version and split in ("train", "val"):
        return f"mini_{split}"
    return split


def nuscenes_split(dataroot: str, version: str = "v1.0-trainval", split: str = "val",
                   image_hw: tuple[int, int] | None = None) -> list[NuScenesScene]:
    from nuscenes import NuScenes
    from nuscenes.utils.splits import create_splits_scenes

    nusc = NuScenes(version=version, dataroot=dataroot, verbose=False)
    names = set(create_splits_scenes()[resolve_split(version, split)])
    return [NuScenesScene(nusc, s["token"], image_hw) for s in nusc.scene if s["name"] in names]
