import numpy as np
import pytest

from fusiondetect.data.synthetic import SyntheticScene
from fusiondetect.faults import FAULT_KINDS, FAULTS, FaultEvent, Scenario, apply_fault, outage


def test_synthetic_is_deterministic(scene):
    a, b = scene.frame(3), SyntheticScene(7, num_frames=12).frame(3)
    assert np.array_equal(a.lidar.points, b.lidar.points)
    assert np.array_equal(a.radar.points, b.radar.points)
    assert all(np.array_equal(x.image, y.image) for x, y in zip(a.cameras, b.cameras, strict=True))


def test_synthetic_sensors_are_consistent(scene):
    f = scene.frame(2)
    assert f.lidar.points.shape[1] == 4 and len(f.lidar.points) > 5000
    assert f.radar.points.shape[1] == 6
    assert len(f.cameras) == 4 and f.cameras[0].image.shape == (96, 160, 3)
    assert f.boxes, "visible objects become ground truth"
    # LiDAR points really land on the ground-truth boxes
    b = f.boxes[0]
    d = np.linalg.norm(f.lidar.points[:, :2] - b.center[:2], axis=1)
    assert (d < max(b.size[:2])).sum() > 0


def test_objects_move_at_their_velocity(scene):
    b0 = {b.track_id: b for b in scene.boxes(0)}
    b5 = {b.track_id: b for b in scene.boxes(5)}
    for tid, b in b0.items():
        np.testing.assert_allclose(b5[tid].center[:2], b.center[:2] + b.velocity * 0.5, atol=1e-5)


def test_camera_projects_object_in_front(scene):
    f = scene.frame(0)
    cam = f.cameras[0]  # CAM_FRONT looks along +x
    ego_to_cam = np.linalg.inv(cam.cam_to_ego)
    p = ego_to_cam[:3, :3] @ np.array([20.0, 0.0, 1.5]) + ego_to_cam[:3, 3]
    uv = cam.intrinsic @ p
    u, v = uv[:2] / uv[2]
    assert p[2] > 0 and abs(u - 80) < 1 and abs(v - 48) < 1


@pytest.mark.parametrize("kind", FAULT_KINDS)
def test_every_fault_is_reproducible_and_labelled(scene, kind):
    def hist(k):
        return scene.frame(max(0, 5 - k))

    a = apply_fault(kind, scene.frame(5), 0.8, seed=3, history=hist)
    b = apply_fault(kind, scene.frame(5), 0.8, seed=3, history=hist)
    modality = FAULTS[kind][0]
    assert a.faults[modality] == kind.split("_", 1)[1]
    for x, y in ((a.lidar, b.lidar), (a.radar, b.radar)):
        assert (x is None) == (y is None)
        if x is not None:
            assert np.array_equal(x.points, y.points)
    if a.cameras is not None:
        assert all(np.array_equal(x.image, y.image) for x, y in zip(a.cameras, b.cameras, strict=True))


def test_fault_does_not_mutate_source(scene):
    f = scene.frame(4)
    before = f.lidar.points.copy()
    apply_fault("lidar_rain", f, 0.9, seed=0)
    assert np.array_equal(f.lidar.points, before)


def test_dropout_and_desync_semantics(scene):
    f = apply_fault("lidar_dropout", scene.frame(4), 1.0, 0)
    assert f.lidar is None
    stale = apply_fault("radar_desync", scene.frame(6), 0.5, 0, history=lambda k: scene.frame(6 - k))
    assert stale.radar.timestamp_us < stale.timestamp_us


def test_scenario_window_and_roundtrip(scene):
    s = outage("camera_blank", onset=3, duration=2, seed=9)
    faulted = [bool(f.faults) for f in s.run(scene, range(8))]
    assert faulted == [False, False, False, True, True, False, False, False]
    assert Scenario.from_json(s.to_json()) == s
    assert FaultEvent("x", 3, 2).active(4) and not FaultEvent("x", 3, 2).active(5)
