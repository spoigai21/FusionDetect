import numpy as np
import pytest

from fusiondetect.data.frames import Box3D
from fusiondetect.data.synthetic import synthetic_split
from fusiondetect.eval.metrics import evaluate, frame_f1
from fusiondetect.faults import apply_fault
from fusiondetect.health.gate import GateCalibration, HealthMonitor


@pytest.fixture(scope="module")
def heldout():
    return synthetic_split("val", 2, 6)


def test_gate_trusts_healthy_sensors(gate, heldout):
    for s in heldout:
        prev = None
        for f in s:
            c = gate.assess(f, prev).confidence
            prev = f.radar
            assert min(c.values()) > 0.5, c


@pytest.mark.parametrize("kind", ["camera_blank", "camera_glare", "camera_blur", "lidar_rain", "radar_clutter",
                                  "lidar_dropout", "camera_dropout", "radar_dropout"])
def test_gate_catches_severe_faults(gate, heldout, kind):
    s = heldout[0]
    modality = kind.split("_")[0]
    f = apply_fault(kind, s.frame(3), 0.9, seed=1)
    prev = apply_fault(kind, s.frame(2), 0.9, seed=1).radar
    c = gate.assess(f, prev).confidence
    assert c[modality] < 0.5
    assert all(v > 0.5 for m, v in c.items() if m != modality), c


def test_gate_catches_stale_data(gate, heldout):
    s = heldout[0]
    f = apply_fault("lidar_desync", s.frame(4), 0.5, 0, history=lambda k: s.frame(4 - k))
    assert gate.assess(f).confidence["lidar"] < 0.5


def test_calibration_roundtrip(gate):
    cal = GateCalibration.from_json(gate.cal.to_json())
    assert cal.lidar["log_ring2"].median == pytest.approx(gate.cal.lidar["log_ring2"].median)


def test_monitor_fails_fast_and_recovers_slowly(gate, heldout):
    s = heldout[0]
    mon = HealthMonitor(gate, recovery_rate=0.25)
    mon.update(s.frame(0))
    dropped = mon.update(apply_fault("lidar_dropout", s.frame(1), 1.0, 0))
    assert dropped.confidence["lidar"] == 0.0
    back = [mon.update(s.frame(i)).confidence["lidar"] for i in range(2, 6)]
    assert back[0] == pytest.approx(0.25)
    assert back == sorted(back) and back[-1] > 0.9


def _box(x, y, label="car", score=1.0, yaw=0.0):
    return Box3D(np.array([x, y, 0.8], dtype=np.float32), np.array([1.9, 4.6, 1.6], dtype=np.float32), yaw,
                 np.zeros(2, dtype=np.float32), label, score)


def test_metrics_perfect_and_empty():
    gts = [[_box(10, 0), _box(-5, 8, "pedestrian")], [_box(20, -3)]]
    m = evaluate(gts, gts, ["car", "pedestrian"])
    assert m.mAP == pytest.approx(1.0)
    assert m.NDS == pytest.approx(0.9)  # attribute error held at 1.0 (no attribute head)
    assert evaluate(gts, [[], []], ["car", "pedestrian"]).mAP == 0.0


def test_metrics_distance_thresholds():
    gts = [[_box(10, 0)] for _ in range(5)]
    preds = [[_box(11.5, 0)] for _ in range(5)]  # 1.5 m off: matches at 2 m and 4 m only
    m = evaluate(gts, preds, ["car"])
    assert m.per_class["car"].ap[0.5] == 0.0 and m.per_class["car"].ap[2.0] == pytest.approx(1.0)
    assert m.mAP == pytest.approx(0.5)
    assert m.tp["trans_err"] == pytest.approx(1.5, abs=1e-4)


def test_metrics_false_positives_lower_ap():
    gts = [[_box(10, 0)] for _ in range(4)]
    preds = [[_box(10, 0, score=0.5), _box(30, 30, score=0.9)] for _ in range(4)]
    assert evaluate(gts, preds, ["car"]).mAP < 0.6


def test_frame_f1():
    assert frame_f1([_box(1, 1)], [_box(1.2, 1, score=0.9)]) == 1.0
    assert frame_f1([_box(1, 1)], [_box(1.2, 1, "truck", 0.9)]) == 0.0


def test_runner_covers_scenes_of_different_lengths(gate, tiny_cfg):
    # nuScenes scenes differ in length; the official evaluator rejects any missing sample
    from fusiondetect.data.synthetic import SyntheticScene
    from fusiondetect.eval.conditions import Steady
    from fusiondetect.eval.runner import run_condition

    scenes = [SyntheticScene(7, num_frames=3, image_hw=tiny_cfg.image_hw),
              SyntheticScene(8, num_frames=5, image_hw=tiny_cfg.image_hw)]
    recs = run_condition({}, scenes, Steady(), gate, tiny_cfg, workers=0)
    assert sorted((r.scene, r.frame_index) for r in recs) == [(0, i) for i in range(3)] + [(1, i) for i in range(5)]
