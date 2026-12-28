"""Real-data checks on nuScenes-mini. Skipped unless the dataset is on disk.

The dataset's licence keeps it out of the repository and CI. Unpack ``v1.0-mini`` into
``data/nuscenes`` (or point ``FUSIONDETECT_NUSCENES_MINI`` at it) and these run with the rest of
the suite. They guard the code paths the synthetic world cannot: real calibration and pose chains,
scenes of different lengths, the official devkit's checks, and six real cameras end to end.
"""

import json
import os
import threading
import urllib.request
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(os.environ.get("FUSIONDETECT_NUSCENES_MINI", Path(__file__).parents[1] / "data" / "nuscenes"))
pytestmark = pytest.mark.skipif(not (ROOT / "v1.0-mini").is_dir(), reason=f"nuScenes-mini not found at {ROOT}")

IMAGE_HW = (64, 112)


@pytest.fixture(scope="module")
def splits():
    pytest.importorskip("nuscenes")
    from fusiondetect.data.nuscenes import nuscenes_split

    return {s: nuscenes_split(str(ROOT), "v1.0-mini", s, IMAGE_HW) for s in ("train", "val")}


@pytest.fixture(scope="module")
def real_gate(splits):
    from fusiondetect.train import calibrate_gate

    return calibrate_gate(scenes=splits["train"], frames=12)


def _points_in_box(p, b):
    d = p[:, :3] - b.center
    c, s = np.cos(-b.yaw), np.sin(-b.yaw)
    lx, ly = c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]
    return int(((abs(lx) < b.size[1] / 2) & (abs(ly) < b.size[0] / 2) & (abs(d[:, 2]) < b.size[2] / 2)).sum())


def test_splits_and_frames(splits):
    assert len(splits["train"]) == 8 and len(splits["val"]) == 2
    f = splits["val"][0].frame(5)
    assert len(f.cameras) == 6 and all(c.image.shape == (*IMAGE_HW, 3) for c in f.cameras)
    assert f.lidar.points.shape[1] == 4 and len(f.lidar.points) > 10_000
    assert f.radar.points.shape[1] == 6 and len(f.radar.points) > 20
    assert f.boxes and "sample_token" in f.meta


def test_boxes_line_up_with_lidar(splits):
    # sensor and annotation transforms both go through the global frame; if either is wrong the
    # boxes drift off their points
    hits = [_points_in_box(f.lidar.points, b) > 0 for s in splits["val"] for f in (s.frame(0), s.frame(20))
            for b in f.boxes]
    assert np.mean(hits) > 0.9


def test_runner_covers_every_sample(splits, real_gate):
    from fusiondetect.config import ModelConfig
    from fusiondetect.data.nuscenes import DETECTION_CLASSES
    from fusiondetect.eval.conditions import Steady
    from fusiondetect.eval.runner import run_condition

    cfg = ModelConfig(classes=DETECTION_CLASSES, image_hw=IMAGE_HW)
    val = splits["val"]
    recs = run_condition({}, val, Steady(), real_gate, cfg, None, 6, workers=0)
    assert len(recs) == sum(len(s) for s in val)  # the two scenes differ in length


def test_ground_truth_scores_the_ceiling_in_the_official_devkit(splits, tmp_path):
    # converter check: ground truth sent through the submission path must come back exact
    from fusiondetect.eval.nuscenes_eval import evaluate_nuscenes

    val = splits["val"]
    frames = [s.frame(i) for s in val for i in range(len(s))]
    preds = [[replace(b, score=1.0) for b in f.boxes] for f in frames]
    m = evaluate_nuscenes(val[0].nusc, frames, preds, tmp_path, "mini_val")
    present = {b.label for f in frames for b in f.boxes}
    assert m["mean_ap"] == pytest.approx(len(present) / 10, abs=1e-3)  # absent classes score 0
    for name in present:
        assert m["label_tp_errors"][name]["trans_err"] < 1e-3
        assert m["label_tp_errors"][name]["scale_err"] < 1e-3


def test_gate_on_real_sensors(splits, real_gate):
    from fusiondetect.faults import apply_fault

    frames = [s.frame(i) for s in splits["val"] for i in range(0, len(s), 8)]
    for f in frames:
        c = real_gate.assess(f).confidence
        assert c["lidar"] > 0.5 and c["radar"] > 0.5 and c["camera"] > 0.5  # daytime val scenes
    for kind, target in (("camera_blank", "camera"), ("lidar_rain", "lidar"), ("radar_clutter", "radar")):
        for i, f in enumerate(frames):
            bad = apply_fault(kind, f.copy(), 0.5, seed=i)
            assert real_gate.assess(bad).confidence[target] < 0.5, (kind, i)


def test_http_service_on_real_frames(splits, real_gate):
    from fusiondetect.config import MODALITIES, ModelConfig
    from fusiondetect.data.nuscenes import DETECTION_CLASSES
    from fusiondetect.model.detector import Detector, ModelSpec
    from fusiondetect.model.network import FusionDetectNet
    from fusiondetect.service.pipeline import FusionDetectService
    from fusiondetect.service.server import decode_frame, encode_frame, make_handler

    cfg = ModelConfig(classes=DETECTION_CLASSES, image_hw=IMAGE_HW, feat_channels=16)
    torch.manual_seed(0)
    det = Detector(FusionDetectNet(cfg, MODALITIES, "gated").eval(), ModelSpec("t", MODALITIES, num_cameras=6),
                   real_gate, "cpu")
    f = splits["val"][1].frame(3)
    g = decode_frame(encode_frame(f))
    assert np.array_equal(g.lidar.points, f.lidar.points) and len(g.cameras) == 6
    assert all(np.allclose(a.intrinsic, b.intrinsic) for a, b in zip(g.cameras, f.cameras, strict=True))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(FusionDetectService(det), {"model": "t"}))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/detect", data=encode_frame(f),
                                     method="POST")
        out = json.load(urllib.request.urlopen(req))
        assert len(out["health"]["camera_confidence"]) == 6
        assert out["degraded"] == []
        assert {"network_ms", "total_ms"} <= set(out["latency_ms"])
    finally:
        httpd.shutdown()
