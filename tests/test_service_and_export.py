import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
import torch

from fusiondetect.config import MODALITIES
from fusiondetect.model.detector import Detector, ModelSpec
from fusiondetect.model.network import FusionDetectNet
from fusiondetect.service.pipeline import FusionDetectService
from fusiondetect.service.server import decode_frame, encode_frame, make_handler


@pytest.fixture(scope="module")
def detector(tiny_cfg, gate):
    torch.manual_seed(0)
    return Detector(FusionDetectNet(tiny_cfg, MODALITIES, "gated").eval(), ModelSpec("t", MODALITIES), gate, "cpu")


def test_frame_codec_roundtrip(scene):
    f = scene.frame(3)
    g = decode_frame(encode_frame(f))
    assert np.array_equal(g.lidar.points, f.lidar.points)
    assert np.array_equal(g.radar.points, f.radar.points)
    assert [c.name for c in g.cameras] == [c.name for c in f.cameras]
    f.lidar = None
    assert decode_frame(encode_frame(f)).lidar is None


def test_service_reports_health_attribution_latency(detector, scene):
    svc = FusionDetectService(detector)
    res = svc.process(scene.frame(1))
    d = res.to_dict(min_score=0.0)
    assert set(d["health"]["confidence"]) == set(MODALITIES)
    assert d["degraded"] == []
    assert {"health_gate_ms", "preprocess_ms", "network_ms", "decode_ms", "total_ms"} <= set(d["latency_ms"])
    for det in d["detections"]:
        assert abs(sum(det["attribution"].values()) - 1.0) < 1e-2
    from fusiondetect.faults import apply_fault

    bad = svc.process(apply_fault("lidar_dropout", scene.frame(2), 1.0, 0))
    assert "lidar" in bad.to_dict()["degraded"]
    assert all(b.attribution["lidar"] < 1e-6 for b in bad.boxes)


def test_http_end_to_end(detector, scene):
    svc = FusionDetectService(detector)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(svc, {"model": "t"}))
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        assert json.load(urllib.request.urlopen(base + "/healthz"))["status"] == "ok"
        req = urllib.request.Request(base + "/detect", data=encode_frame(scene.frame(2)), method="POST")
        out = json.load(urllib.request.urlopen(req))
        assert "detections" in out and "health" in out
        bad = urllib.request.Request(base + "/detect", data=b"not an npz", method="POST")
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(bad)
        assert e.value.code == 400
    finally:
        httpd.shutdown()


def test_onnx_export_matches_torch(tmp_path, detector, scene):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from fusiondetect.deploy.backends import OnnxRuntimeBackend
    from fusiondetect.deploy.export import export_onnx
    from fusiondetect.model.preprocess import collate

    path = export_onnx(detector, tmp_path / "m.onnx")
    f = scene.frame(2)
    batch = collate([detector.inputs(f, detector.gate.assess(f))])
    ref = detector.run_network(batch)
    got = OnnxRuntimeBackend(str(path))(batch)
    for a, b in zip(ref, got, strict=True):
        np.testing.assert_allclose(a, b, atol=2e-3, rtol=1e-3)
