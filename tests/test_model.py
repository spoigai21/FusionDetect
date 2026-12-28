import numpy as np
import pytest
import torch

from fusiondetect.config import MODALITIES
from fusiondetect.model.detector import Detector, ModelSpec, load_checkpoint, save_checkpoint
from fusiondetect.model.network import FusionDetectNet, detection_loss
from fusiondetect.model.preprocess import build_targets, collate, decode, prepare_inputs


def _batch(scene, gate, cfg, idx=(2, 3), use_gate=True):
    frames = [scene.frame(i) for i in idx]
    inputs = collate([prepare_inputs(f, gate.assess(f), cfg, 4, use_gate) for f in frames])
    targets = collate([build_targets(f.boxes, cfg) for f in frames])
    return {k: torch.from_numpy(v) for k, v in inputs.items()}, {k: torch.from_numpy(v) for k, v in targets.items()}


@pytest.mark.parametrize("mods,fusion", [(MODALITIES, "gated"), (MODALITIES, "concat"), (("lidar",), "gated"),
                                         (("camera",), "gated"), (("radar",), "gated")])
def test_forward_shapes(tiny_cfg, scene, gate, mods, fusion):
    net = FusionDetectNet(tiny_cfg, mods, fusion).eval()
    x, _ = _batch(scene, gate, tiny_cfg)
    heat, reg, attr = net(**x)
    g = tiny_cfg.grid
    assert heat.shape == (2, tiny_cfg.num_classes, g.nx, g.ny)
    assert reg.shape == (2, 10, g.nx, g.ny)
    assert attr.shape == (2, 3, g.nx, g.ny)
    assert torch.allclose(attr.sum(1), torch.ones_like(attr.sum(1)), atol=1e-3)


def test_gated_fusion_ignores_a_failed_sensor(tiny_cfg, scene, gate):
    """With its gate at zero, a modality's input cannot change the output, and gets no attribution."""
    net = FusionDetectNet(tiny_cfg, MODALITIES, "gated").eval()
    x, _ = _batch(scene, gate, tiny_cfg)
    x["gate"][:, MODALITIES.index("lidar")] = 0.0
    with torch.no_grad():
        h1, r1, a1 = net(**x)
        x2 = dict(x)
        x2["lidar"] = torch.randn_like(x["lidar"]) * 5
        h2, r2, _ = net(**x2)
    assert torch.allclose(h1, h2, atol=1e-5) and torch.allclose(r1, r2, atol=1e-5)
    assert a1[:, MODALITIES.index("lidar")].abs().max() < 1e-6


def test_naive_fusion_consumes_garbage(tiny_cfg, scene, gate):
    """The concat baseline has no such protection: the documented failure mode."""
    net = FusionDetectNet(tiny_cfg, MODALITIES, "concat").eval()
    x, _ = _batch(scene, gate, tiny_cfg, use_gate=False)
    with torch.no_grad():
        h1, _, _ = net(**x)
        x["lidar"] = torch.randn_like(x["lidar"]) * 5
        h2, _, _ = net(**x)
    assert not torch.allclose(h1, h2, atol=1e-3)


def test_training_step_reduces_loss(tiny_cfg, scene, gate):
    torch.manual_seed(0)
    net = FusionDetectNet(tiny_cfg, ("lidar", "radar"), "gated")
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    x, t = _batch(scene, gate, tiny_cfg)
    losses = []
    for _ in range(15):
        h, r, _ = net(**x)
        loss, _ = detection_loss(h, r, t)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert losses[-1] < 0.6 * losses[0]


def test_targets_decode_roundtrip(tiny_cfg, scene):
    f = scene.frame(1)
    t = build_targets(f.boxes, tiny_cfg)
    g = tiny_cfg.grid
    reg = np.zeros((10, g.nx, g.ny), dtype=np.float32)
    for k in range(int(t["mask"].sum())):
        ix, iy = divmod(int(t["index"][k]), g.ny)
        reg[:, ix, iy] = t["reg"][k]
    heat = np.where(t["heatmap"] == 1.0, 0.99, 0.0).astype(np.float32)
    boxes = decode(heat, reg, np.ones((3, g.nx, g.ny), np.float32) / 3, tiny_cfg, 0.5)
    in_grid = [b for b in f.boxes if abs(b.center[0]) < 25.6 and abs(b.center[1]) < 25.6]
    assert len(boxes) == len(in_grid)
    for b in in_grid:
        d = min(np.linalg.norm(b.center - o.center) for o in boxes)
        assert d < 1e-3


def test_checkpoint_roundtrip(tmp_path, tiny_cfg, scene, gate):
    net = FusionDetectNet(tiny_cfg, MODALITIES, "gated").eval()
    spec = ModelSpec("t", MODALITIES)
    save_checkpoint(tmp_path / "m.pt", net, spec, gate)
    det = load_checkpoint(tmp_path / "m.pt", "cpu")
    ref = Detector(net, spec, gate, "cpu")
    f = scene.frame(2)
    h = gate.assess(f)
    a = ref.run_network(collate([ref.inputs(f, h)]))
    b = det.run_network(collate([det.inputs(f, h)]))
    for x, y in zip(a, b, strict=True):
        np.testing.assert_allclose(x, y, atol=1e-5)



def test_single_sensor_model_ignores_other_sensors_health(tiny_cfg, scene, gate):
    torch.manual_seed(0)
    net = FusionDetectNet(tiny_cfg, ("lidar",), "gated").eval()
    x, _ = _batch(scene, gate, tiny_cfg)
    with torch.no_grad():
        a = net(**x)[0]
        x["gate"] = x["gate"].clone()
        x["gate"][:, [0, 2]] = 0.0  # camera and radar "fail"
        b = net(**x)[0]
    assert torch.equal(a, b)
