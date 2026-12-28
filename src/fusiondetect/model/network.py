"""FusionDetect network: per-sensor BEV encoders, health-gated fusion, CenterPoint-style head.

Fusion modes
  ``gated``   per-cell softmax over modalities of (learned logit + log health confidence). A sick
              sensor's weight goes to ~0 *before* its features are mixed in, and the remaining
              sensors are renormalised, so the fused feature keeps its scale.
  ``concat``  the naive baseline: concatenate every modality's features and convolve. Nothing
              tells it a sensor is missing or lying.

Every forward pass also returns an attribution map: the share of fused evidence each modality
contributed at each BEV cell, so any detection can be traced back to its sensors.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from fusiondetect.config import MODALITIES, REG_CHANNELS, ModelConfig


def conv_bn(cin: int, cout: int, stride: int = 1, dilation: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, padding=dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class ResBlock(nn.Module):
    def __init__(self, c: int, dilation: int = 1):
        super().__init__()
        self.a = conv_bn(c, c, dilation=dilation)
        self.b = nn.Sequential(nn.Conv2d(c, c, 3, padding=dilation, dilation=dilation, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return F.relu(x + self.b(self.a(x)))


class CameraEncoder(nn.Module):
    """Image CNN, then an orthographic feature transform: every BEV cell, at several heights, is
    projected into every camera and the image features there are sampled and averaged, weighted
    by per-camera health and visibility."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        c = cfg.feat_channels
        self.Z = len(cfg.camera_sample_heights)
        self.nx = cfg.grid.nx
        self.backbone = nn.Sequential(
            conv_bn(3, 32, 2), conv_bn(32, 32), conv_bn(32, 64, 2), ResBlock(64), ResBlock(64),
            conv_bn(64, c), ResBlock(c),
        )
        self.lift = nn.Sequential(nn.Conv2d(c * self.Z, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True))
        self.bev = nn.Sequential(ResBlock(c), ResBlock(c))

    def forward(self, camera, cam_grid, cam_weight):
        B, N, _, H, W = camera.shape
        feat = self.backbone(camera.reshape(B * N, 3, H, W))
        C = feat.shape[1]
        ZX, Y = cam_grid.shape[2], cam_grid.shape[3]
        s = F.grid_sample(feat, cam_grid.reshape(B * N, ZX, Y, 2), mode="bilinear", padding_mode="zeros",
                          align_corners=False)
        s = s.reshape(B, N, C, self.Z, self.nx, Y)
        w = cam_weight.unsqueeze(2)  # (B, N, 1, Z, nx, ny)
        s = (s * w).sum(1) / (w.sum(1) + 1e-3)
        return self.bev(self.lift(s.reshape(B, C * self.Z, self.nx, Y)))


class RasterEncoder(nn.Module):
    def __init__(self, cin: int, c: int, dilated: bool = False):
        super().__init__()
        d = (1, 2, 4) if dilated else (1, 1, 1)
        self.net = nn.Sequential(conv_bn(cin, c), ResBlock(c, d[0]), ResBlock(c, d[1]), ResBlock(c, d[2]))

    def forward(self, x):
        return self.net(x)


class BEVBackbone(nn.Module):
    """Small U-Net over the fused BEV map."""

    def __init__(self, cin: int, c: int):
        super().__init__()
        self.s1 = nn.Sequential(conv_bn(cin, c), ResBlock(c))
        self.s2 = nn.Sequential(conv_bn(c, 2 * c, 2), ResBlock(2 * c), ResBlock(2 * c))
        self.s3 = nn.Sequential(conv_bn(2 * c, 2 * c, 2), ResBlock(2 * c), ResBlock(2 * c))
        self.u2 = conv_bn(4 * c, 2 * c)
        self.u1 = conv_bn(3 * c, c)

    def forward(self, x):
        a = self.s1(x)
        b = self.s2(a)
        c = self.s3(b)
        b = self.u2(torch.cat([b, F.interpolate(c, scale_factor=2.0, mode="nearest")], 1))
        return self.u1(torch.cat([a, F.interpolate(b, scale_factor=2.0, mode="nearest")], 1))


class FusionDetectNet(nn.Module):
    def __init__(self, cfg: ModelConfig, modalities: tuple[str, ...] = MODALITIES, fusion: str = "gated"):
        super().__init__()
        assert fusion in ("gated", "concat")
        assert modalities and all(m in MODALITIES for m in modalities)
        self.cfg = cfg
        self.modalities = tuple(m for m in MODALITIES if m in modalities)
        self.fusion = fusion
        c = cfg.feat_channels
        enc = {}
        if "camera" in self.modalities:
            enc["camera"] = CameraEncoder(cfg)
        if "lidar" in self.modalities:
            enc["lidar"] = RasterEncoder(cfg.lidar_channels, c)
        if "radar" in self.modalities:
            enc["radar"] = RasterEncoder(cfg.radar_channels, c, dilated=True)
        self.encoders = nn.ModuleDict(enc)
        if fusion == "gated":
            self.logits = nn.ModuleDict({m: nn.Conv2d(c, 1, 1) for m in self.modalities})
            self.fuse = nn.Identity()
        else:
            self.fuse = nn.Sequential(nn.Conv2d(c * len(self.modalities), c, 1, bias=False), nn.BatchNorm2d(c),
                                      nn.ReLU(inplace=True))
        g = cfg.grid
        xs = (torch.arange(g.nx, dtype=torch.float32) + 0.5) * g.cell + g.x_min
        ys = (torch.arange(g.ny, dtype=torch.float32) + 0.5) * g.cell + g.y_min
        X, Y = torch.meshgrid(xs, ys, indexing="ij")
        pos = torch.stack([X / g.x_max, Y / g.y_max, torch.sqrt(X**2 + Y**2) / math.hypot(g.x_max, g.y_max)])
        self.register_buffer("pos", pos.unsqueeze(0), persistent=False)
        # the backbone sees health values only for this model's own sensors, so a camera-only
        # model cannot react to a radar outage it has no way to use
        own = torch.tensor([float(m in self.modalities) for m in MODALITIES])
        self.register_buffer("gate_mask", own[None, :, None, None], persistent=False)
        self.backbone = BEVBackbone(c + 3 + 3, c)
        K = cfg.num_classes
        self.heat_head = nn.Sequential(conv_bn(c, c), nn.Conv2d(c, K, 1))
        self.reg_head = nn.Sequential(conv_bn(c, c), nn.Conv2d(c, REG_CHANNELS, 1))
        nn.init.constant_(self.heat_head[-1].bias, -2.19)

    def forward(self, camera, cam_grid, cam_weight, lidar, radar, gate):
        """Returns (heatmap logits (B,K,nx,ny), reg (B,10,nx,ny), attribution (B,3,nx,ny))."""
        B = lidar.shape[0]
        feats = []
        for m in self.modalities:
            if m == "camera":
                f = self.encoders[m](camera, cam_grid, cam_weight)
            else:
                f = self.encoders[m](lidar if m == "lidar" else radar)
            feats.append(f)
        idx = [MODALITIES.index(m) for m in self.modalities]
        g = gate[:, idx]  # (B, M)
        if self.fusion == "gated":
            logit = torch.stack([self.logits[m](f)[:, 0] for m, f in zip(self.modalities, feats, strict=True)], 1)
            logit = logit + torch.log(g.clamp_min(1e-4))[:, :, None, None]
            w = torch.softmax(logit, dim=1)  # (B, M, nx, ny)
            # a modality whose gate is ~0 carries zero evidence even if all are ~0
            w = w * (g > 1e-3).to(w.dtype)[:, :, None, None]
            fused = sum(w[:, i: i + 1] * f for i, f in enumerate(feats))
        else:
            w = torch.ones(B, len(feats), *feats[0].shape[2:], device=lidar.device, dtype=feats[0].dtype) / len(feats)
            fused = self.fuse(torch.cat(feats, 1))
        # attribution: weight times feature energy, normalised over modalities
        energy = torch.stack([f.abs().mean(1) for f in feats], 1)
        a = w * (energy + 1e-6)  # where no modality has energy, attribute by fusion weight
        a = a / a.sum(1, keepdim=True).clamp_min(1e-12)
        attribution = torch.zeros(B, len(MODALITIES), *a.shape[2:], device=a.device, dtype=a.dtype)
        for i, j in enumerate(idx):
            attribution[:, j] = a[:, i]
        gate_in = gate[:, :, None, None].to(fused.dtype) * self.gate_mask.to(fused.dtype)
        x = torch.cat([fused, gate_in.expand(-1, -1, *fused.shape[2:]),
                       self.pos.expand(B, -1, -1, -1).to(fused.dtype)], 1)
        x = self.backbone(x)
        return self.heat_head(x), self.reg_head(x), attribution


# ------------------------------------------------------------------------------ losses
def focal_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """CenterNet penalty-reduced focal loss."""
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1).float()
    neg = 1 - pos
    pos_loss = torch.log(p) * (1 - p) ** 2 * pos
    neg_loss = torch.log(1 - p) * p**2 * (1 - target) ** 4 * neg
    n = pos.sum().clamp_min(1.0)
    return -(pos_loss.sum() + neg_loss.sum()) / n


REG_WEIGHTS = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.5])


def detection_loss(heat_logits, reg, targets) -> tuple[torch.Tensor, dict[str, float]]:
    hm = focal_loss(heat_logits, targets["heatmap"])
    B, C = reg.shape[:2]
    flat = reg.reshape(B, C, -1)
    idx = targets["index"]
    pred = flat.gather(2, idx[:, None, :].expand(-1, C, -1)).permute(0, 2, 1)  # (B, M, C)
    mask = targets["mask"][..., None]
    l1 = (torch.abs(pred - targets["reg"]) * mask * REG_WEIGHTS.to(reg.device)).sum() / mask.sum().clamp_min(1.0)
    return hm + l1, {"heatmap": float(hm.detach()), "reg": float(l1.detach())}
