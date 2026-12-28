"""Training on the synthetic world (an effectively infinite stream of procedurally generated scenes).

Model variants, all sharing encoders and head so differences are attributable to fusion alone:

  camera / lidar / radar   single-modality baselines
  naive                    concat fusion, trained on healthy data only (what most projects ship)
  robust                   gated fusion, trained with modality dropout and simulated faults, but
                           the gate input is bare availability: it knows a sensor is *missing*,
                           not that it is *lying*
  gated                    as robust, plus the health gate's confidence (the full system)
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from fusiondetect.config import MODALITIES, ModelConfig
from fusiondetect.data.synthetic import SyntheticScene
from fusiondetect.faults import FAULT_KINDS, FAULTS, FaultEvent, Scenario
from fusiondetect.health.gate import HealthGate
from fusiondetect.model.detector import ModelSpec, default_device, save_checkpoint
from fusiondetect.model.network import FusionDetectNet, detection_loss
from fusiondetect.model.preprocess import build_targets, prepare_inputs

VARIANTS: dict[str, tuple[ModelSpec, bool]] = {  # name -> (spec, train with faults)
    "camera": (ModelSpec("camera", ("camera",), "gated", False), False),
    "lidar": (ModelSpec("lidar", ("lidar",), "gated", False), False),
    "radar": (ModelSpec("radar", ("radar",), "gated", False), False),
    "naive": (ModelSpec("naive", MODALITIES, "concat", False), False),
    "robust": (ModelSpec("robust", MODALITIES, "gated", False), True),
    "gated": (ModelSpec("gated", MODALITIES, "gated", True), True),
}

TRAIN_SEED_RANGE = 900_000
FRAMES_PER_SCENE = 40


@lru_cache(maxsize=32)
def _scene(seed: int) -> SyntheticScene:
    return SyntheticScene(seed, FRAMES_PER_SCENE)


def random_scenario(rng: np.random.Generator, frame_index: int, p_healthy: float = 0.35) -> Scenario:
    """Training-time augmentation: zero, one or two simultaneous faults on different modalities."""
    events = []
    if rng.random() >= p_healthy:
        kind = FAULT_KINDS[rng.integers(len(FAULT_KINDS))]
        events.append(FaultEvent(kind, 0, frame_index + 1, float(rng.uniform(0.2, 1.0))))
        if rng.random() < 0.2:
            used = FAULTS[kind][0]
            other = [k for k in FAULT_KINDS if FAULTS[k][0] != used]
            events.append(FaultEvent(other[rng.integers(len(other))], 0, frame_index + 1, float(rng.uniform(0.2, 1.0))))
    return Scenario("train-aug", events, int(rng.integers(2**31)))


def make_sample(scene: SyntheticScene, frame_index: int, scenario: Scenario, gate: HealthGate,
                cfg: ModelConfig, spec: ModelSpec) -> tuple[dict, dict]:
    frame = scenario.apply(scene, frame_index)
    prev_radar = scenario.apply(scene, frame_index - 1).radar if frame_index > 0 else None
    health = gate.assess(frame, prev_radar) if spec.use_gate else None
    return prepare_inputs(frame, health, cfg, spec.num_cameras, spec.use_gate), build_targets(frame.boxes, cfg)


class SyntheticStream(IterableDataset):
    """Random (scene, frame) samples. Synthetic scenes by default; pass ``scenes`` (for example
    ``nuscenes_split(...)``) to train on a real dataset with the same augmentation."""

    def __init__(self, cfg: ModelConfig, spec: ModelSpec, gate: HealthGate, faults: bool, seed: int = 0,
                 scenes: list | None = None):
        self.cfg, self.spec, self.gate, self.faults, self.seed = cfg, spec, gate, faults, seed
        self.scenes = scenes

    def __iter__(self):
        info = get_worker_info()
        wid = info.id if info else 0
        rng = np.random.default_rng((self.seed, wid))
        while True:
            if self.scenes:
                scene = self.scenes[int(rng.integers(len(self.scenes)))]
            else:
                scene = _scene(int(rng.integers(TRAIN_SEED_RANGE)))
            i = int(rng.integers(1, len(scene)))
            scen = random_scenario(rng, i) if self.faults else Scenario("healthy")
            yield make_sample(scene, i, scen, self.gate, self.cfg, self.spec)


def _collate(items):
    inputs = {k: torch.from_numpy(np.stack([it[0][k] for it in items])) for k in items[0][0]}
    targets = {k: torch.from_numpy(np.stack([it[1][k] for it in items])) for k in items[0][1]}
    return inputs, targets


def calibrate_gate(num_scenes: int = 24, frames: int = 20, scenes: list | None = None) -> HealthGate:
    """Fit the gate's healthy reference statistics on training scenes (never on eval scenes)."""
    rng = np.random.default_rng(12345)
    if scenes:
        pick = [scenes[int(j)] for j in rng.choice(len(scenes), size=min(num_scenes, len(scenes)), replace=False)]
    else:
        pick = [_scene(int(s)) for s in rng.integers(TRAIN_SEED_RANGE, size=num_scenes)]
    return HealthGate.calibrate([sc.frame(i) for sc in pick for i in range(min(frames, len(sc)))])


@dataclass
class TrainConfig:
    iterations: int = 4000
    batch_size: int = 8
    lr: float = 2e-3
    workers: int = 8
    seed: int = 0
    log_every: int = 50
    amp: bool = True


def train(variant: str, out_dir: str | Path, tc: TrainConfig, gate: HealthGate | None = None,
          cfg: ModelConfig | None = None, device: torch.device | None = None, scenes: list | None = None,
          num_cameras: int = 4) -> Path:
    spec, faults = VARIANTS[variant]
    spec = replace(spec, num_cameras=num_cameras)
    cfg = cfg or ModelConfig()
    device = device or default_device()
    torch.manual_seed(tc.seed)
    gate = gate or calibrate_gate(scenes=scenes)
    model = FusionDetectNet(cfg, spec.modalities, spec.fusion).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tc.lr, total_steps=tc.iterations,
                                                pct_start=max(0.1, 3.0 / tc.iterations))
    loader = DataLoader(SyntheticStream(cfg, spec, gate, faults, tc.seed, scenes), batch_size=tc.batch_size,
                        num_workers=tc.workers, collate_fn=_collate, persistent_workers=tc.workers > 0,
                        prefetch_factor=4 if tc.workers > 0 else None)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log = []
    t0 = time.time()
    model.train()
    for it, (inputs, targets) in enumerate(loader):
        if it >= tc.iterations:
            break
        inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
        targets = {k: v.to(device, non_blocking=True) for k, v in targets.items()}
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=tc.amp and device.type in ("mps", "cuda")):
            heat, reg, _ = model(**inputs)
        loss, parts = detection_loss(heat.float(), reg.float(), targets)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        sched.step()
        if it % tc.log_every == 0 or it == tc.iterations - 1:
            rec = {"it": it, "loss": float(loss), **parts, "lr": sched.get_last_lr()[0],
                   "s": round(time.time() - t0, 1)}
            log.append(rec)
            print(f"[{variant}] it {it:5d} loss {rec['loss']:.3f} hm {parts['heatmap']:.3f} reg {parts['reg']:.3f} "
                  f"({rec['s']}s)", flush=True)
            if not math.isfinite(rec["loss"]):
                raise RuntimeError("loss diverged")
    path = out / f"{variant}.pt"
    model.eval()
    save_checkpoint(path, model.cpu(), spec, gate, {"train_log": log, "train_config": tc.__dict__,
                                                    "train_with_faults": faults})
    (out / f"{variant}.trainlog.json").write_text(json.dumps(log, indent=1))
    return path
