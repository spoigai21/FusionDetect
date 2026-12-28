"""fusiondetect command line.

  fusiondetect train      --variant gated|naive|robust|camera|lidar|radar|all
  fusiondetect evaluate   healthy mAP / NDS for every checkpoint in a run directory
  fusiondetect matrix     dropout matrix + corruption matrix
  fusiondetect gate-eval  health gate detection rate / false alarm rate vs severity
  fusiondetect recovery   frames to recover after a sensor returns
  fusiondetect export     ONNX export (+ INT8 quantised copy)
  fusiondetect bench      latency per precision and backend, with accuracy
  fusiondetect serve      HTTP detection service
  fusiondetect replay     run a seeded scenario through the service and print the JSON
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--run-dir", default="runs/main", help="directory holding checkpoints and results")
    p.add_argument("--workers", type=int, default=8)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fusiondetect", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("train", help="train a model variant on the synthetic world")
    _add_common(p)
    p.add_argument("--variant", default="all")
    p.add_argument("--iterations", type=int, default=None, help="default: 3000 fusion, 2000 single-modality")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--nuscenes-root", default=None, help="train on nuScenes instead of the synthetic world")
    p.add_argument("--nuscenes-version", default="v1.0-trainval")

    p = sub.add_parser("nuscenes-eval", help="official devkit mAP / NDS on nuScenes, optionally under a fault")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--nuscenes-root", required=True)
    p.add_argument("--nuscenes-version", default="v1.0-trainval")
    p.add_argument("--split", default="val")
    p.add_argument("--fault", action="append", default=[], help="fault kind(s) to inject, e.g. lidar_rain")
    p.add_argument("--severity", type=float, default=0.7)
    p.add_argument("--out", default="runs/nuscenes-eval")
    p.add_argument("--workers", type=int, default=8)

    for name, help_ in (("evaluate", "healthy-data mAP / NDS per checkpoint"),
                        ("matrix", "dropout and corruption matrices"),
                        ("gate-eval", "health gate accuracy"),
                        ("recovery", "recovery time after a sensor returns")):
        p = sub.add_parser(name, help=help_)
        _add_common(p)
        p.add_argument("--scenes", type=int, default=24)
        p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("export", help="export a checkpoint to ONNX (FP32, FP16 and INT8 copies)")
    _add_common(p)
    p.add_argument("--variant", default="gated")
    p.add_argument("--nuscenes-root", default=None, help="calibrate INT8 on nuScenes train frames")
    p.add_argument("--nuscenes-version", default="v1.0-trainval")

    p = sub.add_parser("bench", help="latency and accuracy per backend / precision")
    _add_common(p)
    p.add_argument("--variant", default="gated")
    p.add_argument("--scenes", type=int, default=8)
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--nuscenes-root", default=None, help="measure on nuScenes val scenes")
    p.add_argument("--nuscenes-version", default="v1.0-trainval")

    p = sub.add_parser("serve", help="run the HTTP detection service")
    p.add_argument("--checkpoint", default="runs/main/gated.pt")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--backend", default="torch", choices=["torch", "onnx", "tensorrt"])
    p.add_argument("--engine", default=None, help="ONNX model or TensorRT engine for non-torch backends")

    p = sub.add_parser("replay", help="replay a seeded fault scenario through the service pipeline")
    p.add_argument("--checkpoint", default="runs/main/gated.pt")
    p.add_argument("--scene-seed", type=int, default=2_000_000)
    p.add_argument("--fault", default="lidar_rain")
    p.add_argument("--onset", type=int, default=10)
    p.add_argument("--duration", type=int, default=10)
    p.add_argument("--severity", type=float, default=0.9)
    p.add_argument("--frames", type=int, default=30)

    args = ap.parse_args(argv)

    if args.cmd == "train":
        from fusiondetect.train import VARIANTS, TrainConfig, calibrate_gate, train

        variants = list(VARIANTS) if args.variant == "all" else args.variant.split(",")
        scenes, cfg, ncam = None, None, 4
        if args.nuscenes_root:
            from fusiondetect.config import ModelConfig
            from fusiondetect.data.nuscenes import DETECTION_CLASSES, nuscenes_split

            cfg = ModelConfig(classes=DETECTION_CLASSES, image_hw=(256, 448))
            scenes = nuscenes_split(args.nuscenes_root, args.nuscenes_version, "train", cfg.image_hw)
            ncam = 6
        gate = calibrate_gate(scenes=scenes)
        for v in variants:
            iters = args.iterations or (3000 if len(VARIANTS[v][0].modalities) > 1 else 2000)
            tc = TrainConfig(iterations=iters, batch_size=args.batch_size, lr=args.lr, workers=args.workers,
                             seed=args.seed)
            print(f"== training {v} for {iters} iterations", flush=True)
            print(train(v, args.run_dir, tc, gate=gate, cfg=cfg, scenes=scenes, num_cameras=ncam), flush=True)
        return 0

    if args.cmd == "nuscenes-eval":
        from fusiondetect.data.nuscenes import nuscenes_split, resolve_split
        from fusiondetect.eval.conditions import Steady
        from fusiondetect.eval.nuscenes_eval import evaluate_nuscenes
        from fusiondetect.eval.runner import run_condition
        from fusiondetect.model.detector import load_checkpoint

        det = load_checkpoint(args.checkpoint)
        scenes = nuscenes_split(args.nuscenes_root, args.nuscenes_version, args.split, det.cfg.image_hw)
        cond = Steady(tuple(args.fault), args.severity)
        recs = run_condition({"m": det}, scenes, cond, det.gate, det.cfg, None, det.spec.num_cameras,
                             workers=args.workers, keep_frames=True)
        frames = [r.frame for r in recs]
        metrics = evaluate_nuscenes(scenes[0].nusc, frames, [r.preds["m"] for r in recs],
                                    Path(args.out) / cond.name, resolve_split(args.nuscenes_version, args.split))
        summary = {"mAP": metrics["mean_ap"], "NDS": metrics["nd_score"], "errors": metrics["tp_errors"],
                   "AP": metrics["mean_dist_aps"], "out": str(Path(args.out) / cond.name)}
        print(json.dumps(summary, indent=1, default=float))
        return 0

    if args.cmd in ("evaluate", "matrix", "gate-eval", "recovery"):
        from fusiondetect.experiments import suite

        fn = {"evaluate": suite.run_evaluate, "matrix": suite.run_matrix, "gate-eval": suite.run_gate_eval,
              "recovery": suite.run_recovery}[args.cmd]
        result = fn(Path(args.run_dir), num_scenes=args.scenes, workers=args.workers, seed=args.seed)
        print(json.dumps(result, indent=1))
        return 0

    if args.cmd == "export":
        from fusiondetect.deploy.export import export_all

        scenes = None
        if args.nuscenes_root:
            from fusiondetect.data.nuscenes import nuscenes_split
            from fusiondetect.model.detector import load_checkpoint

            hw = load_checkpoint(Path(args.run_dir) / f"{args.variant}.pt", "cpu").cfg.image_hw
            scenes = nuscenes_split(args.nuscenes_root, args.nuscenes_version, "train", hw)
        print(json.dumps(export_all(Path(args.run_dir), args.variant, scenes), indent=1))
        return 0

    if args.cmd == "bench":
        from fusiondetect.deploy.bench import run_bench

        scenes = None
        if args.nuscenes_root:
            from fusiondetect.data.nuscenes import nuscenes_split
            from fusiondetect.model.detector import load_checkpoint

            hw = load_checkpoint(Path(args.run_dir) / f"{args.variant}.pt", "cpu").cfg.image_hw
            scenes = nuscenes_split(args.nuscenes_root, args.nuscenes_version, "val", hw)
        print(json.dumps(run_bench(Path(args.run_dir), args.variant, args.scenes, args.iterations, args.workers,
                                   scenes), indent=1))
        return 0

    if args.cmd == "serve":
        from fusiondetect.service.server import serve

        serve(args.checkpoint, args.host, args.port, args.backend, args.engine)
        return 0

    if args.cmd == "replay":
        from fusiondetect.data.synthetic import SyntheticScene
        from fusiondetect.faults import outage
        from fusiondetect.service.pipeline import FusionDetectService

        svc = FusionDetectService.from_checkpoint(args.checkpoint)
        scene = SyntheticScene(args.scene_seed, args.frames)
        scen = outage(args.fault, args.onset, args.duration, args.severity, seed=args.scene_seed)
        for frame in scen.run(scene):
            res = svc.process(frame)
            print(json.dumps({"frame": frame.frame_index, "faults": frame.faults,
                              "health": res.health.to_dict()["confidence"], "num_detections": len(res.boxes),
                              "attribution_mean": res.mean_attribution(), "latency_ms": res.latency_ms}))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
