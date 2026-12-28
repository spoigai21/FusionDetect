"""ONNX export: FP32, FP16 and INT8 (QDQ) graphs from one checkpoint.

The INT8 graph uses explicit quantize/dequantize nodes calibrated on synthetic frames that include
simulated faults, so the activation ranges cover degraded inputs too. The same QDQ graph is what
TensorRT 10 consumes for INT8 (explicit quantisation), so ONNX Runtime and TensorRT share one
calibration.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from fusiondetect.model.detector import Detector, load_checkpoint
from fusiondetect.model.preprocess import INPUT_NAMES, OUTPUT_NAMES

OPSET = 17


def calibration_batches(det: Detector, n: int = 32, seed: int = 0,
                        scenes: list | None = None) -> list[dict[str, np.ndarray]]:
    """Calibration frames from training scenes (synthetic unless ``scenes`` is given, e.g. nuScenes
    train), half of them with a random fault."""
    from fusiondetect.train import _scene, random_scenario

    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        s = scenes[int(rng.integers(len(scenes)))] if scenes else _scene(int(rng.integers(900_000)))
        i = int(rng.integers(1, len(s)))
        scen = random_scenario(rng, i, p_healthy=0.5)
        frame = scen.apply(s, i)
        prev = scen.apply(s, i - 1).radar
        health = det.gate.assess(frame, prev)
        x = det.inputs(frame, health)
        out.append({k: x[k][None] for k in INPUT_NAMES})
    return out


def export_onnx(det: Detector, path: Path, scenes: list | None = None) -> Path:
    example = calibration_batches(det, 1, scenes=scenes)[0]
    args = tuple(torch.from_numpy(example[k]) for k in INPUT_NAMES)
    model = det.model.cpu().eval()  # outputs: heatmap logits, regression, attribution
    torch.onnx.export(model, args, str(path), input_names=list(INPUT_NAMES), output_names=list(OUTPUT_NAMES),
                      opset_version=OPSET, dynamo=False)
    return path


def to_fp16(src: Path, dst: Path) -> Path:
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    m = onnx.load(str(src))
    # keep graph I/O in fp32 so callers do not change; grid_sample stays fp32 for sampling accuracy
    m16 = convert_float_to_float16(m, keep_io_types=True, op_block_list=["GridSample"])
    onnx.save(m16, str(dst))
    return dst


def to_int8(src: Path, dst: Path, det: Detector, scenes: list | None = None) -> Path:
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(calibration_batches(det, 32, seed=1, scenes=scenes))

        def get_next(self):
            return next(self.it, None)

    import onnx

    # detection heads stay in floating point: they are a small share of the compute, and keeping
    # them unquantised cut the INT8 mAP loss from 0.017 to 0.007 on held-out synthetic scenes
    heads = [n.name for n in onnx.load(str(src)).graph.node if n.op_type == "Conv" and "_head" in n.name]
    pre = dst.with_suffix(".pre.onnx")
    quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
    quantize_static(str(pre), str(dst), Reader(), quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8,
                    weight_type=QuantType.QInt8, per_channel=True,
                    nodes_to_exclude=heads, op_types_to_quantize=["Conv"])
    pre.unlink(missing_ok=True)
    return dst


def export_all(run_dir: Path, variant: str = "gated", scenes: list | None = None) -> dict[str, str]:
    """``scenes``: calibration source for INT8 (and the trace example); synthetic when omitted."""
    det = load_checkpoint(run_dir / f"{variant}.pt", "cpu")
    fp32 = export_onnx(det, run_dir / f"{variant}.onnx", scenes)
    fp16 = to_fp16(fp32, run_dir / f"{variant}.fp16.onnx")
    int8 = to_int8(fp32, run_dir / f"{variant}.int8.onnx", det, scenes)
    return {"fp32": str(fp32), "fp16": str(fp16), "int8": str(int8)}
