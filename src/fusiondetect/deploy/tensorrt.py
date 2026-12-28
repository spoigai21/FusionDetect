"""TensorRT lane: build FP32 / FP16 / INT8 engines from the exported ONNX graphs and run them.

Requires an NVIDIA GPU with TensorRT >= 10 and a CUDA build of PyTorch (used for device buffers,
so there is no pycuda dependency). INT8 uses the QDQ graph from ``export.to_int8`` (explicit
quantisation, the TensorRT 10 recommended path), so no separate calibrator runs here.

    python -m fusiondetect.deploy.tensorrt runs/main/gated        # builds gated.{fp32,fp16,int8}.engine
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from fusiondetect.model.preprocess import INPUT_NAMES, OUTPUT_NAMES


def build_engine(onnx_path: str | Path, engine_path: str | Path, precision: str = "fp16",
                 workspace_gb: float = 4.0) -> Path:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(Path(onnx_path).read_bytes()):
        errs = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"TensorRT failed to parse {onnx_path}:\n{errs}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    if precision in ("fp16", "int8"):
        config.set_flag(trt.BuilderFlag.FP16)
    if precision == "int8":
        config.set_flag(trt.BuilderFlag.INT8)  # scales come from the graph's Q/DQ nodes
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError("TensorRT engine build failed")
    Path(engine_path).write_bytes(bytes(blob))
    return Path(engine_path)


class TensorRTBackend:
    """Run a serialized engine. Same call convention as the other backends."""

    def __init__(self, engine_path: str | Path):
        import tensorrt as trt
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("TensorRT backend needs CUDA")
        self.torch = torch
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.buffers = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = {trt.float32: torch.float32, trt.float16: torch.float16}[self.engine.get_tensor_dtype(name)]
            self.buffers[name] = torch.empty(shape, dtype=dtype, device="cuda")
            self.context.set_tensor_address(name, self.buffers[name].data_ptr())

    def _one(self, feed: dict[str, np.ndarray]):
        torch = self.torch
        with torch.cuda.stream(self.stream):
            for k in INPUT_NAMES:
                self.buffers[k].copy_(torch.from_numpy(feed[k]), non_blocking=True)
            self.context.execute_async_v3(self.stream.cuda_stream)
            outs = [self.buffers[k].float().cpu().numpy() for k in OUTPUT_NAMES]
        self.stream.synchronize()
        return outs

    def __call__(self, batch: dict[str, np.ndarray]):
        outs = [self._one({k: batch[k][i: i + 1] for k in INPUT_NAMES}) for i in range(len(batch["lidar"]))]
        return tuple(np.concatenate([o[j] for o in outs]) for j in range(3))


def tensorrt_available() -> bool:
    try:
        import tensorrt  # noqa: F401
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


if __name__ == "__main__":
    stem = sys.argv[1]
    for prec, src in (("fp32", f"{stem}.onnx"), ("fp16", f"{stem}.onnx"), ("int8", f"{stem}.int8.onnx")):
        print(build_engine(src, f"{stem}.{prec}.engine", prec))
