"""Network backends with the Detector's calling convention: dict of numpy inputs -> (heat, reg, attr)."""

from __future__ import annotations

import numpy as np

from fusiondetect.model.preprocess import INPUT_NAMES


class OnnxRuntimeBackend:
    """ONNX Runtime. Engines are exported at batch 1, so batches are run frame by frame."""

    def __init__(self, path: str, providers: list[str] | None = None, threads: int | None = None):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            so.intra_op_num_threads = threads
        self.session = ort.InferenceSession(path, so, providers=providers or ["CPUExecutionProvider"])
        self.input_types = {i.name: i.type for i in self.session.get_inputs()}
        self.path = path

    def _one(self, feed: dict[str, np.ndarray]):
        cast = {k: v.astype(np.float16) if "float16" in self.input_types[k] else v for k, v in feed.items()}
        return [o.astype(np.float32) for o in self.session.run(None, cast)]

    def __call__(self, batch: dict[str, np.ndarray]):
        outs = [self._one({k: batch[k][i: i + 1] for k in INPUT_NAMES}) for i in range(len(batch["lidar"]))]
        return tuple(np.concatenate([o[j] for o in outs]) for j in range(3))
