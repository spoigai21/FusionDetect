### Inference lane: latency (batch 1) and accuracy per backend (SyntheticScene, 4 cameras at 96x160)

| backend | precision | device | network ms (median) | p95 | mAP healthy | mAP lidar_rain | agreement healthy | agreement lidar_rain |
|---|---|---|---|---|---|---|---|---|
| torch-mps | fp32 | Apple M5 (GPU via MPS) | 16.29 | 17.30 | 0.922 | 0.881 | 0.994 | 0.992 |
| torch-mps | fp16 | Apple M5 (GPU via MPS) | 8.91 | 9.10 | 0.922 | 0.881 | 0.994 | 0.992 |
| torch-cpu | fp32 | Apple M5 (CPU) | 100.75 | 104.86 | 0.922 | 0.881 | 0.994 | 0.992 |
| onnxruntime-cpu | fp32 | Apple M5 (CPU) | 70.72 | 72.72 | 0.922 | 0.881 | 0.994 | 0.992 |
| onnxruntime-cpu | fp16 | Apple M5 (CPU) | 71.71 | 74.79 | 0.922 | 0.881 | 0.994 | 0.992 |
| onnxruntime-cpu | int8 | Apple M5 (CPU) | 37.51 | 42.21 | 0.919 | 0.806 | 0.983 | 0.907 |

Agreement: mAP of each backend scored against the confident (score >= 0.3) detections of torch-cpu fp32; 1.000 means reduced precision changed nothing.

End to end, one stream, Apple M5 (GPU via MPS): health_gate_ms 1.867, preprocess_ms 4.525, network_ms 17.274, decode_ms 0.538, total_ms 24.281, frames_per_second 41.18

Not measured here:
- tensorrt fp32: no NVIDIA GPU / TensorRT on this machine, or engine not built
- tensorrt fp16: no NVIDIA GPU / TensorRT on this machine, or engine not built
- tensorrt int8: no NVIDIA GPU / TensorRT on this machine, or engine not built
