# FusionDetect

A camera + LiDAR + radar 3D object detection service built around one behaviour: **it keeps
returning sensible detections when a sensor stops working, and it knows when that has happened.**

```
synchronised frames ──► per-sensor encoders ──► health gate ──► fusion ──► 3D detections
 camera / LiDAR / radar        │                    │                          │
                               │                    └── per-modality           └── per-modality
                               │                        confidence                 attribution
                               └──► ONNX (FP32 / FP16 / INT8) ──► ONNX Runtime / TensorRT
```

See [DESIGN.md](DESIGN.md) for the reasoning. This README covers what was built, how to run it, and
what was measured.

> **Where the numbers come from.** Every result below was measured on a **seeded synthetic driving
> world** (ray-cast LiDAR, simulated radar, rendered cameras; see `data/synthetic.py`) on an
> **Apple M5 laptop** (PyTorch MPS, ONNX Runtime CPU). They are **not nuScenes numbers** and must
> not be compared with nuScenes leaderboards. The nuScenes code path (loader, training, official
> devkit evaluation) has been **run end to end on nuScenes-mini** (10 scenes), which checks that
> it works but is far too small to give meaningful accuracy; see
> [nuScenes-mini check](#nuscenes-mini-check). Full nuScenes training and the TensorRT engine
> builder have **not been run**: this machine has neither the full dataset nor an NVIDIA GPU.
> The commands are under [Running on nuScenes and TensorRT](#running-on-nuscenes-and-tensorrt).

## Quick start

```bash
uv sync                                     # Python 3.10+, PyTorch, ONNX Runtime
uv run pytest -q                            # 56 tests (6 need nuScenes-mini), ~30 s

uv run fusiondetect train --variant all     # 6 models, ~1.5 h on an M5 (MPS)
uv run fusiondetect evaluate                # healthy mAP / NDS
uv run fusiondetect matrix                  # dropout matrix + corruption matrix
uv run fusiondetect gate-eval               # health gate detection / false alarm rates
uv run fusiondetect recovery                # recovery time after a sensor returns
uv run fusiondetect export                  # ONNX FP32 / FP16 / INT8
uv run fusiondetect bench                   # latency + accuracy per backend and precision

uv run fusiondetect serve                   # HTTP service on :8080
uv run fusiondetect replay --fault lidar_rain --onset 10 --duration 10   # watch one outage
```

Results are written as JSON and Markdown to `runs/main/results/`.

## What is in the box

| Piece | Where | What it does |
|---|---|---|
| Frame contract | `data/frames.py` | Camera, LiDAR and radar in the ego frame at the LiDAR timestamp. A missing sensor is `None`, never an empty array, so *absent* and *sees nothing* stay different. |
| Synthetic world | `data/synthetic.py` | Seeded scenes: 32-beam ray-cast LiDAR with occlusion, sparse radar with radial-only velocity, class-dependent RCS and clutter, four 100° cameras, moving objects, unlabelled poles, barriers and walls. Bit-for-bit reproducible. |
| nuScenes loader | `data/nuscenes.py` | 6 cameras, LIDAR_TOP and 5 radars, each moved through the global frame into the reference ego frame. Verified on nuScenes-mini. |
| Failure simulator | `faults/` | Camera blank, glare, blur and dropout. LiDAR rain (range-dependent absorption plus near-field spray) and dropout. Radar guardrail clutter and dropout. Timestamp desync (a stalled driver republishing a stale buffer) for each sensor. Seeded by (scenario, frame, fault), so every run replays exactly. |
| Health gate | `health/gate.py` | Per-modality confidence from signal statistics only, never from the detector. Calibrated with robust (median/MAD) references on healthy training scenes, with a separate night reference for cameras when calibration has night images. Radar includes an incoherent-mover count (moving returns no neighbour agrees with) that catches clutter on real radar. A stateful monitor drops confidence immediately and lets it rise at most `recovery_rate` per frame. |
| Network | `model/network.py` | Camera CNN with an orthographic feature transform to BEV, a LiDAR BEV raster encoder and a radar BEV encoder (dilated), then fusion, a small BEV U-Net and a CenterPoint-style heatmap and regression head. 2.9 M parameters. |
| Fusion | `model/network.py` | `gated`: a per-cell softmax over modalities of (learned logit + log health confidence). A sick sensor's weight goes to ~0 *before* mixing, and the rest renormalise. `concat`: the naive baseline. |
| Attribution | `model/network.py` | Each BEV cell records each modality's share of fused evidence (fusion weight × feature energy). Every detection carries `{"camera": …, "lidar": …, "radar": …}`. |
| Metrics | `eval/metrics.py` | Reimplementation of the nuScenes detection metric (centre-distance AP at 0.5/1/2/4 m, TP errors, NDS) so it runs anywhere. `eval/nuscenes_eval.py` calls the official devkit. |
| Experiments | `experiments/suite.py` | Dropout matrix, corruption matrix, gate accuracy versus severity, recovery time, hysteresis trade-off. |
| Inference lane | `deploy/` | ONNX export, FP16 conversion, INT8 static QDQ quantisation calibrated on faulted frames, ONNX Runtime backend, TensorRT 10 engine builder and runtime, benchmark. |
| Service | `service/` | Stateful per-vehicle pipeline plus a stdlib HTTP server (`/detect` takes an `.npz` frame and returns JSON with detections, health, attribution and per-stage latency). |

### The six trained variants

All six share encoders, backbone and head, so any difference between them comes from fusion and
training alone.

| variant | sensors | fusion | trained with faults | gate input |
|---|---|---|---|---|
| `camera`, `lidar`, `radar` | one | – | no | – |
| `naive` | all three | concat | no | – |
| `robust` | all three | gated | yes (modality dropout + simulated faults) | availability only (present / absent) |
| `gated` | all three | gated | yes | health-gate confidence (the full system) |

`robust` against `gated` isolates what the health gate adds over plain dropout training. A model
can learn to cope with a sensor that is *missing*. It needs the gate to cope with one that is *lying*.

## Results (synthetic world, Apple M5)

Held-out test scenes (seeds 2,000,000+, never seen in training or gate calibration): 24 scenes ×
20 evaluated frames = 480 frames per condition, every condition seeded. Per-class AP, TP errors and
the per-condition raw numbers are in `runs/main/results/*.json`. Bold marks the best fusion model.

### Healthy sensors: does fusion beat the best single modality?

| model | mAP | NDS | mATE (m) | mASE | mAOE (rad) | mAVE (m/s) |
|---|---|---|---|---|---|---|
| camera | 0.417 | 0.336 | 0.562 | 0.168 | 1.495 | 2.597 |
| lidar | 0.942 | 0.635 | 0.197 | 0.160 | 1.472 | 2.685 |
| radar | 0.564 | 0.432 | 0.393 | 0.200 | 0.904 | 1.980 |
| naive | 0.956 | 0.649 | 0.193 | 0.168 | 0.996 | 0.932 |
| robust | 0.954 | 0.641 | 0.197 | 0.166 | 1.002 | 1.038 |
| gated | 0.952 | 0.638 | 0.202 | 0.172 | 1.006 | 1.169 |

Fusion beats LiDAR alone by **+0.014 mAP / +0.014 NDS**. Most of the NDS gain comes from velocity:
one LiDAR sweep carries no motion, and radar Doppler cuts velocity error from 2.69 to under
1.2 m/s. Orientation error is near π/2 for everything because the synthetic boxes are
front/back symmetric, so heading is only observable from motion. mAAE is fixed at 1.0 (no
attribute head), which caps NDS at 0.9.

### 1. The dropout matrix: quality with each modality, and each pair, removed

mAP:

| condition | camera | lidar | radar | naive | robust | gated |
|---|---|---|---|---|---|---|
| healthy | 0.417 | 0.942 | 0.564 | **0.956** | 0.954 | 0.952 |
| camera removed | 0.000 | 0.942 | 0.564 | 0.924 | 0.948 | **0.951** |
| lidar removed | 0.417 | 0.000 | 0.564 | 0.341 | **0.669** | 0.664 |
| radar removed | 0.417 | 0.942 | 0.000 | 0.892 | **0.923** | 0.922 |
| camera removed + lidar removed | 0.000 | 0.000 | 0.564 | 0.065 | 0.513 | **0.540** |
| camera removed + radar removed | 0.000 | 0.942 | 0.000 | 0.796 | 0.913 | **0.919** |
| lidar removed + radar removed | 0.417 | 0.000 | 0.000 | 0.000 | 0.140 | **0.165** |

A single-sensor model scores the same whatever happens to the other sensors: it sees health values
only for its own sensor (`FusionDetectNet.gate_mask`), so its row is constant until its own sensor
goes.

NDS:

| condition | camera | lidar | radar | naive | robust | gated |
|---|---|---|---|---|---|---|
| healthy | 0.336 | 0.635 | 0.432 | **0.649** | 0.641 | 0.638 |
| camera removed | 0.000 | 0.635 | 0.432 | 0.630 | 0.637 | **0.638** |
| lidar removed | 0.336 | 0.000 | 0.432 | 0.296 | **0.480** | 0.479 |
| radar removed | 0.336 | 0.635 | 0.000 | 0.601 | **0.623** | 0.621 |
| camera removed + lidar removed | 0.000 | 0.000 | 0.432 | 0.083 | 0.397 | **0.422** |
| camera removed + radar removed | 0.000 | 0.635 | 0.000 | 0.539 | 0.616 | **0.620** |
| lidar removed + radar removed | 0.336 | 0.000 | 0.000 | 0.020 | 0.169 | **0.181** |

### 2a. Corruption matrix: the sensor is present but degraded or lying

mAP (faults at severity 0.7):

| condition | camera | lidar | radar | naive | robust | gated |
|---|---|---|---|---|---|---|
| healthy | 0.417 | 0.942 | 0.564 | **0.956** | 0.954 | 0.952 |
| camera_blank | 0.000 | 0.942 | 0.564 | **0.951** | 0.949 | 0.951 |
| camera_glare | 0.000 | 0.942 | 0.564 | **0.951** | 0.950 | 0.951 |
| camera_blur | 0.022 | 0.942 | 0.564 | **0.953** | 0.952 | 0.951 |
| lidar_rain | 0.417 | 0.728 | 0.564 | 0.839 | **0.907** | 0.904 |
| radar_clutter | 0.417 | 0.942 | 0.182 | 0.880 | **0.946** | 0.930 |
| camera_desync | 0.272 | 0.942 | 0.564 | 0.950 | 0.950 | **0.951** |
| lidar_desync | 0.417 | 0.497 | 0.564 | 0.681 | 0.757 | **0.807** |
| radar_desync | 0.417 | 0.942 | 0.251 | 0.850 | 0.895 | **0.912** |

Confident false positives per frame (score ≥ 0.5 with no ground truth within 2 m), the direct
measure of *confidently consuming garbage*:

| condition | camera | lidar | radar | naive | robust | gated |
|---|---|---|---|---|---|---|
| healthy | 0.30 | 0.26 | 0.26 | 0.10 | **0.09** | 0.11 |
| camera_blank | 1.00 | 0.26 | 0.26 | 0.13 | **0.09** | 0.12 |
| camera_glare | 1.00 | 0.26 | 0.26 | 0.12 | **0.09** | 0.12 |
| camera_blur | 1.42 | 0.26 | 0.26 | 0.12 | **0.09** | 0.12 |
| lidar_rain | 0.30 | 0.77 | 0.26 | 0.61 | **0.15** | 0.20 |
| radar_clutter | 0.30 | 0.26 | 42.57 | 20.79 | **0.12** | 0.19 |
| camera_desync | 1.52 | 0.26 | 0.26 | 0.11 | **0.10** | 0.12 |
| lidar_desync | 0.30 | 4.18 | 0.26 | 3.06 | 1.35 | **0.36** |
| radar_desync | 0.30 | 0.26 | 3.75 | 1.91 | 0.46 | **0.23** |

### 2b. Does the system know a sensor failed? The health gate

| fault | sev 0.1 | sev 0.3 | sev 0.5 | sev 0.7 | sev 0.9 | alarms on healthy modalities |
|---|---|---|---|---|---|---|
| camera_blank | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.003 |
| camera_glare | 0.00 | 0.38 | 1.00 | 1.00 | 1.00 | 0.003 |
| camera_blur | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.003 |
| lidar_rain | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.002 |
| radar_clutter | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.001 |
| camera_desync | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.003 |
| lidar_desync | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.002 |
| radar_desync | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.001 |
| camera_dropout | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.003 |
| lidar_dropout | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.002 |
| radar_dropout | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.001 |

False alarm rate on healthy data (936 frames): camera 0.000, lidar 0.002, radar 0.004


These are high because the simulated faults are blunt: even "severity 0.1" rain removes a third
of the far returns, so the near-perfect catch rates should not be expected to hold on real
sensors. The informative row is glare, the one gradual fault, which is missed at low severity. Radar
clutter was caught 92% of the time at severity 0.1 before the incoherent-mover statistic was
added (see the nuScenes-mini check, where the count statistic alone caught 1%).
Desync is caught by timestamps rather than by signal content: stale data looks perfectly healthy.

### 3. Recovery after a sensor returns

10-frame outage at 10 Hz from frame 10; the sensor returns at frame 20. F1 is per-frame
class-aware F1 at 2 m, score ≥ 0.3, averaged over 24 scenes.

| fault | gate back above 0.5 (frames) | naive F1 during outage | robust | gated | frames to recover (all models) |
|---|---|---|---|---|---|
| camera_dropout | 1 | 0.95 | 0.98 | 0.98 | 0, 0, 0 |
| camera_blank | 1 | 0.98 | 0.98 | 0.98 | 0, 0, 0 |
| lidar_dropout | 1 | 0.52 | 0.83 | 0.84 | 0, 0, 0 |
| lidar_rain | 1 | 0.84 | 0.93 | 0.94 | 0, 0, 0 |
| radar_clutter | 1 | 0.34 | 0.97 | 0.97 | 0, 0, 0 |

### Inference lane

| backend | precision | device | network ms (median) | p95 | mAP healthy | mAP lidar_rain | agreement healthy | agreement lidar_rain |
|---|---|---|---|---|---|---|---|---|
| torch-mps | fp32 | Apple M5 (GPU via MPS) | 16.29 | 17.30 | 0.922 | 0.881 | 0.994 | 0.992 |
| torch-mps | fp16 | Apple M5 (GPU via MPS) | 8.91 | 9.10 | 0.922 | 0.881 | 0.994 | 0.992 |
| torch-cpu | fp32 | Apple M5 (CPU) | 100.75 | 104.86 | 0.922 | 0.881 | 0.994 | 0.992 |
| onnxruntime-cpu | fp32 | Apple M5 (CPU) | 70.72 | 72.72 | 0.922 | 0.881 | 0.994 | 0.992 |
| onnxruntime-cpu | fp16 | Apple M5 (CPU) | 71.71 | 74.79 | 0.922 | 0.881 | 0.994 | 0.992 |
| onnxruntime-cpu | int8 | Apple M5 (CPU) | 37.51 | 42.21 | 0.919 | 0.806 | 0.983 | 0.907 |

Agreement: mAP of each backend scored against the confident (score ≥ 0.3) detections of the FP32
CPU model (0.994 / 0.992 against itself is the ceiling).

End to end, one stream, Apple M5 (GPU via MPS): health_gate_ms 1.867, preprocess_ms 4.525, network_ms 17.274, decode_ms 0.538, total_ms 24.281, frames_per_second 41.18. At real-data size (six cameras at 256×448) it is 49.0 ms, 20.4 fps: see the [nuScenes-mini check](#nuscenes-mini-check).

Not measured here:
- tensorrt fp32: no NVIDIA GPU / TensorRT on this machine, or engine not built
- tensorrt fp16: no NVIDIA GPU / TensorRT on this machine, or engine not built
- tensorrt int8: no NVIDIA GPU / TensorRT on this machine, or engine not built


## Findings

1. **Naive fusion collapses, exactly as DESIGN.md predicts.** With LiDAR removed, the concat model
   falls to 0.341 mAP, worse than the radar-only model (0.564) running on what is left. With
   camera and LiDAR both gone it scores 0.065 against radar-only's 0.564. Under radar clutter it
   emits **20.8 confident false positives per frame** (gated: 0.19).
2. **Most of the robustness comes from training with faults, not from the gate.** `robust`
   (fault and dropout training, availability flags only) recovers nearly everything: LiDAR
   removed 0.669, ahead of every single-sensor model. Any fusion project should do this first.
3. **The gate earns its place on sensors that lie, not sensors that are missing or thin.** On
   stale LiDAR the gated model scores 0.807 against robust's 0.757 and cuts confident false
   positives from 1.35 to 0.36 per frame. On stale radar it scores 0.912 against 0.895 (FP
   0.47 → 0.23). Desync is the one fault the network cannot see in the data itself. On radar
   clutter the gate costs 0.016 mAP (0.930 against 0.946; confident FP 0.19 against 0.12): the
   stronger clutter alarm makes the gated model discount radar the network could still have used.
   Elsewhere it is neutral within noise.
4. **The network learned to overrule the gate, and attribution shows it.** Under rain the gate
   drives LiDAR confidence to ~0, yet the replay shows LiDAR still carrying 60–80% of the fused
   evidence. That is the right call: rain-thinned LiDAR (0.728 alone) is still the best sensor
   there, and even stale LiDAR (0.807) beats no LiDAR (0.664). A hard gate that excluded any
   flagged sensor would lower accuracy. *Degraded* is not *useless*, and the gate's binary
   threshold cannot tell the difference. A graded quality estimate would be the next step.
5. **Recovery is instant, and the hysteresis is therefore moot for this model.** The gate takes
   1 frame to come back above 0.5 (`recovery_rate` 0.34), and detection quality is back on the
   first frame for every model. The detector is stateless per frame, and on clean data its
   learned fusion weights dominate the gate term. Sweeping `recovery_rate` over 1.0 / 0.34 / 0.15
   changes gate confidence and attribution but no detections, including under a sensor that
   flickers every other frame. Recovery time will only become a real quantity with a temporal
   model (multi-sweep LiDAR, BEV memory). That is the honest answer to question 3 for this
   architecture.
6. **The weakest cell is LiDAR and radar both gone.** All fusion models fall below the
   dedicated camera model (gated 0.165 against camera-only 0.417). Two simultaneous dropouts
   are rare in the training augmentation (20% of faulted samples get a second fault), so the
   camera branch alone is under-trained. Raise that rate if camera-only operation matters.
7. **INT8 is fragile exactly where robustness matters.** INT8 costs 0.003 mAP on healthy data
   but **0.075 under LiDAR rain**, even with faulted frames in calibration and the heads kept in
   floating point. On real nuScenes frames the same holds: agreement with FP32 falls to 0.92
   healthy and 0.81 under rain, while FP16 changes nothing. Check quantised engines on the fault
   matrix, not just on clean validation.
8. **Real time on a laptop, at synthetic size:** 24 ms end to end (41 fps) on the M5 GPU through
   MPS: health gate 1.9 ms, preprocessing 4.5, network 17.3 (8.9 ms in FP16), decoding 0.5. At
   real-data size (six cameras at 256×448) it is **49 ms (20 fps)**, with the network at 25 ms
   FP32 and 17 ms FP16, and the health gate the largest growth (12.6 ms).

## What this does not claim

- **No meaningful nuScenes accuracy.** The loader, training path and devkit evaluation have run
  on nuScenes-mini only. Eight training scenes cannot train this model, so the mini scores below
  test the code, not the method. Full-dataset numbers need a GPU machine.
- **No TensorRT numbers.** `deploy/tensorrt.py` builds FP32/FP16/INT8 engines from the same ONNX
  and QDQ graphs, but there is no NVIDIA GPU here. The benchmark reports TensorRT as *not
  measured*, never estimated.
- **Synthetic is easier than real.** Objects are boxes, the ego vehicle is parked, there is no
  weather in the camera model beyond glare and blur, and faults are blunter than real ones.
  Absolute mAPs near 0.95 say nothing about real performance. The *relative* comparisons
  (naive against robust against gated, per fault) are what this repository measures.
- **No ultrasonic.** It is in no public AV dataset, so it is absent here.

## nuScenes-mini check

Run on this M5 with `v1.0-mini` (8 training scenes, 323 frames; 2 held-out scenes, 81 frames).
It found and fixed two bugs the synthetic world could not reveal: the mini split names
(`mini_train` / `mini_val`), and the runner evaluating every scene for the length of the first
one, which silently dropped frames from longer scenes (nuScenes scenes differ in length).

**Code path.** Every frame loads with 6 cameras, LiDAR and 5 radars. 93% (train) and 99% (val) of
annotated boxes contain LiDAR points, so sensor and box transforms line up. Feeding the ground-truth
boxes through the submission converter scores 0.700 mAP with zero translation and size error on
every class present: 0.700 is the ceiling on `mini_val`, where 3 of the 10 classes do not occur.

**Health gate on real sensors** (calibrated on the training scenes, faults at severity 0.7 unless
stated). The first real run exposed two weaknesses, both since addressed:

- **Radar clutter was caught 1% of the time.** Real radar return counts vary widely between scenes,
  so 180 ghost returns did not stand out against the count statistic, and frame-to-frame
  consistency is loose at 2 Hz keyframes. The gate now also counts *incoherent movers*: returns
  with ego-motion-compensated speed above 1.5 m/s that no return within 4 m agrees with on
  velocity. Healthy real frames reach at most 1.8 spread units above typical on it; the weakest
  clutter frame sits at 5.1. Clutter is now caught at **every severity from 0.1 to 0.9 (100%)**,
  with no radar alarms on healthy frames. Caveat: the statistic was designed knowing that
  simulated ghosts get random Doppler. Whether real multipath ghosts look the same is untested.
- **Night cameras were flagged as failing.** A fixed rule penalised any image more than 30% dark,
  so night scene-1077 (63% dark) was flagged on every frame. Cameras darker than mean grey 80
  are now scored against references fitted on night images, when calibration has at least 30 of
  them. Leave-one-out over the three night scenes (calibrate on the other seven training scenes,
  test the held-out one):

| held-out night scene | brightness | false alarms, day reference only | with night reference | camera faults caught |
|---|---|---|---|---|
| scene-1077 | 25 | 1.00 | 1.00 | 100% |
| scene-1094 | 68 | 0.07 | 0.00 | 100% |
| scene-1100 | 51 | 0.00 | 0.00 | 100% |

  The night reference fixes the moderately dark scene but not the very dark one: the other two
  night scenes are much brighter, so two scenes cannot describe that range. The full dataset has
  many more night scenes. Daytime false alarms stay at 0 and every camera fault (blank, glare,
  blur, desync, dropout) is still caught by day and by night.

With both changes, the gate calibrated on all eight training scenes raises no alarms on any healthy
frame (train or val) and catches all 11 fault kinds on every val frame, with no alarms on the
healthy sensors.

**Training** (1,500 steps, batch 4, about 10 minutes per model), scored with the official devkit
on `mini_val`:

| model | mAP healthy | NDS healthy | mAP, LiDAR removed | NDS, LiDAR removed |
|---|---|---|---|---|
| naive | 0.038 | 0.094 | 0.001 | 0.056 |
| gated | 0.038 | 0.096 | 0.002 | 0.078 |

Both models memorise the 323 training frames and detect little but cars and pedestrians. Neither
learns a usable camera or radar path from 8 scenes, so the LiDAR-removed row cannot show the
robustness gap the synthetic results show. These numbers test the pipeline only.

**Inference at real-data size** (6 cameras at 256×448, versus 4 at 96×160 in the synthetic world):

| backend | precision | network ms (median) | agreement healthy | agreement lidar_rain |
|---|---|---|---|---|
| torch-mps | fp32 | 25.45 | 0.990 | 0.990 |
| torch-mps | fp16 | 16.58 | 0.990 | 0.990 |
| torch-cpu | fp32 | 161.90 | 0.990 | 0.990 |
| onnxruntime-cpu | fp32 | 162.54 | 0.990 | 0.990 |
| onnxruntime-cpu | fp16 | 162.86 | 0.990 | 0.990 |
| onnxruntime-cpu | int8 | 56.31 | 0.923 | 0.808 |

End to end through the service on the M5 GPU: **49.0 ms (20.4 fps)**: health gate 12.6 ms,
preprocessing 7.5, network 27.4, decoding 1.3. That is half the synthetic frame rate. The health
gate grows most (1.9 → 12.6 ms) because it now scores six larger images and a 35,000-point sweep
in Python.

*Agreement* scores each backend against the confident detections (score ≥ 0.3) of the FP32 CPU
model, which stays informative when the model itself is weak. The reference scores 0.990 against
itself, so 0.990 is the ceiling, not 1.0. FP16 changes nothing; INT8 (calibrated on nuScenes train
frames) drifts, and drifts most under rain, the same pattern as on synthetic data (0.983 / 0.907).

**Automated real-data tests.** `tests/test_nuscenes_mini.py` runs with the rest of the suite
whenever `v1.0-mini` is in `data/nuscenes` (or `FUSIONDETECT_NUSCENES_MINI`), and is skipped
otherwise, as in CI. It covers the split names, box and LiDAR alignment, every sample evaluated in
scenes of different lengths, the ground truth scoring the ceiling in the official devkit, the gate
on real sensors, and the HTTP service on six-camera frames. Both bugs above would have failed it.

Reproduce:

```bash
uv sync --extra nuscenes
uv run fusiondetect train --variant naive,gated --nuscenes-root data/nuscenes --nuscenes-version v1.0-mini \
  --iterations 1500 --batch-size 4 --workers 4 --run-dir runs/nuscenes-mini
uv run fusiondetect nuscenes-eval --checkpoint runs/nuscenes-mini/gated.pt --nuscenes-root data/nuscenes \
  --nuscenes-version v1.0-mini --out runs/nuscenes-mini/eval-gated [--fault lidar_dropout]
uv run fusiondetect export --variant gated --run-dir runs/nuscenes-mini --nuscenes-root data/nuscenes \
  --nuscenes-version v1.0-mini
uv run fusiondetect bench --variant gated --run-dir runs/nuscenes-mini --nuscenes-root data/nuscenes \
  --nuscenes-version v1.0-mini --scenes 2
uv run pytest tests/test_nuscenes_mini.py
```

## Running on nuScenes and TensorRT

```bash
uv sync --extra nuscenes
uv run fusiondetect train --nuscenes-root /data/nuscenes --variant naive,robust,gated
uv run fusiondetect nuscenes-eval --checkpoint runs/main/gated.pt --nuscenes-root /data/nuscenes
uv run fusiondetect nuscenes-eval --checkpoint runs/main/gated.pt --nuscenes-root /data/nuscenes --fault lidar_rain

# on a CUDA machine with TensorRT 10
uv run fusiondetect export --variant gated
uv run python -m fusiondetect.deploy.tensorrt runs/main/gated     # fp32 / fp16 / int8 engines
uv run fusiondetect bench --variant gated                         # now includes TensorRT rows
uv run fusiondetect serve --backend tensorrt --engine runs/main/gated.fp16.engine
```

## Service API

```
POST /detect   body: .npz with timestamp_us and any of
                 camera_images (N,H,W,3) uint8, camera_intrinsics (N,3,3), camera_to_ego (N,4,4),
                 camera_timestamps_us (N,), lidar_points (M,4), lidar_timestamp_us,
                 radar_points (K,6) [x y z rcs vx vy], radar_timestamp_us
               a sensor left out of the file is treated as failed, not as empty
POST /reset    forget health-monitor state
GET  /healthz
```

The response holds the detections, each with `attribution`, plus per-modality `health.confidence`,
a `degraded` list, the score-weighted mean attribution and `latency_ms` per stage.
`fusiondetect.service.server.encode_frame` builds the request body from a `MultiSensorFrame`.

## Milestones (DESIGN.md)

| # | milestone | status |
|---|---|---|
| 0 | skeleton, CI, loader, evaluation harness | done. Synthetic loader verified; nuScenes path verified on nuScenes-mini |
| 1–2 | camera, LiDAR, radar baselines | done (synthetic) |
| 3 | fusion versus best single modality | done: +0.014 mAP, +0.014 NDS, velocity error 2.7 → 0.9–1.2 m/s |
| 4 | failure simulator | done: 11 seeded fault kinds, outage and flicker scenarios |
| 5 | dropout matrix | done: every subset, plus a corruption matrix |
| 6 | health gate with false alarm rate | done; also checked on real sensors (nuScenes-mini) |
| 7 | graceful degradation | done: fault training plus the gate (findings 2–4) |
| 8 | recovery time | done: 0–1 frames; why that is trivial here is finding 5 |
| 9 | ONNX / TensorRT, FP16 / INT8 | ONNX lane measured on the M5 at synthetic and real-data size; TensorRT built but not run |

## Reproducing

Everything is seeded. `uv run fusiondetect train --variant all && uv run fusiondetect matrix`
regenerates the tables above. The run here trained from a frozen copy of `src/` to keep
DataLoader workers on one code version (2000–3000 iterations, batch 8, bf16 autocast on MPS,
about 1.5 h total).

