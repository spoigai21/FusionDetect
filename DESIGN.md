# FusionDetect: a multi modal perception service that survives losing a sensor

FusionDetect takes synchronised camera, LiDAR and radar frames and returns 3D object detections. It
runs as a service with a TensorRT inference lane, and its defining behaviour is what it does when
a sensor stops working.

It is a pipeline, not a study. You feed it sensor frames, it returns detections, and it keeps
returning them when a sensor drops out.

## Why sensor dropout is the design centre

Most fusion projects answer "does fusion beat one camera." Yes, obviously, and everyone knows it.

The question a real vehicle faces is different. **A camera is blinded by low sun. A LiDAR fails
in heavy rain. A radar returns clutter near a guardrail. A cable fails.** When that happens a
naive fusion model does not degrade gracefully, it collapses, because it learned to depend on an
input that is now absent or lying.

So the system is built around three questions nobody answers in a tutorial:

1. What is the detection quality with each modality missing, one at a time?
2. Does the model **know** a modality has failed, or does it confidently consume garbage?
3. How fast does it recover when the sensor comes back?

That reframing turns a well trodden project into one with findings.

## What it does, end to end

```
synchronised frames ──► per sensor encoders ──► health gate ──► fusion ──► 3D detections
    camera / LiDAR / radar         │               │                          │
                                   │               └── per modality           └── per modality
                                   │                   confidence                 attribution
                                   └──► ONNX / TensorRT engines
```

**Per sensor encoders.** A camera backbone, a LiDAR point encoder, a radar encoder. Each
produces features in a shared space.

**A health gate before fusion.** Each modality gets a confidence derived from signal statistics
rather than the detector's own output: point density against expectation for LiDAR, image
sharpness and exposure for camera, return consistency for radar. A modality that looks sick is
down weighted before it can poison the fused result.

**Fusion with per modality attribution.** The output records which sensor contributed what, so a
detection can be traced to LiDAR returns rather than being an unexplainable fused number. This is
what makes the thing debuggable, which is most of what perception engineering is.

**A deployable inference lane.** ONNX export, TensorRT engines, FP16 and INT8, measured latency
per frame and end to end throughput. Real time or it is not a perception system.

## How it is measured

**nuScenes**, because it is the public dataset that ships **camera, LiDAR and radar together**,
which matches three of the four sensors in the role. Ultrasonic is not in any public AV dataset
and will not be claimed.

Report:
- 3D mAP and NDS, the standard nuScenes metrics, against published baselines
- **the dropout matrix:** detection quality with each modality removed, and each pair removed
- health gate accuracy: when a sensor is degraded, does the gate catch it, and how often does it
  cry wolf on a healthy sensor
- recovery time in frames after a sensor returns
- latency per frame, FP32 against FP16 against INT8, on a named GPU

**Simulate the failures rather than waiting for them.** Blank the camera, drop LiDAR returns to
simulate rain, inject radar clutter, desynchronise timestamps. Each failure is a seeded,
reproducible scenario, so any result replays exactly. This is the same fault injection discipline
as raftkv's simulator, applied to sensors.

## What this does not claim

This will not beat published nuScenes leaderboard numbers. Those come from large models trained
on serious compute, and the whole point here is a model small enough to train and run on one GPU.
The claim is a working fusion service, a health gate that detects sensor failure, and a measured
dropout matrix most published work does not report.

Ultrasonic is absent from public data and therefore absent from this project. Say so rather than
implying coverage.

## Milestones

0. Repo skeleton, CI, nuScenes loader with synchronised multi sensor frames, evaluation harness
   producing 3D mAP and NDS before any model exists
1. Camera only 3D detection baseline
2. LiDAR only baseline, then radar only
3. Fusion, and the first real result: does it beat the best single modality, and by how much
4. The failure simulator: camera blanking, LiDAR thinning, radar clutter, timestamp desync
5. The dropout matrix across every modality subset
6. The health gate, with false alarm rate reported alongside detection rate
7. Graceful degradation: fusion that down weights a failed sensor instead of collapsing
8. Recovery time measurement after a sensor returns
9. ONNX and TensorRT lane, FP16 and INT8, latency and accuracy on a named GPU
