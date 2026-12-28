"""HTTP front end (standard library only).

  GET  /healthz   liveness, model and backend
  POST /detect    body: an .npz of one frame (see ``encode_frame``), returns JSON detections
  POST /reset     forget health-monitor state (a new drive, or after a sensor swap)

A sensor that is absent from the .npz is treated as absent, not as empty: that is how the gate
distinguishes a cable failure from a sensor that sees nothing.
"""

from __future__ import annotations

import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from fusiondetect.data.frames import CameraFrame, LidarFrame, MultiSensorFrame, RadarFrame
from fusiondetect.service.pipeline import FusionDetectService

MAX_BODY = 64 * 1024 * 1024


def encode_frame(frame: MultiSensorFrame) -> bytes:
    arrays: dict[str, np.ndarray] = {"timestamp_us": np.array(frame.timestamp_us, dtype=np.int64)}
    if frame.cameras:
        arrays["camera_images"] = np.stack([c.image for c in frame.cameras])
        arrays["camera_intrinsics"] = np.stack([c.intrinsic for c in frame.cameras])
        arrays["camera_to_ego"] = np.stack([c.cam_to_ego for c in frame.cameras])
        arrays["camera_timestamps_us"] = np.array([c.timestamp_us for c in frame.cameras], dtype=np.int64)
        arrays["camera_names"] = np.array([c.name for c in frame.cameras])
    if frame.lidar is not None:
        arrays["lidar_points"] = frame.lidar.points
        arrays["lidar_timestamp_us"] = np.array(frame.lidar.timestamp_us, dtype=np.int64)
    if frame.radar is not None:
        arrays["radar_points"] = frame.radar.points
        arrays["radar_timestamp_us"] = np.array(frame.radar.timestamp_us, dtype=np.int64)
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def decode_frame(body: bytes) -> MultiSensorFrame:
    z = np.load(io.BytesIO(body), allow_pickle=False)
    ts = int(z["timestamp_us"])
    cams = None
    if "camera_images" in z:
        imgs = z["camera_images"]
        if imgs.dtype != np.uint8 or imgs.ndim != 4 or imgs.shape[-1] != 3:
            raise ValueError("camera_images must be uint8 (N, H, W, 3)")
        names = z["camera_names"] if "camera_names" in z else [f"CAM_{i}" for i in range(len(imgs))]
        cts = z["camera_timestamps_us"] if "camera_timestamps_us" in z else np.full(len(imgs), ts)
        cams = [CameraFrame(str(names[i]), imgs[i], z["camera_intrinsics"][i].astype(np.float64),
                            z["camera_to_ego"][i].astype(np.float64), int(cts[i])) for i in range(len(imgs))]
    lidar = None
    if "lidar_points" in z:
        p = z["lidar_points"].astype(np.float32)
        if p.ndim != 2 or p.shape[1] != 4:
            raise ValueError("lidar_points must be (N, 4): x, y, z, intensity")
        lidar = LidarFrame(p, int(z["lidar_timestamp_us"]) if "lidar_timestamp_us" in z else ts)
    radar = None
    if "radar_points" in z:
        p = z["radar_points"].astype(np.float32)
        if p.ndim != 2 or p.shape[1] != 6:
            raise ValueError("radar_points must be (N, 6): x, y, z, rcs, vx, vy")
        radar = RadarFrame(p, int(z["radar_timestamp_us"]) if "radar_timestamp_us" in z else ts)
    return MultiSensorFrame(ts, cams, lidar, radar)


def make_handler(service: FusionDetectService, info: dict):
    class Handler(BaseHTTPRequestHandler):
        def _json(self, code: int, obj: dict) -> None:
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/healthz":
                self._json(200, {"status": "ok", **info})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            if n > MAX_BODY:
                self._json(413, {"error": "frame too large"})
                return
            body = self.rfile.read(n)
            if self.path == "/reset":
                service.reset()
                self._json(200, {"status": "reset"})
            elif self.path == "/detect":
                try:
                    frame = decode_frame(body)
                except (ValueError, KeyError, OSError) as e:
                    self._json(400, {"error": f"bad frame: {e}"})
                    return
                self._json(200, service.process(frame).to_dict())
            else:
                self._json(404, {"error": "not found"})

        def log_message(self, fmt, *args):  # keep stdout for results
            pass

    return Handler


def serve(checkpoint: str, host: str = "127.0.0.1", port: int = 8080, backend: str = "torch",
          engine: str | None = None) -> None:
    svc = FusionDetectService.from_checkpoint(checkpoint, backend, engine)
    info = {"model": svc.detector.spec.name, "modalities": list(svc.detector.spec.modalities), "backend": backend}
    httpd = ThreadingHTTPServer((host, port), make_handler(svc, info))
    print(f"FusionDetect serving {info} on http://{host}:{port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
