### Recovery after a 10-frame outage (10 Hz; sensor returns at frame 20)

frames until per-frame F1 is back within 95% of the healthy run; F1 during the outage in brackets

| fault | gate (frames) | naive | robust | gated |
|---|---|---|---|---|
| camera_dropout | 1.0 | 0 (0.95) | 0 (0.98) | 0 (0.98) |
| camera_blank | 1.0 | 0 (0.98) | 0 (0.98) | 0 (0.98) |
| lidar_dropout | 1.0 | 0 (0.52) | 0 (0.83) | 0 (0.84) |
| lidar_rain | 1.0 | 0 (0.84) | 0 (0.93) | 0 (0.94) |
| radar_clutter | 1.0 | 0 (0.34) | 0 (0.97) | 0 (0.97) |

### Gate hysteresis trade-off (gated model)

| recovery rate / frame | rain: recovery frames | rain: F1 under flicker | blank: recovery frames | blank: F1 under flicker |
|---|---|---|---|---|
| 1.0 | 0 | 0.956 | 0 | 0.982 |
| 0.34 | 0 | 0.956 | 0 | 0.982 |
| 0.15 | 0 | 0.956 | 0 | 0.982 |
