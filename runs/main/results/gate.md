### Health gate: detection rate by severity (raw per-frame confidence < 0.5)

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
