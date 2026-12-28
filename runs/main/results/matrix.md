### Dropout matrix: mAP with modalities removed

| condition | camera | lidar | radar | naive | robust | gated |
|---|---|---|---|---|---|---|
| healthy | 0.417 | 0.942 | 0.564 | 0.956 | 0.954 | 0.952 |
| camera_dropout | 0.000 | 0.942 | 0.564 | 0.924 | 0.948 | 0.951 |
| lidar_dropout | 0.417 | 0.000 | 0.564 | 0.341 | 0.669 | 0.664 |
| radar_dropout | 0.417 | 0.942 | 0.000 | 0.892 | 0.923 | 0.922 |
| camera_dropout+lidar_dropout | 0.000 | 0.000 | 0.564 | 0.065 | 0.513 | 0.540 |
| camera_dropout+radar_dropout | 0.000 | 0.942 | 0.000 | 0.796 | 0.913 | 0.919 |
| lidar_dropout+radar_dropout | 0.417 | 0.000 | 0.000 | 0.000 | 0.140 | 0.165 |

### Dropout matrix: NDS

| condition | camera | lidar | radar | naive | robust | gated |
|---|---|---|---|---|---|---|
| healthy | 0.336 | 0.635 | 0.432 | 0.649 | 0.641 | 0.638 |
| camera_dropout | 0.000 | 0.635 | 0.432 | 0.630 | 0.637 | 0.638 |
| lidar_dropout | 0.336 | 0.000 | 0.432 | 0.296 | 0.480 | 0.479 |
| radar_dropout | 0.336 | 0.635 | 0.000 | 0.601 | 0.623 | 0.621 |
| camera_dropout+lidar_dropout | 0.000 | 0.000 | 0.432 | 0.083 | 0.397 | 0.422 |
| camera_dropout+radar_dropout | 0.000 | 0.635 | 0.000 | 0.539 | 0.616 | 0.620 |
| lidar_dropout+radar_dropout | 0.336 | 0.000 | 0.000 | 0.020 | 0.169 | 0.181 |

### Corruption matrix: mAP with a sensor present but degraded

| condition | camera | lidar | radar | naive | robust | gated |
|---|---|---|---|---|---|---|
| healthy | 0.417 | 0.942 | 0.564 | 0.956 | 0.954 | 0.952 |
| camera_blank | 0.000 | 0.942 | 0.564 | 0.951 | 0.949 | 0.951 |
| camera_glare | 0.000 | 0.942 | 0.564 | 0.951 | 0.950 | 0.951 |
| camera_blur | 0.022 | 0.942 | 0.564 | 0.953 | 0.952 | 0.951 |
| lidar_rain | 0.417 | 0.728 | 0.564 | 0.839 | 0.907 | 0.904 |
| radar_clutter | 0.417 | 0.942 | 0.182 | 0.880 | 0.946 | 0.930 |
| camera_desync | 0.272 | 0.942 | 0.564 | 0.950 | 0.950 | 0.951 |
| lidar_desync | 0.417 | 0.497 | 0.564 | 0.681 | 0.757 | 0.807 |
| radar_desync | 0.417 | 0.942 | 0.251 | 0.850 | 0.895 | 0.912 |

### Confident false positives per frame (score >= 0.5, no GT within 2 m)

| condition | camera | lidar | radar | naive | robust | gated |
|---|---|---|---|---|---|---|
| healthy | 0.300 | 0.256 | 0.263 | 0.104 | 0.085 | 0.110 |
| camera_blank | 1.000 | 0.256 | 0.263 | 0.133 | 0.090 | 0.119 |
| camera_glare | 1.000 | 0.256 | 0.263 | 0.119 | 0.090 | 0.119 |
| camera_blur | 1.421 | 0.256 | 0.263 | 0.117 | 0.087 | 0.119 |
| lidar_rain | 0.300 | 0.773 | 0.263 | 0.615 | 0.154 | 0.196 |
| radar_clutter | 0.300 | 0.256 | 42.573 | 20.792 | 0.121 | 0.192 |
| camera_desync | 1.517 | 0.256 | 0.263 | 0.113 | 0.098 | 0.119 |
| lidar_desync | 0.300 | 4.175 | 0.263 | 3.060 | 1.350 | 0.358 |
| radar_desync | 0.300 | 0.256 | 3.750 | 1.906 | 0.465 | 0.227 |
