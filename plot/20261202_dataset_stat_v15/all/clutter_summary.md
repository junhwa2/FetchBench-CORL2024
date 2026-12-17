## Dataset statistics: benchmark_train,benchmark_val,benchmark_eval (6000 tasks, 100 scenes)

| clutter | tasks | n_objects mean ± std | Q1 / med / Q3 | scene_occlusion mean ± std | Q1 / med / Q3 |
|---|---|---|---|---|---|
| low | 2000 | 6.57 ± 1.43 | 6.0 / 7.0 / 7.0 | 0.192 ± 0.136 | 0.086 / 0.171 / 0.274 |
| mid | 2000 | 10.81 ± 2.19 | 9.0 / 11.0 / 12.0 | 0.238 ± 0.121 | 0.148 / 0.228 / 0.311 |
| high | 2000 | 13.82 ± 2.85 | 12.0 / 14.0 / 16.0 | 0.282 ± 0.114 | 0.202 / 0.277 / 0.352 |
| all | 6000 | 10.40 ± 3.72 | 7.0 / 10.0 / 13.0 | 0.237 ± 0.129 | 0.142 / 0.230 / 0.318 |

min. obstructions of the rank-top object (eval target rule) and of the stored target, % of tasks

| clutter | rank-top: 0 | 1 | ≥2 | none graspable | stored target: 0 | 1 | ≥2 | n/a | rank-top == stored |
|---|---|---|---|---|---|---|---|---|---|
| low | 57.8 | 33.7 | 8.4 | 0.1 | 64.9 | 29.9 | 4.7 | 0.4 | 90.8 |
| mid | 21.6 | 45.9 | 32.5 | 0.0 | 32.8 | 46.1 | 19.7 | 1.5 | 78.7 |
| high | 9.0 | 39.0 | 51.9 | 0.1 | 22.2 | 46.2 | 29.4 | 2.2 | 67.7 |
| all | 29.5 | 39.5 | 30.9 | 0.1 | 40.0 | 40.7 | 17.9 | 1.4 | 79.0 |

grasp candidates (GO h5 rows of all movable objects = IK-feasible, FPS-capped, furniture-only grasps dropped, clean grasps <= 50 %; see definitions.md) by 3D GT collision, % of rows pooled over the level (task-mean in parentheses)

| clutter | rows | rows/object | none | gripper only | arm only | both | any furniture contact | furniture only |
|---|---|---|---|---|---|---|---|---|
| low | 150681 | 11.5 | 31.8 (32.3) | 4.7 (4.2) | 8.0 (8.4) | 55.4 (55.1) | 58.5 | 0.0 |
| mid | 251223 | 11.6 | 23.9 (23.7) | 5.8 (5.5) | 7.2 (7.4) | 63.0 (63.4) | 64.4 | 0.0 |
| high | 285186 | 10.3 | 19.8 (19.5) | 6.5 (6.3) | 6.5 (6.6) | 67.2 (67.6) | 67.2 | 0.0 |
| all | 687090 | 11.0 | 24.0 (25.2) | 5.8 (5.3) | 7.1 (7.5) | 63.1 (62.0) | 64.3 | 0.0 |
