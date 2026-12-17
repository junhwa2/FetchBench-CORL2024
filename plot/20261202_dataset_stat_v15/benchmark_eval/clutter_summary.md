## Dataset statistics: benchmark_eval (1200 tasks, 20 scenes)

| clutter | tasks | n_objects mean ± std | Q1 / med / Q3 | scene_occlusion mean ± std | Q1 / med / Q3 |
|---|---|---|---|---|---|
| low | 400 | 6.57 ± 1.56 | 6.0 / 7.0 / 7.0 | 0.195 ± 0.154 | 0.078 / 0.163 / 0.264 |
| mid | 400 | 10.78 ± 2.34 | 9.0 / 11.0 / 12.0 | 0.239 ± 0.138 | 0.144 / 0.215 / 0.304 |
| high | 400 | 13.62 ± 3.13 | 12.0 / 14.0 / 16.0 | 0.284 ± 0.134 | 0.194 / 0.270 / 0.357 |
| all | 1200 | 10.32 ± 3.78 | 7.0 / 10.0 / 13.0 | 0.239 ± 0.147 | 0.135 / 0.217 / 0.313 |

min. obstructions of the rank-top object (eval target rule) and of the stored target, % of tasks

| clutter | rank-top: 0 | 1 | ≥2 | none graspable | stored target: 0 | 1 | ≥2 | n/a | rank-top == stored |
|---|---|---|---|---|---|---|---|---|---|
| low | 57.5 | 33.2 | 9.2 | 0.0 | 68.0 | 27.0 | 3.5 | 1.5 | 86.0 |
| mid | 20.0 | 44.0 | 36.0 | 0.0 | 33.2 | 39.2 | 20.2 | 7.2 | 69.8 |
| high | 8.5 | 37.2 | 54.2 | 0.0 | 29.0 | 38.0 | 22.2 | 10.8 | 51.5 |
| all | 28.7 | 38.2 | 33.2 | 0.0 | 43.4 | 34.8 | 15.3 | 6.5 | 69.1 |

grasp candidates (GO h5 rows of all movable objects = IK-feasible, FPS-capped, furniture-only grasps dropped, clean grasps <= 50 %; see definitions.md) by 3D GT collision, % of rows pooled over the level (task-mean in parentheses)

| clutter | rows | rows/object | none | gripper only | arm only | both | any furniture contact | furniture only |
|---|---|---|---|---|---|---|---|---|
| low | 31368 | 11.9 | 32.1 (32.4) | 4.8 (4.3) | 7.8 (8.2) | 55.3 (55.1) | 57.6 | 0.0 |
| mid | 50999 | 11.8 | 23.6 (23.4) | 5.4 (5.2) | 7.4 (7.6) | 63.6 (63.7) | 64.8 | 0.0 |
| high | 57728 | 10.6 | 19.3 (19.3) | 5.9 (5.7) | 6.5 (6.5) | 68.4 (68.5) | 68.4 | 0.0 |
| all | 140095 | 11.3 | 23.7 (25.0) | 5.5 (5.0) | 7.1 (7.5) | 63.7 (62.5) | 64.7 | 0.0 |
