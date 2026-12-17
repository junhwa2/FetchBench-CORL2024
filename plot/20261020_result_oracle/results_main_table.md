# Main Results — analytic pitch: per-task oracle

## Table A — Main results

**P/R/F1** are the primary comparison at a fixed operating point (threshold 0.5), micro-averaged over per-object collision decisions — fully comparable across methods. **AP** additionally reports threshold-free ranking (Obs: micro AP over per-object collision decisions; Feas: AP over grasps). VORM/GRN output continuous scores; **† geometric baselines are binary, so their AP equals the operating-point value R·P+(1−R)·prevalence, not score ranking**. Analytic baselines use their per-task oracle (best-F1) pitch. Time is per batch of 128 rows. **bold**=VORM (ours), <u>underline</u>=best per column (min for Time).

| Method | Obs P | Obs R | Obs F1 | Obs AP | Feas P | Feas R | Feas F1 | Feas AP | Time (s/b) |
|---|---|---|---|---|---|---|---|---|---|
| **VORM (ours)** | **<u>0.946</u>** | **0.886** | **<u>0.915</u>** | **<u>0.975</u>** | **0.910** | **<u>0.974</u>** | **<u>0.941</u>** | **<u>0.985</u>** | **0.305** |
| MC+FCL | 0.916 | 0.896 | 0.906 | 0.830† | 0.961 | 0.846 | 0.900 | 0.849† | 0.431 |
| OM+FCL | 0.856 | <u>0.915</u> | 0.884 | 0.791† | <u>0.968</u> | 0.721 | 0.827 | 0.764† | 0.665 |
| SAM3D+FCL | 0.779 | 0.908 | 0.839 | 0.716† | 0.962 | 0.572 | 0.718 | 0.652† | 117.800 |
| GRN | 0.675 | 0.613 | 0.642 | 0.586 | 0.500 | 0.624 | 0.555 | 0.551 | <u>0.006</u> |
| CabiNet | — | — | — | — | 0.413 | 0.220 | 0.287 | 0.276 | 0.015 |

## Table B — Obstruction matched F1 by occlusion / clutter

Tabular form of fig_breakdown (CabiNet excluded as in the figure). Occlusion = 1 − visibility. **Prevalence-matched F1**: each bin is resampled to a common target prevalence (10-seed mean), so values are comparable across bins.

| Method | Q1 (0-.25) | Q2 (.25-.5) | Q3 (.5-.75) | Q4 (.75-1) | Low | Mid | High |
|---|---|---|---|---|---|---|---|
| **VORM (ours)** | **<u>0.926</u>** | **<u>0.909</u>** | **<u>0.876</u>** | **<u>0.821</u>** | **<u>0.931</u>** | **<u>0.918</u>** | **<u>0.906</u>** |
| MC+FCL | 0.926 | 0.891 | 0.816 | 0.629 | 0.918 | 0.908 | 0.900 |
| OM+FCL | 0.896 | 0.874 | 0.818 | 0.666 | 0.897 | 0.886 | 0.878 |
| SAM3D+FCL | 0.857 | 0.820 | 0.756 | 0.620 | 0.863 | 0.842 | 0.824 |
| GRN | 0.636 | 0.647 | 0.648 | 0.644 | 0.668 | 0.643 | 0.626 |
