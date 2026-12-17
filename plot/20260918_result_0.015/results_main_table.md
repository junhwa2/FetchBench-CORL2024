# Main Results — analytic pitch: fixed 0.015 m

## Table A — Main results

**P/R/F1** are the primary comparison at a fixed operating point (threshold 0.5), micro-averaged over per-object collision decisions — fully comparable across methods. **AP** additionally reports threshold-free ranking (Obs: micro AP over per-object collision decisions; Feas: AP over grasps). VORM/GRN output continuous scores; **† geometric baselines are binary, so their AP equals the operating-point value R·P+(1−R)·prevalence, not score ranking**. MC/OM/SAM3D use a fixed pitch of 0.015 m for both tasks. Time is per batch of 128 rows. **bold**=VORM (ours), <u>underline</u>=best per column (min for Time).

| Method | Obs P | Obs R | Obs F1 | Obs AP | Feas P | Feas R | Feas F1 | Feas AP | Time (s/b) |
|---|---|---|---|---|---|---|---|---|---|
| **VORM (ours)** | **<u>0.946</u>** | **0.886** | **<u>0.915</u>** | **<u>0.975</u>** | **0.910** | **<u>0.974</u>** | **<u>0.941</u>** | **<u>0.985</u>** | **0.305** |
| MC+FCL | 0.836 | 0.913 | 0.873 | 0.771† | 0.966 | 0.661 | 0.785 | 0.719† | 0.431 |
| OM+FCL | 0.764 | <u>0.930</u> | 0.839 | 0.716† | <u>0.969</u> | 0.494 | 0.654 | 0.599† | 0.818 |
| SAM3D+FCL | 0.727 | 0.922 | 0.813 | 0.678† | 0.967 | 0.432 | 0.597 | 0.552† | 117.764 |
| GRN | 0.675 | 0.613 | 0.642 | 0.586 | 0.500 | 0.624 | 0.555 | 0.551 | <u>0.006</u> |
| CabiNet | — | — | — | — | 0.413 | 0.220 | 0.287 | 0.276 | 0.015 |

## Table B — Obstruction matched F1 by occlusion / clutter

Tabular form of fig_breakdown (CabiNet excluded as in the figure). Occlusion = 1 − visibility. **Prevalence-matched F1**: each bin is resampled to a common target prevalence (10-seed mean), so values are comparable across bins.

| Method | Q1 (0-.25) | Q2 (.25-.5) | Q3 (.5-.75) | Q4 (.75-1) | Low | Mid | High |
|---|---|---|---|---|---|---|---|
| **VORM (ours)** | **<u>0.926</u>** | **<u>0.909</u>** | **<u>0.876</u>** | **<u>0.821</u>** | **<u>0.931</u>** | **<u>0.918</u>** | **<u>0.906</u>** |
| MC+FCL | 0.883 | 0.864 | 0.811 | 0.658 | 0.885 | 0.875 | 0.866 |
| OM+FCL | 0.841 | 0.834 | 0.800 | 0.682 | 0.853 | 0.841 | 0.830 |
| SAM3D+FCL | 0.825 | 0.798 | 0.751 | 0.635 | 0.837 | 0.817 | 0.798 |
| GRN | 0.636 | 0.647 | 0.648 | 0.644 | 0.668 | 0.643 | 0.626 |
