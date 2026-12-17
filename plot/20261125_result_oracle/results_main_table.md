# Main Results — analytic pitch: per-task oracle

## Table A — Main results

**P/R/F1** are the primary comparison at a fixed operating point (threshold 0.5), micro-averaged over per-object collision decisions — fully comparable across methods. **AP** additionally reports threshold-free ranking (Obs: micro AP over per-object collision decisions; Feas: AP over grasps). VORM/GRN output continuous scores; **† geometric baselines are binary, so their AP equals the operating-point value R·P+(1−R)·prevalence, not score ranking**. Analytic baselines use their per-task oracle (best-F1) pitch. Time is per batch of 128 rows. **bold**=VORM (ours), <u>underline</u>=best per column (min for Time).

| Method | Obs P | Obs R | Obs F1 | Obs AP | Feas P | Feas R | Feas F1 | Feas AP | Time (s/b) |
|---|---|---|---|---|---|---|---|---|---|
| **VORM (ours)** | **<u>0.924</u>** | **<u>0.933</u>** | **<u>0.929</u>** | **<u>0.982</u>** | **0.866** | **<u>0.993</u>** | **<u>0.925</u>** | **<u>0.987</u>** | **0.308** |
| MC+FCL | 0.916 | 0.896 | 0.906 | 0.830† | 0.961 | 0.846 | 0.900 | 0.849† | 0.433 |
| OM+FCL | 0.856 | 0.915 | 0.884 | 0.791† | <u>0.968</u> | 0.721 | 0.827 | 0.764† | 0.673 |
| SAM3D+FCL | — | — | — | — | — | — | — | — | — |
| GRN | 0.450 | 0.243 | 0.315 | 0.213 | 0.307 | 0.385 | 0.342 | 0.319 | <u>0.006</u> |
| CabiNet | — | — | — | — | 0.415 | 0.220 | 0.288 | 0.276 | 0.014 |

## Table B — Obstruction matched F1 by occlusion / clutter

Tabular form of fig_breakdown (CabiNet excluded as in the figure). Occlusion = 1 − visibility. **Prevalence-matched F1**: each bin is resampled to a common target prevalence (10-seed mean), so values are comparable across bins.

| Method | Q1 (0-.25) | Q2 (.25-.5) | Q3 (.5-.75) | Q4 (.75-1) | Low | Mid | High |
|---|---|---|---|---|---|---|---|
| **VORM (ours)** | **<u>0.940</u>** | **<u>0.922</u>** | **<u>0.888</u>** | **<u>0.847</u>** | **<u>0.946</u>** | **<u>0.932</u>** | **<u>0.917</u>** |
| MC+FCL | 0.926 | 0.891 | 0.816 | 0.629 | 0.918 | 0.908 | 0.900 |
| OM+FCL | 0.896 | 0.874 | 0.818 | 0.666 | 0.897 | 0.886 | 0.878 |
| GRN | 0.309 | 0.330 | 0.337 | 0.318 | 0.314 | 0.321 | 0.310 |
