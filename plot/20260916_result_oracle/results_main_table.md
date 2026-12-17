# Main Results — analytic pitch: per-task oracle

## Table A — Main results

**P/R/F1** are the primary comparison at a fixed operating point (threshold 0.5), micro-averaged over per-object collision decisions — fully comparable across methods. **AP** additionally reports threshold-free ranking (Obs: micro AP over per-object collision decisions; Feas: AP over grasps). VORM/GRN output continuous scores; **† geometric baselines are binary, so their AP equals the operating-point value R·P+(1−R)·prevalence, not score ranking**. Analytic baselines use their per-task oracle (best-F1) pitch. Time is per batch of 128 rows. **bold**=VORM (ours), <u>underline</u>=best per column (min for Time).

| Method | Obs P | Obs R | Obs F1 | Obs AP | Feas P | Feas R | Feas F1 | Feas AP | Time (s/b) |
|---|---|---|---|---|---|---|---|---|---|
| **VORM (ours)** | **0.915** | **<u>0.887</u>** | **<u>0.901</u>** | **<u>0.965</u>** | **0.791** | **<u>0.942</u>** | **<u>0.860</u>** | **<u>0.949</u>** | **0.264** |
| MC+FCL | <u>0.945</u> | 0.822 | 0.879 | 0.808† | 0.870 | 0.770 | 0.817 | 0.683† | 0.351 |
| OM+FCL | 0.900 | 0.851 | 0.875 | 0.792† | 0.878 | 0.604 | 0.716 | 0.553† | 0.576 |
| SAM3D+FCL | 0.887 | 0.850 | 0.868 | 0.780† | <u>0.883</u> | 0.686 | 0.772 | 0.623† | 95.585 |
| GRN | 0.513 | 0.265 | 0.350 | 0.288 | 0.055 | 0.206 | 0.087 | 0.062 | <u>0.010</u> |
| CabiNet | — | — | — | — | 0.121 | 0.019 | 0.033 | 0.057 | 0.029 |

## Table B — Obstruction matched F1 by visibility / clutter

Tabular form of fig_breakdown (CabiNet excluded as in the figure). **Prevalence-matched F1**: each bin is resampled to a common target prevalence (10-seed mean), so values are comparable across bins.

| Method | Q1 (0-.25) | Q2 (.25-.5) | Q3 (.5-.75) | Q4 (.75-1) | Low | Mid | High |
|---|---|---|---|---|---|---|---|
| **VORM (ours)** | **<u>0.862</u>** | **<u>0.883</u>** | **<u>0.901</u>** | **0.913** | **<u>0.930</u>** | **<u>0.909</u>** | **<u>0.881</u>** |
| MC+FCL | 0.656 | 0.819 | 0.846 | <u>0.933</u> | 0.906 | 0.879 | 0.870 |
| OM+FCL | 0.698 | 0.830 | 0.845 | 0.908 | 0.903 | 0.875 | 0.864 |
| SAM3D+FCL | 0.672 | 0.808 | 0.849 | 0.916 | 0.905 | 0.864 | 0.856 |
| GRN | 0.347 | 0.387 | 0.391 | 0.318 | 0.404 | 0.334 | 0.341 |
