# 최종 옵션 정리 (2026-11-23, 1차 strat1 300 task 기준, --verified-only, gt64 L* 있는 256 task)

공통: S1r(R3 검증 prune + sticky/replay + I-1 + O-1/O-2), max_replan 5, sampling.method fps, 64 grasps/object, kb_plan_vis off.
노이즈: 같은 설정 반복 run(vorm64_t01_sd vs _amp)이 전체 197 vs 194, min_clear ≥ 1(83 task) 43 vs 36 → 전체 ±3, ≥ 1은 ~7 task.

## VORM 최종 = `vorm64_t01_sd` (common.sh CFG)
| 항목 | 값 | 근거 |
|---|---|---|
| backend | vorm (file-RPC server vorm_server_mj) | - |
| checkpoint | model-2504439 (sim 기본) | 논문 ckpt 3458511(_ck)은 ==0 ↑(0.931–0.948) / ≥ 1 ↓(0.410–0.470); 전체는 노이즈 안(198–202 vs 196–197) |
| threshold | 0.1 | 0.5 → 0.2 → 0.1(drop): ≥ 1 0.446 → 0.458/0.482 → 0.518/0.434; noplan 0 → 3 → 7 |
| self_col | drop | vorm64 → vorm64_sd: ==0 0.908 → 0.919, 전체 193 → 196 (noplan 비용 없음) |
| grasps/object | 64 | 128은 202/256(+5, 노이즈 안)이지만 infer 0.42 s·plan +1.6 s; gt64/fcl64와 같은 N 유지 |
| sampling | fps | uniform(_uni) 0.730 = 최저 |
| compute | batch 128 + AMP (VORMB 자동 부착) | 예측 동일, infer 0.23 s(측정) vs fp32 batch 32 ~0.29 s(추정) |

## FCL 최종 = `fcl64_p015_sd_r2` (사용자 결정 2026-11-19/20: vorm과 같은 self_col=drop)
| config | pitch | self_col | 전체 | ==0 | ≥ 1 | noplan(전체) | all P/R/F1 |
|---|---|---|---|---|---|---|---|
| fcl64 | 0.010 | ignore | 200 | 161 | 39 | 2 | 0.889/0.898/0.894 |
| fcl64_sd | 0.010 | drop | 199 | 161 | 38 | 7 | 0.889/0.899/0.894 |
| fcl64_p015 | 0.015 | ignore | 203 | 160 | 43 | 4 | 0.803/0.916/0.856 |
| fcl64_p015_sd(_r2) | 0.015 | drop | 188/189 | 151/152 | 37/37 | 15 | 0.799/0.919/0.855 |
- pitch 0.015는 ignore에서 가장 높지만(203) target 자기-충돌 FP가 많아(all P 0.80) drop을 붙이면 task당 28 grasp가 버려져 noplan 15 → 189로 떨어진다.
- self_col=drop은 vorm에는 이득, fcl에는 손해(-14). 두 방법에 같은 규칙(drop)을 쓰기로 한 결정이 유지되면 fcl64_p015_sd_r2, 방법별 최선을 허용하면 fcl64_p015(ignore, 203)가 후보.

## 2차 (eval full set) = `run_pass12_strat2.sh` (준비만, 미실행)
- SET strat2 = scene당 나머지 45 task(5–19 / 25–39 / 45–59) = 900 task/config; strat1과 합치면 1,200 task.
- 기본 CONFIGS: gt64 → fcl64_p015_sd_r2 → vorm64_t01_sd (gt64가 L* 기준이라 먼저). occ64·grn64는 CONFIGS에 추가.
- ETA(strat1 × 3): gt64 ~12 h, fcl ~9 h, vorm ~9.5 h → 순차 ~30 h. VORM 서버는 (config, subset)마다 새로 띄움(≈3 h 세션).
- 표: logs_sim/tables_pass12_strat2_*.md(900 task), tables_pass12_full_*.md(1,200 task), 각각 --pc-est 4.2 버전(_pcest) 포함.
- vorm64_t01_sd의 strat1 run(11-19, fp32 batch 32)은 분리 로그가 없어 infer time이 추정값(~)으로 남는다. axis_tables는 config 안에 추정 row가 하나라도 있으면 열 전체에 ~를 붙이므로, full set의 vorm infer time을 측정값으로 만들려면
  (a) strat1 300 task를 다시 돌리거나(~3 h; runs의 strat1 폴더를 runs_old_fp32/로 옮긴 뒤 SET=strat1 run_config) (b) vorm 자리를 strat1이 이미 측정값인 vorm64_t01_sd_amp로 두고 strat2를 그 폴더에서 돌린다.
