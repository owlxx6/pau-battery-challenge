# Pre-registration: KIT public cells in the power_law prior table

Written before any evaluation run. Branch `kit-prior` (from `taha`, a9c7ae0). Code: `src/forecast/kit_prior.py`,
plus an optional `row_weight` in `PriorTable` (`src/forecast/common.py`; absent = exactly the original numbers).

## Question

Does adding KIT cells (Luh & Blank 2024, CC BY 4.0, 228 NMC cells) to the PRIOR TABLE of `power_law` improve
out-of-domain generalisation (LODO) without hurting anything else? Nothing else changes.

## Data

- Source: KITopen dataset 10.35097/1969, `cell_eocv2_*.csv` (one row per charge or discharge run) and `cfg`.
- Kept: the 180 cells with `age_type` 2 (cyclic, parameters 17-64) or 3 (WLTP profile, parameters 65-76).
  Excluded: the 48 calendar cells (`age_type` 1) and the 12 `P000` channels without a test condition.
- Nominal capacity 3.0 Ah (test matrix: 1.0 / 3.0 / 5.0 A = 0.33 / 1.0 / 1.67 C).
- EFC at every row = (total charge + total discharge throughput, all modes) / 2 / 3.0 Ah.
- Check-up SoH = 100 x `cap_aged_est_Ah` / 3.0 of the check-up DISCHARGE capacity run (`cyc_condition` 2,
  `cyc_charged` 0, finite capacity), one value per check-up number. `kit_checkups.csv` keeps all 8004 check-up
  capacity rows (charge and discharge, 228 cells) for traceability.

## Descriptor mapping (the 8 Daher descriptors)

Window = regular-operation runs (`cyc_condition` 1) with EFC <= 200 (Daher: median over the first 200 rows, one row
per EFC); all regular runs if fewer than 10 fall in it. Interval of a run = time since the previous row (rest + run).

| Descriptor | KIT computation |
|---|---|
| t_mean | median over the window of (t_start + t_end) / 2, degC |
| soc_mean | median of (soc_start + soc_end) / 2, as a fraction |
| soc_std | median of abs(soc_end - soc_start) / sqrt(12) (linear ramp), fraction |
| i_rms | median of I x sqrt(run / interval), I = abs(delta_q) / run duration (constant-current approximation; underestimates the WLTP rms) |
| rest_fraction | median of 1 - run / interval |
| hot_share | whole life, time share of intervals with mean temperature > 36.5 degC (Daher threshold inferred from the data: 0 below 35, 1 between 38 and 40) |
| high_soc_share | whole life, time share with SoC > 80 % (rest at the starting SoC + linear-ramp share of the run; Daher threshold inferred: 0 at 75-80 %, 1 at 80-85 %) |
| efc_per_day | EFC at the last row / days between first and last row |

All 8 are computable. Any value that comes out non-finite is set to the Daher training center of the fold (neutral)
and reported.

## Fit of (log b, c) per KIT cell

Same code as the Daher training cells: `fitting.prior_entries` (least squares of log(100 - SoH) on log EFC, floor
0.05, same noise and rate formulas, same minimum of 5 check-ups), on a table holding the KIT check-ups only.

## Configs (exactly 3, no others)

Per fold, the baseline procedure runs unchanged on the Daher training cells (`fitting.tune_power_law`: strength,
noise scale, bandwidth, center, scale). The KIT rows are then appended to that prior table; hyperparameters, center and
scale are NOT refitted.

- A: KIT weight 1.0.
- B: KIT weight 0.3 (each KIT row counts 0.3 in the kernel weights and in the global covariance of the floor).
- C: KIT weight 0.3 and only KIT cells whose 8-descriptor lies within [min, max] of the Daher training cells of the
  fold on every component.

## Evaluation

- KIT cells are never evaluated. All numbers are Daher held-out cells, lockbox excluded, folds of `src.forecast.cv`
  (15 = 5-fold whole-cell x seeds 0, 1, 2; 3 LODO folds), organizers' unmodified scorer, in-process replay must match
  (1e-6).
- Baseline (no KIT) rerun in the same harness; it must reproduce CV 4.8189 and LODO mean 8.5749
  (b346 11.8944, d18b 8.4983, e304 5.3321, `results/forecast/cv/report.txt`) within 1e-4.
- Reported per config: CV mean, LODO mean and per domain, % of forecasts overestimating by > 5 points,
  MAE at horizon > 1500 EFC.
- v1 / v2: scored ONCE per config, only after the study table is written. No tuning on v1 / v2.

## Acceptance (ALL must hold)

1. LODO mean improves by >= 0.5 vs baseline.
2. CV mean degrades by <= 0.10.
3. v1 <= 5.1215 + 0.20 and v2 <= 4.2862 + 0.10.
4. No single Daher domain in LODO degrades by > 0.5.
5. Strict `server_check` passes on Python 3.13.
6. Still 3 files, numpy only, predict time on v1 <= 1.15 x the baseline in the same run.

Several pass: best LODO mean; tie (within 0.01) -> fewer KIT cells (C > B > A). None passes: reported as a negative result.

## Guard rails

`submissions_final/`, tags and the lockbox are not touched; no `--final`; candidates go to
`submissions_candidates/power_law_kit_<cfg>/` with `weights.json` = the v1-fold weights (no all-cells fit).
The submission stays v1.1. Timebox 03:00.
