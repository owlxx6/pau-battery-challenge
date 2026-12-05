# Lockbox, final run (once)

One run per folder of the organizers' unmodified `evaluate_future_soh.py` on the 15 lockbox cells (`configs/validation_cells/lockbox.json`,
253,174 forecasts), worker under Python 3.13 (fresh venv: numpy 2.5.5, pandas 2.3.3), `--final` path (`score.run_official(final=True)`,
logged in `results/forecast/final-runs.jsonl`). Per-forecast errors come from the in-process replay of the same loop, checked against
the official report (1e-6). No rerun, no tuning. `submissions_final/` untouched.

| Folder | Weights | Official MAE | Forecasts overestimating > 5 pts | > 2 pts | Mean signed error | Predict |
|---|---|---:|---:|---:|---:|---:|
| `lockbox_submissions/power_law` (v1.1) | `weights_lockbox.json` sha256 6ad3b432… | **5.2555** | 10.3 % | 23.8 % | +1.33 | 6.2 s |
| `lockbox_submissions/power_law_kit_A` | `weights_lockbox.json` sha256 be57d32c… | **5.0662** | 9.1 % | 19.6 % | +0.93 | 5.2 s |

Difference: -0.189 points (-3.6 %). A is better on 12 of 15 cells; the 3 others move by at most +0.09.

## Per cell (MAE, points; % of forecasts overestimating by > 5 points)

| Cell | v1.1 | A | A - v1.1 | > 5 pts v1.1 | > 5 pts A | Forecasts |
|---|---:|---:|---:|---:|---:|---:|
| 3f05217c | 4.03 | 3.55 | -0.48 | 21.1 | 17.9 | 56,616 |
| 0b880ce3 | 7.75 | 7.34 | -0.40 | 47.2 | 43.1 | 16,290 |
| c4769db2 | 6.19 | 5.81 | -0.37 | 36.8 | 33.3 | 5,356 |
| 77f54db1 | 2.23 | 1.86 | -0.37 | 0.0 | 0.0 | 34,453 |
| 8d7f00ba | 4.48 | 4.17 | -0.31 | 26.1 | 20.2 | 5,460 |
| 26d1e9a6 | 1.52 | 1.28 | -0.23 | 1.9 | 0.5 | 6,441 |
| cb39a472 | 3.03 | 2.84 | -0.20 | 15.4 | 17.0 | 6,216 |
| 39af0de6 | 2.55 | 2.36 | -0.19 | 0.0 | 0.2 | 13,695 |
| 13885303 | 1.73 | 1.60 | -0.14 | 1.2 | 0.6 | 32,131 |
| fc3eb966 | 0.62 | 0.50 | -0.12 | 0.0 | 0.0 | 69,751 |
| 04ca268b | 4.09 | 4.01 | -0.08 | 17.1 | 17.9 | 6,095 |
| a642cbd8 | 14.41 | 14.37 | -0.04 | 86.4 | 86.4 | 44 |
| e9f8be31 | 7.77 | 7.77 | +0.01 | 80.2 | 80.2 | 253 |
| 6cfe78e5 | 7.04 | 7.05 | +0.01 | 77.1 | 77.1 | 253 |
| a3393c09 | 11.39 | 11.48 | +0.09 | 81.7 | 81.7 | 120 |

Notes. The v1.1 folder is the one built on 2026-12-04 (code with a separate `common.py`); A is the single-file package of branch
`kit-prior` with the same 71 Daher prior rows plus 147 KIT rows (weight 1.0). The four short cells (44 to 253 forecasts) are poorly
predicted by both and barely change. The submission stays v1.1 until decided otherwise.
