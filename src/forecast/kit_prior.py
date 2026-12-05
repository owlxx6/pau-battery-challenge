"""KIT public cells (Luh & Blank 2024, CC BY 4.0) added to the PRIOR TABLE of power_law only. Pre-registration: docs/prereg_kit_prior.md.

    python -m src.forecast.kit_prior data  --raw public_data/kit_luh_blank_nmc_2024/raw --out public_data/kit_luh_blank_nmc_2024
    python -m src.forecast.kit_prior run   --out results/kit_prior --stage study      # baseline + A/B/C on 15 CV folds + 3 LODO folds
    python -m src.forecast.kit_prior run   --out results/kit_prior --stage final      # v1 / v2, once per config, after the study
    python -m src.forecast.kit_prior report --out results/kit_prior

Nothing else of power_law changes: per fold, the hyperparameters (strength, noise scale, bandwidth) and the normalisation of the
descriptor (center, scale) are those the existing procedure (fitting.tune_power_law) chooses on the Daher training cells of the fold;
the KIT rows are appended to that prior table afterwards. KIT cells are never evaluated: every number is on Daher held-out cells,
with the folds of src.forecast.cv (lockbox excluded), on the organizers' scorer, checked against an in-process replay (1e-6).
"""
import argparse
import copy
import json
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from src.defense import records
from src.forecast import cv, fitting, package, protocol, score
from src.forecast.common import STRESS_NAMES
from src.forecast.schema import FEATURES

NOMINAL_AH = 3.0              # 1 C = 3 A in the KIT test matrix (1.0 / 3.0 / 5.0 A = 0.33 / 1.0 / 1.67 C)
WINDOW_EFC = 200.0            # Daher: median over the first 200 rows, one row per EFC
HOT_DEGC = 36.5               # Daher hot_hours: 0 for rows below 35 degC, 1 for rows between 38 and 40 degC (no row in between)
HIGH_SOC_PCT = 80.0           # Daher high_soc_hours: 0 for flat rows at 75-80 % SoC, 1 at 80-85 %
AGE_TYPES = {2: "cyclic", 3: "profile"}   # 1 = calendar: excluded
CONFIGS = {"A": {"weight": 1.0, "in_range": False}, "B": {"weight": 0.3, "in_range": False}, "C": {"weight": 0.3, "in_range": True}}
STUDY_PREFIXES = ("cv_", "lodo_")


# ---------------------------------------------------------------- KIT data
def read_cell(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep=";")
    frame = frame.sort_values("timestamp_s", kind="stable").reset_index(drop=True)
    frame["efc"] = (frame["total_q_chg_sum_Ah"] + frame["total_q_dischg_sum_Ah"]) / 2.0 / NOMINAL_AH
    return frame


def checkups_of(frame: pd.DataFrame) -> pd.DataFrame:
    """Every check-up capacity row (charge and discharge) with a finite capacity; soh = 100 * capacity / nominal."""
    cu = frame[(frame["cyc_condition"] == 2) & np.isfinite(frame["cap_aged_est_Ah"])]
    return pd.DataFrame({"checkup": cu["num_cycles_checkup"].to_numpy(int), "charged": cu["cyc_charged"].to_numpy(int),
                         "efc": cu["efc"].to_numpy(float), "soh": 100.0 * cu["cap_aged_est_Ah"].to_numpy(float) / NOMINAL_AH,
                         "timestamp_s": cu["timestamp_s"].to_numpy(float)})


def descriptor_of(frame: pd.DataFrame) -> dict[str, float]:
    """The 8 Daher descriptors from the end-of-run table (one row per charge or discharge run). See docs/prereg_kit_prior.md."""
    ts = frame["timestamp_s"].to_numpy(float)
    duration = frame["cyc_duration_s"].to_numpy(float)
    interval = np.r_[np.nan, np.diff(ts)]                                  # rest before the run + the run itself
    temp = (frame["t_start_degC"].to_numpy(float) + frame["t_end_degC"].to_numpy(float)) / 2.0
    s0, s1 = frame["soc_est_start"].to_numpy(float), frame["soc_est_end"].to_numpy(float)
    dq = frame["delta_q_Ah"].to_numpy(float)
    valid = np.isfinite(interval) & (interval > 0) & np.isfinite(duration) & (duration > 0) & (duration <= interval * 1.001)
    regular = valid & (frame["cyc_condition"].to_numpy() == 1)
    window = regular & (frame["efc"].to_numpy(float) <= WINDOW_EFC)
    if window.sum() < 10:                                                  # a cell that never reaches the window size: all its regular runs
        window = regular
    current = np.abs(dq) * 3600.0 / np.where(duration > 0, duration, np.nan)  # A, constant-current approximation of the run
    out = {
        "t_mean": float(np.nanmedian(temp[window])),
        "soc_mean": float(np.nanmedian(((s0 + s1) / 2.0)[window])) / 100.0,
        "soc_std": float(np.nanmedian((np.abs(s1 - s0) / np.sqrt(12.0))[window])) / 100.0,
        "i_rms": float(np.nanmedian((current * np.sqrt(duration / np.where(interval > 0, interval, np.nan)))[window])),
        "rest_fraction": float(np.nanmedian(np.clip(1.0 - duration / np.where(interval > 0, interval, np.nan), 0.0, 1.0)[window])),
    }
    rest = np.clip(interval - duration, 0.0, None)
    lo, hi = np.minimum(s0, s1), np.maximum(s0, s1)
    above = np.where(hi > lo, np.clip((hi - HIGH_SOC_PCT) / np.where(hi > lo, hi - lo, 1.0), 0.0, 1.0), (hi > HIGH_SOC_PCT).astype(float))
    high = rest * (s0 > HIGH_SOC_PCT) + duration * above
    total = float(np.nansum(interval[valid]))
    out["hot_share"] = float(np.nansum(interval[valid] * (temp[valid] > HOT_DEGC))) / total
    out["high_soc_share"] = float(np.nansum(high[valid])) / total
    out["efc_per_day"] = float(frame["efc"].iloc[-1]) / max((ts[-1] - ts[0]) / 86400.0, 1e-6)
    return out


def build_data(raw: Path, out: Path) -> None:
    """kit_checkups.csv (all check-up capacity rows, 228 cells) and kit_cells.csv (one row per cycling / profile cell: descriptor, fit)."""
    files = sorted((raw / "eoc").glob("cell_eocv2_P*.csv"))
    checkups, cells = [], []
    for path in files:
        name = path.stem.removeprefix("cell_eocv2_")
        parameter = int(name[1:4])
        if parameter == 0:                                                 # P000: channels without a test condition
            continue
        frame = read_cell(path)
        age_type = int(frame["age_type"].mode().iloc[0])
        cu = checkups_of(frame).assign(cell=name, parameter=parameter, age_type=age_type)
        checkups.append(cu)
        if age_type not in AGE_TYPES:
            continue
        dis = cu[cu["charged"] == 0].sort_values("efc").drop_duplicates("checkup", keep="last")
        cells.append({"cell": name, "parameter": parameter, "age_type": AGE_TYPES[age_type], "age_temp": int(frame["age_temp"].mode().iloc[0]),
                      "age_profile": int(frame["age_profile"].mode().iloc[0]), "n_checkups": len(dis), "efc_end": float(frame["efc"].iloc[-1]),
                      "soh_first": float(dis["soh"].iloc[0]) if len(dis) else np.nan, "soh_last": float(dis["soh"].iloc[-1]) if len(dis) else np.nan,
                      **descriptor_of(frame)})
    all_cu = pd.concat(checkups, ignore_index=True)
    all_cu[["cell", "parameter", "age_type", "checkup", "charged", "efc", "soh", "timestamp_s"]].to_csv(out / "kit_checkups.csv", index=False)
    table = pd.DataFrame(cells)
    fits = entries_from_checkups(all_cu[all_cu["cell"].isin(table["cell"])])
    table["log_b"] = table["cell"].map(lambda c: fits[c]["theta"][0] if c in fits else np.nan)
    table["c"] = table["cell"].map(lambda c: fits[c]["theta"][1] if c in fits else np.nan)
    table["noise"] = table["cell"].map(lambda c: fits[c]["noise"] if c in fits else np.nan)
    table["rate"] = table["cell"].map(lambda c: fits[c]["rate"] if c in fits else np.nan)
    table.to_csv(out / "kit_cells.csv", index=False)
    print(f"{all_cu['cell'].nunique()} cells, {len(all_cu)} check-up rows -> kit_checkups.csv; {len(table)} cycling/profile cells, "
          f"{len(fits)} with >= {fitting.MIN_CHECKUPS_PRIOR} check-ups -> kit_cells.csv")


def entries_from_checkups(cu: pd.DataFrame) -> dict[str, dict]:
    """(log b, c), rate and noise of every KIT cell with the SAME code as the Daher training cells (fitting.prior_entries), on a table that
    carries only the check-up columns: one row per discharge check-up, EFC_last_cu / soh_last_cu = that check-up."""
    frames = {}
    for name, group in cu[cu["charged"] == 0].groupby("cell"):
        group = group.sort_values("efc").drop_duplicates("checkup", keep="last")
        frame = pd.DataFrame(np.nan, index=range(len(group)), columns=FEATURES)
        frame["EFC_last_cu"] = frame["EFC"] = group["efc"].to_numpy(float)
        frame["soh_last_cu"] = group["soh"].to_numpy(float)
        frame["age_days"] = 1.0
        frame[["hot_hours_cumulative", "high_soc_hours_cumulative"]] = 0.0
        frames[name] = frame
    return fitting.prior_entries(frames)


def kit_rows(data: Path) -> pd.DataFrame:
    table = pd.read_csv(data / "kit_cells.csv")
    return table[np.isfinite(table["log_b"])].reset_index(drop=True)


# ---------------------------------------------------------------- prior table with KIT rows
def augment(weights: dict, kit: pd.DataFrame, config: str) -> tuple[dict, int]:
    """power_law weights of a fold with the KIT rows appended to its prior table (hyperparameters, center and scale unchanged)."""
    spec = CONFIGS[config]
    prior = weights["prior"]
    daher = np.asarray(prior["descriptor"], float)
    x = kit[STRESS_NAMES].to_numpy(float)
    x = np.where(np.isfinite(x), x, np.asarray(prior["center"], float))      # a missing descriptor = the Daher training center (neutral)
    keep = np.ones(len(x), bool)
    if spec["in_range"]:
        keep = ((x >= daher.min(axis=0)) & (x <= daher.max(axis=0))).all(axis=1)
    x, rows = x[keep], kit[keep]
    out = copy.deepcopy(weights)
    p = out["prior"]
    n_daher = len(p["descriptor"])
    p["descriptor"] = [*p["descriptor"], *x.tolist()]
    p["theta"] = [*p["theta"], *rows[["log_b", "c"]].to_numpy(float).tolist()]
    p["rate"] = [*p["rate"], *rows["rate"].to_numpy(float).tolist()]
    p["noise"] = [*p["noise"], *rows["noise"].to_numpy(float).tolist()]
    p["row_weight"] = [1.0] * n_daher + [spec["weight"]] * len(rows)
    return out, int(keep.sum())


# ---------------------------------------------------------------- evaluation
def fold_list(train: pd.DataFrame, stage: str) -> list[dict]:
    folds = cv.all_folds(train)
    if stage == "study":
        return [f for f in folds if f["name"].startswith(STUDY_PREFIXES)]
    return [f for f in folds if f["name"] in ("v1", "v2")]


def run_fold(task: dict) -> list[dict]:
    out, fold, kit_dir = Path(task["out"]), task["fold"], Path(task["kit_data"])
    cv.validate_partition(fold)
    done = out / "results" / f"{fold['name']}.json"
    if done.exists():
        return json.loads(done.read_text(encoding="utf-8"))
    cells = cv.load_cells(task["data"])
    weights_path = out / "weights" / f"base__{fold['name']}.json"
    if weights_path.exists():
        base = json.loads(weights_path.read_text(encoding="utf-8"))
    else:
        base = fitting.tune_power_law({n: cells[n] for n in fold["train"]}, fitting.prior_entries({n: cells[n] for n in fold["train"]}), log=lambda *_: None)
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        weights_path.write_text(json.dumps(base, default=float), encoding="utf-8")
    kit = kit_rows(kit_dir)
    variants = {"base": (base, 0)}
    for config in CONFIGS:
        variants[config] = augment(base, kit, config)
    data_dir = Path(task["data_dir"])
    valid = {n: cells[n] for n in fold["valid"]}
    results = []
    for name, (weights, n_kit) in variants.items():
        (out / "weights" / f"{name}__{fold['name']}.json").write_text(json.dumps(weights, default=float), encoding="utf-8")
        with tempfile.TemporaryDirectory(prefix="kit_") as tmp:
            folder = package.assemble_folder("power_law", Path(tmp) / "submission", weights)
            official = score.run_official(Path(task["evaluator"]), data_dir, folder / "submission.py", Path(tmp) / "report.json")
            module, model = records.load_submission(folder / "submission.py")
            recs, _ = records.replay_records(module, model, valid)
        records.check_against_official(recs, {"mae_macro": official["mae_macro_cell_pts"], "pairs": official["n_pairs"]}, f"{name}/{fold['name']}")
        err = recs["soh_pred"] - recs["soh_true"]
        long = recs["horizon"] > 1500
        per_cell = recs.assign(err=err).groupby("cell_id").agg(domain=("domain", "first"), mae=("abs_error", "mean"))
        results.append({"config": name, "fold": fold["name"], "kind": fold["kind"], "n_kit": n_kit, "mae": official["mae_macro_cell_pts"],
                        "by_domain": {cv.short(k): v for k, v in official["mae_by_domain_pts"].items()}, "pairs": official["n_pairs"],
                        "predict_s": official["inference_seconds"], "over5_pct": float((err > 5).mean() * 100),
                        "long_mae": float(recs.loc[long, "abs_error"].mean()) if long.any() else float("nan"), "long_pairs": int(long.sum()),
                        "long_signed": float(err[long].mean()) if long.any() else float("nan"),
                        "per_cell": per_cell.reset_index().to_dict("records")})
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(json.dumps(results), encoding="utf-8")
    return results


def run(args: argparse.Namespace) -> None:
    train = pd.read_parquet(args.data)
    folds = fold_list(train, args.stage)
    if args.stage == "final" and not (args.out / "STUDY_DONE").exists():
        raise SystemExit("final stage before the study is reported: run `report` first")
    tasks = []
    for fold in folds:
        data_dir = cv.write_fold_data(train, fold, args.kit / "schema.json", args.out)
        tasks.append({"fold": fold, "data": str(args.data), "data_dir": str(data_dir), "out": str(args.out), "kit_data": str(args.kit_data),
                      "evaluator": str(args.kit / "evaluate_future_soh.py")})
    started = time.perf_counter()
    print(f"{len(tasks)} folds x {1 + len(CONFIGS)} configs on {args.workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_fold, task) for task in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            res = future.result()
            print(f"  [{i}/{len(tasks)} {time.perf_counter() - started:5.0f} s] {res[0]['fold']:10s} "
                  + "  ".join(f"{r['config']} {r['mae']:.4f}" for r in res), flush=True)


def load(out: Path) -> pd.DataFrame:
    rows = []
    for path in sorted((out / "results").glob("*.json")):
        for r in json.loads(path.read_text(encoding="utf-8")):
            rows.append({k: v for k, v in r.items() if k != "per_cell"})
    return pd.DataFrame(rows)


def report(args: argparse.Namespace) -> None:
    frame = load(args.out)
    lines = []
    for config, g in frame.groupby("config", sort=False):
        cvs, lodo = g[g.kind == "cv"], g[g.kind == "lodo"].set_index("fold")
        row = {"config": config, "n_kit_cv": cvs.n_kit.mean(), "cv_mean": cvs.mae.mean(), "cv_folds": len(cvs),
               **{f"lodo_{f.removeprefix('lodo_')}": lodo.loc[f, "mae"] for f in lodo.index}, "lodo_mean": lodo.mae.mean(),
               "over5_cv": np.average(cvs.over5_pct, weights=cvs.pairs), "over5_lodo": np.average(lodo.over5_pct, weights=lodo.pairs),
               "long_mae_cv": np.average(cvs.long_mae, weights=cvs.long_pairs), "long_mae_lodo": np.average(lodo.long_mae.fillna(0), weights=lodo.long_pairs),
               "predict_s_cv": cvs.predict_s.sum()}
        for split in ("v1", "v2"):
            s = g[g.fold == split]
            row[split] = float(s.mae.iloc[0]) if len(s) else np.nan
            row[f"{split}_predict_s"] = float(s.predict_s.iloc[0]) if len(s) else np.nan
        lines.append(row)
    table = pd.DataFrame(lines)
    table.to_csv(args.out / "summary.csv", index=False)
    print(table.round(4).T.to_string())
    (args.out / "STUDY_DONE").write_text("study reported\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("data")
    d.add_argument("--raw", type=Path, default=Path("public_data/kit_luh_blank_nmc_2024/raw"))
    d.add_argument("--out", type=Path, default=Path("public_data/kit_luh_blank_nmc_2024"))
    r = sub.add_parser("run")
    r.add_argument("--data", type=Path, default=Path("data/raw/daher/train.parquet"))
    r.add_argument("--kit", type=Path, default=Path("data/raw/daher/kit"))
    r.add_argument("--kit-data", type=Path, default=Path("public_data/kit_luh_blank_nmc_2024"))
    r.add_argument("--out", type=Path, default=Path("results/kit_prior"))
    r.add_argument("--stage", choices=["study", "final"], required=True)
    r.add_argument("--workers", type=int, default=6)
    p = sub.add_parser("report")
    p.add_argument("--out", type=Path, default=Path("results/kit_prior"))
    args = parser.parse_args()
    if args.command == "data":
        build_data(args.raw, args.out)
    elif args.command == "run":
        run(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
