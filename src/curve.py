"""Data-efficiency curve: how much training data do we really need?

    python -m src.curve --config configs/<data>.json --experiment configs/experiments/ridge.yaml configs/experiments/lgbm.yaml
        --fractions 0.1,0.25,0.5,0.75,1.0 --repeats 5

For every split of the data config (the same held-out cells as `src.run cv`), each fraction keeps that share of the
TRAINING cells only (stratified by the config's optional `condition_column`; held-out cells are never touched), fits,
and scores the held-out cells with the cv metrics. Each repeat draws another subset (seed). One row per
(experiment, target, fraction, seed) is appended to results/log.csv (mode "curve"), with the energy per fit measured
by the configured tracker. Writes results/curves/curve_<run_id>.png, .csv (mean ± std) and .txt (finding).
"""
import argparse
import json
import random
import time
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # files only
import matplotlib.pyplot as plt  # noqa: E402

from src.energy import make_tracker  # noqa: E402
from src.load import load  # noqa: E402
from src.metrics import macro_average, per_cell_scores  # noqa: E402
from src.run import (append_log, benchmark, experiment_features, experiment_fields, fit_and_predict, fit_model,  # noqa: E402
                     git_author, git_hash, labelled_cells, load_experiments, prepare_dataset, read_config,
                     working_tree_dirty)
from src.splits import make_splits  # noqa: E402

TOLERANCE = 0.10        # "close enough": mean MAE within 10% of the full-data MAE
ENERGY_BUDGET_S = 2.0   # wall time of work per energy measurement (tiny models are below tracker resolution)
COLORS = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#000000"]  # Okabe-Ito


def parse_fractions(text: str) -> list[float]:
    fractions = sorted({float(f) for f in text.split(",") if f.strip()} | {1.0})  # full data is the reference
    if not all(0 < f <= 1 for f in fractions):
        raise SystemExit(f"--fractions must be in (0, 1], got {fractions}")
    return fractions


def cell_conditions(config: dict, cells: list[str]) -> dict[str, str] | None:
    """Operating condition per cell from the data config's optional condition_column (most frequent value)."""
    column = config.get("condition_column")
    if not column:
        return None
    measurements, _ = load(config)
    if column not in measurements:
        raise SystemExit(f"condition_column {column!r} is not a measurement column: {list(measurements.columns)}")
    modes = measurements.groupby("cell_id")[column].agg(lambda s: s.mode().iloc[0] if s.notna().any() else "unknown")
    return {c: str(modes.get(c, "unknown")) for c in cells}


def subsample_cells(train_cells: list[str], fraction: float, seed: int,
                    conditions: dict[str, str] | None = None) -> list[str]:
    """Keep round(fraction x n) training cells (at least 1). With conditions, every condition keeps its share
    (largest remainder) and at least one cell when the budget allows."""
    pool = sorted(train_cells)
    n = int(np.clip(np.floor(fraction * len(pool) + 0.5), 1, len(pool)))
    rng = random.Random(seed)
    if not conditions:
        return sorted(rng.sample(pool, n))
    groups: dict[str, list[str]] = {}
    for cell in pool:
        groups.setdefault(conditions.get(cell, "unknown"), []).append(cell)
    shares = {g: n * len(cells) / len(pool) for g, cells in groups.items()}
    take = {g: int(np.floor(s)) for g, s in shares.items()}
    if n >= len(groups):  # every condition stays represented
        take = {g: max(t, 1) for g, t in take.items()}
    for g in sorted(groups, key=lambda g: shares[g] - np.floor(shares[g]), reverse=True):
        if sum(take.values()) >= n:
            break
        take[g] += 1
    while sum(take.values()) > n:  # the "at least one" rule may overshoot: trim the largest groups
        g = max(take, key=lambda g: (take[g], len(groups[g])))
        take[g] -= 1
    return sorted(c for g, cells in groups.items() for c in rng.sample(cells, min(take[g], len(cells))))


def adaptive_repeats(experiment: dict, target: str, train: pd.DataFrame, features: list[str], cap: int) -> int:
    """Calls per energy measurement so that each measurement covers about ENERGY_BUDGET_S of work."""
    start = time.perf_counter()
    fit_model(experiment, target, train, features)
    return int(np.clip(np.ceil(ENERGY_BUDGET_S / max(time.perf_counter() - start, 1e-4)), 5, cap))


def run_curve(dataset, columns, config, experiments, fractions, repeats, conditions, tracker, energy_cap,
              base_row: dict) -> list[dict]:
    splits = make_splits(labelled_cells(dataset), config.get("split", {"kind": "loco"}))
    rows = []
    for experiment in experiments:
        features = experiment_features(experiment, columns)
        for target in experiment["targets"]:
            for fraction in fractions:
                seeds = [0] if fraction == 1.0 else list(range(repeats))  # the full set is the same for every seed
                cost = None
                for seed in seeds:
                    predictions, used, n_cells = [], [], []
                    for fold, (train_cells, test_cells) in enumerate(splits):
                        subset = subsample_cells(train_cells, fraction, seed * 1000 + fold, conditions)
                        assert not set(subset) & set(test_cells)  # held-out cells are never trained on
                        fit = fit_and_predict(dataset, features, target, experiment, subset, test_cells)
                        if fit is None:
                            continue
                        predictions.append(fit["predictions"])
                        used.append(len(subset) / len(train_cells))
                        n_cells.append(len(subset))
                        if cost is None:  # energy: one measurement per (experiment, target, fraction)
                            train = dataset[dataset["cell_id"].isin(subset) & dataset[target].notna()]
                            experiment_e = {**experiment, "energy_repeats": adaptive_repeats(
                                experiment, target, train, features, energy_cap)}
                            cost = benchmark(dataset, features, target, experiment_e, subset, test_cells, tracker, energy_cap)
                    if not predictions:
                        continue
                    cell_scores = per_cell_scores(pd.concat(predictions, ignore_index=True))
                    rows.append({**base_row, "mode": "curve", "target": target, **experiment_fields(experiment),
                                 "k": float(np.mean(n_cells)), "fraction": fraction,
                                 "fraction_used": float(np.mean(used)), "seed": seed,
                                 **macro_average(cell_scores), "per_cell": cell_scores.round(5).to_json(orient="index"),
                                 "n_fits": len(predictions), **(cost or {})})
    return rows


def summarise(rows: list[dict]) -> pd.DataFrame:
    table = pd.DataFrame(rows)
    summary = (table.groupby(["experiment", "target", "fraction"], sort=True)
               .agg(fraction_used=("fraction_used", "mean"), train_cells=("k", "mean"), mae_mean=("mae", "mean"),
                    mae_std=("mae", "std"), rmse_mean=("rmse", "mean"), seeds=("seed", "nunique"),
                    train_kWh=("train_kWh", "mean"), train_wall_s=("train_wall_s", "mean"))
               .reset_index())
    summary["mae_std"] = summary["mae_std"].fillna(0.0)
    full = summary[summary["fraction"] == 1.0].set_index(["experiment", "target"])["mae_mean"]
    summary["vs_full"] = summary.apply(lambda r: r["mae_mean"] / full.get((r["experiment"], r["target"]), np.nan) - 1, axis=1)
    return summary


def smallest_enough(summary: pd.DataFrame) -> pd.DataFrame:
    """Per experiment and target: the smallest fraction whose mean MAE is within TOLERANCE of the full-data MAE."""
    ok = summary[summary["vs_full"] <= TOLERANCE]
    first = ok.sort_values("fraction").groupby(["experiment", "target"], sort=False).first().reset_index()
    return first[["experiment", "target", "fraction", "fraction_used", "train_cells", "mae_mean", "vs_full"]]


def plot(summary: pd.DataFrame, enough: pd.DataFrame, path: Path) -> str:
    targets = list(dict.fromkeys(summary["target"]))
    experiments = list(dict.fromkeys(summary["experiment"]))
    fig, axes = plt.subplots(1, len(targets), figsize=(5.8 * len(targets), 4.4), squeeze=False)
    headline = []
    for ax, target in zip(axes[0], targets):
        reach = []
        for i, name in enumerate(experiments):
            color = COLORS[i % len(COLORS)]
            s = summary[(summary["experiment"] == name) & (summary["target"] == target)].sort_values("fraction_used")
            if s.empty:
                continue
            x = 100 * s["fraction_used"]
            ax.plot(x, s["mae_mean"], marker="o", color=color, lw=1.8, label=f"{name} (mean of seeds)")
            ax.fill_between(x, s["mae_mean"] - s["mae_std"], s["mae_mean"] + s["mae_std"], color=color, alpha=0.18,
                            label=f"{name} +/- 1 std across seeds")
            full = s.loc[s["fraction"] == 1.0, "mae_mean"].iloc[0]
            ax.axhline(full, color=color, lw=1, linestyle="--", label=f"{name} full-data MAE")
            hit = enough[(enough["experiment"] == name) & (enough["target"] == target)]
            if len(hit):
                h = hit.iloc[0]
                ax.plot(100 * h["fraction_used"], h["mae_mean"], marker="*", markersize=14, color=color,
                        markeredgecolor="black", label=f"{name}: smallest within {TOLERANCE:.0%}")
                reach.append(f"{name} {h['fraction_used']:.0%}")
        headline.append(f"{target}: " + ", ".join(reach))
        ax.set_xlabel("training cells used (% of each fold's training cells)")
        unit = "SoH fraction" if target == "SoH" else "cycles"
        ax.set_ylabel(f"{target} MAE ({unit})\nmacro over held-out cells")
        ax.set_xlim(0, 105)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0][0].get_legend_handles_labels()  # one legend below the panels: never over the bands
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7, frameon=False)
    title = (f"Training cells needed to stay within {TOLERANCE:.0%} of the full-data MAE (star): "
             + "; ".join(headline)) if headline else "Data-efficiency curve"
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return title


def findings_text(summary: pd.DataFrame, enough: pd.DataFrame, config: dict, repeats: int, n_splits: int) -> str:
    lines = [f"Data-efficiency curve, dataset {config['dataset']}, split {json.dumps(config.get('split', {'kind': 'loco'}))} "
             f"({n_splits} folds), {repeats} seeds per fraction, stratified by "
             f"{config.get('condition_column') or 'nothing (no condition_column in the data config)'}.",
             f"Finding: smallest fraction of training cells whose mean MAE is within {TOLERANCE:.0%} of the full-data MAE.", ""]
    for (name, target), s in summary.groupby(["experiment", "target"], sort=False):
        hit = enough[(enough["experiment"] == name) & (enough["target"] == target)]
        full = s.loc[s["fraction"] == 1.0, "mae_mean"].iloc[0]
        if len(hit):
            h = hit.iloc[0]
            lines.append(f"- {name} / {target}: {h['fraction_used']:.0%} of training cells ({h['train_cells']:.1f} cells per "
                         f"fold) gives MAE {h['mae_mean']:.4g} vs {full:.4g} with all of them ({h['vs_full']:+.1%}).")
        else:
            lines.append(f"- {name} / {target}: no smaller fraction is within {TOLERANCE:.0%} of the full-data MAE {full:.4g}.")
    lines += ["", "experiment target fraction used cells  MAE mean +/- std  vs full"]
    for _, r in summary.iterrows():
        lines.append(f"{r['experiment']:>12s} {r['target']:>3s}  {r['fraction']:.2f}  {r['fraction_used']:.2f}  "
                     f"{r['train_cells']:5.1f}  {r['mae_mean']:.4g} +/- {r['mae_std']:.2g}  {r['vs_full']:+.1%}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path, help="data config (.json or .yaml)")
    parser.add_argument("--experiment", required=True, nargs="+", help="experiment YAML file(s), folder(s) or glob(s)")
    parser.add_argument("--fractions", default="0.1,0.25,0.5,0.75,1.0", help="shares of the training cells (1.0 always added)")
    parser.add_argument("--repeats", type=int, default=5, help="seeds per fraction (different training subsets)")
    parser.add_argument("--tracker", help="tracker kind, overrides config (codecarbon | none | module:Class)")
    parser.add_argument("--energy-repeats", type=int, help="max fits per energy measurement (default: config energy.repeats)")
    parser.add_argument("--allow-dirty", action="store_true", help="log even with uncommitted changes")
    args = parser.parse_args()
    if working_tree_dirty() and not args.allow_dirty:
        parser.exit(2, "refusing to run: working tree is dirty, so results could not be tied to a commit.\n"
                       "Commit your changes, or pass --allow-dirty for a scratch run.\n")

    config = read_config(args.config)
    experiments = load_experiments(args.experiment)
    fractions = parse_fractions(args.fractions)
    feature_sets = list(dict.fromkeys(name for e in experiments for name in e["feature_sets"]))
    tracker_config = {**config.get("tracker", {}), **({"kind": args.tracker} if args.tracker else {})}
    energy_cap = args.energy_repeats or config.get("energy", {}).get("repeats", 200)
    results_dir = Path(config.get("results_dir", "results"))
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")

    tracker = make_tracker(tracker_config)
    tracker.start()
    try:
        started = time.perf_counter()
        dataset, columns, prep_info = prepare_dataset(config, feature_sets)  # same feature code path as cv
        conditions = cell_conditions(config, labelled_cells(dataset))
        base_row = {"date": datetime.now().isoformat(timespec="seconds"), "run_id": run_id, "git_hash": git_hash(),
                    "author": git_author(), "dataset": config["dataset"],
                    "split": json.dumps(config.get("split", {"kind": "loco"})),
                    "tracker": getattr(tracker, "name", tracker_config.get("kind")), **prep_info,
                    "data_config": args.config.as_posix()}
        rows = run_curve(dataset, columns, config, experiments, fractions, args.repeats, conditions, tracker,
                         energy_cap, base_row)
        wall = time.perf_counter() - started
    finally:
        tracker.stop()
    if not rows:
        raise SystemExit("no curve row: no labelled training rows for these experiments")
    append_log([{**r, "run_total_wall_s": wall} for r in rows], results_dir / "log.csv")

    summary = summarise(rows)
    enough = smallest_enough(summary)
    out = results_dir / "curves"
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / f"curve_{run_id}.csv", index=False)
    title = plot(summary, enough, out / f"curve_{run_id}.png")
    n_splits = len(make_splits(labelled_cells(dataset), config.get("split", {"kind": "loco"})))
    text = findings_text(summary, enough, config, args.repeats, n_splits)
    (out / f"curve_{run_id}.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"{title}\nrun {run_id}: {len(rows)} rows appended to {results_dir / 'log.csv'}; "
          f"figure, table and finding in {out} ({wall:.0f} s)")


if __name__ == "__main__":
    main()
