"""Standalone cascade: a light model with calibrated intervals, a richer model only when needed.

    python -m src.cascade --config configs/<data>.json                     # evaluation (outer split of the config)
    python -m src.cascade --config configs/<data>.json --test-cells C1,C2  # frozen cascade + complete submission

Level 1 = light experiment (default configs/experiments/ridge.yaml). Its 90% intervals are split-conformal, calibrated
on held-out CELLS: absolute residuals of leave-one-cell-out models fitted on the training cells, never on rows of the
scored cell. Residuals are binned by predicted value (Mondrian conformal) so the width can grow with the prediction.
--calibration cells (default): one score per calibration cell and bin (the cell's largest residual, or another
quantile with --cell-quantile), conformal quantile over cells (max over cells when too few cells for a guarantee);
--calibration rows: one score per calibration row.
Level 2 = richer experiment (default configs/experiments/lgbm.yaml on every registered feature set), same calibration,
used only when the level-1 interval is wider than a threshold. Out-of-domain inputs (outside the training range) stay
on level 1, which extrapolates linearly (trees cannot), and are flagged "inspection recommended", as are level-2 rows
still wider than the threshold; the prediction is returned anyway, so the submission is always complete. The
threshold is chosen on the inner leave-one-cell-out predictions of the training cells only. Uses only the features
the pipeline already computes: no extra measurement.
Writes results/cascade/<run_id>/: risk_coverage.png, summary.csv, rows_<target>.csv, findings.txt.
"""
import argparse
import json
import textwrap
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # files only
import matplotlib.pyplot as plt  # noqa: E402

from src.curve import adaptive_repeats  # noqa: E402
from src.energy import make_tracker  # noqa: E402
from src.features import FEATURE_SETS  # noqa: E402
from src.plugins import load_plugins  # noqa: E402
from src.run import (benchmark, experiment_features, fit_and_predict, fit_model, labelled_cells, load_experiments,  # noqa: E402
                     parse_cells, predict, prepare_dataset, read_config)
from src.splits import make_splits  # noqa: E402
from src.submission import write_submission  # noqa: E402

ALPHA = 0.10      # 90% target coverage
N_BINS = 3        # Mondrian bins on the predicted value
MIN_BIN = 30      # fewer calibration rows per bin: one global quantile instead
OOD_STD = 0.5     # out of domain: a feature more than 0.5 training std outside the training [min, max]
NEAR_TIE = 0.01   # thresholds within 1% of the best inner error are ties: keep the one with most level-1 rows
ENERGY_NOISE = 0.25  # run-to-run spread of the energy estimate: smaller differences are reported as comparable
CELL_QUANTILE = 1.0  # cell calibration: a calibration cell's score is this quantile of its residuals in the bin (1 = max)


# ---------------------------------------------------------------- conformal calibration
def conformal_quantile(scores: np.ndarray, alpha: float = ALPHA) -> float:
    """Split-conformal quantile: the ceil((n + 1)(1 - alpha))-th smallest score (inf if n is too small)."""
    scores = np.sort(np.asarray(scores, dtype=float))
    k = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    return float(scores[k - 1]) if 0 < k <= len(scores) else np.inf


@dataclass
class Calibration:
    edges: np.ndarray       # inner bin edges on the predicted value
    quantiles: np.ndarray   # one conformal quantile per bin
    guaranteed: bool = True  # False when a bin had too few cells and the max over cells was used

    @classmethod
    def fit(cls, predictions: np.ndarray, residuals: np.ndarray, cells: np.ndarray | None = None,
            cell_quantile: float = CELL_QUANTILE) -> "Calibration":
        """Rows mode (cells=None): conformal quantile of the row residuals per bin. Cells mode: one score per
        calibration cell per bin (its cell_quantile residual), then the conformal quantile over cells."""
        edges = (np.unique(np.quantile(predictions, np.linspace(0, 1, N_BINS + 1)[1:-1]))
                 if len(predictions) >= N_BINS * MIN_BIN else np.array([]))
        bins = np.searchsorted(edges, predictions, side="right")
        quantiles, guaranteed = [], True
        for b in range(len(edges) + 1):
            in_bin = bins == b
            if cells is None:
                quantiles.append(conformal_quantile(residuals[in_bin]))
                continue
            scores = pd.Series(residuals[in_bin]).groupby(np.asarray(cells)[in_bin]).quantile(cell_quantile).to_numpy()
            q = conformal_quantile(scores)
            if np.isinf(q) and len(scores):  # too few cells for the conformal rank: most conservative finite choice
                q, guaranteed = float(scores.max()), False
            quantiles.append(q)
        return cls(edges, np.array(quantiles), guaranteed)

    def half_width(self, predictions: np.ndarray) -> np.ndarray:
        return self.quantiles[np.searchsorted(self.edges, predictions, side="right")]


def feature_ranges(X: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"lo": X.min(), "hi": X.max(), "std": X.std().replace(0, np.nan)})


def ood_distance(X: pd.DataFrame, ranges: pd.DataFrame) -> np.ndarray:
    """Largest distance outside the training range, in training standard deviations (0 inside the range)."""
    r = ranges.reindex(X.columns)
    below = (r["lo"].to_numpy() - X.to_numpy(float)) / r["std"].to_numpy()
    above = (X.to_numpy(float) - r["hi"].to_numpy()) / r["std"].to_numpy()
    return np.nan_to_num(np.maximum(np.maximum(below, above), 0.0), nan=0.0).max(axis=1)


# ---------------------------------------------------------------- one level, the cascade
def fit_level(dataset, features, target, experiment, train_cells, inner_split: dict, by_cell: bool = False,
              cell_quantile: float = CELL_QUANTILE) -> dict:
    """Model on all training cells + conformal calibration from leave-one-cell-out models on the same cells."""
    cells = [c for c in train_cells if dataset.loc[dataset["cell_id"] == c, target].notna().any()]
    parts = []
    for inner_train, inner_test in make_splits(cells, inner_split):
        fit = fit_and_predict(dataset, features, target, experiment, inner_train, inner_test)
        if fit is None:
            continue
        inner_rows = dataset[dataset["cell_id"].isin(inner_train) & dataset[target].notna()]
        parts.append(fit["predictions"].assign(ood=ood_distance(fit["test"][features], feature_ranges(inner_rows[features]))))
    inner = pd.concat(parts, ignore_index=True)
    train = dataset[dataset["cell_id"].isin(cells) & dataset[target].notna()]
    return {"model": fit_model(experiment, target, train, features), "features": features, "experiment": experiment["name"],
            "calibration": Calibration.fit(inner["y_pred"].to_numpy(), (inner["y_true"] - inner["y_pred"]).abs().to_numpy(),
                                           inner["cell_id"].to_numpy() if by_cell else None, cell_quantile),
            "ranges": feature_ranges(train[features]), "inner": inner, "n_inner_fits": len(parts)}


def choose_threshold(level1: dict, level2: dict) -> float:
    """Width threshold minimizing the cascade's inner macro MAE (training cells only); near-ties keep more level 1."""
    a = level1["inner"].assign(hw=level1["calibration"].half_width(level1["inner"]["y_pred"].to_numpy()))
    b = level2["inner"][["cell_id", "cycle", "y_pred"]].rename(columns={"y_pred": "y_pred2"})
    rows = a.merge(b, on=["cell_id", "cycle"], how="inner")
    err1, err2 = (rows["y_true"] - rows["y_pred"]).abs(), (rows["y_true"] - rows["y_pred2"]).abs()
    scores = {}
    for tau in sorted(set(rows["hw"])) + [np.inf]:
        to_level2 = (rows["hw"] > tau) & (rows["ood"] <= OOD_STD)  # out-of-domain rows always stay on level 1
        error = pd.Series(np.where(to_level2, err2, err1)).groupby(rows["cell_id"]).mean().mean()  # macro over cells
        scores[tau] = (error, 1 - to_level2.mean())
    best = min(e for e, _ in scores.values())
    return max((tau for tau, (e, _) in scores.items() if e <= best * (1 + NEAR_TIE)), key=lambda t: scores[t][1])


def fit_cascade(dataset, target, exp1, feats1, exp2, feats2, train_cells, inner_split, by_cell: bool = False,
                cell_quantile: float = CELL_QUANTILE) -> dict:
    level1 = fit_level(dataset, feats1, target, exp1, train_cells, inner_split, by_cell, cell_quantile)
    level2 = fit_level(dataset, feats2, target, exp2, train_cells, inner_split, by_cell, cell_quantile)
    return {"target": target, "level1": level1, "level2": level2, "tau": choose_threshold(level1, level2),
            "alpha": ALPHA, "ood_std": OOD_STD, "train_cells": list(train_cells),
            "calibration_mode": "cells" if by_cell else "rows"}


def apply_cascade(cascade: dict, rows: pd.DataFrame, all_levels: bool = False) -> pd.DataFrame:
    """Level 1 on every row; level 2 on routed rows (or on all rows with all_levels, for evaluation curves)."""
    l1, l2, target, tau = cascade["level1"], cascade["level2"], cascade["target"], cascade["tau"]
    out = rows[["cell_id", "cycle"]].copy()
    out["pred1"] = predict(l1["model"], rows[l1["features"]], target)
    out["hw1"] = l1["calibration"].half_width(out["pred1"].to_numpy())
    out["ood_distance"] = ood_distance(rows[l1["features"]], l1["ranges"])
    ood = out["ood_distance"] > OOD_STD  # out of domain: stays on level 1 (linear extrapolation), flagged below
    out["route"] = np.where((out["hw1"] > tau) & ~ood, "L2", "L1")
    need = out["route"].eq("L2") | all_levels
    out["pred2"], out["hw2"] = np.nan, np.nan
    if need.any():
        out.loc[need, "pred2"] = predict(l2["model"], rows.loc[need, l2["features"]], target)
        out.loc[need, "hw2"] = l2["calibration"].half_width(out.loc[need, "pred2"].to_numpy())
    level2 = out["route"].eq("L2")
    out["pred"] = np.where(level2, out["pred2"], out["pred1"])
    half = np.where(level2, out["hw2"], out["hw1"])
    out["lower"], out["upper"] = out["pred"] - half, out["pred"] + half
    if target == "RUL":
        out["lower"] = out["lower"].clip(lower=0)
    out["inspection"] = ood | (level2 & (out["hw2"] > tau))
    return out


# ---------------------------------------------------------------- evaluation and outputs
def risk_coverage(rows: pd.DataFrame) -> pd.DataFrame:
    """Accept rows on level 1 in routing order: out-of-domain rows always (they never go to level 2), then in-domain
    rows from the narrowest interval. Error vs share accepted, starting at the out-of-domain share."""
    ood = rows["ood_distance"] > OOD_STD
    order = rows.assign(o=~ood).sort_values(["o", "hw1", "ood_distance"]).reset_index(drop=True)
    err1, err2 = (order["y_true"] - order["pred1"]).abs(), (order["y_true"] - order["pred2"]).abs()
    n, points = len(order), []
    for k in sorted(set(range(int(ood.sum()), n + 1, max(1, n // 100))) | {n}):
        points.append({"coverage": k / n, "selective_mae": err1[:k].mean() if k else np.nan,
                       "cascade_mae": (err1[:k].sum() + err2[k:].sum()) / n})
    return pd.DataFrame(points)


def summarise(rows: pd.DataFrame, costs: dict, n_inner: float) -> dict:
    def macro(column: str) -> float:
        return float((rows["y_true"] - rows[column]).abs().groupby(rows["cell_id"]).mean().mean())

    level1, level2 = rows["route"].eq("L1"), rows["route"].eq("L2")
    final_in = (rows["y_true"] >= rows["lower"]) & (rows["y_true"] <= rows["upper"])
    e1, e2 = costs["L1"]["infer_kWh_per_sample"], costs["L2"]["infer_kWh_per_sample"]
    return {
        "mae_level1_only": macro("pred1"), "mae_level2_only": macro("pred2"), "mae_cascade": macro("pred"),
        "share_level1": float(level1.mean()), "share_level2": float(level2.mean()),
        "share_inspection": float(rows["inspection"].mean()), "share_ood": float((rows["ood_distance"] > OOD_STD).mean()),
        "coverage_final": float(final_in.mean()),
        "coverage_level1": float(((rows["y_true"] - rows["pred1"]).abs() <= rows["hw1"]).mean()),
        "coverage_level2": float(((rows["y_true"] - rows["pred2"]).abs() <= rows["hw2"]).mean()),
        "coverage_target": 1 - ALPHA,
        # does a wider level-1 interval mean a larger level-1 error? (> 0: routing by width makes sense). Within each
        # fold is what routing uses (one threshold per fold); pooled mixes in fold-level offsets, kept for reference.
        "width_error_rank_corr": float(np.nanmean([
            g["hw1"].corr((g["y_true"] - g["pred1"]).abs(), method="spearman")
            for _, g in rows.groupby("fold") if g["hw1"].nunique() > 1])),
        "width_error_rank_corr_pooled": float(rows["hw1"].corr((rows["y_true"] - rows["pred1"]).abs(), method="spearman")),
        "infer_kWh_per_sample_L1_path": e1, "infer_kWh_per_sample_L2_path": e1 + e2,
        "infer_kWh_per_sample_cascade": float(level1.mean() * e1 + level2.mean() * (e1 + e2)),
        "infer_kWh_per_sample_level2_alone": e2,
        "train_kWh_per_cascade_fit": (1 + n_inner) * (costs["L1"]["train_kWh"] + costs["L2"]["train_kWh"]),
    }


def plot(curves: dict, summaries: dict, path: Path) -> str:
    targets = list(curves)
    fig, axes = plt.subplots(1, len(targets), figsize=(5.8 * len(targets), 4.4), squeeze=False)
    parts = []
    for ax, target in zip(axes[0], targets):
        c, s = curves[target], summaries[target]
        ax.plot(100 * c["coverage"], c["selective_mae"], color="#0072B2", lw=1.8, label="level 1 on the rows it keeps")
        ax.plot(100 * c["coverage"], c["cascade_mae"], color="#E69F00", lw=1.8, label="cascade (level 2 on the rest)")
        ax.axhline(s["rowmae_level1"], color="#0072B2", lw=1, linestyle="--", label="level 1 on all rows")
        ax.axhline(s["rowmae_level2"], color="#E69F00", lw=1, linestyle="--", label="level 2 on all rows")
        ax.plot(100 * s["share_level1"], s["rowmae_cascade"], "D", color="black", markersize=8,
                label="operating point (threshold chosen per fold, inner CV only)")
        unit = "SoH fraction" if target == "SoH" else "cycles"
        ax.axvspan(0, 100 * s["share_ood"], color="0.9", label="out of domain: always on level 1 + flagged")
        ax.set_xlabel("cases on level 1 (% of rows; out of domain first, then most confident)")
        ax.set_ylabel(f"{target} MAE (all rows; {unit})")
        ax.set_xlim(0, 100)
        ax.set_title(textwrap.fill(f"{target}: {s['share_level1']:.0%} on level 1, interval coverage {s['coverage_final']:.0%} "
                                   f"(target {1 - ALPHA:.0%}; {s['calibration']} calibration), "
                                   f"{s['share_inspection']:.0%} flagged", 62), fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        parts.append(f"{target}: cascade MAE {s['mae_cascade']:.3g} vs {s['mae_level1_only']:.3g} (level 1 alone) and "
                     f"{s['mae_level2_only']:.3g} (level 2 alone), {s['share_level1']:.0%} of rows on level 1")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7, frameon=False)
    title = "; ".join(parts)
    fig.suptitle(textwrap.fill(title, 110), fontsize=10)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return title


def level_experiments(args) -> tuple[dict, dict]:
    exp1 = load_experiments([args.level1])[0]
    exp2 = load_experiments([args.level2])[0]
    if not args.level2_yaml_features:  # "richer": every registered feature set
        load_plugins()
        exp2 = {**exp2, "feature_sets": list(dict.fromkeys(exp2["feature_sets"] + list(FEATURE_SETS))), "columns": None}
    return exp1, exp2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path, help="data config (.json or .yaml)")
    parser.add_argument("--level1", default="configs/experiments/ridge.yaml", help="light experiment YAML")
    parser.add_argument("--level2", default="configs/experiments/lgbm.yaml", help="richer experiment YAML")
    parser.add_argument("--level2-yaml-features", action="store_true",
                        help="level 2 uses only its YAML's feature sets (default: every registered set)")
    parser.add_argument("--inner-k", type=int, help="inner group k-fold instead of leave-one-cell-out (many cells)")
    parser.add_argument("--calibration", choices=["rows", "cells"], default="cells",
                        help="conformal scores: one per calibration cell and bin (default), or one per calibration row")
    parser.add_argument("--cell-quantile", type=float, default=CELL_QUANTILE,
                        help="cells calibration: quantile of each cell's residuals used as its score (1.0 = max)")
    parser.add_argument("--test-cells", help="fit a frozen cascade on the other labelled cells and predict these")
    parser.add_argument("--tracker", help="tracker kind, overrides config (codecarbon | none | module:Class)")
    parser.add_argument("--energy-repeats", type=int, help="max calls per energy measurement")
    args = parser.parse_args()

    config = read_config(args.config)
    exp1, exp2 = level_experiments(args)
    dataset, columns, _ = prepare_dataset(config, list(dict.fromkeys(exp1["feature_sets"] + exp2["feature_sets"])))
    feats1, feats2 = experiment_features(exp1, columns), experiment_features(exp2, columns)
    inner_split = {"kind": "group_kfold", "k": args.inner_k} if args.inner_k else {"kind": "loco"}
    by_cell = args.calibration == "cells"
    targets = [t for t in ("SoH", "RUL") if t in exp1["targets"] and dataset[t].notna().any()]
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    results_dir = Path(config.get("results_dir", "results"))

    if args.test_cells:  # frozen cascade: train on every labelled cell outside the test set, predict every test row
        test_cells = parse_cells(args.test_cells)
        unknown = sorted(set(test_cells) - set(dataset["cell_id"]))
        if unknown:
            raise SystemExit(f"--test-cells not found in the data: {unknown}")
        train_cells = [c for c in labelled_cells(dataset) if c not in test_cells]
        test_rows = dataset[dataset["cell_id"].isin(test_cells)].reset_index(drop=True)
        submission, details, frozen = test_rows[["cell_id", "cycle"]].copy(), [], {}
        for target in ("SoH", "RUL"):
            if target not in targets:
                submission[f"{target}_pred"] = np.nan
                continue
            cascade = fit_cascade(dataset, target, exp1, feats1, exp2, feats2, train_cells, inner_split, by_cell,
                                      args.cell_quantile)
            out = apply_cascade(cascade, test_rows)
            submission[f"{target}_pred"] = out["pred"].to_numpy()
            details.append(out.add_prefix(f"{target}_").rename(columns={f"{target}_cell_id": "cell_id",
                                                                         f"{target}_cycle": "cycle"}))
            frozen[target] = {**cascade, "level1": {k: v for k, v in cascade["level1"].items() if k != "inner"},
                              "level2": {k: v for k, v in cascade["level2"].items() if k != "inner"}}
        models_dir = Path(config.get("models_dir", "models"))
        models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(frozen, models_dir / f"cascade_{run_id}.joblib")
        path = write_submission(submission, results_dir / f"predictions_cascade_{run_id}.csv")
        detail = pd.concat([d.set_index(["cell_id", "cycle"]) for d in details], axis=1).reset_index()
        detail.to_csv(results_dir / f"predictions_cascade_{run_id}_details.csv", index=False)
        print(f"frozen cascade -> {models_dir / f'cascade_{run_id}.joblib'}\nsubmission -> {path} ({len(submission)} rows, "
              f"every row predicted); intervals, paths and inspection flags -> "
              f"{results_dir / f'predictions_cascade_{run_id}_details.csv'}")
        return

    out_dir = results_dir / "cascade" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = make_splits(labelled_cells(dataset), config.get("split", {"kind": "loco"}))
    tracker_config = {**config.get("tracker", {}), **({"kind": args.tracker} if args.tracker else {})}
    energy_cap = args.energy_repeats or config.get("energy", {}).get("repeats", 200)
    tracker = make_tracker(tracker_config)
    tracker.start()
    curves, summaries, lines = {}, {}, []
    try:
        for target in targets:
            rows, taus, inner_fits, guaranteed = [], [], [], []
            for fold, (train_cells, test_cells) in enumerate(splits):
                test = dataset[dataset["cell_id"].isin(test_cells) & dataset[target].notna()]
                if test.empty:
                    continue
                cascade = fit_cascade(dataset, target, exp1, feats1, exp2, feats2, train_cells, inner_split, by_cell,
                                      args.cell_quantile)
                guaranteed.append(cascade["level1"]["calibration"].guaranteed and cascade["level2"]["calibration"].guaranteed)
                taus.append(cascade["tau"])
                inner_fits.append(cascade["level1"]["n_inner_fits"])
                rows.append(apply_cascade(cascade, test, all_levels=True).assign(y_true=test[target].to_numpy(), fold=fold))
            rows = pd.concat(rows, ignore_index=True)
            costs = {}  # energy per path: one benchmark per level on the first split
            for level, (experiment, features) in {"L1": (exp1, feats1), "L2": (exp2, feats2)}.items():
                train = dataset[dataset["cell_id"].isin(splits[0][0]) & dataset[target].notna()]
                experiment = {**experiment, "energy_repeats": adaptive_repeats(experiment, target, train, features, energy_cap)}
                costs[level] = benchmark(dataset, features, target, experiment, *splits[0], tracker, energy_cap)
            summary = summarise(rows, costs, float(np.mean(inner_fits)))
            summary.update({f"rowmae_{k}": float((rows["y_true"] - rows[c]).abs().mean())
                            for k, c in (("level1", "pred1"), ("level2", "pred2"), ("cascade", "pred"))})
            summary["thresholds"] = json.dumps([None if np.isinf(t) else round(float(t), 5) for t in taus])
            summary["calibration"] = ("rows" if not by_cell else "cells, per-cell " + (
                "max" if args.cell_quantile >= 1 else f"q{args.cell_quantile:g}"))
            summary["conformal_guarantee_every_fold"] = bool(all(guaranteed))
            curves[target], summaries[target] = risk_coverage(rows), summary
            rows.to_csv(out_dir / f"rows_{target}.csv", index=False)
    finally:
        tracker.stop()

    pd.DataFrame(summaries).T.rename_axis("target").to_csv(out_dir / "summary.csv")
    title = plot(curves, summaries, out_dir / "risk_coverage.png")
    def versus(value: float, reference: float) -> str:  # energy differences under 25% are run-to-run noise
        change = value / reference - 1
        return "comparable" if abs(change) < ENERGY_NOISE else f"{change:+.0%}"

    for target, s in summaries.items():
        e = s["infer_kWh_per_sample_cascade"]
        ranks = s["width_error_rank_corr"]
        lines.append(
            f"{target}: cascade macro MAE {s['mae_cascade']:.4g} (level 1 alone {s['mae_level1_only']:.4g}, level 2 alone "
            f"{s['mae_level2_only']:.4g}); paths: {s['share_level1']:.0%} level 1, {s['share_level2']:.0%} level 2 "
            f"({s['share_ood']:.0%} of rows out of domain), {s['share_inspection']:.0%} flagged for inspection; interval "
            f"coverage {s['coverage_final']:.0%} (level 1 {s['coverage_level1']:.0%}, level 2 {s['coverage_level2']:.0%}, "
            f"target {1 - ALPHA:.0%}, {s['calibration']} calibration"
            + ("" if s["conformal_guarantee_every_fold"] else ", too few calibration cells for the conformal rank in some "
               "folds: max over cells used, no formal guarantee")
            + f"); level-1 width vs error rank correlation {ranks:+.2f} within folds ({s['width_error_rank_corr_pooled']:+.2f} "
            f"pooled; "
            + ("the width ranks errors, routing by width is meaningful" if ranks >= 0.2 else
               "the width does not rank errors on these cells, routing by width is not yet reliable")
            + f"); inference energy per sample {e:.2e} kWh: {versus(e, s['infer_kWh_per_sample_L1_path'])} vs level 1 "
            f"alone, {versus(e, s['infer_kWh_per_sample_level2_alone'])} vs level 2 alone; training energy per cascade "
            f"fit {s['train_kWh_per_cascade_fit']:.2e} kWh (calibration fits included); thresholds per fold "
            f"{s['thresholds']}.")
    text = "\n".join(lines) + "\n"
    (out_dir / "findings.txt").write_text(text, encoding="utf-8")
    print(text + f"{title}\nresults -> {out_dir}")


if __name__ == "__main__":
    main()
