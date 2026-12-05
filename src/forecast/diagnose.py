"""Where power_law's error comes from: per cell, domain, horizon, history length and knee cells. Diagnosis only, nothing here is tuned.

    python -m src.forecast.diagnose --cv results/forecast/cv --data data/raw/daher/train.parquet

Reads the per-cell errors of the cross-validation run (v1, v2, and the out-of-fold error of every cell, averaged over the seeds) and
replays power_law with the weights saved for each fold to split the error by history length. Macro-cell weighting throughout, as in the
official score: a cell counts once and its error is the mean over its (origin, target) pairs.
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecast import cv, protocol
from src.forecast.candidates import power_law
from src.forecast.common import CellCache
from src.forecast.schema import FEATURES, TARGET

CANDIDATE = "power_law"
BUCKETS = [label for label, _, _ in protocol.BUCKETS]
KNEE_RATIO = 2.0   # fade rate over the last 30 % of the life at least this many times the rate over the first 70 %
CHECKUP_BINS = [(0, 1, "0-1 check-ups"), (2, 4, "2-4"), (5, 9, "5-9"), (10, 10 ** 6, "10+")]
ROW_BINS = [(1, 32, "1-32 rows"), (33, 128, "33-128"), (129, 512, "129-512"), (513, 10 ** 6, "513+")]


def cell_rows(results: dict, folds: list[str]) -> pd.DataFrame:
    return pd.DataFrame([row for fold in folds for row in results[fold]["per_cell"]])


def knee_flags(cells: dict[str, pd.DataFrame]) -> pd.Series:
    """True for the cells whose check-up series accelerates: fade rate in the last 30 % of its EFC range >= KNEE_RATIO x the earlier rate."""
    flags = {}
    for name, frame in cells.items():
        e, s = CellCache().update(frame[FEATURES]).checkups()
        flag = False
        if len(e) >= 6 and e[-1] > e[0]:
            cut = e[0] + 0.7 * (e[-1] - e[0])
            early, late = e <= cut, e >= cut
            if early.sum() >= 3 and late.sum() >= 3:
                early_rate, late_rate = -np.polyfit(e[early], s[early], 1)[0], -np.polyfit(e[late], s[late], 1)[0]
                flag = bool(early_rate > 1e-9 and late_rate >= KNEE_RATIO * early_rate)
        flags[name] = flag
    return pd.Series(flags, name="knee")


def origin_errors(weights: dict, cells: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per (cell, origin): rows of history, check-ups seen, number of pairs and sum of their absolute errors."""
    rows = []
    for name, frame in cells.items():
        efc, truth, history = frame["EFC"].to_numpy(float), frame[TARGET].to_numpy(float), frame[FEATURES]
        model = power_law.Model(copy.deepcopy(weights))
        for origin in range(0, len(frame), 8):
            targets = np.arange(origin + 8, len(frame), 8)
            targets = targets[efc[targets] > efc[origin]]
            if not targets.size:
                continue
            error = np.abs(power_law.predict(model, history.iloc[: origin + 1], efc[targets]) - truth[targets])
            rows.append({"cell_id": name, "rows": origin + 1, "checkups": len(model.cache.cu_e), "pairs": len(error), "abs_sum": float(error.sum())})
    return pd.DataFrame(rows)


def share_by(table: pd.DataFrame, bins: list[tuple[int, int, str]], key: str) -> pd.DataFrame:
    """Macro-cell share of the MAE carried by the origins in each bin, and the MAE of the pairs of that bin."""
    table = table.assign(unit=table["fold"] + "/" + table["cell_id"])  # v1 and v2 overlap: the macro unit is (fold, cell)
    total_pairs = table.groupby("unit")["pairs"].sum()
    out = []
    for low, high, label in bins:
        part = table[(table[key] >= low) & (table[key] <= high)]
        carried = part.groupby("unit")["abs_sum"].sum().reindex(total_pairs.index, fill_value=0.0) / total_pairs
        pairs = part["pairs"].sum()
        out.append({"bin": label, "share of pairs": pairs / table["pairs"].sum(), "MAE of its pairs": part["abs_sum"].sum() / pairs if pairs else np.nan,
                    "contribution to macro MAE": carried.mean()})
    return pd.DataFrame(out)


def describe(label: str, per_cell: pd.DataFrame, knee: pd.Series) -> list[str]:
    macro = per_cell["mae"].mean()
    ordered = per_cell.sort_values("mae", ascending=False)
    top = max(1, int(round(0.1 * len(per_cell))))
    lines = [f"== {label}: {len(per_cell)} cells, macro MAE {macro:.4f}",
             f"   the {top} worst cells (10 %) carry {ordered['mae'].head(top).sum() / per_cell['mae'].sum():.1%} of the total cell error"]
    by_domain = per_cell.groupby("domain").agg(cells=("mae", "size"), mean_mae=("mae", "mean")).assign(
        share_of_macro=lambda t: t["cells"] * t["mean_mae"] / per_cell["mae"].sum())
    lines += ["   by domain:", *("     " + row for row in by_domain.round(3).to_string().splitlines())]
    flagged = per_cell.assign(knee=per_cell["cell_id"].map(knee))
    by_knee = flagged.groupby("knee").agg(cells=("mae", "size"), mean_mae=("mae", "mean")).assign(share_of_macro=lambda t: t["cells"] * t["mean_mae"] / per_cell["mae"].sum())
    lines += ["   knee cells (fade rate in the last 30 % of life >= 2x the earlier rate):", *("     " + row for row in by_knee.round(3).to_string().splitlines())]
    buckets = per_cell[[f"mae_{b}" for b in BUCKETS]].mean()
    lines += ["   macro MAE by horizon bucket: " + ", ".join(f"{b} {buckets[f'mae_{b}']:.3f}" for b in BUCKETS)]
    lines += ["   worst cells: " + ", ".join(f"{row.cell_id[:12]} ({row.domain}, {row.mae:.2f}{', knee' if row.knee else ''})" for row in ordered.assign(knee=ordered['cell_id'].map(knee)).head(6).itertuples())]
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cv", type=Path, default=Path("results/forecast/cv"))
    parser.add_argument("--data", type=Path, default=Path("data/raw/daher/train.parquet"))
    args = parser.parse_args()
    train = pd.read_parquet(args.data)
    cells = protocol.cells_from_frame(train.loc[~train.cell_id.isin(cv.build.lockbox_cell_ids())])
    results = cv.load_results(args.cv)[CANDIDATE]
    knee = knee_flags(cells)
    lines = [f"Diagnosis of {CANDIDATE} (macro-cell MAE in SoH points)", f"knee cells among the {len(knee)} cells: {int(knee.sum())}", ""]
    for split in ("v1", "v2"):
        lines += describe(f"{split} (official split)", cell_rows(results, [split]), knee) + [""]
    folds = [f"cv_s{seed}_f{k}" for seed in cv.SEEDS for k in range(cv.FOLDS)]
    oof = cell_rows(results, folds).groupby(["cell_id", "domain"], as_index=False).mean(numeric_only=True)
    lines += describe("out-of-fold, all cells (mean over the 3 seeds)", oof, knee) + [""]

    fold_defs = {fold["name"]: fold for fold in cv.all_folds(train)}
    tables = []
    for name in ("v1", "v2", *(f"cv_s0_f{k}" for k in range(cv.FOLDS))):
        weights = json.loads((args.cv / "weights" / CANDIDATE / f"{name}.json").read_text(encoding="utf-8"))
        tables.append(origin_errors(weights, {c: cells[c] for c in fold_defs[name]["valid"]}).assign(fold=name))
    errors = pd.concat(tables)
    for label, subset in (("v1 + v2", errors[errors["fold"].isin(["v1", "v2"])]), ("out-of-fold, seed 0", errors[errors["fold"].str.startswith("cv_s0")])):
        lines += [f"== history length at the origin, {label}:", "   by check-ups seen:", *("     " + r for r in share_by(subset, CHECKUP_BINS, "checkups").round(3).to_string(index=False).splitlines()),
                  "   by rows of history:", *("     " + r for r in share_by(subset, ROW_BINS, "rows").round(3).to_string(index=False).splitlines()), ""]
    text = "\n".join(lines)
    (args.cv / "diagnosis.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
