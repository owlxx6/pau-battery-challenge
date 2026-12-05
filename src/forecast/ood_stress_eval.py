"""Leave-one-domain-out evaluation of the stress detector, and where it routes the cells of the validation splits.

    python -m src.forecast.ood_stress_eval --data data/raw/daher/train.parquet [--out results/forecast/ood_stress]

The protocol is fixed in src/forecast/ood_stress_preregistration.txt (section 2). The 15 lockbox cells are left out of every fit and every
evaluation, including the comparison detector.
Recall: share of the held-out domain's cells flagged by a detector fitted on all the other domains. False positives: share of the other
domains' cells flagged under 5-fold cross-fitting by cell (a cell is never judged by a detector that saw it).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecast import build, ood, ood_stress, protocol
from src.forecast.schema import FEATURES
from src.forecast.validation import split_cells

FOLDS = 5
SEED = 0
MIN_RECALL = 0.80
MAX_FALSE_POSITIVES = 0.10


def descriptor_table(cells: dict[str, pd.DataFrame], excluded: set[str]) -> pd.DataFrame:
    """One row per cell: its domain and its descriptor (public columns only), without the excluded cells."""
    rows = {name: {"domain": frame["domain_id"].iloc[0], **dict(zip(ood_stress.FEATURE_NAMES, ood_stress.describe(frame[FEATURES])))}
            for name, frame in sorted(cells.items()) if name not in excluded}
    return pd.DataFrame.from_dict(rows, orient="index")


def descriptors(table: pd.DataFrame) -> np.ndarray:
    return table[list(ood_stress.FEATURE_NAMES)].to_numpy(float)


def flagged(weights: dict, table: pd.DataFrame) -> np.ndarray:
    """True where the detector fitted as `weights` sends the cell to power_law (invalid descriptors included)."""
    detector = ood_stress.StressDetector(weights)
    return np.array([not np.isfinite(row).all() or detector.score(row) > detector.threshold for row in descriptors(table)], bool)


def fold_of_cells(table: pd.DataFrame, folds: int = FOLDS, seed: int = SEED) -> pd.Series:
    """Fold of every cell: within each domain (sorted), the sorted cell ids are permuted with default_rng(seed) and the i-th goes to fold i mod folds."""
    fold = pd.Series(0, index=table.index)
    for domain in sorted(table["domain"].unique()):
        ids = np.array(sorted(table.index[table["domain"] == domain]))
        for rank, position in enumerate(np.random.default_rng(seed).permutation(len(ids))):
            fold[ids[position]] = rank % folds
    return fold


def cross_fitted_flags(pool: pd.DataFrame) -> pd.Series:
    """Flag of every cell of `pool` by a detector fitted on the four other folds of the pool."""
    fold = fold_of_cells(pool)
    flags = pd.Series(False, index=pool.index)
    for number in range(FOLDS):
        inside = fold == number
        if inside.any() and (~inside).sum() >= 2:
            flags[inside] = flagged(ood_stress.fit_descriptors(descriptors(pool[~inside])), pool[inside])
    return flags


def leave_one_domain_out(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per held-out domain, one row per cell with its flag in the fold where it is held out or cross-fitted)."""
    summary, per_cell = [], []
    for held in sorted(table["domain"].unique()):
        pool, target = table[table["domain"] != held], table[table["domain"] == held]
        weights = ood_stress.fit_descriptors(descriptors(pool))
        held_flags = flagged(weights, target)
        pool_flags = cross_fitted_flags(pool)
        z = (descriptors(pool) - np.asarray(weights["center"])) / np.asarray(weights["scale"])
        loo_rate = float((ood_stress._scores(z, z, weights["k"], skip_self=True) > weights["threshold"]).mean())
        recall, false_positives = float(held_flags.mean()), float(pool_flags.mean())
        summary.append({"held_out_domain": held, "cells_held_out": len(target), "pool_cells": len(pool), "threshold": weights["threshold"],
                        "recall": recall, "false_positives": false_positives, "leave_one_cell_out_rate": loo_rate,
                        "passes": bool(recall >= MIN_RECALL and false_positives <= MAX_FALSE_POSITIVES)})
        per_cell += [{"fold": held, "cell_id": name, "domain": target.loc[name, "domain"], "role": "held out", "flagged": bool(flag)}
                     for name, flag in zip(target.index, held_flags)]
        per_cell += [{"fold": held, "cell_id": name, "domain": pool.loc[name, "domain"], "role": "in-domain, cross-fitted", "flagged": bool(flag)}
                     for name, flag in pool_flags.items()]
    return pd.DataFrame(summary), pd.DataFrame(per_cell)


def routing(cells: dict[str, pd.DataFrame], splits: dict[str, dict[str, list[str]]]) -> pd.DataFrame:
    """Cells of v1 and v2 sent to power_law, by this detector and by the one of ood.py, each fitted on the split's training cells as build does."""
    rows = []
    locked = build.lockbox_cell_ids()
    for split in ("v1", "v2"):
        if locked.intersection(splits[split]["valid"]):
            raise ValueError(f"{split}: routing study includes reserved validation cells")
        train = {name: cells[name] for name in splits[split]["train"] if name not in locked}
        stress = ood_stress.StressDetector(build.fit_detector(train, "stress_knn"))
        previous = ood.OODDetector(build.fit_detector(train, "knn_prefix"))
        for name in splits[split]["valid"]:
            history = cells[name][FEATURES].iloc[:ood_stress.N_ROWS]  # what the hybrid hands the detector, once, at 33 rows
            rows.append({"split": split, "cell_id": name, "domain": cells[name]["domain_id"].iloc[0],
                         "stress_detector": stress.classify(history)["is_ood"], "ood_py_detector": previous.classify(history)["is_ood"]})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/raw/daher/train.parquet"))
    parser.add_argument("--out", type=Path, default=Path("results/forecast/ood_stress"))
    parser.add_argument("--no-routing", action="store_true", help="skip the routing of the v1 and v2 validation cells")
    args = parser.parse_args()
    frame = pd.read_parquet(args.data)
    cells = protocol.cells_from_frame(frame)
    lockbox = build.lockbox_cell_ids()
    table = descriptor_table(cells, lockbox)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "descriptors.csv")
    print(f"{len(table)} cells ({len(lockbox)} lockbox cells left out): " + ", ".join(f"{d[7:11]} {n}" for d, n in table["domain"].value_counts().sort_index().items()))
    summary, per_cell = leave_one_domain_out(table)
    summary.to_csv(args.out / "lodo_summary.csv", index=False)
    per_cell.to_csv(args.out / "lodo_cells.csv", index=False)
    print("\nleave-one-domain-out (targets: recall >= 80 %, false positives <= 10 %)")
    for _, row in summary.iterrows():
        print(f"  held out {row.held_out_domain[7:11]}: {row.cells_held_out:3d} cells | recall {row.recall:6.1%} | false positives {row.false_positives:6.1%} "
              f"(pool {row.pool_cells} cells; leave-one-cell-out {row.leave_one_cell_out_rate:5.1%}; threshold {row.threshold:.3f}) -> "
              f"{'pass' if row.passes else 'FAIL'}")
    if not args.no_routing:
        routes = routing(cells, split_cells(frame))
        routes.to_csv(args.out / "routing.csv", index=False)
        print("\ncells sent to power_law by the detector, v1 / v2 validation cells (fit on each split's training cells)")
        for split, group in routes.groupby("split"):
            by_domain = ", ".join(f"{d[7:11]} {int(g.stress_detector.sum())}/{len(g)}" for d, g in group.groupby("domain"))
            print(f"  {split}: stress detector {int(group.stress_detector.sum())}/{len(group)} ({by_domain}); ood.py detector {int(group.ood_py_detector.sum())}/{len(group)}")
    print(f"\nfiles in {args.out}")


if __name__ == "__main__":
    main()
