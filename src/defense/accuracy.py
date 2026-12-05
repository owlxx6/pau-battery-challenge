"""Accuracy rates: share of forecasts within +/-2 and +/-5 SoH points, and MAE, per model, split, domain and horizon bucket.

    python -m src.defense.accuracy [--submissions results/forecast/submissions] [--out results/defence]

Models: the kit baseline mean_rate, power_law (the submission) and the hybrid, each with the weights_v1 / weights_v2 of src.forecast.build
(fitted without the held-out cells). For every (model, split) the organizers' evaluate_future_soh.py runs first, then the per-forecast
replay of src.defense.records, which must give the same macro MAE and number of forecasts. The horizon is the EFC between the origin and
the target. Two readings of every rate: "pooled" counts forecasts (long cells weigh more), "macro cell" averages the rate of each cell
(as the official MAE does). Writes official_scores.csv, accuracy_long.csv, per_cell.csv and records/<model>_<split>.parquet.
The lockbox cells are in neither split.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.defense.records import checked_records

MODELS = ("mean_rate", "power_law", "hybrid")
SPLITS = ("v1", "v2")
BANDS = (2.0, 5.0)
BUCKET_LABELS = ("0-50", "50-150", "150-300", ">300")
BUCKET_EDGES = (0.0, 50.0, 150.0, 300.0, np.inf)


def bucket_of(horizon) -> pd.Series:
    """Horizon bucket of every forecast: (0, 50], (50, 150], (150, 300], (300, inf) EFC ahead."""
    bucket = pd.cut(np.asarray(horizon, float), bins=BUCKET_EDGES, labels=BUCKET_LABELS, right=True)
    if pd.isna(bucket).any():
        raise ValueError("a forecast has a non-positive horizon")
    return pd.Series(np.asarray(bucket.astype(str)))


def summarize(records: pd.DataFrame) -> pd.DataFrame:
    """One row per (domain, horizon bucket), 'ALL' for the whole: counts, pooled rates and macro-cell rates."""
    error = records["abs_error"].to_numpy(float)
    frame = pd.DataFrame({"cell_id": records["cell_id"].to_numpy(), "domain": records["domain"].to_numpy(), "bucket": bucket_of(records["horizon"]).to_numpy(),
                          "n": 1, "error": error, "within2": error <= BANDS[0], "within5": error <= BANDS[1]})
    sums = ["n", "error", "within2", "within5"]
    per_cell = frame.groupby(["cell_id", "domain", "bucket"], sort=False)[sums].sum().reset_index()
    whole = per_cell.groupby(["cell_id", "domain"], sort=False)[sums].sum().reset_index().assign(bucket="ALL")
    per_cell = pd.concat([per_cell, whole], ignore_index=True)
    rows = []
    for domain in ("ALL", *sorted(per_cell["domain"].unique())):
        in_domain = per_cell if domain == "ALL" else per_cell[per_cell["domain"] == domain]
        for bucket in ("ALL", *BUCKET_LABELS):
            part = in_domain[in_domain["bucket"] == bucket]
            if part.empty:
                continue
            total = part["n"].sum()
            rows.append({"domain": domain, "horizon_bucket": bucket, "forecasts": int(total), "cells": int(part["cell_id"].nunique()),
                         "mae": part["error"].sum() / total, "within2_pct": 100 * part["within2"].sum() / total,
                         "within5_pct": 100 * part["within5"].sum() / total, "mae_macro_cell": (part["error"] / part["n"]).mean(),
                         "within2_macro_cell_pct": 100 * (part["within2"] / part["n"]).mean(),
                         "within5_macro_cell_pct": 100 * (part["within5"] / part["n"]).mean()})
    return pd.DataFrame(rows)


def per_cell_table(records: pd.DataFrame, routes: dict[str, str]) -> pd.DataFrame:
    error = records["abs_error"]
    grouped = records.assign(within2=error <= BANDS[0], within5=error <= BANDS[1]).groupby("cell_id", sort=True)
    table = grouped.agg(domain=("domain", "first"), forecasts=("abs_error", "size"), mae=("abs_error", "mean"),
                        within2_pct=("within2", "mean"), within5_pct=("within5", "mean")).reset_index()
    table[["within2_pct", "within5_pct"]] *= 100
    table["route"] = table["cell_id"].map(routes)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--submissions", type=Path, default=Path("results/forecast/submissions"))
    parser.add_argument("--valid", type=Path, default=Path("data/valid"))
    parser.add_argument("--evaluator", type=Path, default=Path("data/raw/daher/kit/evaluate_future_soh.py"))
    parser.add_argument("--out", type=Path, default=Path("results/defence"))
    args = parser.parse_args()
    (args.out / "records").mkdir(parents=True, exist_ok=True)

    scores, long_rows, cell_rows = [], [], []
    for model in MODELS:
        for split in SPLITS:
            records, routes, official = checked_records(args.submissions / model, split, args.evaluator, args.valid)
            records.to_parquet(args.out / "records" / f"{model}_{split}.parquet", index=False)
            table = summarize(records)
            long_rows.append(table.assign(model=model, split=split))
            cell_rows.append(per_cell_table(records, routes).assign(model=model, split=split))
            overall = table[(table.domain == "ALL") & (table.horizon_bucket == "ALL")].iloc[0]
            scores.append({"model": model, "split": split, "official_mae": official["mae_macro"], "replay_mae": overall["mae_macro_cell"],
                           "forecasts": official["pairs"], "cells": official["cells"], "predict_s": official["predict_s"],
                           **{key: value for key, value in official.items() if key.startswith("dom_")}})
            print(f"{model:10s} {split}: official {official['mae_macro']:.4f} = replay {overall['mae_macro_cell']:.4f} | "
                  f"{overall['within2_pct']:.1f} % within 2, {overall['within5_pct']:.1f} % within 5 (pooled, {int(overall['forecasts']):,} forecasts)", flush=True)
    pd.DataFrame(scores).to_csv(args.out / "official_scores.csv", index=False)
    long = pd.concat(long_rows, ignore_index=True)
    long[["model", "split", "domain", "horizon_bucket", *[c for c in long.columns if c not in ("model", "split", "domain", "horizon_bucket")]]
         ].to_csv(args.out / "accuracy_long.csv", index=False)
    pd.concat(cell_rows, ignore_index=True).to_csv(args.out / "per_cell.csv", index=False)
    print(f"files in {args.out}")


if __name__ == "__main__":
    main()
