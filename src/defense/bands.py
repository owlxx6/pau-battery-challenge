"""Accuracy bands: share of predictions within +/-2 and +/-5 SoH points, power_law and hybrid, on v1 and v2.

    python -m src.defense.bands --submissions results/forecast/submissions --out results/defense

The submissions are the folders of src.forecast.build (weights_v1.json / weights_v2.json fitted without the held-out cells).
For each (candidate, split) the organizers' unmodified evaluate_future_soh.py is run first (src.forecast.score.evaluate), then a
per-pair replay of the same loop; the run fails if the replay's macro MAE or pair count differs from the official report. The bands
are therefore computed on the predictions the official scorer scored.

Two readings of a band: "pairs" counts every (origin, target) pair, so long cells weigh more; "macro" takes the share within each
cell, then averages over cells, as the official MAE does. Writes bands.csv, routes.csv and pairs_<candidate>_<split>.csv.gz.
"""
import argparse
from pathlib import Path

import pandas as pd

from src.defense.pairs import load_cells, load_submission, macro_mae, replay_pairs
from src.forecast import score

CANDIDATES = ("power_law", "hybrid")
SPLITS = ("v1", "v2")
BANDS = (2.0, 5.0)
TOLERANCE = 1e-6


def band_row(pairs: pd.DataFrame) -> dict:
    row = {"mae_macro": macro_mae(pairs), "pairs": len(pairs), "cells": pairs["cell_id"].nunique()}
    for band in BANDS:
        inside = pairs["abs_error"] <= band
        row[f"pairs_within_{band:g}"] = 100 * float(inside.mean())
        row[f"macro_within_{band:g}"] = 100 * float(inside.groupby(pairs["cell_id"]).mean().mean())
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--submissions", type=Path, default=Path("results/forecast/submissions"))
    parser.add_argument("--valid", type=Path, default=Path("data/valid"))
    parser.add_argument("--evaluator", type=Path, default=Path("data/raw/daher/kit/evaluate_future_soh.py"))
    parser.add_argument("--out", type=Path, default=Path("results/defense"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows, routes = [], []
    for candidate in CANDIDATES:
        folder = args.submissions / candidate
        for split in SPLITS:
            official = score.evaluate(folder, split, args.evaluator, args.valid)
            module, model = load_submission(folder, folder / f"weights_{split}.json")
            pairs = replay_pairs(module, model, load_cells(args.valid / split / "test.parquet"))
            if abs(macro_mae(pairs) - official["mae_macro"]) > TOLERANCE or len(pairs) != official["pairs"]:
                raise RuntimeError(f"{candidate}/{split}: per-pair replay {macro_mae(pairs):.9f} ({len(pairs)} pairs) differs from the "
                                   f"official {official['mae_macro']:.9f} ({official['pairs']} pairs)")
            pairs.to_csv(args.out / f"pairs_{candidate}_{split}.csv.gz", index=False)
            row = {"candidate": candidate, "split": split, "official_mae": official["mae_macro"], **band_row(pairs)}
            for domain, sub in pairs.groupby("domain"):
                for band in BANDS:
                    row[f"{domain}_pairs_within_{band:g}"] = 100 * float((sub["abs_error"] <= band).mean())
            rows.append(row)
            if candidate == "hybrid":
                last = pairs.groupby("cell_id").agg(domain=("domain", "first"), route=("route", "last"))
                for (domain, route), count in last.groupby(["domain", "route"]).size().items():
                    routes.append({"split": split, "domain": domain, "final_route": route, "cells": int(count)})
            print(f"{candidate} / {split}: official {official['mae_macro']:.4f}, "
                  + ", ".join(f"+/-{b:g}: {row[f'pairs_within_{b:g}']:.1f} % of pairs" for b in BANDS), flush=True)
    pd.DataFrame(rows).to_csv(args.out / "bands.csv", index=False)
    pd.DataFrame(routes).to_csv(args.out / "routes.csv", index=False)
    print(pd.DataFrame(rows)[["candidate", "split", "official_mae", "pairs_within_2", "pairs_within_5", "macro_within_2",
                              "macro_within_5"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
