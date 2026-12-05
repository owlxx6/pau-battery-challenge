"""Learning curve of power_law with and without the KIT public cells in its prior table (config A of the kit-prior study).

    python -m src.defense.learning_curve_kit [--out results/defence] [--workers 8]

Same draws, same fits and same scorer as src.defense.learning_curve (whole cells, stratified by domain, 25 / 50 / 75 / 100 % of each split's
training cells without the lockbox, 3 seeds for the partial fractions). For every fit the weights are scored twice by the organizers'
unmodified evaluate_future_soh.py on data/valid/<split>: as fitted (Daher cells only), then with the 147 KIT rows appended to the prior
table (src.forecast.kit_prior.augment, config A, weight 1.0; hyperparameters, center and scale unchanged). Writes learning_curve_kit_runs.csv
and learning_curve_kit.csv. No lockbox cell is trained on or scored.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from src.defense import learning_curve as curve
from src.forecast import build, kit_prior, protocol

_CELLS: dict[str, dict[str, pd.DataFrame]] = {}


def run_task(task: dict) -> dict:
    if task["data"] not in _CELLS:
        _CELLS[task["data"]] = protocol.cells_from_frame(pd.read_parquet(task["data"]))
    cells = _CELLS[task["data"]]
    started = time.perf_counter()
    weights = build.train_split(task["split"], {name: cells[name] for name in task["train"]}, ["power_law"], log=lambda *_: None)["power_law"]
    train_s = time.perf_counter() - started
    evaluator, valid, kit = Path(task["evaluator"]), Path(task["valid"]), Path(task["kit"])
    mae_daher = curve.official_mae(weights, task["split"], evaluator, valid, kit)
    augmented, n_kit = kit_prior.augment(weights, kit_prior.kit_rows(Path(task["kit_data"])), "A")
    mae_kit = curve.official_mae(augmented, task["split"], evaluator, valid, kit)
    return {"split": task["split"], "fraction": task["fraction"], "seed": task["seed"], "n_cells": len(task["train"]), "n_kit": n_kit,
            "train_s": train_s, "mae_daher_only": mae_daher, "mae_with_kit": mae_kit}


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    table = runs.groupby(["split", "fraction"], sort=True).agg(
        n_cells=("n_cells", "mean"), runs=("mae_daher_only", "size"), mae_daher_mean=("mae_daher_only", "mean"), mae_daher_std=("mae_daher_only", "std"),
        mae_kit_mean=("mae_with_kit", "mean"), mae_kit_std=("mae_with_kit", "std")).reset_index()
    table["gain_kit"] = table["mae_daher_mean"] - table["mae_kit_mean"]
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/raw/daher/train.parquet"))
    parser.add_argument("--valid", type=Path, default=Path("data/valid"))
    parser.add_argument("--evaluator", type=Path, default=Path("data/raw/daher/kit/evaluate_future_soh.py"))
    parser.add_argument("--kit", type=Path, default=Path("data/raw/daher/kit"))
    parser.add_argument("--kit-data", type=Path, default=Path("public_data/kit_luh_blank_nmc_2024"))
    parser.add_argument("--out", type=Path, default=Path("results/defence"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"
    frame = pd.read_parquet(args.data)
    tasks = curve.build_tasks(frame, args.data, args.evaluator, args.valid, args.kit)
    for task in tasks:
        task["kit_data"] = str(args.kit_data)
    print(f"{len(tasks)} fits x 2 scores on {args.workers} workers (lockbox cells excluded)", flush=True)
    started, results = time.perf_counter(), []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_task, task) for task in tasks]
        for done, future in enumerate(as_completed(futures), 1):
            result = future.result()
            results.append(result)
            print(f"  [{done}/{len(tasks)} {time.perf_counter() - started:5.0f} s] {result['split']} {100 * result['fraction']:.0f} % seed {result['seed']:>2}: "
                  f"{result['n_cells']} cells, Daher only {result['mae_daher_only']:.4f}, with KIT {result['mae_with_kit']:.4f}", flush=True)
    runs = pd.DataFrame(results).sort_values(["split", "fraction", "seed"]).reset_index(drop=True)
    runs.to_csv(args.out / "learning_curve_kit_runs.csv", index=False)
    summary = summarize(runs)
    summary.to_csv(args.out / "learning_curve_kit.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
