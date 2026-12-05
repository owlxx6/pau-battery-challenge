"""Learning curve of power_law on the validation splits: macro MAE of the organizers' scorer against the share of training cells used.

    python -m src.defense.learning_curve [--out results/defence] [--workers 6]

For each split (v1: new cells of the known domains; v2: held-out domains, models fitted on b346 only) power_law is fitted by its unchanged
procedure (src.forecast.build.train_split) on 25, 50, 75 and 100 % of the split's training cells, drawn as whole cells and stratified by
domain (stratified_draw below), with 3 seeds for the partial fractions; 100 % is a single fit. Every fit is scored by the
organizers' unmodified evaluate_future_soh.py on data/valid/<split>. The 15 lockbox cells (configs/validation_cells/lockbox.json) are taken
out of every training pool, so the 100 % point is the split's training cells without them (90 cells for v1, 100 for v2) and differs a little
from the official score of the submission, whose weights saw 105 / 115 cells. Writes learning_curve_runs.csv and learning_curve.csv.
"""
import argparse
import json
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecast import build, protocol, score
from src.forecast.validation import split_cells

FRACTIONS = (0.25, 0.50, 0.75, 1.00)
SEEDS = (0, 1, 2)
SPLITS = ("v1", "v2")
_CELLS: dict[str, dict[str, pd.DataFrame]] = {}


# Taken unchanged from the former src/defense/data_curve.py (irieange2003-cyber), which is removed; test_defence.py pins its draws.
def stratified_draw(train_cells: list[str], domain: pd.Series, n: int, rng: np.random.Generator) -> list[str]:
    """n cells out of train_cells, each domain keeping its share (largest remainders), at least one per domain when n allows."""
    groups = {d: sorted(c for c in train_cells if domain[c] == d) for d in sorted(domain[train_cells].unique())}
    total = len(train_cells)
    quota = {d: n * len(cells) / total for d, cells in groups.items()}
    count = {d: int(np.floor(q)) for d, q in quota.items()}
    if n >= len(groups):
        for d in groups:
            count[d] = max(count[d], 1)
    while sum(count.values()) > n:
        d = max((d for d in count if count[d] > 1), key=lambda d: count[d] - quota[d])
        count[d] -= 1
    for d in sorted(groups, key=lambda d: quota[d] - count[d], reverse=True):
        if sum(count.values()) >= n:
            break
        if count[d] < len(groups[d]):
            count[d] += 1
    return sorted(c for d, cells in groups.items() for c in rng.choice(cells, size=min(count[d], len(cells)), replace=False))


def training_pool(frame: pd.DataFrame, split: str) -> list[str]:
    """The split's training cells without the lockbox cells."""
    lockbox = build.lockbox_cell_ids()
    return [cell for cell in split_cells(frame)[split]["train"] if cell not in lockbox]


def draw(pool: list[str], domain: pd.Series, fraction: float, seed: int, split: str) -> list[str]:
    """Round(fraction * len(pool)) whole cells of the pool, stratified by domain, reproducible from (split, fraction, seed)."""
    if fraction >= 1.0:
        return sorted(pool)
    rng = np.random.default_rng([seed, int(round(100 * fraction)), SPLITS.index(split)])
    return stratified_draw(pool, domain, int(round(fraction * len(pool))), rng)


def build_tasks(frame: pd.DataFrame, data: Path, evaluator: Path, valid: Path, kit: Path, seeds=SEEDS) -> list[dict]:
    domain = frame.groupby("cell_id")["domain_id"].first()
    tasks = []
    for split in SPLITS:
        pool = training_pool(frame, split)
        for fraction in FRACTIONS:
            for seed in (seeds if fraction < 1.0 else seeds[:1]):  # all the cells: nothing left to draw
                chosen = draw(pool, domain, fraction, seed, split)
                tasks.append({"split": split, "fraction": fraction, "seed": seed if fraction < 1.0 else -1, "train": chosen,
                              "domains": {d[7:11]: int((domain[chosen] == d).sum()) for d in sorted(domain[chosen].unique())},
                              "data": str(data), "evaluator": str(evaluator), "valid": str(valid), "kit": str(kit)})
    return sorted(tasks, key=lambda task: -len(task["train"]))  # the long fits first: better load balance


def official_mae(weights: dict, split: str, evaluator: Path, valid: Path, kit: Path) -> float:
    """Macro MAE of the organizers' scorer for a power_law folder (current code) with these weights."""
    with tempfile.TemporaryDirectory(prefix="defence_curve_") as tmp:
        folder = build.assemble(Path(tmp), kit, ["power_law"])["power_law"]
        (folder / "weights.json").write_text(json.dumps(weights), encoding="utf-8")
        report = score.run_official(evaluator, valid / split, folder / "submission.py", Path(tmp) / "report.json")
    return float(report["mae_macro_cell_pts"])


def run_task(task: dict) -> dict:
    if task["data"] not in _CELLS:
        _CELLS[task["data"]] = protocol.cells_from_frame(pd.read_parquet(task["data"]))
    cells = _CELLS[task["data"]]
    started = time.perf_counter()
    weights = build.train_split(task["split"], {name: cells[name] for name in task["train"]}, ["power_law"], log=lambda *_: None)["power_law"]
    train_s = time.perf_counter() - started
    return {"split": task["split"], "fraction": task["fraction"], "seed": task["seed"], "n_cells": len(task["train"]),
            "n_prior_cells": len(weights["prior"]["theta"]), "cells_by_domain": json.dumps(task["domains"]), "train_s": train_s,
            "mae_official": official_mae(weights, task["split"], Path(task["evaluator"]), Path(task["valid"]), Path(task["kit"]))}


def summarize(runs: pd.DataFrame, reference: dict[str, float] | None = None) -> pd.DataFrame:
    table = runs.groupby(["split", "fraction"], sort=True).agg(n_cells=("n_cells", "mean"), runs=("mae_official", "size"),
                                                              mae_mean=("mae_official", "mean"), mae_std=("mae_official", "std"),
                                                              mae_min=("mae_official", "min"), mae_max=("mae_official", "max"),
                                                              train_s_mean=("train_s", "mean")).reset_index()
    if reference:
        table["reference_mae_submission"] = table["split"].map(reference)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/raw/daher/train.parquet"))
    parser.add_argument("--valid", type=Path, default=Path("data/valid"))
    parser.add_argument("--evaluator", type=Path, default=Path("data/raw/daher/kit/evaluate_future_soh.py"))
    parser.add_argument("--kit", type=Path, default=Path("data/raw/daher/kit"))
    parser.add_argument("--out", type=Path, default=Path("results/defence"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"  # one thread per fit: the workers share the cores
    frame = pd.read_parquet(args.data)
    tasks = build_tasks(frame, args.data, args.evaluator, args.valid, args.kit, tuple(args.seeds))
    print(f"{len(tasks)} fits on {args.workers} workers (lockbox cells excluded)", flush=True)
    started, results = time.perf_counter(), []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_task, task) for task in tasks]
        for done, future in enumerate(as_completed(futures), 1):
            result = future.result()
            results.append(result)
            print(f"  [{done}/{len(tasks)} {time.perf_counter() - started:5.0f} s] {result['split']} {100 * result['fraction']:.0f} % seed {result['seed']:>2}: "
                  f"{result['n_cells']} cells, official MAE {result['mae_official']:.4f}", flush=True)
    runs = pd.DataFrame(results).sort_values(["split", "fraction", "seed"]).reset_index(drop=True)
    runs.to_csv(args.out / "learning_curve_runs.csv", index=False)
    scores_file = args.out / "official_scores.csv"
    reference = None
    if scores_file.exists():
        official = pd.read_csv(scores_file)
        reference = official[official["model"] == "power_law"].set_index("split")["official_mae"].to_dict()
    summary = summarize(runs, reference)
    summary.to_csv(args.out / "learning_curve.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
