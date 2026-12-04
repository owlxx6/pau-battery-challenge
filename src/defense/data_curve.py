"""Data curve: power_law macro MAE against the number of training cells (10, 25, 50, 100, all), whole-cell cross-validation.

    python -m src.defense.data_curve --out results/defense/curve --workers 8

Folds: the stratified whole-cell 5-fold of src.forecast.cv (seeds 0, 1, 2: 15 folds). In each fold the held-out cells never change;
only the TRAINING cells are subsampled: n cells drawn without replacement, stratified by domain (each domain keeps its share, at least
one cell when n allows), with numpy default_rng(1000 * cv_seed + fold + n). "all" is the fold's full training set (104 or 105 cells),
which is exactly the power_law run of src.forecast.cv: its mean must equal the 4.8189 reported in power_law_v2_report.txt.
power_law is trained by its unchanged procedure (fitting.tune_power_law) and scored by the in-process replay of the organizers' loop
(src.forecast.protocol), which src.forecast.cv checks against the official scorer to 1e-6. Writes curve_tasks.csv and curve.csv.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecast import cv, fitting, protocol
from src.forecast.candidates import power_law

SIZES = ("10", "25", "50", "100", "all")
CV_REFERENCE = 4.8189  # power_law, 5-fold x 3 seeds, official scorer (power_law_v2_report.txt)
_CELLS: dict[str, dict[str, pd.DataFrame]] = {}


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


def run_task(task: dict) -> dict:
    out = Path(task["out"]) / "tasks" / f"{task['fold']}__n{task['size']}.json"
    if out.exists():
        return json.loads(out.read_text(encoding="utf-8"))
    if task["data"] not in _CELLS:
        _CELLS[task["data"]] = protocol.cells_from_frame(pd.read_parquet(task["data"]))
    cells = _CELLS[task["data"]]
    train = {c: cells[c] for c in task["train"]}
    started = time.perf_counter()
    entries = fitting.prior_entries(train)
    result = {"fold": task["fold"], "size": task["size"], "n_train": len(train), "n_prior": len(entries)}
    if len(entries) < 2:
        result.update(mae=np.nan, error="fewer than 2 training cells with 5 check-ups: no prior")
    else:
        weights = fitting.tune_power_law(train, entries, log=lambda *_: None)
        result["train_s"] = time.perf_counter() - started
        per_cell = protocol.replay(lambda _c: (lambda m: (lambda h, t: power_law.predict(m, h, t)))(power_law.Model(weights)),
                                   {c: cells[c] for c in task["valid"]})
        result.update(mae=float(per_cell["mae"].mean()), pairs=int(per_cell["pairs"].sum()),
                      by_domain={d.removeprefix("domain_")[:4]: float(v) for d, v in per_cell.groupby("domain_id")["mae"].mean().items()})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/raw/daher/train.parquet"))
    parser.add_argument("--out", type=Path, default=Path("results/defense/curve"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(cv.SEEDS))
    args = parser.parse_args()

    train = pd.read_parquet(args.data)
    domain = cv.domains_of(train)
    tasks = []
    for fold in cv.cv_folds(train, seeds=tuple(args.seeds)):
        seed, index = (int(part[1:]) for part in fold["name"].split("_")[1:])
        for size in SIZES:
            if size == "all":
                chosen = fold["train"]
            else:
                n = int(size)
                chosen = stratified_draw(fold["train"], domain, n, np.random.default_rng(1000 * seed + index + n))
            tasks.append({"fold": fold["name"], "size": size, "train": chosen, "valid": fold["valid"], "data": str(args.data),
                          "out": str(args.out)})
    print(f"{len(tasks)} tasks on {args.workers} workers", flush=True)
    started, results = time.perf_counter(), []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_task, task) for task in tasks]
        for done, future in enumerate(as_completed(futures), 1):
            result = future.result()
            results.append(result)
            print(f"  [{done}/{len(tasks)} {time.perf_counter() - started:5.0f} s] {result['fold']} n={result['size']}: "
                  f"MAE {result['mae']:.4f}", flush=True)
    table = pd.DataFrame(results)
    table.drop(columns=["by_domain"], errors="ignore").to_csv(args.out / "curve_tasks.csv", index=False)
    summary = table.groupby("size", sort=False).agg(n_train=("n_train", "mean"), mae_mean=("mae", "mean"), mae_std=("mae", "std"),
                                                    folds=("mae", "count"), train_s=("train_s", "mean"))
    summary = summary.reindex(list(SIZES))
    summary.to_csv(args.out / "curve.csv")
    print(summary.round(4).to_string())
    reference = summary.loc["all", "mae_mean"]
    print(f"'all' mean {reference:.4f} vs power_law CV reference {CV_REFERENCE} (difference {reference - CV_REFERENCE:+.4f})")


if __name__ == "__main__":
    main()
