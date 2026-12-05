"""Numbers behind documentation.pdf that are not already in results/: replays of the out-of-fold CV models of the kit-prior study.

    python -m src.defense.documentation_analysis [--workers 8]

For each of the 15 CV folds of results/kit_prior (5 folds x seeds 0-2, whole cells, lockbox excluded: asserted) the model of the fold is rebuilt from
its weights (config A = Daher cells + 147 KIT cells in the prior table; base = Daher cells only) and replayed on the fold's held-out cells with the
organizers' loop (src.defense.records). Two outputs, written to results/defence/documentation_cache/:

* horizon_<model>.csv: forecasts, absolute error and over-estimation counts by horizon class, pooled over the 15 folds.
* permutation.csv: permutation importance of the 8 stress descriptors. In the held-out cells of a fold, descriptor j is replaced, at every
  forecast, by its end-of-history value in another held-out cell (random permutation, 2 repeats); the importance is the rise of the macro MAE.
No lockbox cell is read, trained on or scored.
"""
import argparse
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from src.defense import records
from src.forecast import build, common, package, protocol

KIT_PRIOR = Path("results/kit_prior")
CACHE = Path("results/defence/documentation_cache")
STRESS = list(common.STRESS_NAMES)
EDGES = [0, 50, 150, 300, 700, 1500, np.inf]
LABELS = ["0-50", "50-150", "150-300", "300-700", "700-1500", ">1500"]
REPEATS = 2
FOLDS = [f"cv_s{seed}_f{fold}" for seed in range(3) for fold in range(5)]
_FIRST_ROW = ["EFC", "age_days", "v_mean", "i_mean", "t_mean"]


def replay(weights: dict, cells: dict[str, pd.DataFrame], permutation: tuple[int, dict] | None = None, partners: dict | None = None):
    """(forecast records, end-of-history descriptor of every cell). `permutation` = (descriptor index, {cell: partner cell})."""
    with tempfile.TemporaryDirectory(prefix="doc_") as tmp:
        folder = package.assemble_folder("power_law", Path(tmp) / "submission", weights)
        module, model = records.load_submission(folder / "submission.py")
    lookup = {tuple(float(frame[column].iloc[0]) for column in _FIRST_ROW): name for name, frame in cells.items()}
    if len(lookup) != len(cells):
        raise ValueError("cells cannot be told apart by their first row")
    cache_class, original_predict, original_descriptor = module.common.CellCache, module.predict, module.common.CellCache.descriptor
    finals: dict[str, np.ndarray] = {}

    def descriptor(self):
        values = original_descriptor(self).copy()
        if permutation is not None:
            index, partner = permutation
            values[index] = partners[partner[self._cell]][index]
        return values

    def predict(state, history, targets):
        state.cache._cell = lookup[tuple(float(history[column].iloc[0]) for column in _FIRST_ROW)]
        out = original_predict(state, history, targets)
        finals[state.cache._cell] = original_descriptor(state.cache)
        return out

    cache_class.descriptor, module.predict = descriptor, predict
    try:
        recs, _ = records.replay_records(module, model, cells)
    finally:
        cache_class.descriptor, module.predict = original_descriptor, original_predict
    return recs, finals


def horizon_table(recs: pd.DataFrame) -> pd.DataFrame:
    error = recs["soh_pred"] - recs["soh_true"]
    group = pd.cut(recs["horizon"], EDGES, labels=LABELS, right=True)
    frame = pd.DataFrame({"horizon_class": group, "abs": error.abs(), "signed": error, "over2": error > 2, "over5": error > 5})
    table = frame.groupby("horizon_class", observed=False).agg(forecasts=("abs", "size"), sum_abs=("abs", "sum"), sum_signed=("signed", "sum"),
                                                              over2=("over2", "sum"), over5=("over5", "sum")).reset_index()
    return table


def fold_task(name: str) -> dict:
    frame = pd.read_parquet(KIT_PRIOR / "data" / name / "test.parquet")
    if set(frame["cell_id"]) & build.lockbox_cell_ids():
        raise ValueError(f"{name}: lockbox cell among the held-out cells")
    cells = protocol.cells_from_frame(frame)
    weights = {m: json.loads((KIT_PRIOR / "weights" / f"{m}__{name}.json").read_text(encoding="utf-8")) for m in ("A", "base")}
    result = {"fold": name, "horizon": {}, "macro": {}, "permutation": []}
    reference, finals = None, None
    for model in ("base", "A"):
        recs, descriptors = replay(weights[model], cells)
        result["horizon"][model] = horizon_table(recs).to_dict("records")
        result["macro"][model] = records.macro_mae(recs)
        if model == "A":
            reference, finals = result["macro"]["A"], descriptors
    names = sorted(cells)
    for index, descriptor_name in enumerate(STRESS):
        for repeat in range(REPEATS):
            rng = np.random.default_rng([FOLDS.index(name), index, repeat])
            shuffled = list(rng.permutation(names))
            if all(a == b for a, b in zip(names, shuffled)):
                shuffled = shuffled[1:] + shuffled[:1]
            recs, _ = replay(weights["A"], cells, (index, dict(zip(names, shuffled))), finals)
            result["permutation"].append({"fold": name, "descriptor": descriptor_name, "repeat": repeat, "mae_reference": reference,
                                          "mae_permuted": records.macro_mae(recs)})
    return result


def run(workers: int) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fold_task, name): name for name in FOLDS}
        for done, future in enumerate(as_completed(futures), 1):
            result = future.result()
            results.append(result)
            print(f"[{done}/{len(FOLDS)}] {result['fold']}: base {result['macro']['base']:.4f}  A {result['macro']['A']:.4f}", flush=True)
    for model in ("base", "A"):
        parts = [pd.DataFrame(r["horizon"][model]) for r in results]
        pooled = pd.concat(parts).groupby("horizon_class", observed=False, sort=False).sum().reindex(LABELS).reset_index()
        pooled.to_csv(CACHE / f"horizon_{model}.csv", index=False)
    pd.DataFrame([row for r in results for row in r["permutation"]]).to_csv(CACHE / "permutation.csv", index=False)
    pd.DataFrame([{"fold": r["fold"], "mae_base": r["macro"]["base"], "mae_A": r["macro"]["A"]} for r in sorted(results, key=lambda r: r["fold"])]).to_csv(
        CACHE / "folds.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8)
    run(parser.parse_args().workers)


if __name__ == "__main__":
    main()
