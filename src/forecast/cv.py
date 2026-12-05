"""Whole-cell cross-validation, leave-one-domain-out and the v1 / v2 splits of power_law candidates, on the organizers' scorer.

    python -m src.forecast.cv run --data data/raw/daher/train.parquet --kit data/raw/daher/kit --out results/forecast/cv \
        [--candidates power_law power_law_v2 power_law_v2_a_only power_law_v2_b_only] [--workers 18]
    python -m src.forecast.cv report --out results/forecast/cv

For every (candidate, fold): weights fitted on the fold's training cells only, a three-file submission folder built from them (the code
that would be handed in), the organizers' unmodified evaluate_future_soh.py on the held-out cells, and an in-process replay of the same
loop that must give the same macro MAE (1e-6) and the per-cell errors. Results go to <out>/results, one json per task, so a run can be
resumed. The decision rule is the one of src/forecast/power_law_v2_preregistration.txt, written before any result.
"""
import argparse
import copy
import importlib
import json
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecast import build, fitting, fitting_v2, package, protocol, score
from src.forecast.validation import split_cells

SEEDS, FOLDS = (0, 1, 2), 5
BASELINE = "power_law"
V1_REFERENCE, V2_REFERENCE = 5.1215, 4.2862          # official scores of power_law, quoted in the pre-registration
MIN_GAIN, MIN_WINS = 0.2, 8                           # decision rule (1) and (2)
CANDIDATES = {                                        # name -> (module that is packaged, options of its training)
    "power_law": ("power_law", {}),
    "power_law_v2": ("power_law_v2", {"ridge": True, "recent": True}),                # the pre-registered variant
    "power_law_v2_a_only": ("power_law_v2", {"ridge": True, "recent": False}),        # diagnostics only, never used for the decision
    "power_law_v2_b_only": ("power_law_v2", {"ridge": False, "recent": True}),
}
TOLERANCE = 1e-6


def short(domain: str) -> str:
    return domain.removeprefix("domain_")[:4]


# ---------------------------------------------------------------- folds
def domains_of(train: pd.DataFrame) -> pd.Series:
    return train.drop_duplicates("cell_id").set_index("cell_id")["domain_id"]


def cv_folds(train: pd.DataFrame, seeds=SEEDS, k: int = FOLDS) -> list[dict]:
    """k-fold over whole cells, stratified by domain. Per seed and per domain (domains sorted), the sorted cell ids are permuted with
    numpy default_rng(seed) and the i-th permuted cell goes to fold i mod k."""
    domain = domains_of(train)
    folds = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        assignment: dict[str, int] = {}
        for name in sorted(domain.unique()):
            ids = sorted(domain.index[domain == name])
            for i, cell in enumerate(rng.permutation(ids)):
                assignment[str(cell)] = i % k
        for fold in range(k):
            valid = sorted(cell for cell, assigned in assignment.items() if assigned == fold)
            folds.append({"name": f"cv_s{seed}_f{fold}", "kind": "cv", "train": sorted(set(assignment) - set(valid)), "valid": valid})
    return folds


def lodo_folds(train: pd.DataFrame) -> list[dict]:
    domain = domains_of(train)
    return [{"name": f"lodo_{short(name)}", "kind": "lodo", "train": sorted(domain.index[domain != name]), "valid": sorted(domain.index[domain == name])}
            for name in sorted(domain.unique())]


def split_folds(train: pd.DataFrame) -> list[dict]:
    splits = split_cells(train)
    return [{"name": name, "kind": "split", **splits[name]} for name in ("v1", "v2")]


def all_folds(train: pd.DataFrame) -> list[dict]:
    locked = build.lockbox_cell_ids()
    working = train.loc[~train.cell_id.isin(locked)]
    fixed = split_folds(train)  # reproduce the historical validation IDs before removing training cells
    for fold in fixed:
        if locked.intersection(fold["valid"]):
            raise ValueError(f"{fold['name']}: historical validation intersects the lockbox")
        fold["train"] = sorted(set(fold["train"]) - locked)
    return [*fixed, *lodo_folds(working), *cv_folds(working)]


def write_fold_data(train: pd.DataFrame, fold: dict, schema: Path, out: Path) -> Path:
    """schema.json + test.parquet of the held-out cells, in the format of the organizers' scorer."""
    folder = out / "data" / fold["name"]
    if (folder / "test.parquet").exists():
        ids = pd.read_parquet(folder / "test.parquet", columns=["cell_id"]).cell_id
        if set(ids) != set(fold["valid"]):
            raise ValueError(f"{folder}: cached validation cells differ. Use a fresh output directory.")
    else:
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy(schema, folder / "schema.json")
        train[train["cell_id"].isin(fold["valid"])].to_parquet(folder / "test.parquet", index=False)
    return folder


# ---------------------------------------------------------------- one task
def train_weights(candidate: str, cells: dict[str, pd.DataFrame]) -> dict:
    if candidate == BASELINE:  # the existing procedure, unchanged
        return fitting.tune_power_law(cells, fitting.prior_entries(cells), log=lambda *_: None)
    return fitting_v2.fit(cells, **CANDIDATES[candidate][1])


_CELLS: dict[str, dict[str, pd.DataFrame]] = {}


def load_cells(data: str) -> dict[str, pd.DataFrame]:
    if data not in _CELLS:
        _CELLS[data] = protocol.cells_from_frame(pd.read_parquet(data))
    return _CELLS[data]


def run_task(task: dict) -> dict:
    out, fold, candidate = Path(task["out"]), task["fold"], task["candidate"]
    validate_partition(fold)
    result_path = out / "results" / f"{candidate}__{fold['name']}.json"
    if result_path.exists():
        cached = json.loads(result_path.read_text(encoding="utf-8"))
        if cached.get("partition") != fold:
            raise ValueError(f"{result_path}: cached training/validation partition differs or is unknown. Use a fresh output directory.")
        return cached
    cells = load_cells(task["data"])
    started = time.perf_counter()
    weights = train_weights(candidate, {name: cells[name] for name in fold["train"]})
    train_seconds = time.perf_counter() - started
    weights_path = out / "weights" / candidate / f"{fold['name']}.json"
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    weights_path.write_text(json.dumps(weights), encoding="utf-8")
    module_name = CANDIDATES[candidate][0]
    with tempfile.TemporaryDirectory(prefix="cv_") as tmp:
        folder = package.assemble_folder(module_name, Path(tmp) / "submission", weights)
        official = score.run_official(Path(task["evaluator"]), Path(task["data_dir"]), folder / "submission.py", Path(tmp) / "report.json")
    module = importlib.import_module(f"src.forecast.candidates.{module_name}")
    replay = protocol.replay(lambda _cell: partial(module.predict, module.Model(copy.deepcopy(weights))), {name: cells[name] for name in fold["valid"]})
    if abs(replay["mae"].mean() - official["mae_macro_cell_pts"]) > TOLERANCE or int(replay["pairs"].sum()) != official["n_pairs"]:
        raise RuntimeError(f"{candidate}/{fold['name']}: replay {replay['mae'].mean():.9f} differs from the official {official['mae_macro_cell_pts']:.9f}")
    result = {"candidate": candidate, "fold": fold["name"], "kind": fold["kind"], "mae": official["mae_macro_cell_pts"],
              "by_domain": {short(k): v for k, v in official["mae_by_domain_pts"].items()}, "cells": official["n_cells"], "pairs": official["n_pairs"],
              "train_s": train_seconds, "predict_s": official["inference_seconds"],
              "per_cell": replay.assign(domain=[short(d) for d in replay["domain_id"]]).drop(columns=["domain_id"]).to_dict("records")}
    result["partition"] = fold
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result), encoding="utf-8")
    return result


def run(args: argparse.Namespace) -> None:
    train = pd.read_parquet(args.data)
    folds = [fold for fold in all_folds(train) if not args.only or fold["name"] in args.only]
    tasks = []
    for fold in folds:
        data_dir = write_fold_data(train, fold, args.kit / "schema.json", args.out)
        for candidate in args.candidates:
            tasks.append({"candidate": candidate, "fold": fold, "data": str(args.data), "data_dir": str(data_dir), "out": str(args.out),
                          "evaluator": str(args.kit / "evaluate_future_soh.py")})
    print(f"{len(tasks)} tasks ({len(folds)} folds x {len(args.candidates)} candidates) on {args.workers} workers", flush=True)
    started, done = time.perf_counter(), 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_task, task): task for task in tasks}
        for future in as_completed(futures):
            result, done = future.result(), done + 1
            print(f"  [{done}/{len(tasks)} {time.perf_counter() - started:5.0f} s] {result['candidate']:20s} {result['fold']:10s} MAE {result['mae']:.4f}", flush=True)


# ---------------------------------------------------------------- decision and report
def decide(base: dict, cand: dict) -> dict:
    """The pre-registered decision rule. base / cand: {"cv": 15 macro MAEs in the same fold order, "lodo": {domain: MAE}, "v1": MAE, "v2": MAE}."""
    gain = np.asarray(base["cv"], float) - np.asarray(cand["cv"], float)
    checks = {
        f"(1) CV mean gain >= {MIN_GAIN}": bool(gain.mean() >= MIN_GAIN),
        f"(2) CV wins >= {MIN_WINS}/{len(gain)}": bool((gain > 0).sum() >= MIN_WINS),
        "(3) LODO wins on every domain": bool(all(cand["lodo"][d] < base["lodo"][d] for d in base["lodo"])),
        f"(4a) v1 below {V1_REFERENCE}": bool(cand["v1"] < V1_REFERENCE),
        f"(4b) v2 not above {V2_REFERENCE}": bool(cand["v2"] <= V2_REFERENCE),
    }
    return {"gain_mean": float(gain.mean()), "gain_sd": float(gain.std(ddof=1)) if len(gain) > 1 else float("nan"), "wins": int((gain > 0).sum()),
            "folds": len(gain), "checks": checks, "accepted": all(checks.values())}


def validate_partition(fold: dict) -> None:
    if not fold or "train" not in fold or "valid" not in fold:
        raise ValueError("unverified CV partition: use a fresh output directory")
    train, valid = set(fold["train"]), set(fold["valid"])
    if train & valid or (train | valid) & build.lockbox_cell_ids():
        raise ValueError("overlapping or lockbox cells in study partition")


def load_results(out: Path) -> dict[str, dict[str, dict]]:
    results: dict[str, dict[str, dict]] = {}
    for path in sorted((out / "results").glob("*.json")):
        item = json.loads(path.read_text(encoding="utf-8"))
        validate_partition(item.get("partition", {}))
        results.setdefault(item["candidate"], {})[item["fold"]] = item
    return results


def collect(results: dict[str, dict[str, dict]], candidate: str) -> dict:
    by = results[candidate]
    cv = [by[name]["mae"] for name in sorted(by) if by[name]["kind"] == "cv"]
    lodo = {name.removeprefix("lodo_"): by[name]["mae"] for name in sorted(by) if by[name]["kind"] == "lodo"}
    return {"cv": cv, "lodo": lodo, "v1": by["v1"]["mae"], "v2": by["v2"]["mae"]}


def report(args: argparse.Namespace) -> None:
    results = load_results(args.out)
    if BASELINE not in results:
        raise SystemExit(f"no results for {BASELINE} in {args.out}")
    base = collect(results, BASELINE)
    lines = ["MAE macro of the held-out cells, organizers' scorer (SoH points, lower is better)", "",
             f"{'candidate':22s}{'v1':>8s}{'v2':>8s}{'CV mean':>9s}{'seed 0':>8s}{'seed 1':>8s}{'seed 2':>8s}" + "".join(f"{'LODO ' + d:>11s}" for d in base["lodo"]) + f"{'LODO mean':>11s}"]
    for candidate in results:
        row = collect(results, candidate)
        per_seed = [np.mean(row["cv"][i * FOLDS:(i + 1) * FOLDS]) for i in range(len(SEEDS))]
        lines.append(f"{candidate:22s}{row['v1']:8.4f}{row['v2']:8.4f}{np.mean(row['cv']):9.4f}" + "".join(f"{v:8.4f}" for v in per_seed)
                     + "".join(f"{row['lodo'][d]:11.4f}" for d in base["lodo"]) + f"{np.mean(list(row['lodo'].values())):11.4f}")
    summary = {}
    for candidate in results:
        if candidate == BASELINE:
            continue
        verdict = decide(base, collect(results, candidate))
        summary[candidate] = verdict
        lines += ["", f"{candidate} vs {BASELINE}: CV gain {verdict['gain_mean']:+.4f} +/- {verdict['gain_sd'] / np.sqrt(verdict['folds']):.4f} (s.e.), "
                  f"wins {verdict['wins']}/{verdict['folds']}", *(f"  {'PASS' if ok else 'FAIL'}  {name}" for name, ok in verdict["checks"].items()),
                  f"  => {'ACCEPTED' if verdict['accepted'] else 'REJECTED'}" + ("" if candidate == "power_law_v2" else " (diagnostic only, not a decision)")]
    text = "\n".join(lines)
    (args.out / "report.txt").write_text(text + "\n", encoding="utf-8")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--data", type=Path, default=Path("data/raw/daher/train.parquet"))
    run_parser.add_argument("--kit", type=Path, default=Path("data/raw/daher/kit"))
    run_parser.add_argument("--out", type=Path, default=Path("results/forecast/cv"))
    run_parser.add_argument("--candidates", nargs="+", default=list(CANDIDATES), choices=list(CANDIDATES))
    run_parser.add_argument("--workers", type=int, default=18)
    run_parser.add_argument("--only", nargs="*", help="run only these folds (names such as v1, lodo_e304, cv_s0_f0)")
    report_parser = sub.add_parser("report")
    report_parser.add_argument("--out", type=Path, default=Path("results/forecast/cv"))
    args = parser.parse_args()
    run(args) if args.command == "run" else report(args)


if __name__ == "__main__":
    main()
