"""Score submission folders on the local validation sets v1 and v2 in one command, with THEIR scorer.

    python -m src.forecast.score results/forecast/submissions/*

For each folder and each split: the folder is copied to a temp directory (weights_<split>.json becomes weights.json when it exists,
so a validation number never comes from weights that saw its cells), then the organizers' unmodified evaluate_future_soh.py is run
on data/valid/<split> (schema.json + test.parquet) with the submission as its worker. Official numbers: MAE macro cell, MAE per
domain, prediction seconds. The error by horizon bucket is not in their report, so it comes from an in-process replay of the same loop
(src.forecast.protocol); its macro MAE is checked against theirs and the run fails if they differ.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.forecast import build, protocol

BUCKET_COLUMNS = [f"mae_{label}" for label, _, _ in protocol.BUCKETS]
TOLERANCE = 1e-6
FINAL_AUDIT = Path(__file__).resolve().parents[2] / "results" / "forecast" / "final-runs.jsonl"


def short(domain: str) -> str:
    return domain.removeprefix("domain_")[:4]


def is_lockbox(valid_dir: Path, parquet: Path | None = None) -> bool:
    if "lockbox" in {valid_dir.name.casefold(), valid_dir.resolve().name.casefold()}:
        return True
    parquet = parquet or valid_dir / "test.parquet"
    return parquet.is_file() and not build.lockbox_cell_ids().isdisjoint(
        pd.read_parquet(parquet, columns=["cell_id"]).cell_id.unique()
    )


def require_final(valid_dir: Path, final: bool, parquet: Path | None = None) -> None:
    if not final and is_lockbox(valid_dir, parquet):
        raise ValueError("lockbox is reserved for final evaluation. Pass --final to the score command.")


def audit_final(event: str, **fields) -> None:
    entry = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), "event": event, **fields}
    FINAL_AUDIT.parent.mkdir(parents=True, exist_ok=True)
    with FINAL_AUDIT.open("ab", buffering=0) as stream:
        stream.write((json.dumps(entry) + "\n").encode("utf-8"))


def run_official(evaluator: Path, valid_dir: Path, submission: Path, report: Path, worker_python: str | None = None,
                 *, final: bool = False) -> dict:
    """The scorer's main process runs here; the worker (the submission) runs under worker_python, this interpreter by default."""
    require_final(valid_dir, final)
    if final:
        audit_final("official_attempt", validation=str(valid_dir.resolve()), submission=str(submission.resolve()))
    command = [sys.executable, "-I", "-B", str(evaluator), "--data-dir", str(valid_dir), "--report", str(report), "--",
               str(worker_python or sys.executable), "-I", "-B", str(evaluator), "--worker", str(submission)]
    # -I makes the worker ignore PYTHONIOENCODING, so its (French) console output is not UTF-8: decode leniently, it is only a log
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", env=os.environ)
    if result.returncode:
        raise RuntimeError(f"official scorer failed on {submission}:\n{result.stderr[-3000:]}")
    return json.loads(report.read_text(encoding="utf-8"))


def replay_folder(submission: Path, test_parquet: Path, *, final: bool = False) -> dict:
    """In-process replay of the same loop on the same cells: error by horizon bucket."""
    require_final(test_parquet.parent, final, test_parquet)
    sys.path.insert(0, str(submission.parent))
    try:
        spec = importlib.util.spec_from_file_location(f"submission_{abs(hash(str(submission)))}", submission)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        model = module.load_model()
    finally:
        sys.path.remove(str(submission.parent))

    def make(_name: str):
        state = copy.deepcopy(model)
        return lambda history, targets: module.predict(state, history, targets)

    cells = protocol.cells_from_frame(pd.read_parquet(test_parquet))
    return protocol.summarize(protocol.replay(make, cells))


def evaluate(folder: Path, split: str, evaluator: Path, valid: Path, *, final: bool = False) -> dict:
    valid_dir = valid / split
    require_final(valid_dir, final)
    if split == "smoke":
        raise ValueError("use the smoke command path for an execution check without metrics")
    lockbox = is_lockbox(valid_dir)
    weights = folder / ("weights_lockbox.json" if lockbox else f"weights_{split}.json")
    fitted = folder.name in {"mean_rate", "per_cell_rate", "power_law", "residual_ml", "hybrid"} or (folder / "weights.json").is_file()
    if (lockbox or (split in ("v1", "v2") and fitted)) and not weights.is_file():
        raise FileNotFoundError(f"{weights}: held-out scoring requires weights fitted without the validation cells")
    with tempfile.TemporaryDirectory(prefix="forecast_score_") as tmp:
        copy_dir = Path(tmp) / folder.name
        shutil.copytree(folder, copy_dir, ignore=shutil.ignore_patterns("__pycache__", "weights_*.json"))
        if weights.is_file():
            shutil.copy(weights, copy_dir / "weights.json")
        official = run_official(evaluator, valid_dir, copy_dir / "submission.py", Path(tmp) / "report.json", final=final)
        replay = replay_folder(copy_dir / "submission.py", valid_dir / "test.parquet", final=final)
    if abs(official["mae_macro_cell_pts"] - replay["mae_macro"]) > TOLERANCE or official["n_pairs"] != replay["pairs"]:
        raise RuntimeError(f"{folder.name}/{split}: the replay ({replay['mae_macro']:.9f}, {replay['pairs']} pairs) differs from the official "
                           f"scorer ({official['mae_macro_cell_pts']:.9f}, {official['n_pairs']} pairs)")
    row = {"submission": folder.name, "split": split, "mae_macro": official["mae_macro_cell_pts"], "predict_s": official["inference_seconds"],
           "cells": official["n_cells"], "origins": official["n_origins"], "pairs": official["n_pairs"]}
    row.update({f"dom_{short(k)}": v for k, v in official["mae_by_domain_pts"].items()})
    row.update({column: replay[column] for column in BUCKET_COLUMNS})
    return row


def smoke(folder: Path, evaluator: Path, valid: Path, *, final: bool = False) -> None:
    with tempfile.TemporaryDirectory(prefix="forecast_smoke_") as tmp:
        copy_dir = Path(tmp) / folder.name
        shutil.copytree(folder, copy_dir, ignore=shutil.ignore_patterns("__pycache__", "weights_*.json"))
        report = run_official(evaluator, valid / "smoke", copy_dir / "submission.py", Path(tmp) / "report.json", final=final)
    print(f"{folder.name} / smoke: finite forecasts on {report['n_cells']} cells ({report['inference_seconds']:.1f} s)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path, help="submission folders (submission.py, requirements.txt, weights[_split].json)")
    parser.add_argument("--splits", nargs="+", default=["v1", "v2"])
    parser.add_argument("--evaluator", type=Path, default=Path("data/raw/daher/kit/evaluate_future_soh.py"),
                        help="the organizers' evaluate_future_soh.py (a copy is fine, never modified)")
    parser.add_argument("--valid", type=Path, default=Path("data/valid"))
    parser.add_argument("--baseline", default="mean_rate", help="submission name the deltas are computed against")
    parser.add_argument("--out", type=Path, help="results folder (default results/forecast, or results/forecast/lockbox for final lockbox scores)")
    parser.add_argument("--final", action="store_true", help="authorize a final score run and append it to final-runs.jsonl")
    args = parser.parse_args()
    if args.final:
        audit_final("invocation", validation_root=str(args.valid.resolve()), splits=args.splits,
                    submissions=[str(folder.resolve()) for folder in args.folders])
    for split in args.splits:
        try:
            require_final(args.valid / split, args.final)
        except ValueError as error:
            parser.error(str(error))
    if args.out is None:
        args.out = FINAL_AUDIT.parent / "lockbox" if any(is_lockbox(args.valid / split) for split in args.splits) else Path("results/forecast")
    if "smoke" in args.splits and args.splits != ["smoke"]:
        parser.error("score smoke on its own. It reports only execution and timing for quick checks.")
    if not args.evaluator.exists():
        raise SystemExit(f"{args.evaluator} not found: copy the organizers' evaluate_future_soh.py there (or pass --evaluator)")
    if args.splits == ["smoke"]:
        for folder in args.folders:
            smoke(folder, args.evaluator, args.valid, final=args.final)
        return
    digest = hashlib.sha256(args.evaluator.read_bytes()).hexdigest()[:12]

    rows = []
    for folder in args.folders:
        for split in args.splits:
            rows.append(evaluate(folder, split, args.evaluator, args.valid, final=args.final))
            print(f"  {folder.name} / {split}: {rows[-1]['mae_macro']:.3f} points, predict {rows[-1]['predict_s']:.1f} s", flush=True)
    table = pd.DataFrame(rows)
    base = table[table.submission == args.baseline].set_index("split")["mae_macro"]
    table["vs_baseline_pts"] = table["mae_macro"] - table["split"].map(base)
    table["vs_baseline_pct"] = 100 * table["vs_baseline_pts"] / table["split"].map(base)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "scores.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.float_format", lambda v: f"{v:.3f}"):
        text = []
        for split in args.splits:
            sub = table[table.split == split].sort_values("mae_macro")
            text += [f"\n== {split}: {int(sub.cells.iloc[0])} held-out cells, {int(sub.pairs.iloc[0]):,} pairs; official scorer sha256 {digest} ==",
                     sub[["submission", "mae_macro", "vs_baseline_pts", "vs_baseline_pct", *BUCKET_COLUMNS, "predict_s"]].to_string(index=False),
                     "per domain (official):",
                     sub[["submission", *[c for c in sub.columns if c.startswith("dom_")]]].to_string(index=False)]
    summary = "\n".join(text)
    (args.out / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
