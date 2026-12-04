"""Server-like check of packaged submission folders.

    python -m src.forecast.server_check submissions_final/power_law
        [--validation-weights results/forecast/submissions/power_law] [--python <interpreter>] [--reference results/forecast/scores.csv]

For every distinct requirements.txt: a fresh temporary venv, `pip install --only-binary=:all: -r requirements.txt` plus pandas (the
kit's worker imports it while the kit's own mean_rate asks for numpy only, so the server has to provide it), then the organizers'
unmodified evaluate_future_soh.py on data/valid/v1 and v2 with the submission run as worker by THAT venv (the scorer's main process,
which reads the parquet, stays in this environment). Two runs per split:
  all-cells weights: the folder as it is. It has seen the validation cells: not a score, it only has to run and be finite.
  validation weights: weights_<split>.json from --validation-weights swapped in. Must equal the score already recorded in --reference.
Exit status 1 when a run fails, is not finite, or differs from its reference.
"""
import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

from src.forecast import package, score

HARNESS_DEPENDENCIES = ["pandas"]
TOLERANCE = 1e-6
SPLITS = ["v1", "v2"]
STRICT_CANDIDATES = {"power_law", "hybrid"}
RETRIES = 4
RETRY_SECONDS = 8


def venv_python(directory: Path) -> Path:
    return directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def build_environment(python: str, directory: Path, requirements: Path) -> tuple[Path, str]:
    """Fresh venv from the submission's requirements.txt only (plus the scorer's own pandas), binary wheels only."""
    subprocess.run([python, "-m", "venv", str(directory)], check=True)
    interpreter = venv_python(directory)
    subprocess.run([str(interpreter), "-m", "pip", "install", "--disable-pip-version-check", "--only-binary=:all:",
                    "-r", str(requirements), *HARNESS_DEPENDENCIES], check=True)
    # Windows Smart App Control can block a freshly installed DLL on its first load ("application control policy"): it passes
    # once the DLL has been checked, so the import is retried. It also warms the venv up before the worker starts.
    for attempt in range(RETRIES):
        described = subprocess.run([str(interpreter), "-c", "import sys, numpy, pandas; print(f'python {sys.version.split()[0]}, numpy "
                                   "{numpy.__version__}, pandas {pandas.__version__}')"], capture_output=True, text=True, encoding="utf-8", errors="replace")
        if not described.returncode:
            break
        time.sleep(RETRY_SECONDS)
    else:
        raise SystemExit(f"the packages installed in the fresh venv do not import (after {RETRIES} tries):\n" + described.stderr[-1500:])
    return interpreter, described.stdout.strip()


def run_one(evaluator: Path, valid: Path, folder: Path, split: str, weights: Path | None, interpreter: Path) -> dict:
    with tempfile.TemporaryDirectory(prefix="server_check_run_", ignore_cleanup_errors=True) as tmp:
        copy = Path(tmp) / folder.name
        shutil.copytree(folder, copy)
        if weights is not None:
            shutil.copy(weights, copy / "weights.json")
        try:
            report = score.run_official(evaluator, valid / split, copy / "submission.py", Path(tmp) / "report.json", str(interpreter))
        except RuntimeError as error:
            return {"error": str(error)[-400:].replace("\n", " ")}
    return {"mae": report["mae_macro_cell_pts"], "predict_s": report["inference_seconds"]}


def verdict(run: dict, reference: float | None) -> tuple[str, bool]:
    if "error" in run:
        return f"FAILED: {run['error']}", False
    if not math.isfinite(run["mae"]):
        return "NOT FINITE", False
    if reference is None:
        return "ok (finite)", True
    difference = run["mae"] - reference
    return (f"matches reference {reference:.4f} (diff {difference:+.1e})" if abs(difference) <= TOLERANCE
            else f"DIFFERS from reference {reference:.9f} (diff {difference:+.1e})"), abs(difference) <= TOLERANCE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", type=Path, help="packaged submission folders")
    parser.add_argument("--python", default=sys.executable, help="interpreter the fresh venv is built from (e.g. 3.13 when the server may use another one)")
    parser.add_argument("--evaluator", type=Path, default=Path("data/raw/daher/kit/evaluate_future_soh.py"))
    parser.add_argument("--valid", type=Path, default=Path("data/valid"))
    parser.add_argument("--validation-weights", type=Path, help="folder with weights_v1.json / weights_v2.json (default results/forecast/submissions/<name>)")
    parser.add_argument("--reference", type=Path, default=Path("results/forecast/scores.csv"), help="scores already recorded by src.forecast.score")
    parser.add_argument("--out", type=Path, default=Path("results/forecast/server_check.txt"))
    parser.add_argument("--venv-dir", type=Path, help="keep the venv here (must not exist); default: a temporary one, removed afterwards")
    args = parser.parse_args()
    if not args.evaluator.exists():
        raise SystemExit(f"{args.evaluator} not found: copy the organizers' evaluate_future_soh.py there (or pass --evaluator)")
    reference = pd.read_csv(args.reference).set_index(["submission", "split"])["mae_macro"] if args.reference.exists() else None

    groups: dict[str, list[Path]] = {}
    for folder in args.folders:
        package.check_self_contained(folder)
        if folder.name in STRICT_CANDIDATES and any(
            not (folder / name).is_file() or (folder / name).is_symlink() for name in package.SUBMISSION_FILES
        ):
            raise SystemExit(f"{folder}: expected exactly three regular files: {', '.join(sorted(package.SUBMISSION_FILES))}")
        groups.setdefault((folder / "requirements.txt").read_text(encoding="utf-8"), []).append(folder)
    if args.venv_dir and (args.venv_dir.exists() or len(groups) > 1):
        raise SystemExit("--venv-dir must not exist and is only usable with folders that share one requirements.txt")

    lines, ok = [], True
    for requirements_text, folders in groups.items():
        with tempfile.TemporaryDirectory(prefix="server_check_venv_", ignore_cleanup_errors=True) as scratch:
            directory = args.venv_dir or Path(scratch) / "venv"
            interpreter, described = build_environment(args.python, directory, folders[0] / "requirements.txt")
            lines.append(f"fresh venv from requirements.txt ({' '.join(requirements_text.split())}) + {', '.join(HARNESS_DEPENDENCIES)}: {described}")
            print(lines[-1], flush=True)
            for folder in folders:
                validation = args.validation_weights or Path("results/forecast/submissions") / folder.name
                for split in SPLITS:
                    runs = [("all-cells weights (in-sample, only has to run)", None, None)]
                    split_weights = validation / f"weights_{split}.json"
                    known = reference.get((folder.name, split)) if reference is not None else None
                    if folder.name in STRICT_CANDIDATES:
                        if not split_weights.is_file():
                            raise SystemExit(f"missing validation weights: {split_weights}")
                        if known is None or not math.isfinite(known):
                            raise SystemExit(f"missing official reference for {folder.name}/{split} in {args.reference}")
                    if split_weights.is_file():
                        runs.append((f"{split} weights", split_weights, known))
                    for label, weights, known in runs:
                        run = run_one(args.evaluator, args.valid, folder, split, weights, interpreter)
                        text, passed = verdict(run, known)
                        ok &= passed
                        timing = f", predict {run['predict_s']:.1f} s" if "mae" in run else ""
                        mae = f"MAE {run['mae']:.6f}" if "mae" in run else "no score"
                        lines.append(f"  {folder.name} / {split} / {label}: {mae}{timing} -> {text}")
                        print(lines[-1], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nserver-like check: " + ("all runs pass" if ok else "PROBLEMS FOUND"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
