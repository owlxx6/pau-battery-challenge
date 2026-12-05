"""Train the forecast submissions and assemble self-contained folders (code + weights), one command:

    python -m src.forecast.build --data data/raw/daher/train.parquet --kit data/raw/daher/kit --out results/forecast/submissions

For every submission and every split (v1, v2, final) the weights are fitted on that split's TRAINING cells only and written as
weights_<split>.json; weights.json is the 'final' fit (all cells). src.forecast.score picks weights_v1 / weights_v2 itself when it
scores a folder, so a validation number never comes from weights that saw its cells.
mean_rate is the organizers' own submission.py (copied unmodified from --kit), refitted per split with their formula.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import pandas as pd

from src.forecast import fitting, ood, ood_stress, protocol
from src.forecast.validation import FIXED_SETS, lockbox_split, split_cells

CODE = Path(__file__).resolve().parent
MODELS = ["mean_rate", "anchor_only", "per_cell_rate", "power_law", "residual_ml"]
HELPERS = {
    "residual_ml": ["power_law.py"],
    "hybrid": ["power_law.py", "residual_ml.py"],
}
DETECTORS = ["knn_prefix", "stress_knn"]  # the detector of ood.py (PR #14) and the pre-registered one of ood_stress.py
DEFAULT_DETECTOR = "knn_prefix"


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def lockbox_cell_ids() -> set[str]:
    """The committed lockbox cells (configs/validation_cells/lockbox.json)."""
    manifest = json.loads((FIXED_SETS / "lockbox.json").read_text(encoding="utf-8"))
    return {cell for cells in manifest["domains"].values() for cell in cells}


def fit_detector(train_cells: dict[str, pd.DataFrame], detector: str = DEFAULT_DETECTOR) -> dict:
    """Weights of the hybrid's detector. The stress detector never sees the lockbox cells, whatever the split."""
    if detector == "stress_knn":
        lockbox = lockbox_cell_ids()
        return ood_stress.fit({name: frame for name, frame in train_cells.items() if name not in lockbox})
    if detector != "knn_prefix":
        raise ValueError(f"unknown detector {detector!r}: expected one of {DETECTORS}")
    return ood.fit(train_cells)


def assemble(out: Path, kit: Path, models: list[str]) -> dict[str, Path]:
    folders = {}
    for name in models:
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        if name == "mean_rate":
            shutil.copy(kit / "submissions" / "mean_rate" / "submission.py", folder / "submission.py")
            shutil.copy(kit / "submissions" / "mean_rate" / "requirements.txt", folder / "requirements.txt")
        else:
            shutil.copy(CODE / "candidates" / f"{name}.py", folder / "submission.py")
            shutil.copy(CODE / "common.py", folder / "common.py")
            for helper in HELPERS.get(name, []):
                shutil.copy(CODE / "candidates" / helper, folder / helper)
            if name == "hybrid":
                shutil.copy(CODE / "ood.py", folder / "ood.py")
                shutil.copy(CODE / "ood_stress.py", folder / "ood_stress.py")
            (folder / "requirements.txt").write_text("numpy\n", encoding="utf-8")
        folders[name] = folder
    return folders


def train_split(split: str, train_cells: dict[str, pd.DataFrame], models: list[str], log=print,
                detector: str = DEFAULT_DETECTOR) -> dict[str, dict]:
    """Weights of every requested model for one split (`detector`: the detector the hybrid carries)."""
    if detector == "stress_knn":
        locked = lockbox_cell_ids()
        train_cells = {name: frame for name, frame in train_cells.items() if name not in locked}
    weights: dict[str, dict] = {}
    if "mean_rate" in models:
        weights["mean_rate"] = {"rate_points_per_efc": fitting.fit_mean_rate(train_cells)}
    if any(m in models for m in ("per_cell_rate", "power_law", "residual_ml", "hybrid")):
        entries = fitting.prior_entries(train_cells)
        log(f"  prior table: {len(entries)} of {len(train_cells)} training cells (>= {fitting.MIN_CHECKUPS_PRIOR} check-ups)")
        power = fitting.tune_power_law(train_cells, entries, log)
        names = list(entries)
        if "power_law" in models or "residual_ml" in models:
            weights["power_law"] = power
        if "per_cell_rate" in models:
            weights["per_cell_rate"] = fitting.tune_per_cell_rate(train_cells, entries, power["prior"]["bandwidth"], log)
        if "residual_ml" in models or "hybrid" in models:
            residual = fitting.fit_residual(train_cells, power, names, log=log)
            if "residual_ml" in models:
                weights["residual_ml"] = residual
            if "hybrid" in models:
                weights["hybrid"] = {**residual, "ood": fit_detector(train_cells, detector)}
    return weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="train.parquet")
    parser.add_argument("--kit", type=Path, required=True, help="folder with submissions/mean_rate/ of the organizers' kit (copied, never modified)")
    parser.add_argument("--out", type=Path, default=Path("results/forecast/submissions"))
    parser.add_argument("--models", nargs="+", default=MODELS, choices=[*MODELS, "hybrid"])
    parser.add_argument("--splits", nargs="+", default=["v1", "v2", "final"], choices=["v1", "v2", "final", "lockbox"],
                        help="lockbox fits on v1 training cells with the committed lockbox cells removed")
    parser.add_argument("--detector", default=DEFAULT_DETECTOR, choices=DETECTORS, help="detector carried by the hybrid weights")
    args = parser.parse_args()

    train = pd.read_parquet(args.data)
    cells = protocol.cells_from_frame(train)
    splits = split_cells(train)
    if "lockbox" in args.splits:
        splits["lockbox"] = lockbox_split(train, splits)
    folders = assemble(args.out, args.kit, args.models)
    for split in args.splits:
        started = time.perf_counter()
        print(f"split {split}: fitting on {len(splits[split]['train'])} training cells")
        weights = train_split(split, {n: cells[n] for n in splits[split]["train"]}, args.models, detector=args.detector)
        for name in args.models:
            if name not in weights:  # anchor_only has nothing to fit
                continue
            payload = weights[name]
            write_json(folders[name] / f"weights_{split}.json", payload)
            if split == "final":
                write_json(folders[name] / "weights.json", payload)
        print(f"split {split} done in {time.perf_counter() - started:.0f} s")
    print(f"folders in {args.out}: {', '.join(args.models)}")


if __name__ == "__main__":
    main()
