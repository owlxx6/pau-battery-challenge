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

from src.forecast import fitting, ood, protocol
from src.forecast.validation import lockbox_split, split_cells

CODE = Path(__file__).resolve().parent
MODELS = ["mean_rate", "anchor_only", "per_cell_rate", "power_law", "residual_ml"]
HELPERS = {
    "residual_ml": ["power_law.py"],
    "hybrid": ["power_law.py", "residual_ml.py"],
}


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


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
            (folder / "requirements.txt").write_text("numpy\n", encoding="utf-8")
        folders[name] = folder
    return folders


def train_split(split: str, train_cells: dict[str, pd.DataFrame], models: list[str], log=print) -> dict[str, dict]:
    """Weights of every requested model for one split."""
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
                weights["hybrid"] = {**residual, "ood": ood.fit(train_cells)}
    return weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="train.parquet")
    parser.add_argument("--kit", type=Path, required=True, help="folder with submissions/mean_rate/ of the organizers' kit (copied, never modified)")
    parser.add_argument("--out", type=Path, default=Path("results/forecast/submissions"))
    parser.add_argument("--models", nargs="+", default=MODELS, choices=[*MODELS, "hybrid"])
    parser.add_argument("--splits", nargs="+", default=["v1", "v2", "final"], choices=["v1", "v2", "final", "lockbox"],
                        help="lockbox fits on v1 training cells with the committed lockbox cells removed")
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
        weights = train_split(split, {n: cells[n] for n in splits[split]["train"]}, args.models)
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
