"""Local validation sets built from WHOLE train cells, in the format of the organizers' scorer (schema.json + test.parquet).

    python -m src.forecast.validation --data data/raw/daher/train.parquet --schema data/raw/daher/kit/schema.json --out data/valid

v1: 20% of the cells of every domain (at least 1), fixed seed. v2: domain holdout, every domain but the largest is held out and
models are fitted on the largest domain only. Nothing here is committed (data/ is git-excluded). cells.json lists the cells.
"""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 0
V1_FRACTION = 0.2
FIXED_SETS = Path(__file__).resolve().parents[2] / "configs" / "validation_cells"


def split_cells(train: pd.DataFrame, seed: int = SEED) -> dict[str, dict[str, list[str]]]:
    """split name -> {"train": cell ids to fit on, "valid": cell ids held out}. 'final' fits on everything (no validation)."""
    by_domain = train.groupby("domain_id").cell_id.unique()
    everything = sorted(train.cell_id.unique())
    rng = np.random.default_rng(seed)
    v1 = set()
    for _, ids in by_domain.items():
        v1 |= set(rng.choice(ids, size=max(1, int(round(V1_FRACTION * len(ids)))), replace=False))
    largest = by_domain.map(len).idxmax()
    v2 = {c for domain, ids in by_domain.items() if domain != largest for c in ids}
    return {"v1": {"train": [c for c in everything if c not in v1], "valid": sorted(v1)},
            "v2": {"train": [c for c in everything if c not in v2], "valid": sorted(v2)},
            "final": {"train": everything, "valid": []}}


def write_validation(train_path: Path, schema_path: Path, out: Path) -> dict[str, dict[str, list[str]]]:
    train = pd.read_parquet(train_path)
    splits = split_cells(train)
    for name in ("v1", "v2"):
        folder = out / name
        if folder.exists():
            raise SystemExit(f"{folder} already exists: remove it yourself to rebuild (nothing is overwritten)")
        folder.mkdir(parents=True)
        shutil.copy(schema_path, folder / "schema.json")
        train[train.cell_id.isin(splits[name]["valid"])].to_parquet(folder / "test.parquet", index=False)
        (folder / "cells.json").write_text(json.dumps(splits[name], indent=1), encoding="utf-8")
        print(f"{name}: {len(splits[name]['valid'])} validation cells, {len(splits[name]['train'])} training cells -> {folder}")
    return splits


def fixed_cell_ids(train: pd.DataFrame, name: str) -> set[str]:
    manifest_path = FIXED_SETS / f"{name}.json"
    if not manifest_path.is_file():
        raise ValueError(f"{name}: committed cell list is missing ({manifest_path})")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assigned = [(cell, domain) for domain, cells in manifest["domains"].items() for cell in cells]
    actual = train[["cell_id", "domain_id"]].drop_duplicates().set_index("cell_id")["domain_id"]
    selected = {cell for cell, _ in assigned}
    if not assigned or len(selected) != len(assigned) or not actual.index.is_unique or any(
        actual.get(cell) != domain for cell, domain in assigned
    ):
        raise ValueError(f"{name}: cell list contains missing, duplicate or incorrectly assigned cells")
    return selected


def lockbox_split(train: pd.DataFrame, splits: dict[str, dict[str, list[str]]]) -> dict[str, list[str]]:
    selected = fixed_cell_ids(train, "lockbox")
    v1 = splits["v1"]
    if not selected <= set(v1["train"]):
        raise ValueError("lockbox cells must be disjoint from v1 validation cells")
    if not selected.isdisjoint(splits["v2"]["valid"]):
        raise ValueError("lockbox cells must be disjoint from v2 validation cells")
    if not selected.isdisjoint(fixed_cell_ids(train, "smoke")):
        raise ValueError("lockbox cells must be disjoint from smoke cells")
    return {"train": [cell for cell in v1["train"] if cell not in selected], "valid": sorted(selected)}


def write_fixed_validation(train_path: Path, schema_path: Path, out: Path, name: str) -> None:
    train = pd.read_parquet(train_path)
    selected = lockbox_split(train, split_cells(train))["valid"] if name == "lockbox" else fixed_cell_ids(train, name)
    folder = out / name
    if folder.exists():
        raise FileExistsError(f"{folder} already exists")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{name}_", dir=out) as stage:
        staged = Path(stage) / name
        staged.mkdir()
        shutil.copyfile(schema_path, staged / "schema.json")
        train[train["cell_id"].isin(selected)].to_parquet(staged / "test.parquet", index=False)
        staged.rename(folder)
    print(f"{name}: {len(selected)} cells -> {folder}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="train.parquet")
    parser.add_argument("--schema", type=Path, required=True, help="the organizers' schema.json")
    parser.add_argument("--out", type=Path, default=Path("data/valid"))
    parser.add_argument("--fixed", choices=["smoke", "lockbox"], help="materialize a committed fixed cell set")
    args = parser.parse_args()
    if args.fixed:
        write_fixed_validation(args.data, args.schema, args.out, args.fixed)
    else:
        write_validation(args.data, args.schema, args.out)


if __name__ == "__main__":
    main()
