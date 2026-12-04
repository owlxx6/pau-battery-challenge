"""Local validation sets built from WHOLE train cells, in the format of the organizers' scorer (schema.json + test.parquet).

    python -m src.forecast.validation --data data/raw/daher/train.parquet --schema data/raw/daher/kit/schema.json --out data/valid

v1: 20% of the cells of every domain (at least 1), fixed seed. v2: domain holdout, every domain but the largest is held out and
models are fitted on the largest domain only. Nothing here is committed (data/ is git-excluded). cells.json lists the cells.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 0
V1_FRACTION = 0.2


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="train.parquet")
    parser.add_argument("--schema", type=Path, required=True, help="the organizers' schema.json")
    parser.add_argument("--out", type=Path, default=Path("data/valid"))
    args = parser.parse_args()
    write_validation(args.data, args.schema, args.out)


if __name__ == "__main__":
    main()
