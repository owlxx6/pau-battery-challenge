"""Cell-level splits only: a cell is never split between train and test."""
import itertools
import random
from math import comb


def leave_one_cell_out(cells: list[str]) -> list[tuple[list[str], list[str]]]:
    return [([c for c in cells if c != test], [test]) for test in cells]


def grouped_kfold(cells: list[str], k: int, seed: int = 0) -> list[tuple[list[str], list[str]]]:
    if not 2 <= k <= len(cells):
        raise ValueError(f"k must be in [2, {len(cells)}], got {k}")
    shuffled = sorted(cells)
    random.Random(seed).shuffle(shuffled)
    folds = [shuffled[i::k] for i in range(k)]
    return [([c for c in cells if c not in fold], sorted(fold)) for fold in folds]


def make_splits(cells: list[str], split_config: dict) -> list[tuple[list[str], list[str]]]:
    kind = split_config.get("kind", "loco")
    if kind == "loco":
        return leave_one_cell_out(cells)
    if kind == "group_kfold":
        return grouped_kfold(cells, split_config["k"], split_config.get("seed", 0))
    if kind == "fixed":
        test = split_config["test_cells"]
        return [([c for c in cells if c not in test], list(test))]
    raise ValueError(f"unknown split kind {kind!r}")


def k_cell_subsets(train_cells: list[str], ks: list[int], repeats: int, seed: int = 0) -> dict[int, list[list[str]]]:
    """For each k, up to `repeats` distinct random subsets of k training cells.

    If C(n, k) <= repeats every combination is returned (no randomness needed).
    The test set is fixed by the caller; only the training pool is subsampled.
    """
    rng = random.Random(seed)
    pool = sorted(train_cells)
    subsets = {}
    for k in ks:
        if not 1 <= k <= len(pool):
            continue
        if comb(len(pool), k) <= repeats:
            subsets[k] = [list(s) for s in itertools.combinations(pool, k)]
            continue
        chosen: set[tuple[str, ...]] = set()
        while len(chosen) < repeats:
            chosen.add(tuple(sorted(rng.sample(pool, k))))
        subsets[k] = [list(s) for s in sorted(chosen)]
    return subsets
