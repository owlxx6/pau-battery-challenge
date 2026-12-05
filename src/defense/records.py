"""Per-forecast records of a build folder on a validation split, checked against the organizers' scorer.

The loop is the scorer's own (src.forecast.protocol.replay: origins every 8 rows, targets every 8 rows after the origin, kept when their
EFC exceeds the origin's), but every forecast is kept instead of one MAE per cell: cell, domain, row and EFC of the origin, horizon (target
EFC minus origin EFC), true and predicted SoH, absolute error. The submission runs as src.forecast.score runs it, from a temporary copy of
the build folder with weights_<split>.json as weights.json, so a validation number never comes from weights that saw its cells. The run
fails when the macro MAE or the number of forecasts differs from the organizers' evaluate_future_soh.py report (tolerance 1e-6).
Read-only on the models, the scorer and the build folders.
"""
import copy
import importlib.util
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecast import protocol, score
from src.forecast.schema import FEATURES, TARGET

TOLERANCE = 1e-6


def short_domain(domain_id: str) -> str:
    """'domain_b346a28175ee4f3c' -> 'b346'."""
    return domain_id.removeprefix("domain_")[:4]


@contextmanager
def submission_for(folder: Path, split: str):
    """submission.py of a temporary copy of `folder` whose weights.json is weights_<split>.json (what src.forecast.score.evaluate runs)."""
    weights = folder / f"weights_{split}.json"
    if not weights.is_file():
        raise FileNotFoundError(f"{weights}: build the submissions first (python -m src.forecast.build)")
    with tempfile.TemporaryDirectory(prefix="defence_") as tmp:
        copy_dir = Path(tmp) / folder.name
        shutil.copytree(folder, copy_dir, ignore=shutil.ignore_patterns("__pycache__", "weights_*.json"))
        shutil.copy(weights, copy_dir / "weights.json")
        yield copy_dir / "submission.py"


def load_submission(submission: Path):
    """(module, model) of a submission file, as the organizers' worker does: its folder on the path, then load_model()."""
    sys.path.insert(0, str(submission.parent))
    try:
        spec = importlib.util.spec_from_file_location(f"defence_submission_{abs(hash(str(submission)))}", submission)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, module.load_model()
    finally:
        sys.path.remove(str(submission.parent))


def replay_records(module, model, cells: dict[str, pd.DataFrame], origin_stride: int = 8, target_stride: int = 8) -> tuple[pd.DataFrame, dict[str, str]]:
    """(one row per forecast, route of every cell). The route is that of a hybrid at the end of the cell ('' for any other model)."""
    columns: dict[str, list] = {key: [] for key in ("cell_id", "domain", "origin_row", "origin_efc", "horizon", "soh_true", "soh_pred")}
    routes: dict[str, str] = {}
    for name, frame in cells.items():
        efc, truth = frame["EFC"].to_numpy(float), frame[TARGET].to_numpy(float)
        history, state, domain = frame[FEATURES], copy.deepcopy(model), short_domain(frame["domain_id"].iloc[0])
        for origin in range(0, len(frame), origin_stride):
            targets = np.arange(origin + target_stride, len(frame), target_stride)
            targets = targets[efc[targets] > efc[origin]]
            if not targets.size:
                continue
            predicted = np.asarray(module.predict(state, history.iloc[: origin + 1], efc[targets]), float)
            count = targets.size
            columns["cell_id"].append(np.full(count, name))
            columns["domain"].append(np.full(count, domain))
            columns["origin_row"].append(np.full(count, origin))
            columns["origin_efc"].append(np.full(count, efc[origin]))
            columns["horizon"].append(efc[targets] - efc[origin])
            columns["soh_true"].append(truth[targets])
            columns["soh_pred"].append(predicted)
        route = getattr(state, "out_of_domain", None)
        routes[name] = "" if route is None else ("power_law" if route else "residual_ml")
    records = pd.DataFrame({key: np.concatenate(parts) for key, parts in columns.items()})
    records["abs_error"] = (records["soh_pred"] - records["soh_true"]).abs()
    return records, routes


def macro_mae(records: pd.DataFrame) -> float:
    """Mean over cells of the mean absolute error of the cell: the organizers' score."""
    return float(records.groupby("cell_id")["abs_error"].mean().mean())


def check_against_official(records: pd.DataFrame, official: dict, label: str) -> float:
    """The replay must give the official macro MAE and the official number of forecasts."""
    macro = macro_mae(records)
    if abs(macro - official["mae_macro"]) > TOLERANCE or len(records) != official["pairs"]:
        raise RuntimeError(f"{label}: the per-forecast replay gives {macro:.9f} over {len(records)} forecasts, the official scorer "
                           f"{official['mae_macro']:.9f} over {official['pairs']}")
    return macro


def checked_records(folder: Path, split: str, evaluator: Path, valid: Path) -> tuple[pd.DataFrame, dict[str, str], dict]:
    """(records, routes, official row of src.forecast.score.evaluate) of one build folder on one split."""
    official = score.evaluate(folder, split, evaluator, valid)
    with submission_for(folder, split) as submission:
        module, model = load_submission(submission)
        records, routes = replay_records(module, model, protocol.cells_from_frame(pd.read_parquet(valid / split / "test.parquet")))
    check_against_official(records, official, f"{folder.name}/{split}")
    return records, routes, official
