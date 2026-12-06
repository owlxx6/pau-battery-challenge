"""Per-pair replay of the organizers' scoring loop: every (cell, origin, target) prediction, not only the per-cell MAE.

Same loop as src.forecast.protocol.replay (origins every 8 rows, targets every 8 rows after the origin, kept when their EFC exceeds
the origin's). Its macro MAE is compared with the official evaluate_future_soh.py report by the callers (tolerance 1e-6).
"""
import copy
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecast import protocol
from src.forecast.schema import FEATURES, TARGET


def load_submission(folder: Path, weights: Path):
    """(module, model) of a submission folder, with the given weights file instead of weights.json."""
    submission = folder / "submission.py"
    sys.path.insert(0, str(folder))
    try:
        name = f"defense_submission_{abs(hash((str(submission), str(weights))))}"
        spec = importlib.util.spec_from_file_location(name, submission)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        from src.forecast.common import load_json
        model = module.Model(load_json(weights)) if not hasattr(module, "OODAdapter") else _hybrid_model(module, load_json(weights))
    finally:
        sys.path.remove(str(folder))
    return module, model


def _hybrid_model(module, weights: dict):
    detector = module.OODAdapter(weights["ood"]) if "ood" in weights else None
    return module.Model(weights, detector)


def replay_pairs(module, model, cells: dict[str, pd.DataFrame], origin_stride: int = 8, target_stride: int = 8) -> pd.DataFrame:
    """One row per (cell, origin, target): EFC, horizon, true and predicted SoH, absolute error, and the route of a hybrid."""
    rows = []
    for name, frame in cells.items():
        efc, truth = frame["EFC"].to_numpy(float), frame[TARGET].to_numpy(float)
        history = frame[FEATURES]
        state = copy.deepcopy(model)
        for origin in range(0, len(frame), origin_stride):
            targets = np.arange(origin + target_stride, len(frame), target_stride)
            targets = targets[efc[targets] > efc[origin]]
            if not targets.size:
                continue
            predicted = np.asarray(module.predict(state, history.iloc[: origin + 1], efc[targets]), float)
            route = getattr(state, "out_of_domain", None)
            rows.append(pd.DataFrame({
                "cell_id": name, "domain": frame["domain_id"].iloc[0].removeprefix("domain_")[:4], "origin_row": origin,
                "origin_efc": efc[origin], "target_efc": efc[targets], "horizon_efc": efc[targets] - efc[origin],
                "soh_true": truth[targets], "soh_pred": predicted,
                "route": "" if route is None else ("power_law" if route else "residual_ml"),
            }))
    pairs = pd.concat(rows, ignore_index=True)
    pairs["abs_error"] = (pairs["soh_pred"] - pairs["soh_true"]).abs()
    return pairs


def macro_mae(pairs: pd.DataFrame) -> float:
    return float(pairs.groupby("cell_id")["abs_error"].mean().mean())


def load_cells(test_parquet: Path) -> dict[str, pd.DataFrame]:
    return protocol.cells_from_frame(pd.read_parquet(test_parquet))
