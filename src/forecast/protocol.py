"""In-process replay of the organizers' scoring loop, with the error split by horizon bucket.

For tuning and diagnostics only. Official numbers come from THEIR evaluate_future_soh.py (src.forecast.score runs it and checks
that this replay gives the same macro MAE). Loop, as in their scorer: per cell, origins at rows 0, s, 2s, ...; targets at rows
origin+s, origin+2s, ... kept when their EFC exceeds the origin's; the model gets the rows 0..origin and the target EFC.
"""
import time
from collections.abc import Callable

import numpy as np
import pandas as pd

from src.forecast.schema import FEATURES, TARGET

BUCKETS = [("<=50", 0.0, 50.0), ("50-200", 50.0, 200.0), ("200-500", 200.0, 500.0), (">500", 500.0, np.inf)]


def cells_from_frame(frame: pd.DataFrame, names=None) -> dict[str, pd.DataFrame]:
    """cell_id -> its rows sorted by point_index (all columns kept)."""
    frame = frame.sort_values(["cell_id", "point_index"], kind="stable")
    return {name: group.reset_index(drop=True) for name, group in frame.groupby("cell_id", sort=True) if names is None or name in names}


def replay(make_predictor: Callable[[str], Callable], cells: dict[str, pd.DataFrame], origin_stride: int = 8,
           target_stride: int = 8) -> pd.DataFrame:
    """make_predictor(cell_id) -> f(history_df, target_efc) -> SoH array, with fresh per-cell state. One row per cell."""
    rows = []
    for name, frame in cells.items():
        efc, truth = frame["EFC"].to_numpy(float), frame[TARGET].to_numpy(float)
        history = frame[FEATURES]
        predictor = make_predictor(name)
        errors, horizons, seconds, origins = [], [], 0.0, 0
        for origin in range(0, len(frame), origin_stride):
            targets = np.arange(origin + target_stride, len(frame), target_stride)
            targets = targets[efc[targets] > efc[origin]]
            if not targets.size:
                continue
            start = time.perf_counter()
            predicted = np.asarray(predictor(history.iloc[: origin + 1], efc[targets]), float)
            seconds += time.perf_counter() - start
            if predicted.shape != targets.shape or not np.isfinite(predicted).all():
                raise ValueError(f"cell {name}: one finite prediction per target is required")
            errors.append(np.abs(predicted - truth[targets]))
            horizons.append(efc[targets] - efc[origin])
            origins += 1
        if not errors:
            continue
        error, horizon = np.concatenate(errors), np.concatenate(horizons)
        row = {"cell_id": name, "domain_id": frame["domain_id"].iloc[0], "origins": origins, "pairs": len(error), "mae": float(error.mean()),
               "predict_s": seconds}
        for label, low, high in BUCKETS:
            inside = (horizon > low) & (horizon <= high)
            row[f"mae_{label}"] = float(error[inside].mean()) if inside.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(per_cell: pd.DataFrame) -> dict:
    """Macro over cells (each cell counts once, as in the official score), overall, per domain and per horizon bucket."""
    out = {"mae_macro": float(per_cell["mae"].mean()), "cells": len(per_cell), "origins": int(per_cell["origins"].sum()),
           "pairs": int(per_cell["pairs"].sum()), "predict_s": float(per_cell["predict_s"].sum())}
    out["by_domain"] = {k: float(v) for k, v in per_cell.groupby("domain_id")["mae"].mean().items()}
    for label, _, _ in BUCKETS:
        out[f"mae_{label}"] = float(per_cell[f"mae_{label}"].mean())  # NaN-skipping mean over the cells that have such pairs
    return out
