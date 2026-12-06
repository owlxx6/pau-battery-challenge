"""Scores computed per cell, then macro-averaged so long-lived cells do not dominate."""
from collections.abc import Callable

import numpy as np
import pandas as pd

# Hook for the organizers' metric: set with set_official_metric(fn), fn(y_true, y_pred) -> float.
OFFICIAL_METRIC: Callable[[np.ndarray, np.ndarray], float] | None = None


def set_official_metric(fn: Callable[[np.ndarray, np.ndarray], float] | None) -> None:
    global OFFICIAL_METRIC
    OFFICIAL_METRIC = fn


def regression_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    error = y_pred - y_true
    nonzero = np.abs(y_true) > 1e-9  # RUL = 0 at EOL would make MAPE infinite
    scores = {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mape": float(np.mean(np.abs(error[nonzero] / y_true[nonzero])) * 100) if nonzero.any() else np.nan,
        "bias": float(np.mean(error)),  # > 0 = over-estimation (optimistic SoH / RUL)
    }
    if OFFICIAL_METRIC is not None:
        scores["official"] = float(OFFICIAL_METRIC(y_true, y_pred))
    return scores


def per_cell_scores(predictions: pd.DataFrame) -> pd.DataFrame:
    """predictions: [cell_id, y_true, y_pred] -> one row of scores per cell."""
    rows = {cell: regression_scores(g["y_true"], g["y_pred"]) for cell, g in predictions.groupby("cell_id")}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("cell_id")


def macro_average(cell_scores: pd.DataFrame) -> dict[str, float]:
    return {name: float(value) for name, value in cell_scores.mean(numeric_only=True).items()}
