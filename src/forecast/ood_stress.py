"""Out-of-domain detector from causal stress descriptors. NumPy only: no pandas, no src import, public history columns only.

The variant is fixed in src/forecast/ood_stress_preregistration.txt. A cell is described by 7 numbers read from the first N_ROWS rows
of its history: the median temperature, state of charge, RMS current and rest fraction, and the hours spent hot, at high state of
charge and at high C-rate per equivalent full cycle. After a robust standardisation it is out of domain when its mean distance to
its K nearest training cells exceeds the PERCENTILE of the leave-one-cell-out distances of the training cells.

    weights = fit({cell_id: history table})                 # TRAINING cells only
    StressDetector(weights).classify(history)["is_ood"]     # history: the table the scorer passes (any length)
"""
import numpy as np

KIND = "stress_knn"
N_ROWS = 33  # the hybrid asks the detector once, at the first forecast with this many rows (its MIN_DETECTOR_ROWS)
K_NEIGHBORS = 3
PERCENTILE = 95.0
FEATURE_NAMES = ("t_mean", "soc_mean", "c_rate", "rest_fraction", "hot_hours_per_efc", "high_soc_hours_per_efc",
                 "high_c_rate_hours_per_efc")
MEDIAN_COLUMNS = ("t_mean", "soc_mean", "i_rms", "rest_fraction")  # c_rate is the median RMS current, the C-rate among the public columns
CUMULATIVE_COLUMNS = ("hot_hours_cumulative", "high_soc_hours_cumulative", "high_c_rate_hours_cumulative")
# Floors of the scale of each descriptor, in FEATURE_NAMES order: constant or near-constant training descriptors stay usable.
SCALE_FLOOR = np.array([1.0, 0.02, 0.05, 0.02, 0.1, 0.1, 0.1])


def _median(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(np.median(finite)) if len(finite) else np.nan


def describe(history) -> np.ndarray:
    """Descriptor (FEATURE_NAMES order) of the first N_ROWS rows of a history table; NaN when it cannot be computed.

    Nothing after row N_ROWS - 1 is read, so a cell gets the same descriptor whatever the length of the history it is asked with."""
    descriptor = np.full(len(FEATURE_NAMES), np.nan)
    if len(history) < N_ROWS:
        return descriptor
    first = {name: np.asarray(history[name], float)[:N_ROWS] for name in (*MEDIAN_COLUMNS, "EFC", *CUMULATIVE_COLUMNS)}
    descriptor[:len(MEDIAN_COLUMNS)] = [_median(first[name]) for name in MEDIAN_COLUMNS]
    efc = first["EFC"][-1]
    for position, name in enumerate(CUMULATIVE_COLUMNS, len(MEDIAN_COLUMNS)):
        hours = first[name][-1]
        if np.isfinite(efc) and efc >= 0 and np.isfinite(hours) and hours >= 0:
            descriptor[position] = np.log1p(hours / max(efc, 1.0))
    return descriptor


def _scores(query: np.ndarray, reference: np.ndarray, k: int, skip_self: bool = False) -> np.ndarray:
    """Mean distance from each query row to its k nearest reference rows; distance = RMS over the standardised dimensions."""
    distance = np.sqrt(np.mean((query[:, None, :] - reference[None, :, :]) ** 2, axis=2))
    if skip_self:  # query and reference are the same cells: a cell is not its own neighbour
        np.fill_diagonal(distance, np.inf)
    return np.partition(distance, k - 1, axis=1)[:, :k].mean(axis=1)


def fit_descriptors(descriptors, k: int = K_NEIGHBORS, percentile: float = PERCENTILE) -> dict:
    """JSON-ready weights from the descriptors of the TRAINING cells, one row per cell (rows with a NaN are left out)."""
    x = np.asarray(descriptors, float).reshape(-1, len(FEATURE_NAMES))
    x = x[np.isfinite(x).all(axis=1)]
    if len(x) < 2:
        raise ValueError("at least two training cells with a valid descriptor are needed")
    center = np.median(x, axis=0)
    scale = np.maximum(np.percentile(x, 75, axis=0) - np.percentile(x, 25, axis=0), SCALE_FLOOR)
    z = (x - center) / scale
    k = min(int(k), len(x) - 1)
    threshold = max(float(np.percentile(_scores(z, z, k, skip_self=True), percentile)), 1e-8)
    return {"kind": KIND, "version": 1, "feature_names": list(FEATURE_NAMES), "n_rows": N_ROWS, "k": k, "percentile": float(percentile),
            "center": center.tolist(), "scale": scale.tolist(), "reference_z": z.tolist(), "threshold": threshold, "n_train_cells": len(x)}


def fit(train_cells: dict) -> dict:
    """Weights fitted on TRAINING cells only, {cell_id: history table}. The caller (src.forecast.build) removes the lockbox cells."""
    return fit_descriptors([describe(frame) for _, frame in sorted(train_cells.items())])


def is_stress_weights(weights: dict) -> bool:
    return weights.get("kind") == KIND


class StressDetector:
    """Stateless inference from the weights: safe to call on different cells and on histories of any length."""

    def __init__(self, weights: dict) -> None:
        if not is_stress_weights(weights) or tuple(weights["feature_names"]) != FEATURE_NAMES or int(weights["n_rows"]) != N_ROWS:
            raise ValueError("incompatible stress detector weights")
        self.center = np.asarray(weights["center"], float)
        self.scale = np.asarray(weights["scale"], float)
        self.reference = np.asarray(weights["reference_z"], float)
        self.threshold = float(weights["threshold"])
        self.k = int(weights["k"])

    def score(self, descriptor: np.ndarray) -> float:
        z = ((np.asarray(descriptor, float) - self.center) / self.scale)[None, :]
        return float(_scores(z, self.reference, self.k)[0])

    def classify(self, history) -> dict:
        descriptor = describe(history)
        sufficient = bool(np.isfinite(descriptor).all())
        distance = self.score(descriptor) if sufficient else None
        return {"distance": distance, "threshold": self.threshold, "is_ood": bool(not sufficient or distance > self.threshold),
                "sufficient_history": sufficient,
                "features": {name: float(value) if np.isfinite(value) else None for name, value in zip(FEATURE_NAMES, descriptor)}}
