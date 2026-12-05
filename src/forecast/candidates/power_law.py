"""Submission power_law: SoH(e) = 100 - b * e^c fitted on the cell's check-ups, shrunk toward a prior learned on training cells.

Fit in log space, log(100 - SoH) = log b + c log e, as a Gaussian posterior: the prior (mean, covariance of (log b, c)) is the
kernel-weighted average over the training cells with a similar stress profile, so with few check-ups the cell inherits the
behaviour of similar cells and with many it trusts its own. The forecast is anchored on the last check-up:
SoH(t) = anchor SoH - (b t^c - b anchor_EFC^c), clipped to [0, 100], never rising. numpy only; weights.json next to this file.
"""
from pathlib import Path

import numpy as np

try:
    from common import CellCache, PriorTable, curve_from_decay, load_json, make_monotone
except ImportError:  # imported from the repo package (training, tests)
    from src.forecast.common import CellCache, PriorTable, curve_from_decay, load_json, make_monotone

SOH_FLOOR = 0.05  # 100 - SoH is floored here before the log (a cell can start at 100.3 %)


class Model:
    def __init__(self, weights: dict) -> None:
        self.strength = float(weights["strength"])          # prior covariance multiplier (smaller = trust the prior more)
        self.noise_scale = float(weights["noise_scale"])    # multiplier of the check-up noise variance (larger = trust the prior more)
        self.c_min, self.c_max = float(weights.get("c_min", 0.05)), float(weights.get("c_max", 3.0))
        self.prior = PriorTable(weights["prior"])
        self.cache = CellCache()


def load_model() -> Model:
    return Model(load_json(Path(__file__).resolve().parent / "weights.json"))


def regression_terms(cache: CellCache, e: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """X'X and X'y of the log-log regression of the check-ups. They only change when a check-up is added, so the cache keeps them."""
    terms = cache.memo.get("power_law_terms")
    if terms is None:
        X = np.c_[np.ones(len(e)), np.log(np.maximum(e, 1.0))]
        y = np.log(np.maximum(100.0 - s, SOH_FLOOR))
        terms = cache.memo["power_law_terms"] = (X.T @ X, X.T @ y)
    return terms


def posterior(model: Model, cache: CellCache) -> tuple[float, float]:
    """(log b, c) of the cell: Gaussian posterior mean given its check-ups and the stress-conditioned prior."""
    descriptor = cache.descriptor()
    w = model.prior.weights(descriptor)  # once for both priors
    mean, cov = model.prior.theta_prior(descriptor, w)
    precision = np.linalg.inv(cov * model.strength)
    noise = model.noise_scale * max(model.prior.noise_prior(descriptor, w), 1e-4)
    e, s = cache.checkups()
    A, b = precision.copy(), precision @ mean
    if len(e):
        xtx, xty = regression_terms(cache, e, s)
        A += xtx / noise
        b += xty / noise
    log_b, c = np.linalg.solve(A, b)
    return float(log_b), min(max(float(c), model.c_min), model.c_max)


def curve(model: Model, cache: CellCache, target_efc) -> np.ndarray:
    return curve_from_posterior(cache, target_efc, *posterior(model, cache))


def curve_from_posterior(cache: CellCache, target_efc, log_b: float, c: float) -> np.ndarray:
    """The forecast curve for (log b, c) already computed by posterior(): callers that need both compute the posterior once."""
    scale = np.exp(log_b)
    return curve_from_decay(cache, target_efc, lambda z: scale * np.maximum(z, 1.0) ** c)


def predict(model: Model, history_df, target_efc) -> np.ndarray:
    cache = model.cache.update(history_df)
    prediction = make_monotone(target_efc, curve(model, cache, target_efc))
    return np.minimum(prediction, min(max(cache.anchor()[1], 0.0), 100.0))
