"""Submission residual_ml: the power_law forecast plus a learned correction of its error.

A gradient-boosting model, trained on training cells only (with leave-one-cell-out priors, so the power law it corrects is as
imperfect as it will be on a new cell), predicts  true SoH - power_law SoH  from the anchor (SoH, EFC, age of the last check-up,
number of check-ups), the horizon, the power-law parameters and forecast, recent and average fade rates, and the stress
descriptors at the origin. The trees are stored as plain arrays: numpy only, no model pickle. weights.json next to this file.
"""
from pathlib import Path

import numpy as np

try:
    from common import CellCache, compile_ensemble, ensemble_predict, load_json, make_monotone
    import power_law
except ImportError:  # imported from the repo package (training, tests)
    from src.forecast.common import CellCache, compile_ensemble, ensemble_predict, load_json, make_monotone
    from src.forecast.candidates import power_law

FEATURE_NAMES = ["horizon_origin", "horizon_anchor", "log_horizon_anchor", "staleness", "n_checkups", "anchor_soh", "anchor_efc",
                 "origin_efc", "age_days", "base_drop", "base_soh", "log_b", "c", "rate_last2", "rate_all",
                 "t_mean", "soc_mean", "soc_std", "i_rms", "rest_fraction", "hot_share", "high_soc_share", "efc_per_day"]


class Model:
    def __init__(self, weights: dict) -> None:
        self.base = power_law.Model(weights["power_law"])
        self.ensemble = compile_ensemble(weights["ensemble"])  # numpy arrays once, not JSON lists at every call
        self.shrink = float(weights.get("shrink", 1.0))
        self.cache = self.base.cache  # one cache for both


def load_model() -> Model:
    return Model(load_json(Path(__file__).resolve().parent / "weights.json"))


FEATURE_DECIMALS = 6


def pair_features(model: Model, cache: CellCache, target_efc) -> tuple[np.ndarray, np.ndarray]:
    """(feature matrix, power-law forecast) for the targets of one origin."""
    t = np.asarray(target_efc, float)
    e, s = cache.checkups()
    anchor_e, anchor_s = cache.anchor()
    log_b, c = power_law.posterior(model.base, cache)
    base = power_law.curve_from_posterior(cache, t, log_b, c)  # same posterior, computed once
    horizon_anchor = np.maximum(t - anchor_e, 0.0)
    rate_last2 = float(max((s[-2] - s[-1]) / (e[-1] - e[-2]), 0.0)) if len(e) > 1 and e[-1] > e[-2] else 0.0
    rate_all = float(max((s[0] - s[-1]) / (e[-1] - e[0]), 0.0)) if len(e) > 1 and e[-1] > e[0] else 0.0
    features = np.empty((len(t), len(FEATURE_NAMES)))  # columns in the order of FEATURE_NAMES; the others are constant over the targets
    features[:, 0] = t - cache.origin_efc
    features[:, 1] = horizon_anchor
    features[:, 2] = np.log1p(horizon_anchor)
    features[:, 3:9] = cache.staleness(), float(len(e)), anchor_s, anchor_e, cache.origin_efc, cache.age_days
    features[:, 9] = anchor_s - base
    features[:, 10] = base
    features[:, 11:15] = log_b, c, rate_last2, rate_all
    features[:, 15:] = cache.descriptor()
    # Rounded on purpose: the scorer sends rows through JSON (15 decimals), and several cells share exact values (same check-up
    # schedule), so a tree threshold can sit exactly on a value. 1e-15 of transport noise must never flip a split.
    return np.round(features, FEATURE_DECIMALS), base


def predict(model: Model, history_df, target_efc) -> np.ndarray:
    cache = model.cache.update(history_df)
    features, base = pair_features(model, cache, target_efc)
    correction = model.shrink * ensemble_predict(model.ensemble, features)
    corrected = np.minimum(base + correction, cache.anchor()[1])  # never above the last measured SoH
    return make_monotone(target_efc, corrected)
