"""Submission power_law_v2: power_law with a stress-conditioned prior that extrapolates and a fit that follows recent check-ups.

Same model as power_law (log(100 - SoH) = log b + c log e, Gaussian posterior on (log b, c), anchored on the last check-up), with two
changes fixed in src/forecast/power_law_v2_preregistration.txt:
  A. the prior mean and covariance blend the kernel prior of power_law (trusted where training cells with a similar stress are
     close) with a ridge from four causal stress features at the origin (used when they are not): hotter or more stressed cells fade
     faster, by physics and not by the identity of the nearest cell. rho = M / (0.1 + M) with M the unnormalised kernel mass.
  B. the last `recent_k` check-ups weigh `recent_weight` times more in the fit, so the exponent can rise when the cell accelerates,
     and the exponent is capped (c_max). The output stays non-increasing, clipped to [0, 100] and capped at the last check-up.
With no ridge, recent_k = 0 and c_max = 3 it is power_law, exactly. numpy only; weights.json next to this file.
"""
from pathlib import Path

import numpy as np

try:
    from common import CellCache, PriorTable, curve_from_decay, load_json, make_monotone
except ImportError:  # imported from the repo package (training, tests)
    from src.forecast.common import CellCache, PriorTable, curve_from_decay, load_json, make_monotone

SOH_FLOOR = 0.05          # 100 - SoH is floored here before the log (a cell can start at 100.3 %)
GATE_EPSILON = 0.1        # kernel mass at which the prior is half kernel, half ridge
Z_CLIP = 3.0              # standardised stress features are clipped here before the ridge (no wild extrapolation)
STRESS_NAMES = ["t_mean_weighted", "log_hot_per_efc", "log_high_soc_per_efc", "log_high_c_per_efc"]


class StressCache(CellCache):
    """CellCache plus the causal stress features at the origin, updated from the new rows only."""

    def reset(self) -> None:
        super().reset()
        self.t_sum = self.duration_sum = 0.0
        self.high_c_hours = 0.0

    def update(self, history) -> "StressCache":
        n = len(history)
        if n < self.n_rows:  # not a continuation of the previous call: a new cell
            self.reset()
        if n == self.n_rows:
            return self
        new = history.iloc[self.n_rows:]
        duration, t_mean = new["duration_hours"].to_numpy(float), new["t_mean"].to_numpy(float)
        good = np.isfinite(duration) & np.isfinite(t_mean) & (duration > 0)
        self.t_sum += float((t_mean[good] * duration[good]).sum())
        self.duration_sum += float(duration[good].sum())
        self.high_c_hours = float(new["high_c_rate_hours_cumulative"].to_numpy(float)[-1])
        return super().update(history)

    def stress(self) -> np.ndarray:
        """t_mean weighted by duration over the history, and log1p of the cumulative hot / high-SoC / high-C-rate hours per EFC."""
        efc = max(self.origin_efc, 1.0)
        t_mean = self.t_sum / self.duration_sum if self.duration_sum > 0 else np.nan
        return np.array([t_mean, np.log1p(self.hot_hours / efc), np.log1p(self.high_soc_hours / efc), np.log1p(self.high_c_hours / efc)])


class Model:
    def __init__(self, weights: dict) -> None:
        self.strength = float(weights["strength"])          # prior covariance multiplier (smaller = trust the prior more)
        self.noise_scale = float(weights["noise_scale"])    # multiplier of the check-up noise variance (larger = trust the prior more)
        self.c_min, self.c_max = float(weights.get("c_min", 0.05)), float(weights.get("c_max", 3.0))
        self.recent_k = int(weights.get("recent_k", 0))
        self.recent_weight = float(weights.get("recent_weight", 1.0))
        self.gate_epsilon = float(weights.get("gate_epsilon", GATE_EPSILON))
        self.prior = PriorTable(weights["prior"])
        self.ridge = None
        if weights.get("ridge"):
            ridge = weights["ridge"]
            self.ridge = {"center": np.asarray(ridge["center"], float), "scale": np.asarray(ridge["scale"], float),
                          "coef": np.asarray(ridge["coef"], float),          # (5, 2): intercept then one row per stress feature
                          "cov": np.asarray(ridge["cov"], float)}            # (2, 2): leave-one-cell-out residual covariance
        self.cache = StressCache()


def load_model() -> Model:
    return Model(load_json(Path(__file__).resolve().parent / "weights.json"))


def kernel_mass(prior: PriorTable, descriptor) -> float:
    """Unnormalised mass of the stress kernel: how many training cells are close to this cell."""
    z = (np.asarray(descriptor, float) - prior.center) / prior.scale
    return float((np.exp(-0.5 * ((prior._z - z) ** 2).sum(axis=1) / prior.bandwidth ** 2) * prior.keep).sum())


def ridge_mean(ridge: dict, stress) -> np.ndarray:
    z = np.clip((np.asarray(stress, float) - ridge["center"]) / ridge["scale"], -Z_CLIP, Z_CLIP)
    z = np.where(np.isfinite(z), z, 0.0)  # a missing feature counts as an average one
    return ridge["coef"][0] + z @ ridge["coef"][1:]


def prior_of(model: Model, cache: StressCache) -> tuple[np.ndarray, np.ndarray]:
    """Prior (mean, covariance) of (log b, c): the kernel prior of power_law, blended with the stress ridge when training cells are far."""
    descriptor = cache.descriptor()
    mean, cov = model.prior.theta_prior(descriptor)
    if model.ridge is None:
        return mean, cov
    mass = kernel_mass(model.prior, descriptor)
    rho = mass / (model.gate_epsilon + mass)
    return rho * mean + (1.0 - rho) * ridge_mean(model.ridge, cache.stress()), rho * cov + (1.0 - rho) * model.ridge["cov"]


def posterior(model: Model, cache: StressCache) -> tuple[float, float]:
    """(log b, c) of the cell: Gaussian posterior mean given its check-ups (the recent ones weigh more) and the prior."""
    mean, cov = prior_of(model, cache)
    precision = np.linalg.inv(cov * model.strength)
    noise = model.noise_scale * max(model.prior.noise_prior(cache.descriptor()), 1e-4)
    e, s = cache.checkups()
    A, b = precision.copy(), precision @ mean
    if len(e):
        X = np.c_[np.ones(len(e)), np.log(np.maximum(e, 1.0))]
        y = np.log(np.maximum(100.0 - s, SOH_FLOOR))
        w = np.ones(len(e))
        if model.recent_k > 0:
            w[-model.recent_k:] = model.recent_weight
        A += X.T @ (X * w[:, None]) / noise
        b += X.T @ (w * y) / noise
    log_b, c = np.linalg.solve(A, b)
    return float(log_b), float(np.clip(c, model.c_min, model.c_max))


def curve(model: Model, cache: StressCache, target_efc) -> np.ndarray:
    log_b, c = posterior(model, cache)
    scale = np.exp(log_b)
    return curve_from_decay(cache, target_efc, lambda z: scale * np.maximum(z, 1.0) ** c)


def predict(model: Model, history_df, target_efc) -> np.ndarray:
    cache = model.cache.update(history_df)
    prediction = make_monotone(target_efc, curve(model, cache, target_efc))
    return np.minimum(prediction, np.clip(cache.anchor()[1], 0.0, 100.0))
