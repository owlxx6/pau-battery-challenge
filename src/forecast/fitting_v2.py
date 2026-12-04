"""Training side of power_law_v2 (repo only, never shipped). Everything is fitted on the TRAINING cells it is given.

The ridge maps four causal stress features at an origin to the (log b, c) of the cell's full-life power-law fit, on pairs taken at several
prefixes of every training cell (what the model will see at an origin). Its penalty is chosen by leave-one-cell-out error, and the
hyperparameters of the model are chosen exactly like power_law's: leave-one-cell-out replay at stride 16 (a cell is left out of its
own kernel prior AND of its own ridge). See src/forecast/power_law_v2_preregistration.txt.
"""
import copy
from collections.abc import Callable
from functools import partial

import numpy as np
import pandas as pd

from src.forecast import fitting, protocol
from src.forecast.candidates import power_law_v2 as model_module
from src.forecast.candidates.power_law_v2 import Model, StressCache, predict

LANDMARKS = (33, 65, 129, 257, 513, 1025, 2049, 4097)   # prefix lengths (rows) at which the ridge pairs are taken, plus the whole history
RIDGE_LAMBDAS = (0.1, 1.0, 10.0)                         # in units of one cell's weight
RECENT_K, RECENT_WEIGHT, C_MAX_RECENT = 3, 3.0, 1.5     # variant B
MIN_RIDGE_CELLS = 4                                      # fewer training cells than this: no ridge (not enough to fit 5 coefficients)


def stress_at(history: pd.DataFrame, positions) -> np.ndarray:
    """The four stress features of StressCache at the given zero-based row endpoints of a history, in one pass."""
    idx = np.asarray(positions, dtype=int)
    duration, t_mean = history["duration_hours"].to_numpy(float), history["t_mean"].to_numpy(float)
    good = np.isfinite(duration) & np.isfinite(t_mean) & (duration > 0)
    numerator, denominator = np.cumsum(np.where(good, t_mean * duration, 0.0))[idx], np.cumsum(np.where(good, duration, 0.0))[idx]
    columns = [np.divide(numerator, denominator, out=np.full(len(idx), np.nan), where=denominator > 0)]
    efc = np.maximum(history["EFC"].to_numpy(float)[idx], 1.0)
    for name in ("hot_hours_cumulative", "high_soc_hours_cumulative", "high_c_rate_hours_cumulative"):
        columns.append(np.log1p(history[name].to_numpy(float)[idx] / efc))
    return np.column_stack(columns)


# ---------------------------------------------------------------- ridge
def ridge_pairs(cells: dict[str, pd.DataFrame], entries: dict[str, dict]) -> dict:
    """(stress at a prefix, full-life theta) pairs of the training cells that are in the prior table; every cell weighs 1 in total."""
    X, theta, weight, owner = [], [], [], []
    for index, name in enumerate(entries):
        frame = cells[name]
        n = len(frame)
        positions = sorted({size - 1 for size in LANDMARKS if size <= n} | {n - 1})
        x = stress_at(frame, positions)
        x = x[np.isfinite(x).all(axis=1)]
        if not len(x):
            continue
        X.append(x)
        theta.append(np.tile(entries[name]["theta"], (len(x), 1)))
        weight.append(np.full(len(x), 1.0 / len(x)))
        owner.append(np.full(len(x), index))
    return {"X": np.vstack(X), "theta": np.vstack(theta), "w": np.concatenate(weight), "owner": np.concatenate(owner)}


def solve_ridge(Z: np.ndarray, theta: np.ndarray, w: np.ndarray, penalty: float) -> np.ndarray:
    design = np.c_[np.ones(len(Z)), Z]
    gram = design.T @ (design * w[:, None]) + penalty * np.diag([0.0, 1.0, 1.0, 1.0, 1.0])
    return np.linalg.solve(gram, design.T @ (theta * w[:, None]))


def fit_ridge(cells: dict[str, pd.DataFrame], entries: dict[str, dict]) -> tuple[dict | None, dict[str, dict]]:
    """(ridge weights, per-cell leave-one-out ridge for tuning), or (None, {}) when there are too few cells."""
    data = ridge_pairs(cells, entries)
    X, theta, w, owner = data["X"], data["theta"], data["w"], data["owner"]
    owners = np.unique(owner)
    if len(owners) < MIN_RIDGE_CELLS:
        return None, {}
    center = (X * w[:, None]).sum(axis=0) / w.sum()
    scale = np.sqrt(((X - center) ** 2 * w[:, None]).sum(axis=0) / w.sum())
    scale = np.where(scale > 1e-9, scale, 1.0)
    Z = np.clip((X - center) / scale, -model_module.Z_CLIP, model_module.Z_CLIP)
    variance = ((theta - (theta * w[:, None]).sum(axis=0) / w.sum()) ** 2 * w[:, None]).sum(axis=0) / w.sum() + 1e-12
    best = None
    for penalty in RIDGE_LAMBDAS:
        error, residuals, coefficients = 0.0, np.zeros_like(theta), {}
        for cell in owners:
            held = owner == cell
            coef = solve_ridge(Z[~held], theta[~held], w[~held], penalty)
            coefficients[int(cell)] = coef
            residuals[held] = theta[held] - np.c_[np.ones(held.sum()), Z[held]] @ coef
            error += float((w[held][:, None] * residuals[held] ** 2 / variance).sum())
        if best is None or error < best[0]:
            best = (error, penalty, residuals, coefficients)
    _, penalty, residuals, coefficients = best
    cov = (residuals * w[:, None]).T @ residuals / w.sum() + 1e-6 * np.eye(2)
    final = solve_ridge(Z, theta, w, penalty)
    names = list(entries)
    make = lambda coef: {"center": center, "scale": scale, "coef": coef, "cov": cov}
    loo = {names[int(cell)]: make(coef) for cell, coef in coefficients.items()}
    as_lists = {key: np.asarray(value).tolist() for key, value in make(final).items()} | {"penalty": penalty}
    return as_lists, loo


# ---------------------------------------------------------------- tuning
def loo_factory(weights: dict, names: list[str], loo_ridge: dict[str, dict]) -> Callable[[str], Callable]:
    """Predictor factory in which a cell is left out of its own kernel prior and of its own ridge."""
    base, index = Model(weights), {name: i for i, name in enumerate(names)}

    def make(cell: str) -> Callable:
        model = copy.copy(base)
        model.prior = copy.copy(base.prior)
        model.prior.keep = base.prior.keep.copy()
        model.cache = StressCache()
        if cell in index:
            model.prior.keep[index[cell]] = False
        if base.ridge is not None and cell in loo_ridge:
            model.ridge = {key: np.asarray(value, float) for key, value in loo_ridge[cell].items()}
        return partial(predict, model)
    return make


def score(weights: dict, cells: dict[str, pd.DataFrame], names: list[str], loo_ridge: dict[str, dict], stride: int = fitting.TUNING_STRIDE) -> float:
    return protocol.summarize(protocol.replay(loo_factory(weights, names, loo_ridge), cells, stride, stride))["mae_macro"]


def fit(cells: dict[str, pd.DataFrame], ridge: bool = True, recent: bool = True, log=lambda *_: None) -> dict:
    """Weights of power_law_v2 (ridge: variant A, recent: variant B) fitted on the training cells only."""
    entries = fitting.prior_entries(cells)
    ridge_weights, loo_ridge = fit_ridge(cells, entries) if ridge else (None, {})
    options = {"recent_k": RECENT_K if recent else 0, "recent_weight": RECENT_WEIGHT if recent else 1.0, "c_max": C_MAX_RECENT if recent else 3.0}
    if ridge_weights is not None:
        options["ridge"] = ridge_weights

    def evaluate(bandwidth: float, strength: float, noise_scale: float) -> tuple[float, dict]:
        prior, names = fitting.make_prior(entries, bandwidth)
        weights = {"strength": strength, "noise_scale": noise_scale, "prior": prior, **options}
        return score(weights, cells, names, loo_ridge), weights

    best = None
    for strength in (0.03, 0.1, 0.3, 1.0):
        for noise_scale in (1.0, 4.0, 16.0):
            candidate = evaluate(1.0, strength, noise_scale)
            log(f"    v2 strength {strength} noise x{noise_scale} bandwidth 1.0: {candidate[0]:.3f}")
            if best is None or candidate[0] < best[0]:
                best = candidate
    for bandwidth in (0.5, 2.0, 4.0):
        candidate = evaluate(bandwidth, best[1]["strength"], best[1]["noise_scale"])
        log(f"    v2 bandwidth {bandwidth}: {candidate[0]:.3f}")
        if candidate[0] < best[0]:
            best = candidate
    log(f"  power_law_v2 chosen: strength {best[1]['strength']}, noise x{best[1]['noise_scale']}, bandwidth {best[1]['prior']['bandwidth']}, "
        f"ridge penalty {None if ridge_weights is None else ridge_weights['penalty']} (leave-one-cell-out macro MAE {best[0]:.3f})")
    return best[1]
