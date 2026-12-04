"""Training side of the forecast submissions (repo only, never shipped). Everything is fitted on the TRAINING cells it is given.

Priors come from per-cell fits of the training cells; hyperparameters are chosen by replaying the scoring protocol on those same
training cells with leave-one-cell-out priors (a cell never contributes to its own prior), at stride 16 for speed.
"""
import copy
from collections.abc import Callable

import numpy as np
import pandas as pd

from src.forecast import protocol
from src.forecast.common import CellCache
from src.forecast.candidates import per_cell_rate, power_law, residual_ml
from src.forecast.schema import FEATURES, TARGET

MIN_CHECKUPS_PRIOR = 5     # a training cell enters the prior table with at least this many check-ups
TUNING_STRIDE = 16
SOH_FLOOR = power_law.SOH_FLOOR


# ---------------------------------------------------------------- priors
def prior_entries(cells: dict[str, pd.DataFrame]) -> dict[str, dict]:
    """Per training cell: full-life power-law fit of its check-ups, fade rate, residual variance and stress descriptor."""
    entries = {}
    for name, frame in cells.items():
        cache = CellCache().update(frame[FEATURES])
        e, s = cache.checkups()
        if len(e) < MIN_CHECKUPS_PRIOR:
            continue
        X = np.c_[np.ones(len(e)), np.log(np.maximum(e, 1.0))]
        y = np.log(np.maximum(100.0 - s, SOH_FLOOR))
        theta, *_ = np.linalg.lstsq(X, y, rcond=None)
        noise = float(np.sum((y - X @ theta) ** 2) / max(len(e) - 2, 1))
        rate = float(max((s[0] - s[-1]) / (e[-1] - e[0]), 0.0)) if e[-1] > e[0] else 0.0
        entries[name] = {"descriptor": cache.descriptor(), "theta": theta, "rate": rate, "noise": max(noise, 1e-3)}
    return entries


def make_prior(entries: dict[str, dict], bandwidth: float, covariance_floor: float = 0.1) -> tuple[dict, list[str]]:
    names = list(entries)
    descriptor = np.array([entries[n]["descriptor"] for n in names])
    scale = descriptor.std(axis=0)
    prior = {"descriptor": descriptor.tolist(), "theta": [entries[n]["theta"].tolist() for n in names],
             "rate": [entries[n]["rate"] for n in names], "noise": [entries[n]["noise"] for n in names],
             "center": descriptor.mean(axis=0).tolist(), "scale": np.where(scale > 1e-9, scale, 1.0).tolist(),
             "bandwidth": bandwidth, "covariance_floor": covariance_floor}
    return prior, names


# ---------------------------------------------------------------- tuning
def loo_factory(module, weights: dict, names: list[str], prior_of: Callable = lambda model: model.prior) -> Callable[[str], Callable]:
    """Predictor factory in which a cell is left out of its own prior."""
    base, index = module.Model(weights), {n: i for i, n in enumerate(names)}

    def make(cell: str) -> Callable:
        model = copy.deepcopy(base)
        if cell in index:
            prior_of(model).keep[index[cell]] = False
        return lambda history, targets: module.predict(model, history, targets)
    return make


def score(module, weights, cells, names, stride=TUNING_STRIDE, prior_of=lambda model: model.prior) -> dict:
    return protocol.summarize(protocol.replay(loo_factory(module, weights, names, prior_of), cells, stride, stride))


def fit_mean_rate(cells: dict[str, pd.DataFrame]) -> float:
    """The organizers' formula (train_mean_rate.py): mean over cells of the mean of -dSoH/dEFC on the PCHIP series."""
    rates = []
    for frame in cells.values():
        dx, dy = np.diff(frame["EFC"].to_numpy(float)), np.diff(frame[TARGET].to_numpy(float))
        valid = (dx > 0) & np.isfinite(dx) & np.isfinite(dy)
        if valid.any():
            rates.append(float(np.mean(-dy[valid] / dx[valid])))
    return float(np.mean(rates))


def tune_power_law(cells: dict[str, pd.DataFrame], entries: dict[str, dict], log=print) -> dict:
    """Coarse search: prior strength x noise scale at a mid bandwidth, then the bandwidth of the stress kernel."""
    best = None
    for bandwidth in (1.0,):
        prior, names = make_prior(entries, bandwidth)
        for strength in (0.03, 0.1, 0.3, 1.0):
            for noise_scale in (1.0, 4.0, 16.0):
                weights = {"strength": strength, "noise_scale": noise_scale, "prior": prior}
                macro = score(power_law, weights, cells, names)["mae_macro"]
                log(f"    power_law strength {strength} noise x{noise_scale} bandwidth {bandwidth}: {macro:.3f}")
                if best is None or macro < best[0]:
                    best = (macro, weights, names)
    _, weights, names = best
    for bandwidth in (0.5, 2.0, 4.0, 1e6):  # 1e6 = a global prior (no stress conditioning)
        prior, _ = make_prior(entries, bandwidth)
        candidate = {**weights, "prior": prior}
        macro = score(power_law, candidate, cells, names)["mae_macro"]
        log(f"    power_law bandwidth {bandwidth}: {macro:.3f}")
        if macro < best[0]:
            best = (macro, candidate, names)
    macro, weights, names = best
    log(f"  power_law chosen: strength {weights['strength']}, noise x{weights['noise_scale']}, bandwidth {weights['prior']['bandwidth']} "
        f"(leave-one-cell-out macro MAE on the training cells {macro:.3f})")
    return weights


def tune_per_cell_rate(cells: dict[str, pd.DataFrame], entries: dict[str, dict], bandwidth: float, log=print) -> dict:
    prior, names = make_prior(entries, bandwidth)
    best = None
    for window in (2, 3, 5):
        for cap in (None, 50, 100, 200, 400):
            weights = {"window": window, "max_horizon": cap, "prior": prior}
            macro = score(per_cell_rate, weights, cells, names)["mae_macro"]
            log(f"    per_cell_rate window {window} cap {cap}: {macro:.3f}")
            if best is None or macro < best[0]:
                best = (macro, weights)
    log(f"  per_cell_rate chosen: window {best[1]['window']}, cap {best[1]['max_horizon']} "
        f"(leave-one-cell-out macro MAE on the training cells {best[0]:.3f})")
    return best[1]


# ---------------------------------------------------------------- residual model
def residual_pairs(cells: dict[str, pd.DataFrame], pl_weights: dict, names: list[str], max_pairs_per_cell: int,
                   rng: np.random.Generator) -> dict:
    """(features, residual, macro weight, cell) of origin/target pairs of the training cells; the power law of each cell is
    computed with a leave-one-cell-out prior and only from the rows up to the origin, as it will be at inference."""
    base, index = power_law.Model(pl_weights), {n: i for i, n in enumerate(names)}
    X, y, w, owner = [], [], [], []
    for name, frame in cells.items():
        model = copy.deepcopy(base)
        if name in index:
            model.prior.keep[index[name]] = False
        shell = type("Shell", (), {"base": model})()
        efc, truth, history = frame["EFC"].to_numpy(float), frame[TARGET].to_numpy(float), frame[FEATURES]
        rows, targets_y, base_pred = [], [], []
        for origin in range(0, len(frame), 8):
            targets = np.arange(origin + 8, len(frame), 8)
            targets = targets[efc[targets] > efc[origin]]
            if not targets.size:
                continue
            cache = model.cache.update(history.iloc[: origin + 1])
            features, base_curve = residual_ml.pair_features(shell, cache, efc[targets])
            rows.append(features)
            targets_y.append(truth[targets] - power_law.make_monotone(efc[targets], base_curve))
        if not rows:
            continue
        features, residual = np.vstack(rows), np.concatenate(targets_y)
        keep = rng.choice(len(residual), size=min(max_pairs_per_cell, len(residual)), replace=False)
        X.append(features[keep])
        y.append(residual[keep])
        w.append(np.full(len(keep), 1.0 / len(keep)))  # each cell weighs 1: the macro-cell metric
        owner.append(np.full(len(keep), name))
    return {"X": np.vstack(X), "y": np.concatenate(y), "w": np.concatenate(w), "cell": np.concatenate(owner)}


def export_trees(model) -> dict:
    """A fitted HistGradientBoostingRegressor as plain arrays for src.forecast.common.ensemble_predict (no sklearn at inference).
    Leaf values already contain the learning rate."""
    trees = []
    for stage in model._predictors:
        nodes = stage[0].nodes
        leaf = nodes["is_leaf"].astype(bool)
        left, right = nodes["left"].astype(np.int64), nodes["right"].astype(np.int64)  # uint32 in sklearn: -1 would wrap around
        trees.append({"left": np.where(leaf, -1, left).tolist(), "right": np.where(leaf, -1, right).tolist(),
                      "feature": nodes["feature_idx"].astype(int).tolist(), "threshold": nodes["num_threshold"].astype(float).tolist(),
                      "value": nodes["value"].astype(float).tolist(), "depth": int(nodes["depth"].max())})
    return {"init": float(np.ravel(model._baseline_prediction)[0]), "learning_rate": 1.0, "trees": trees}


def fit_residual(cells: dict[str, pd.DataFrame], pl_weights: dict, names: list[str], seed: int = 0, log=print) -> dict:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from src.forecast.common import ensemble_predict

    rng = np.random.default_rng(seed)
    data = residual_pairs(cells, pl_weights, names, max_pairs_per_cell=3000, rng=rng)
    X, y, w, owner = data["X"], data["y"], data["w"], data["cell"]
    params = dict(loss="absolute_error", max_iter=150, learning_rate=0.08, max_leaf_nodes=15, min_samples_leaf=200,
                  l2_regularization=1.0, early_stopping=False, random_state=seed)
    # 4-fold CV by cell: how much of the power-law error does the correction remove on cells it has not seen, and how much to trust it
    folds = np.array_split(rng.permutation(sorted(set(owner))), 4)
    corrected = {shrink: [] for shrink in (0.0, 0.25, 0.5, 0.75, 1.0)}
    for held in folds:
        mask = np.isin(owner, held)
        model = HistGradientBoostingRegressor(**params).fit(X[~mask], y[~mask], sample_weight=w[~mask])
        predicted = model.predict(X[mask])
        for shrink in corrected:
            error = np.abs(y[mask] - shrink * predicted)
            for cell in held:
                inside = owner[mask] == cell
                corrected[shrink].append(error[inside].mean())
    cv = {shrink: float(np.mean(values)) for shrink, values in corrected.items()}
    shrink = min(cv, key=cv.get)
    log("    residual cross-fit by cell, macro MAE of the correction at shrink " + ", ".join(f"{k}: {v:.3f}" for k, v in cv.items()))
    final = HistGradientBoostingRegressor(**params).fit(X, y, sample_weight=w)
    exported = export_trees(final)
    check = np.abs(ensemble_predict(exported, X[:2000]) - final.predict(X[:2000])).max()
    if check > 1e-6:
        raise RuntimeError(f"tree export does not reproduce the sklearn model (max difference {check})")
    log(f"  residual_ml chosen: shrink {shrink}, {len(exported['trees'])} trees, out-of-fold macro MAE of the power law alone "
        f"{cv[0.0]:.3f} -> {cv[shrink]:.3f} (pair-level, sampled)")
    return {"power_law": pl_weights, "ensemble": exported, "shrink": shrink, "cross_fit_macro_mae": cv}
