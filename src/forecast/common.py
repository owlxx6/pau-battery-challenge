"""Inference helpers shared by the forecast submissions. numpy only: this file is copied into every submission folder.

The worker calls predict(model, history_df, target_efc) once per origin with the FULL history (rows 0..origin), so
everything per cell is cached in the model object (CellCache) and only the new rows are processed at each call.
Causality: a prediction uses only the rows of the history and the requested EFC.
"""
import json
from pathlib import Path

import numpy as np

STRESS_ROWS = 200  # rows used for the median stress descriptors (the start of life is enough, and stable)
STRESS_NAMES = ["t_mean", "soc_mean", "soc_std", "i_rms", "rest_fraction", "hot_share", "high_soc_share", "efc_per_day"]
_MEDIAN_COLUMNS = ["t_mean", "soc_mean", "soc_std", "i_rms", "rest_fraction"]


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _median(values: list[float]) -> float:
    """Median of the finite values of a stress column. NaN when none is finite (np.nanmedian warns on an all-NaN slice); the prior treats
    a NaN component as an average one (PriorTable.weights). Identical to np.median when the column is clean."""
    array = np.asarray(values, float)
    return float(np.nanmedian(array)) if np.isfinite(array).any() else float("nan")


class CellCache:
    """Per-cell state built incrementally from the history table."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.n_rows = 0
        self.cu_e: list[float] = []
        self.cu_s: list[float] = []
        self._last = (np.nan, np.nan)
        self.origin_efc = self.age_days = np.nan
        self.hot_hours = self.high_soc_hours = 0.0
        self._stress = {c: [] for c in _MEDIAN_COLUMNS}
        self._medians: list[float] | None = None    # cached; the stress lists stop growing after STRESS_ROWS rows
        self._sorted: tuple[np.ndarray, np.ndarray] | None = None  # cached checkups(), reset when a check-up is added

    def update(self, history) -> "CellCache":
        n = len(history)
        if n < self.n_rows:  # not a continuation of the previous call: a new cell
            self.reset()
        if n == self.n_rows:
            return self
        start = self.n_rows  # only the new rows are read, column by column as numpy (no DataFrame slice)

        def column(name: str) -> np.ndarray:
            return history[name].to_numpy(float)[start:]

        ce, cs = column("EFC_last_cu"), column("soh_last_cu")
        prev_e, prev_s = np.r_[self._last[0], ce[:-1]], np.r_[self._last[1], cs[:-1]]
        finite = np.isfinite(ce) & np.isfinite(cs)
        for i in np.flatnonzero(finite & ((ce != prev_e) | (cs != prev_s))):  # a new check-up shows up
            self.cu_e.append(float(ce[i]))
            self.cu_s.append(float(cs[i]))
            self._sorted = None
        if finite.any():
            last = np.flatnonzero(finite)[-1]
            self._last = (float(ce[last]), float(cs[last]))
        room = STRESS_ROWS - self.n_rows
        if room > 0:
            for name in _MEDIAN_COLUMNS:
                self._stress[name].extend(column(name)[:room].tolist())
            self._medians = None
        self.origin_efc = float(history["EFC"].to_numpy(float)[-1])
        self.age_days = float(history["age_days"].to_numpy(float)[-1])
        self.hot_hours = float(history["hot_hours_cumulative"].to_numpy(float)[-1])
        self.high_soc_hours = float(history["high_soc_hours_cumulative"].to_numpy(float)[-1])
        self.n_rows = n
        return self

    def checkups(self) -> tuple[np.ndarray, np.ndarray]:
        """Check-ups seen so far, ordered by EFC. Cached until the next check-up; the arrays are read-only."""
        if self._sorted is None:
            e, s = np.asarray(self.cu_e, float), np.asarray(self.cu_s, float)
            order = np.argsort(e, kind="stable")
            e, s = e[order], s[order]
            e.flags.writeable = s.flags.writeable = False
            self._sorted = (e, s)
        return self._sorted

    def anchor(self) -> tuple[float, float]:
        """(EFC, SoH) of the last check-up; (0, 100) when none is available yet."""
        e, s = self.checkups()
        return (float(e[-1]), float(s[-1])) if len(e) else (0.0, 100.0)

    def staleness(self) -> float:
        """EFC since the last check-up, clipped at 0 (in train the check-up can be a few EFC ahead of its row)."""
        return max(self.origin_efc - self.anchor()[0], 0.0)

    def descriptor(self) -> np.ndarray:
        """Stress descriptor of the cell (see STRESS_NAMES): median over the first STRESS_ROWS rows plus cumulative shares."""
        if self._medians is None:
            self._medians = [_median(self._stress[c]) for c in _MEDIAN_COLUMNS]
        medians = self._medians
        hours = max(self.age_days * 24.0, 1e-6)
        return np.array(medians + [self.hot_hours / hours, self.high_soc_hours / hours, self.origin_efc / max(self.age_days, 1e-6)])


def curve_from_decay(cache: CellCache, target_efc, decay) -> np.ndarray:
    """SoH(t) = anchor SoH - (decay(t) - decay(anchor EFC)) for t after the anchor, linear interpolation of the check-ups before it,
    clipped to [0, 100]. `decay` must be non-decreasing, so the curve never rises after the anchor."""
    t = np.asarray(target_efc, float)
    e, s = cache.checkups()
    anchor_e, anchor_s = cache.anchor()
    out = np.empty_like(t)
    after = t >= anchor_e
    if after.any():
        out[after] = anchor_s - np.maximum(decay(t[after]) - decay(np.array([anchor_e]))[0], 0.0)
    if (~after).any():
        out[~after] = np.interp(t[~after], e, s) if len(e) > 1 else anchor_s
    return np.clip(out, 0.0, 100.0)


def make_monotone(target_efc, soh) -> np.ndarray:
    """Non-increasing in the target EFC, whatever the order of the targets."""
    t, y = np.asarray(target_efc, float), np.asarray(soh, float)
    order = np.argsort(t, kind="stable")
    out = np.empty_like(y)
    out[order] = np.minimum.accumulate(y[order])
    return np.clip(out, 0.0, 100.0)


class PriorTable:
    """Per-cell parameters of the training cells (power-law fit, fade rate, residual variance) and their stress descriptors.
    A prior for a new cell is the kernel-weighted mean / covariance of the training cells with a similar descriptor."""

    def __init__(self, data: dict) -> None:
        self.x = np.asarray(data["descriptor"], float)
        self.theta = np.asarray(data["theta"], float)           # (n, 2): log b, c of SoH = 100 - b * EFC^c
        self.rate = np.asarray(data["rate"], float)             # (n,) average fade rate, SoH points per EFC
        self.noise = np.asarray(data["noise"], float)           # (n,) residual variance of the log fit
        self.center = np.asarray(data["center"], float)
        self.scale = np.asarray(data["scale"], float)
        self.bandwidth = float(data["bandwidth"])
        self.floor = float(data.get("covariance_floor", 0.1))
        self.keep = np.ones(len(self.x), bool)                  # training only: leave a cell out of its own prior
        self._z = (self.x - self.center) / self.scale
        self.global_cov = np.cov(self.theta.T) + 1e-9 * np.eye(2)

    def weights(self, descriptor) -> np.ndarray:
        z = (np.asarray(descriptor, float) - self.center) / self.scale
        z = np.where(np.isfinite(z), z, 0.0)  # a missing component counts as an average one (the training mean): no NaN weights
        w = np.exp(-0.5 * ((self._z - z) ** 2).sum(axis=1) / self.bandwidth ** 2) * self.keep + 1e-12 * self.keep
        return w / w.sum()

    def theta_prior(self, descriptor, w=None) -> tuple[np.ndarray, np.ndarray]:
        """w: self.weights(descriptor) when the caller already has it (computed once for several priors)."""
        w = self.weights(descriptor) if w is None else w
        mean = w @ self.theta
        dev = self.theta - mean
        return mean, (w[:, None] * dev).T @ dev + self.floor * self.global_cov

    def rate_prior(self, descriptor) -> float:
        return float(self.weights(descriptor) @ self.rate)

    def noise_prior(self, descriptor, w=None) -> float:
        w = self.weights(descriptor) if w is None else w
        return float(w @ self.noise)


def compile_ensemble(ensemble: dict) -> dict:
    """The exported trees as flat numpy arrays, built once at load time for ensemble_predict. Every node of every tree gets a global
    index (tree after tree); a leaf points to itself on both sides, so walking a reached leaf leaves it where it is. Same numbers as
    the JSON lists."""
    if ensemble.get("compiled"):
        return ensemble
    trees = ensemble["trees"]
    sizes = [len(tree["left"]) for tree in trees]
    roots = np.r_[0, np.cumsum(sizes)[:-1]].astype(np.intp) if trees else np.zeros(0, np.intp)
    left, right, feature, threshold, value = [], [], [], [], []
    for root, tree in zip(roots, trees):
        own = np.arange(len(tree["left"]), dtype=np.intp) + root
        tree_left, tree_right = np.asarray(tree["left"], np.int64), np.asarray(tree["right"], np.int64)
        leaf = tree_left < 0
        left.append(np.where(leaf, own, tree_left + root))
        right.append(np.where(leaf, own, tree_right + root))
        feature.append(np.where(leaf, 0, np.asarray(tree["feature"], np.int64)))  # a leaf reads column 0, as before, and never moves
        threshold.append(np.asarray(tree["threshold"], float))
        value.append(np.asarray(tree["value"], float))

    def flat(parts: list, dtype) -> np.ndarray:
        return np.concatenate(parts).astype(dtype) if parts else np.zeros(0, dtype)
    return {"compiled": True, "init": float(ensemble["init"]), "learning_rate": float(ensemble["learning_rate"]), "roots": roots,
            "left": flat(left, np.intp), "right": flat(right, np.intp), "feature": flat(feature, np.intp),
            "threshold": flat(threshold, float), "value": flat(value, float), "depth": max((int(tree["depth"]) for tree in trees), default=0)}


def ensemble_predict(ensemble: dict, features: np.ndarray) -> np.ndarray:
    """Gradient boosting exported as plain arrays (init + learning_rate * sum of trees): no sklearn needed at inference.
    All trees walk all rows together; the sum is accumulated tree after tree, in the same order as a loop over trees."""
    compiled = compile_ensemble(ensemble)
    features = np.ascontiguousarray(features, dtype=float)
    roots = compiled["roots"]
    n, n_trees = len(features), len(roots)
    if n_trees == 0 or n == 0:
        return np.full(n, compiled["init"])
    left, right, feature, threshold = compiled["left"], compiled["right"], compiled["feature"], compiled["threshold"]
    flat_features = features.ravel()
    row_start = (np.arange(n, dtype=np.intp) * features.shape[1])[:, None]
    node = np.broadcast_to(roots, (n, n_trees)).copy()
    for _ in range(compiled["depth"]):
        go_left = flat_features[row_start + feature[node]] <= threshold[node]
        node = np.where(go_left, left[node], right[node])
    terms = np.empty((n, n_trees + 1))
    terms[:, 0] = compiled["init"]
    terms[:, 1:] = compiled["learning_rate"] * compiled["value"][node]
    return np.cumsum(terms, axis=1)[:, -1]  # sequential: ((init + t0) + t1) + ..., the order of the former loop
