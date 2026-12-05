"""Submission power_law: SoH(e) = 100 - b * e^c fitted on the cell's check-ups, shrunk toward a prior learned on training cells.

Fit in log space, log(100 - SoH) = log b + c log e, as a Gaussian posterior: the prior (mean, covariance of (log b, c)) is the
kernel-weighted average over the training cells with a similar stress profile, so with few check-ups the cell inherits the
behaviour of similar cells and with many it trusts its own. The forecast is anchored on the last check-up:
SoH(t) = anchor SoH - (b t^c - b anchor_EFC^c), clipped to [0, 100], never rising. numpy only; weights.json next to this file.
"""

# Single file built by src.forecast.package: common are inlined below, each as a namespace of the same name.
import types


def _namespace(values):
    """The names a helper module defines, as attributes (the helper is inlined as a function, see src/forecast/package.py)."""
    return types.SimpleNamespace(**{key: value for key, value in values.items() if not key.startswith("__")})


def _load_common():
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

        def update(self, history) -> "CellCache":
            n = len(history)
            if n < self.n_rows:  # not a continuation of the previous call: a new cell
                self.reset()
            if n == self.n_rows:
                return self
            new = history.iloc[self.n_rows:]
            efc = new["EFC"].to_numpy(float)
            ce, cs = new["EFC_last_cu"].to_numpy(float), new["soh_last_cu"].to_numpy(float)
            prev_e, prev_s = np.r_[self._last[0], ce[:-1]], np.r_[self._last[1], cs[:-1]]
            finite = np.isfinite(ce) & np.isfinite(cs)
            for i in np.flatnonzero(finite & ((ce != prev_e) | (cs != prev_s))):  # a new check-up shows up
                self.cu_e.append(float(ce[i]))
                self.cu_s.append(float(cs[i]))
            if finite.any():
                last = np.flatnonzero(finite)[-1]
                self._last = (float(ce[last]), float(cs[last]))
            room = STRESS_ROWS - self.n_rows
            if room > 0:
                for column in _MEDIAN_COLUMNS:
                    self._stress[column].extend(new[column].to_numpy(float)[:room].tolist())
            self.origin_efc = float(efc[-1])
            self.age_days = float(new["age_days"].to_numpy(float)[-1])
            self.hot_hours = float(new["hot_hours_cumulative"].to_numpy(float)[-1])
            self.high_soc_hours = float(new["high_soc_hours_cumulative"].to_numpy(float)[-1])
            self.n_rows = n
            return self

        def checkups(self) -> tuple[np.ndarray, np.ndarray]:
            """Check-ups seen so far, ordered by EFC."""
            e, s = np.asarray(self.cu_e, float), np.asarray(self.cu_s, float)
            order = np.argsort(e, kind="stable")
            return e[order], s[order]

        def anchor(self) -> tuple[float, float]:
            """(EFC, SoH) of the last check-up; (0, 100) when none is available yet."""
            e, s = self.checkups()
            return (float(e[-1]), float(s[-1])) if len(e) else (0.0, 100.0)

        def staleness(self) -> float:
            """EFC since the last check-up, clipped at 0 (in train the check-up can be a few EFC ahead of its row)."""
            return max(self.origin_efc - self.anchor()[0], 0.0)

        def descriptor(self) -> np.ndarray:
            """Stress descriptor of the cell (see STRESS_NAMES): median over the first STRESS_ROWS rows plus cumulative shares."""
            medians = [_median(self._stress[c]) for c in _MEDIAN_COLUMNS]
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

        def theta_prior(self, descriptor) -> tuple[np.ndarray, np.ndarray]:
            w = self.weights(descriptor)
            mean = w @ self.theta
            dev = self.theta - mean
            return mean, (w[:, None] * dev).T @ dev + self.floor * self.global_cov

        def rate_prior(self, descriptor) -> float:
            return float(self.weights(descriptor) @ self.rate)

        def noise_prior(self, descriptor) -> float:
            return float(self.weights(descriptor) @ self.noise)


    def ensemble_predict(ensemble: dict, features: np.ndarray) -> np.ndarray:
        """Gradient boosting exported as plain arrays (init + learning_rate * sum of trees): no sklearn needed at inference."""
        out = np.full(len(features), float(ensemble["init"]))
        rows = np.arange(len(features))
        for tree in ensemble["trees"]:
            left, right = np.asarray(tree["left"]), np.asarray(tree["right"])
            feature, threshold, value = np.asarray(tree["feature"]), np.asarray(tree["threshold"]), np.asarray(tree["value"])
            node = np.zeros(len(features), dtype=int)
            for _ in range(int(tree["depth"])):
                leaf = left[node] < 0
                go_left = features[rows, np.where(leaf, 0, feature[node])] <= threshold[node]
                node = np.where(leaf, node, np.where(go_left, left[node], right[node]))
            out += float(ensemble["learning_rate"]) * value[node]
        return out
    return _namespace(locals())


common = _load_common()


from pathlib import Path

import numpy as np

CellCache, PriorTable, curve_from_decay, load_json, make_monotone = common.CellCache, common.PriorTable, common.curve_from_decay, common.load_json, common.make_monotone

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


def posterior(model: Model, cache: CellCache) -> tuple[float, float]:
    """(log b, c) of the cell: Gaussian posterior mean given its check-ups and the stress-conditioned prior."""
    descriptor = cache.descriptor()
    mean, cov = model.prior.theta_prior(descriptor)
    precision = np.linalg.inv(cov * model.strength)
    noise = model.noise_scale * max(model.prior.noise_prior(descriptor), 1e-4)
    e, s = cache.checkups()
    A, b = precision.copy(), precision @ mean
    if len(e):
        X = np.c_[np.ones(len(e)), np.log(np.maximum(e, 1.0))]
        y = np.log(np.maximum(100.0 - s, SOH_FLOOR))
        A += X.T @ X / noise
        b += X.T @ y / noise
    log_b, c = np.linalg.solve(A, b)
    return float(log_b), float(np.clip(c, model.c_min, model.c_max))


def curve(model: Model, cache: CellCache, target_efc) -> np.ndarray:
    log_b, c = posterior(model, cache)
    scale = np.exp(log_b)
    return curve_from_decay(cache, target_efc, lambda z: scale * np.maximum(z, 1.0) ** c)


def predict(model: Model, history_df, target_efc) -> np.ndarray:
    cache = model.cache.update(history_df)
    prediction = make_monotone(target_efc, curve(model, cache, target_efc))
    return np.minimum(prediction, np.clip(cache.anchor()[1], 0.0, 100.0))
