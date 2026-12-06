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
    import math
    from pathlib import Path

    import numpy as np

    STRESS_ROWS = 200  # rows used for the median stress descriptors (the start of life is enough, and stable)
    STRESS_NAMES = ["t_mean", "soc_mean", "soc_std", "i_rms", "rest_fraction", "hot_share", "high_soc_share", "efc_per_day"]
    _MEDIAN_COLUMNS = ["t_mean", "soc_mean", "soc_std", "i_rms", "rest_fraction"]
    # what CellCache.update reads from the history, in this order: the check-up of every row, then the last row's values, then the stress columns
    _UPDATE_COLUMNS = ["EFC_last_cu", "soh_last_cu", "EFC", "age_days", "hot_hours_cumulative", "high_soc_hours_cumulative", *_MEDIAN_COLUMNS]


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
            self._medians: np.ndarray | None = None     # cached; the stress lists stop growing after STRESS_ROWS rows
            self._sorted: tuple[np.ndarray, np.ndarray] | None = None  # cached checkups(), reset when a check-up is added
            self._anchor: tuple[float, float] = (0.0, 100.0)  # anchor of _sorted
            self._columns = self._positions = None      # column layout of the history table, checked at every call
            self._public_only = True
            self.memo: dict = {}                        # what the models derive from the check-ups alone; cleared when a check-up is added

        def update(self, history) -> "CellCache":
            n = len(history)
            if n < self.n_rows:  # not a continuation of the previous call: a new cell
                self.reset()
            if n == self.n_rows:
                return self
            start = self.n_rows
            values = self._new_rows(history, start)  # (new rows, len(_UPDATE_COLUMNS)): one pandas conversion for all the columns read
            # A gap carries no CU observation. Compare with the last observed pair across and within calls.
            prev_e, prev_s = self._last
            for e, s in values[:, :2].tolist():
                if math.isfinite(e) and math.isfinite(s):
                    if e != prev_e or s != prev_s:
                        self.cu_e.append(e)
                        self.cu_s.append(s)
                        self._sorted = None
                        self.memo.clear()
                    prev_e, prev_s = e, s
            self._last = prev_e, prev_s
            room = STRESS_ROWS - self.n_rows
            if room > 0:
                for column, name in enumerate(_MEDIAN_COLUMNS, 6):
                    self._stress[name].extend(values[:room, column].tolist())
                self._medians = None
            last_row = values[-1]
            self.origin_efc, self.age_days = float(last_row[2]), float(last_row[3])
            self.hot_hours, self.high_soc_hours = float(last_row[4]), float(last_row[5])
            self.n_rows = n
            return self

        def _new_rows(self, history, start: int) -> np.ndarray:
            """The rows of `history` from `start`, restricted to _UPDATE_COLUMNS, as a float array. The positions of the columns are cached and
            checked against the table at every call; a table that cannot be converted as a whole (an extra text column) is read column by column."""
            columns = history.columns
            if self._columns is None or not columns.equals(self._columns):
                positions = columns.get_indexer(_UPDATE_COLUMNS)
                if (positions < 0).any():
                    raise KeyError(_UPDATE_COLUMNS[int(np.flatnonzero(positions < 0)[0])])
                self._columns, self._positions = columns, positions
                self._public_only = not any(name in columns for name in ("domain_id", "cell_id", "point_index", "soh_pct"))
            if not self._public_only:
                return history.iloc[start:, self._positions].to_numpy(float)
            try:
                return history.iloc[start:].to_numpy(float)[:, self._positions]
            except (TypeError, ValueError):
                return np.column_stack([history[name].to_numpy(float)[start:] for name in _UPDATE_COLUMNS])

        def _sorted_checkups(self) -> tuple[np.ndarray, np.ndarray]:
            """The check-ups ordered by EFC and the anchor, built once per set of check-ups. The arrays are the cache's own: never handed out."""
            if self._sorted is None:
                e, s = np.asarray(self.cu_e, float), np.asarray(self.cu_s, float)
                order = np.argsort(e, kind="stable")
                e, s = e[order], s[order]
                e.flags.writeable = s.flags.writeable = False
                self._sorted = (e, s)
                self._anchor = (float(e[-1]), float(s[-1])) if len(e) else (0.0, 100.0)
            return self._sorted

        def checkups(self) -> tuple[np.ndarray, np.ndarray]:
            """Check-ups seen so far, ordered by EFC, as (EFC, SoH). Fresh arrays: the caller may modify them, the cache keeps its own (the sort is
            done once per set of check-ups). Handing out the cache's read-only arrays instead would save 0.012 to 0.024 s on the hybrid's run on
            v2, under 1 % of the scorer's predict_s."""
            e, s = self._sorted_checkups()
            return e.copy(), s.copy()

        def anchor(self) -> tuple[float, float]:
            """(EFC, SoH) of the last check-up; (0, 100) when none is available yet."""
            self._sorted_checkups()
            return self._anchor

        def staleness(self) -> float:
            """EFC since the last check-up, clipped at 0 (in train the check-up can be a few EFC ahead of its row)."""
            return max(self.origin_efc - self.anchor()[0], 0.0)

        def descriptor(self) -> np.ndarray:
            """Stress descriptor of the cell (see STRESS_NAMES): median over the first STRESS_ROWS rows plus cumulative shares."""
            if self._medians is None:
                self._medians = np.array([_median(self._stress[c]) for c in _MEDIAN_COLUMNS])
            out = np.empty(len(STRESS_NAMES))
            out[:len(_MEDIAN_COLUMNS)] = self._medians
            hours = max(self.age_days * 24.0, 1e-6)
            out[-3:] = self.hot_hours / hours, self.high_soc_hours / hours, self.origin_efc / max(self.age_days, 1e-6)
            return out


    def curve_from_decay(cache: CellCache, target_efc, decay) -> np.ndarray:
        """SoH(t) = anchor SoH - (decay(t) - decay(anchor EFC)) for t after the anchor, linear interpolation of the check-ups before it,
        clipped to [0, 100]. `decay` must be non-decreasing, so the curve never rises after the anchor."""
        t = np.asarray(target_efc, float)
        e, s = cache.checkups()
        anchor_e, anchor_s = cache.anchor()
        after = t >= anchor_e
        if after.all():  # the usual case: same numbers as the general path below, without the masks
            return np.clip(anchor_s - np.maximum(decay(t) - decay(np.array([anchor_e]))[0], 0.0), 0.0, 100.0)
        out = np.empty_like(t)
        if after.any():
            out[after] = anchor_s - np.maximum(decay(t[after]) - decay(np.array([anchor_e]))[0], 0.0)
        if (~after).any():
            out[~after] = np.interp(t[~after], e, s) if len(e) > 1 else anchor_s
        return np.clip(out, 0.0, 100.0)


    def make_monotone(target_efc, soh) -> np.ndarray:
        """Non-increasing in the target EFC, whatever the order of the targets."""
        t, y = np.asarray(target_efc, float), np.asarray(soh, float)
        if t.size < 2 or bool((t[1:] >= t[:-1]).all()):  # already sorted (what the scorer sends): the stable argsort would be the identity
            return np.clip(np.minimum.accumulate(y), 0.0, 100.0)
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
            # optional weight of every row in the kernel (external cells counted less); absent = every row counts 1, the original numbers
            self.row_weight = np.asarray(data["row_weight"], float) if "row_weight" in data else None
            self._z = (self.x - self.center) / self.scale
            if self.row_weight is None:
                self.global_cov = np.cov(self.theta.T) + 1e-9 * np.eye(2)
            else:
                self.global_cov = np.cov(self.theta.T, aweights=self.row_weight) + 1e-9 * np.eye(2)

        def weights(self, descriptor) -> np.ndarray:
            z = (np.asarray(descriptor, float) - self.center) / self.scale
            z = np.where(np.isfinite(z), z, 0.0)  # a missing component counts as an average one (the training mean): no NaN weights
            k = self.keep if self.row_weight is None else self.keep * self.row_weight
            w = np.exp(-0.5 * ((self._z - z) ** 2).sum(axis=1) / self.bandwidth ** 2) * k + 1e-12 * k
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
        index (tree after tree); child[2 * node] and child[2 * node + 1] are its left and right child, and a leaf points to itself on both
        sides, so walking a reached leaf leaves it where it is. lr_value is learning_rate * value, the product that used to be taken at every
        call. Same numbers as the JSON lists."""
        if ensemble.get("compiled"):
            return ensemble
        trees = ensemble["trees"]
        sizes = [len(tree["left"]) for tree in trees]
        roots = np.r_[0, np.cumsum(sizes)[:-1]].astype(np.intp) if trees else np.zeros(0, np.intp)
        child, leaves, feature, threshold, value = [], [], [], [], []
        for root, tree in zip(roots, trees):
            own = np.arange(len(tree["left"]), dtype=np.intp) + root
            tree_left, tree_right = np.asarray(tree["left"], np.int64), np.asarray(tree["right"], np.int64)
            leaf = tree_left < 0
            pair = np.empty(2 * len(own), dtype=np.intp)
            pair[0::2], pair[1::2] = np.where(leaf, own, tree_left + root), np.where(leaf, own, tree_right + root)
            child.append(pair)
            leaves.append(leaf)
            feature.append(np.where(leaf, 0, np.asarray(tree["feature"], np.int64)))  # a leaf reads column 0, as before, and never moves
            threshold.append(np.asarray(tree["threshold"], float))
            value.append(np.asarray(tree["value"], float))

        def flat(parts: list, dtype) -> np.ndarray:
            return np.concatenate(parts).astype(dtype) if parts else np.zeros(0, dtype)
        return {"compiled": True, "init": float(ensemble["init"]), "roots": roots, "child": flat(child, np.intp), "leaf": flat(leaves, bool),
                "feature": flat(feature, np.intp), "threshold": flat(threshold, float),
                "lr_value": float(ensemble["learning_rate"]) * flat(value, float), "depth": max((int(tree["depth"]) for tree in trees), default=0)}


    COMPACT_AFTER = (4, 7)  # levels after which the (row, tree) pairs that already sit on a leaf stop being walked


    def ensemble_predict(ensemble: dict, features: np.ndarray) -> np.ndarray:
        """Gradient boosting exported as plain arrays (init + learning_rate * sum of trees): no sklearn needed at inference.
        All trees walk all rows together; the sum is accumulated tree after tree, in the same order as a loop over trees. Most pairs reach a
        leaf long before the deepest tree ends, so the pairs still walking are compacted at COMPACT_AFTER: the comparisons and the leaves
        are the same, only the pairs that would stay where they are are no longer visited."""
        compiled = compile_ensemble(ensemble)
        features = np.ascontiguousarray(features, dtype=float)
        roots = compiled["roots"]
        n, n_trees = len(features), len(roots)
        if n_trees == 0 or n == 0:
            return np.full(n, compiled["init"])
        child, feature, threshold, leaf = compiled["child"], compiled["feature"], compiled["threshold"], compiled["leaf"]
        flat_features = features.ravel()
        offset = np.repeat(np.arange(n, dtype=np.intp) * features.shape[1], n_trees)
        final = np.broadcast_to(roots, (n, n_trees)).reshape(-1).copy()  # the node every (row, tree) pair ends on
        node, walking = final, None                                       # walking: positions in `final` of the pairs still being walked
        for level in range(compiled["depth"]):
            go_left = flat_features[offset + feature[node]] <= threshold[node]
            node = child[(node << 1) + ~go_left]
            if level + 1 in COMPACT_AFTER:
                moving = ~leaf[node]
                if walking is None:
                    final, walking = node, np.flatnonzero(moving)
                    node, offset = node[walking], offset[walking]
                else:
                    final[walking[~moving]] = node[~moving]
                    walking, node, offset = walking[moving], node[moving], offset[moving]
        if walking is None:
            final = node
        else:
            final[walking] = node
        terms = np.empty((n, n_trees + 1))
        terms[:, 0] = compiled["init"]
        terms[:, 1:] = compiled["lr_value"][final].reshape(n, n_trees)
        return np.cumsum(terms, axis=1)[:, -1]  # sequential: ((init + t0) + t1) + ..., the order of the former loop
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
