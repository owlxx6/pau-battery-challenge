"""The speed-ups of the inference path change nothing: every forecast equals, bit for bit, what the former code gave.

The former code is rewritten here, as it was before the speed-up: a CellCache with nothing cached (columns read one by one, check-ups sorted
and the stress medians recomputed at every call), the kernel weights computed once per prior, the masks of curve_from_decay, the argsort of
make_monotone, the loop over trees. Synthetic data only.
"""
import copy
import unittest

import numpy as np
import pandas as pd

from src.forecast import common
from src.forecast.candidates import power_law, residual_ml
from src.forecast.common import STRESS_ROWS, CellCache, compile_ensemble, ensemble_predict, make_monotone
from src.forecast.schema import FEATURES
from src.forecast.test_forecast import synthetic_cells, trained_weights
from src.forecast.test_package import through_json


class FormerCellCache:
    """CellCache before the speed-up: nothing is kept between calls except what the history itself adds."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.n_rows = 0
        self.cu_e: list[float] = []
        self.cu_s: list[float] = []
        self._last = (np.nan, np.nan)
        self.origin_efc = self.age_days = np.nan
        self.hot_hours = self.high_soc_hours = 0.0
        self._stress = {c: [] for c in common._MEDIAN_COLUMNS}

    def update(self, history) -> "FormerCellCache":
        n = len(history)
        if n < self.n_rows:
            self.reset()
        if n == self.n_rows:
            return self
        new = history.iloc[self.n_rows:]
        efc = new["EFC"].to_numpy(float)
        ce, cs = new["EFC_last_cu"].to_numpy(float), new["soh_last_cu"].to_numpy(float)
        prev_e, prev_s = np.r_[self._last[0], ce[:-1]], np.r_[self._last[1], cs[:-1]]
        finite = np.isfinite(ce) & np.isfinite(cs)
        for i in np.flatnonzero(finite & ((ce != prev_e) | (cs != prev_s))):
            self.cu_e.append(float(ce[i]))
            self.cu_s.append(float(cs[i]))
        if finite.any():
            last = np.flatnonzero(finite)[-1]
            self._last = (float(ce[last]), float(cs[last]))
        room = STRESS_ROWS - self.n_rows
        if room > 0:
            for column in common._MEDIAN_COLUMNS:
                self._stress[column].extend(new[column].to_numpy(float)[:room].tolist())
        self.origin_efc = float(efc[-1])
        self.age_days = float(new["age_days"].to_numpy(float)[-1])
        self.hot_hours = float(new["hot_hours_cumulative"].to_numpy(float)[-1])
        self.high_soc_hours = float(new["high_soc_hours_cumulative"].to_numpy(float)[-1])
        self.n_rows = n
        return self

    def checkups(self) -> tuple[np.ndarray, np.ndarray]:
        e, s = np.asarray(self.cu_e, float), np.asarray(self.cu_s, float)
        order = np.argsort(e, kind="stable")
        return e[order], s[order]

    def anchor(self) -> tuple[float, float]:
        e, s = self.checkups()
        return (float(e[-1]), float(s[-1])) if len(e) else (0.0, 100.0)

    def staleness(self) -> float:
        return max(self.origin_efc - self.anchor()[0], 0.0)

    def descriptor(self) -> np.ndarray:
        medians = [common._median(self._stress[c]) for c in common._MEDIAN_COLUMNS]
        hours = max(self.age_days * 24.0, 1e-6)
        return np.array(medians + [self.hot_hours / hours, self.high_soc_hours / hours, self.origin_efc / max(self.age_days, 1e-6)])


def former_posterior(model: power_law.Model, cache: FormerCellCache) -> tuple[float, float]:
    descriptor = cache.descriptor()
    mean, cov = model.prior.theta_prior(descriptor)  # the kernel weights are computed here ...
    precision = np.linalg.inv(cov * model.strength)
    noise = model.noise_scale * max(model.prior.noise_prior(descriptor), 1e-4)  # ... and again here
    e, s = cache.checkups()
    A, b = precision.copy(), precision @ mean
    if len(e):
        X = np.c_[np.ones(len(e)), np.log(np.maximum(e, 1.0))]
        y = np.log(np.maximum(100.0 - s, power_law.SOH_FLOOR))
        A += X.T @ X / noise
        b += X.T @ y / noise
    log_b, c = np.linalg.solve(A, b)
    return float(log_b), float(np.clip(c, model.c_min, model.c_max))


def former_curve_from_decay(cache: FormerCellCache, target_efc, decay) -> np.ndarray:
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


def former_make_monotone(target_efc, soh) -> np.ndarray:
    t, y = np.asarray(target_efc, float), np.asarray(soh, float)
    order = np.argsort(t, kind="stable")
    out = np.empty_like(y)
    out[order] = np.minimum.accumulate(y[order])
    return np.clip(out, 0.0, 100.0)


def former_power_law_predict(model: power_law.Model, cache: FormerCellCache, target_efc) -> np.ndarray:
    """posterior + curve + make_monotone + the cap at the last check-up, as power_law.predict did."""
    log_b, c = former_posterior(model, cache)
    scale = np.exp(log_b)
    curve = former_curve_from_decay(cache, target_efc, lambda z: scale * np.maximum(z, 1.0) ** c)
    return np.minimum(former_make_monotone(target_efc, curve), np.clip(cache.anchor()[1], 0.0, 100.0))


def former_pair_features(model: residual_ml.Model, cache: FormerCellCache, target_efc) -> tuple[np.ndarray, np.ndarray]:
    t = np.asarray(target_efc, float)
    e, s = cache.checkups()
    anchor_e, anchor_s = cache.anchor()
    log_b, c = former_posterior(model.base, cache)
    scale = np.exp(log_b)
    base = former_curve_from_decay(cache, t, lambda z: scale * np.maximum(z, 1.0) ** c)
    horizon_anchor = np.maximum(t - anchor_e, 0.0)
    rate_last2 = float(max((s[-2] - s[-1]) / (e[-1] - e[-2]), 0.0)) if len(e) > 1 and e[-1] > e[-2] else 0.0
    rate_all = float(max((s[0] - s[-1]) / (e[-1] - e[0]), 0.0)) if len(e) > 1 and e[-1] > e[0] else 0.0
    n = len(t)
    columns = [t - cache.origin_efc, horizon_anchor, np.log1p(horizon_anchor), np.full(n, cache.staleness()), np.full(n, float(len(e))),
               np.full(n, anchor_s), np.full(n, anchor_e), np.full(n, cache.origin_efc), np.full(n, cache.age_days), anchor_s - base, base,
               np.full(n, log_b), np.full(n, c), np.full(n, rate_last2), np.full(n, rate_all)]
    columns += [np.full(n, v) for v in cache.descriptor()]
    return np.round(np.column_stack(columns), residual_ml.FEATURE_DECIMALS), base


def target_sets(frame: pd.DataFrame, origin: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """The targets the scorer sends (increasing, after the origin) and the awkward ones (shuffled, before the last check-up, repeated)."""
    efc = frame["EFC"].to_numpy(float)
    after = efc[origin + 1:][::7]
    before = efc[: origin + 1][:: max(1, (origin + 1) // 5)]
    return {"increasing": after, "shuffled": rng.permutation(np.r_[before, after]), "with ties": np.r_[after, after[:3]], "before only": before}


class PowerLawNonRegressionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cells = synthetic_cells()
        cls.weights = trained_weights(cls.cells)

    def test_power_law_predict_equals_the_former_path_bit_for_bit(self) -> None:
        for name, frame in self.cells.items():
            for kind in ("increasing", "shuffled", "with ties", "before only"):
                model, former = power_law.Model(self.weights["power_law"]), FormerCellCache()
                rng = np.random.default_rng(len(name) + len(kind))
                for origin in range(0, len(frame), 8):
                    history = frame[FEATURES].iloc[: origin + 1]
                    targets = target_sets(frame, origin, rng)[kind]
                    if not targets.size:
                        continue
                    expected = former_power_law_predict(model, former.update(history), targets)
                    np.testing.assert_array_equal(power_law.predict(model, history, targets.copy()), expected, err_msg=f"{name} {kind} origin {origin}")

    def test_the_same_through_the_scorers_json_form_with_null_columns(self) -> None:
        for name in ("cell_00", "cell_03"):
            frame = self.cells[name]
            model, former = power_law.Model(self.weights["power_law"]), FormerCellCache()
            for origin in (0, 1, 9, 17, 40, 41, 100):
                history = through_json(frame[FEATURES].iloc[: origin + 1])
                if origin == 9:
                    history = history.assign(EFC_last_cu=np.nan, soh_last_cu=np.nan)  # check-up columns with no value at all
                targets = frame["EFC"].to_numpy(float)[origin + 1:][::9]
                expected = former_power_law_predict(model, former.update(history), targets)
                np.testing.assert_array_equal(power_law.predict(model, history, targets), expected, err_msg=f"{name} origin {origin}")

    def test_the_residual_features_equal_the_former_construction(self) -> None:
        weights = self.weights["residual_ml"]
        for name in ("cell_01", "cell_08"):
            frame = self.cells[name]
            model, former = residual_ml.Model(weights), FormerCellCache()
            for origin in range(0, len(frame), 16):
                history = frame[FEATURES].iloc[: origin + 1]
                targets = frame["EFC"].to_numpy(float)[origin + 1:][::7]
                if not targets.size:
                    continue
                features, base = residual_ml.pair_features(model, model.cache.update(history), targets)
                expected_features, expected_base = former_pair_features(model, former.update(history), targets)
                np.testing.assert_array_equal(features, expected_features, err_msg=f"{name} origin {origin}")
                np.testing.assert_array_equal(base, expected_base)


class CellCacheTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.frame = synthetic_cells()["cell_03"][FEATURES]

    def assert_same_state(self, cache: CellCache, former: FormerCellCache, label: str) -> None:
        self.assertEqual((cache.cu_e, cache.cu_s, cache._last), (former.cu_e, former.cu_s, former._last), label)
        self.assertEqual((cache.origin_efc, cache.age_days, cache.hot_hours, cache.high_soc_hours), (former.origin_efc, former.age_days, former.hot_hours,
                                                                                                    former.high_soc_hours), label)
        np.testing.assert_array_equal(cache.descriptor(), former.descriptor(), err_msg=label)
        np.testing.assert_array_equal(cache.checkups()[0], former.checkups()[0], err_msg=label)
        np.testing.assert_array_equal(cache.checkups()[1], former.checkups()[1], err_msg=label)
        self.assertEqual(cache.anchor(), former.anchor(), label)

    def test_missing_rows_cannot_duplicate_a_checkup_at_any_batch_boundary(self) -> None:
        rng = np.random.default_rng(7)
        for trial in range(25):
            frame = self.frame.iloc[:120].copy().reset_index(drop=True)
            for column in ("EFC_last_cu", "soh_last_cu"):
                frame.loc[rng.random(len(frame)) < 0.25, column] = np.nan
            frame.loc[rng.random(len(frame)) < 0.1, "EFC_last_cu"] = frame["EFC_last_cu"].shift(1)  # repeated values around the gaps
            cache, size = CellCache(), 0
            while size < len(frame):
                size = min(len(frame), size + int(rng.integers(1, 20)))
                cache.update(frame.iloc[:size])
                pairs = frame.iloc[:size][["EFC_last_cu", "soh_last_cu"]].dropna()
                distinct = pairs.loc[pairs.ne(pairs.shift()).any(axis=1)]
                np.testing.assert_array_equal(cache.cu_e, distinct["EFC_last_cu"])
                np.testing.assert_array_equal(cache.cu_s, distinct["soh_last_cu"])

    def test_checkups_are_copies_and_the_cache_arrays_are_never_handed_out(self) -> None:
        cache = CellCache().update(self.frame.iloc[:100])
        e, s = cache.checkups()
        self.assertGreater(len(e), 2)
        before = (e.copy(), s.copy())
        e[:] = -1.0
        s[:] = -1.0  # a caller writing into what it got must not touch the cache
        np.testing.assert_array_equal(cache.checkups()[0], before[0])
        np.testing.assert_array_equal(cache.checkups()[1], before[1])
        self.assertEqual(cache.anchor(), (float(before[0][-1]), float(before[1][-1])))
        for array in cache._sorted:
            with self.assertRaises(ValueError):
                array[0] = 0.0  # the private arrays are read-only

    def test_what_the_models_derive_from_the_check_ups_is_dropped_when_a_check_up_arrives(self) -> None:
        cache = CellCache()
        counts, seen = [], None
        for size in range(8, 160, 8):
            cache.update(self.frame.iloc[:size])
            power_law.posterior(power_law.Model(trained_weights(synthetic_cells())["power_law"]), cache) if size == 8 else None
            terms = power_law.regression_terms(cache, *cache.checkups()) if len(cache.cu_e) else None
            counts.append(len(cache.cu_e))
            if terms is not None and seen is not None and counts[-1] == counts[-2]:
                self.assertIs(cache.memo["power_law_terms"], seen)  # same set of check-ups: the very same terms
            if terms is not None:
                seen = cache.memo["power_law_terms"]
        self.assertGreater(counts[-1], counts[0])

    def test_a_layout_change_between_calls_is_followed_and_a_missing_column_is_named(self) -> None:
        frame = self.frame.iloc[:60]
        cache = CellCache().update(frame.iloc[:30])
        reordered = frame[list(reversed(FEATURES))]
        former = FormerCellCache().update(frame.iloc[:30])
        cache.update(reordered)
        former.update(reordered)
        self.assert_same_state(cache, former, "columns in the reverse order")
        with self.assertRaises(KeyError) as error:
            CellCache().update(frame.drop(columns=["age_days"]))
        self.assertIn("age_days", str(error.exception))

    def test_an_extra_text_column_falls_back_to_reading_the_columns_one_by_one(self) -> None:
        frame = self.frame.iloc[:60].assign(label="x")
        cache, former = CellCache().update(frame), FormerCellCache().update(frame)
        self.assert_same_state(cache, former, "extra text column")


class TreesAndCurvesTest(unittest.TestCase):
    @staticmethod
    def loop_over_trees(ensemble: dict, features: np.ndarray) -> np.ndarray:
        out, rows = np.full(len(features), float(ensemble["init"])), np.arange(len(features))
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

    @staticmethod
    def caterpillar(depth: int, rng: np.random.Generator, columns: int) -> dict:
        """A tree that is a chain: node k splits and its left child is a leaf, so a row that keeps going right walks `depth` levels."""
        size = 2 * depth + 1
        left, right = [-1] * size, [-1] * size
        feature, threshold = [0] * size, [0.0] * size
        for k in range(depth):
            left[2 * k], right[2 * k] = 2 * k + 1, 2 * k + 2
            feature[2 * k], threshold[2 * k] = int(rng.integers(columns)), float(rng.normal())
        return {"left": left, "right": right, "feature": feature, "threshold": threshold, "value": rng.normal(size=size).tolist(), "depth": depth}

    def test_trees_deeper_than_the_compaction_levels_give_the_same_sums(self) -> None:
        rng = np.random.default_rng(3)
        columns = 6
        trees = [self.caterpillar(int(depth), rng, columns) for depth in (12, 12, 9, 5, 3, 1, 12, 8)]
        ensemble = {"init": 0.25, "learning_rate": 0.08, "trees": trees}
        rows = np.vstack([rng.normal(size=(200, columns)), np.full((5, columns), 50.0), np.full((5, columns), -50.0), np.full((1, columns), np.nan)])
        for features in (rows, rows[:1], rows[:0]):
            np.testing.assert_array_equal(ensemble_predict(ensemble, features), self.loop_over_trees(ensemble, features))
        deepest = compile_ensemble(ensemble)
        self.assertEqual(deepest["depth"], 12)
        self.assertGreater(deepest["depth"], max(common.COMPACT_AFTER))

    def test_the_sorted_targets_shortcuts_equal_the_general_paths(self) -> None:
        rng = np.random.default_rng(5)
        cache = CellCache().update(synthetic_cells()["cell_03"][FEATURES].iloc[:150])
        decay = lambda z: 0.7 * np.maximum(z, 1.0) ** 0.4  # noqa: E731
        anchor_e = cache.anchor()[0]
        for targets in (np.sort(rng.uniform(anchor_e, anchor_e + 500, 40)), np.sort(rng.uniform(0, anchor_e + 300, 40)), rng.permutation(np.sort(rng.uniform(anchor_e, anchor_e + 90, 25))),
                        np.full(5, anchor_e), np.array([anchor_e + 3.0]), np.array([]), np.array([anchor_e + 10.0, anchor_e + 1e7])):  # the last one is clipped at 0
            np.testing.assert_array_equal(common.curve_from_decay(cache, targets, decay), former_curve_from_decay(FormerFromCache(cache), targets, decay))
            soh = rng.uniform(0, 100, len(targets))
            np.testing.assert_array_equal(make_monotone(targets, soh), former_make_monotone(targets, soh))
        ties_nan = np.array([5.0, np.nan, 7.0])
        np.testing.assert_array_equal(make_monotone(ties_nan, np.array([9.0, 8.0, 7.0])), former_make_monotone(ties_nan, np.array([9.0, 8.0, 7.0])))


class FormerFromCache:
    """The reading side of a CellCache seen through the former interface (for curve_from_decay, which only needs check-ups and the anchor)."""

    def __init__(self, cache: CellCache) -> None:
        self.cache = cache

    def checkups(self):
        return self.cache.checkups()

    def anchor(self):
        return self.cache.anchor()


if __name__ == "__main__":
    unittest.main()
