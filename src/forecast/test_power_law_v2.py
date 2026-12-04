"""power_law_v2 and its cross-validation harness. Synthetic data only."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecast import cv, diagnose, fitting, fitting_v2, package
from src.forecast.candidates import power_law, power_law_v2
from src.forecast.candidates.power_law_v2 import Model, StressCache
from src.forecast.common import PriorTable
from src.forecast.schema import FEATURES
from src.forecast.test_forecast import synthetic_cells, synthetic_train, trained_weights
from src.forecast.test_package import load_packaged, through_json


def v2_weights(cells: dict[str, pd.DataFrame], **options) -> dict:
    return fitting_v2.fit(cells, **options)


class StressTest(unittest.TestCase):
    def test_incremental_stress_equals_the_batch_one(self) -> None:
        frame = synthetic_cells()["cell_03"]
        cache = StressCache()
        for n in (1, 7, 40, 41, 100, len(frame)):
            cache.update(frame[FEATURES].iloc[:n])
            np.testing.assert_allclose(cache.stress(), fitting_v2.stress_at(frame, [n - 1])[0], rtol=1e-10, atol=1e-12)

    def test_stress_is_causal(self) -> None:
        frame = synthetic_cells()["cell_03"][FEATURES]
        changed = frame.copy()
        numeric = [column for column in frame.columns if column != "has_cu"]
        changed.loc[changed.index[50:], numeric] = 9999.0
        a, b = StressCache().update(frame.iloc[:50]), StressCache().update(changed.iloc[:50])
        np.testing.assert_array_equal(a.stress(), b.stress())

    def test_a_shorter_history_starts_a_new_cell(self) -> None:
        cells = synthetic_cells()
        cache = StressCache().update(cells["cell_00"][FEATURES])
        cache.update(cells["cell_09"][FEATURES].iloc[:5])
        np.testing.assert_allclose(cache.stress(), StressCache().update(cells["cell_09"][FEATURES].iloc[:5]).stress())


class ReductionTest(unittest.TestCase):
    def test_with_no_ridge_no_recent_weights_and_cap_3_it_is_power_law_exactly(self) -> None:
        cells = synthetic_cells()
        weights = trained_weights(cells)["power_law"]
        frame = cells["cell_03"]
        efc = frame["EFC"].to_numpy(float)
        for origin in (0, 20, 60, 120):
            targets = efc[origin + 1:][::9]
            a = power_law.predict(power_law.Model(weights), frame[FEATURES].iloc[: origin + 1].copy(), targets)
            b = power_law_v2.predict(Model(weights), frame[FEATURES].iloc[: origin + 1].copy(), targets)
            np.testing.assert_array_equal(a, b)


class RidgeAndGateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cells = synthetic_cells()
        cls.entries = fitting.prior_entries(cls.cells)

    def test_solve_ridge_recovers_a_planted_linear_relation(self) -> None:
        rng = np.random.default_rng(0)
        Z = rng.normal(size=(200, 4))
        coef = np.array([[1.0, -2.0], [0.5, 0.0], [0.0, 1.5], [-1.0, 0.3], [0.2, 0.2]])
        theta = np.c_[np.ones(200), Z] @ coef
        np.testing.assert_allclose(fitting_v2.solve_ridge(Z, theta, np.full(200, 1 / 200), 1e-9), coef, atol=1e-6)

    def test_gate_far_from_every_training_cell_uses_the_ridge_and_near_a_twin_uses_the_kernel(self) -> None:
        weights = v2_weights(self.cells)
        model = Model(weights)
        self.assertIsNotNone(model.ridge)
        cache = StressCache().update(self.cells["cell_03"][FEATURES].iloc[:120])
        near_mean, _ = power_law_v2.prior_of(model, cache)
        kernel_mean, _ = model.prior.theta_prior(cache.descriptor())
        ridge_mean = power_law_v2.ridge_mean(model.ridge, cache.stress())
        mass = power_law_v2.kernel_mass(model.prior, cache.descriptor())
        rho = mass / (model.gate_epsilon + mass)
        np.testing.assert_allclose(near_mean, rho * kernel_mean + (1 - rho) * ridge_mean)
        far = cache.descriptor() + 1e3 * model.prior.scale  # a stress profile nobody in training has
        self.assertLess(power_law_v2.kernel_mass(model.prior, far), 1e-9)

        class Far(StressCache):
            def descriptor(self):
                return far
        far_cache = Far().update(self.cells["cell_03"][FEATURES].iloc[:120])
        far_mean, far_cov = power_law_v2.prior_of(model, far_cache)
        np.testing.assert_allclose(far_mean, ridge_mean, atol=1e-6)
        np.testing.assert_allclose(far_cov, model.ridge["cov"], atol=1e-6)

    def test_a_missing_stress_feature_counts_as_an_average_one(self) -> None:
        model = Model(v2_weights(self.cells))
        value = power_law_v2.ridge_mean(model.ridge, np.array([np.nan, np.nan, np.nan, np.nan]))
        np.testing.assert_allclose(value, model.ridge["coef"][0])

    def test_too_few_cells_for_a_ridge_means_no_ridge(self) -> None:
        few = {name: self.cells[name] for name in list(self.cells)[:3]}
        ridge, loo = fitting_v2.fit_ridge(few, fitting.prior_entries(few))
        self.assertIsNone(ridge)
        self.assertEqual(loo, {})

    def test_leave_one_out_ridge_never_saw_its_cell(self) -> None:
        ridge, loo = fitting_v2.fit_ridge(self.cells, self.entries)
        self.assertEqual(set(loo), set(self.entries))
        final = np.asarray(ridge["coef"])
        self.assertTrue(any(not np.allclose(np.asarray(loo[name]["coef"]), final) for name in loo))


class RecentWeightsTest(unittest.TestCase):
    @staticmethod
    def cache_with(e: list[float], soh: list[float]) -> StressCache:
        cache = StressCache()
        cache.cu_e, cache.cu_s = list(e), list(soh)
        cache.n_rows = 10
        cache.origin_efc, cache.age_days = e[-1], 100.0
        cache._stress = {c: [20.0, 20.0] for c in cache._stress}
        return cache

    def test_with_a_huge_recent_weight_and_no_prior_the_fit_is_the_log_log_line_through_the_last_checkups(self) -> None:
        weights = trained_weights(synthetic_cells())["power_law"]
        e = [10.0, 30.0, 60.0, 100.0, 150.0, 220.0]
        soh = [100.0 - 0.9 * x ** 0.5 if x < 100 else 100.0 - 0.9 * 100 ** 0.5 - 0.02 * (x - 100) ** 1.4 for x in e]
        model = Model({**weights, "recent_k": 3, "recent_weight": 1e6, "c_max": 3.0, "strength": 1e12, "noise_scale": 1.0})
        cache = self.cache_with(e, soh)
        log_b, c = power_law_v2.posterior(model, cache)
        slope, intercept = np.polyfit(np.log(e[-3:]), np.log(100.0 - np.asarray(soh[-3:])), 1)
        self.assertAlmostEqual(c, slope, places=3)
        self.assertAlmostEqual(log_b, intercept, places=3)

    def test_no_recent_weight_means_the_plain_fit(self) -> None:
        weights = trained_weights(synthetic_cells())["power_law"]
        e, soh = [10.0, 30.0, 60.0, 100.0], [98.0, 96.0, 94.5, 93.0]
        plain = power_law_v2.posterior(Model(weights), self.cache_with(e, soh))
        for options in ({"recent_k": 3, "recent_weight": 1.0}, {"recent_k": 0, "recent_weight": 7.0}):
            self.assertEqual(power_law_v2.posterior(Model({**weights, **options}), self.cache_with(e, soh)), plain)

    def test_the_exponent_cap_holds(self) -> None:
        weights = trained_weights(synthetic_cells())["power_law"]
        e = [10.0, 30.0, 60.0, 100.0, 150.0]
        soh = [100.0 - 0.001 * x ** 2.5 for x in e]  # a steeply accelerating cell
        capped = Model({**weights, "recent_k": 3, "recent_weight": 3.0, "c_max": 0.7, "strength": 1e6, "noise_scale": 1e-6})
        self.assertLessEqual(power_law_v2.posterior(capped, self.cache_with(e, soh))[1], 0.7)


class FittedModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cells = synthetic_cells()
        cls.weights = {"v2": v2_weights(cls.cells), "a": v2_weights(cls.cells, recent=False), "b": v2_weights(cls.cells, ridge=False)}

    def test_weights_describe_the_requested_variant_and_survive_json(self) -> None:
        self.assertIn("ridge", self.weights["v2"])
        self.assertEqual((self.weights["v2"]["recent_k"], self.weights["v2"]["recent_weight"], self.weights["v2"]["c_max"]), (3, 3.0, 1.5))
        self.assertNotIn("ridge", self.weights["b"])
        self.assertEqual((self.weights["a"]["recent_k"], self.weights["a"]["c_max"]), (0, 3.0))
        for weights in self.weights.values():
            self.assertEqual(json.loads(json.dumps(weights)).keys(), weights.keys())

    def test_prediction_is_causal(self) -> None:
        frame = self.cells["cell_03"]
        changed = frame.copy()
        changed.iloc[70:, [frame.columns.get_loc(c) for c in ("t_mean", "hot_hours_cumulative", "EFC_last_cu", "soh_last_cu")]] = 1e6
        targets = np.array([90.0, 400.0, 1500.0])
        a = power_law_v2.predict(Model(self.weights["v2"]), frame[FEATURES].iloc[:70].copy(), targets)
        b = power_law_v2.predict(Model(self.weights["v2"]), changed[FEATURES].iloc[:70].copy(), targets)
        np.testing.assert_array_equal(a, b)

    def test_packaged_folder_gives_the_predictions_of_the_repository_module_and_valid_outputs(self) -> None:
        frame = self.cells["cell_03"]
        efc = frame["EFC"].to_numpy(float)
        with tempfile.TemporaryDirectory() as tmp:
            folder = package.assemble_folder("power_law_v2", Path(tmp) / "f", self.weights["v2"])
            self.assertEqual({f.name for f in folder.iterdir()}, {"submission.py", "weights.json", "requirements.txt"})
            package.smoke_test(folder)
            module, model = load_packaged(folder)
            reference = Model(self.weights["v2"])
            for origin in (0, 20, 60, 100):
                targets = efc[origin + 1:][::7]
                history = frame[FEATURES].iloc[: origin + 1]
                packaged = module.predict(copy.deepcopy(model), history.copy(), targets.copy())
                np.testing.assert_array_equal(packaged, power_law_v2.predict(copy.deepcopy(reference), history.copy(), targets.copy()))
                self.assertTrue(np.isfinite(packaged).all() and ((packaged >= 0) & (packaged <= 100)).all())
                self.assertTrue((np.diff(packaged) <= 1e-9).all())
            awkward = {"1 row": frame[FEATURES].iloc[:1], "1 row json": through_json(frame[FEATURES].iloc[:1])}
            no_cu = frame[FEATURES].iloc[:61].copy()
            no_cu["has_cu"] = False
            no_cu[["EFC_last_cu", "soh_last_cu"]] = np.nan
            awkward["no check-up"] = no_cu
            missing_stress = frame[FEATURES].iloc[:61].copy()
            missing_stress[["high_c_rate_hours_cumulative", "duration_hours"]] = np.nan  # what the variant adds to the shared descriptor
            awkward["missing stress columns"] = missing_stress
            for label, history in awkward.items():
                for targets in (np.array([5.0, 70.0, 5000.0]), np.array([5000.0, 70.0, 5.0])):
                    out = np.asarray(module.predict(copy.deepcopy(model), history.copy(), targets.copy()), float)
                    self.assertTrue(np.isfinite(out).all() and ((out >= 0) & (out <= 100)).all(), label)
                    order = np.argsort(targets)
                    self.assertTrue((np.diff(out[order]) <= 1e-9).all(), label)


class FoldsAndDecisionTest(unittest.TestCase):
    def test_cv_folds_are_deterministic_disjoint_whole_cells_stratified_by_domain(self) -> None:
        train = synthetic_train()
        a, b = cv.cv_folds(train), cv.cv_folds(train)
        self.assertEqual(a, b)
        domain = cv.domains_of(train)
        for seed in cv.SEEDS:
            folds = [f for f in a if f["name"].startswith(f"cv_s{seed}_")]
            self.assertEqual(len(folds), cv.FOLDS)
            self.assertEqual(sorted(c for f in folds for c in f["valid"]), sorted(domain.index))
            for fold in folds:
                self.assertFalse(set(fold["train"]) & set(fold["valid"]))
                self.assertEqual(set(fold["train"]) | set(fold["valid"]), set(domain.index))
            for name in domain.unique():
                sizes = [int((domain[f["valid"]] == name).sum()) for f in folds]
                self.assertLessEqual(max(sizes) - min(sizes), 1, f"seed {seed} {name}")
        self.assertNotEqual({tuple(f["valid"]) for f in a if f["name"].startswith("cv_s0")}, {tuple(f["valid"]) for f in a if f["name"].startswith("cv_s1")})

    def test_lodo_holds_one_whole_domain_out(self) -> None:
        train = synthetic_train()
        domain = cv.domains_of(train)
        folds = cv.lodo_folds(train)
        self.assertEqual(len(folds), domain.nunique())
        for fold in folds:
            self.assertEqual(len(set(domain[fold["valid"]])), 1)
            self.assertFalse(set(domain[fold["train"]]) & set(domain[fold["valid"]]))

    def test_the_decision_rule(self) -> None:
        base = {"cv": [5.0] * 15, "lodo": {"b346": 5.0, "d18b": 6.0, "e304": 9.0}, "v1": 5.1215, "v2": 4.2862}
        good = {"cv": [4.7] * 15, "lodo": {"b346": 4.9, "d18b": 5.5, "e304": 8.0}, "v1": 5.0, "v2": 4.2}
        self.assertTrue(cv.decide(base, good)["accepted"])
        cases = {"gain below 0.2": {**good, "cv": [4.85] * 15}, "wins 7 of 15": {**good, "cv": [3.0] * 7 + [5.01] * 8},
                 "one LODO domain lost": {**good, "lodo": {**good["lodo"], "d18b": 6.0}}, "v1 not below": {**good, "v1": 5.1215},
                 "v2 above": {**good, "v2": 4.2863}}
        for label, candidate in cases.items():
            with self.subTest(label):
                self.assertFalse(cv.decide(base, candidate)["accepted"], label)
        edge = {**good, "cv": [4.8] * 15}  # exactly the minimum gain (up to float)
        self.assertEqual(cv.decide(base, {**edge, "cv": [4.8 - 1e-9] * 15})["checks"]["(1) CV mean gain >= 0.2"], True)
        self.assertTrue(cv.decide(base, {**good, "cv": [3.0] * 8 + [5.01] * 7})["checks"]["(2) CV wins >= 8/15"])


class DiagnoseTest(unittest.TestCase):
    def test_knee_cells_are_the_ones_whose_fade_accelerates(self) -> None:
        flags = diagnose.knee_flags(synthetic_cells())  # the synthetic odd cells have a late quadratic knee, the even ones do not
        self.assertEqual({name for name, flag in flags.items() if flag}, {f"cell_{i:02d}" for i in range(12) if i % 2})

    def test_contributions_sum_to_the_macro_mae_even_when_two_folds_share_a_cell(self) -> None:
        table = pd.DataFrame({"fold": ["a", "a", "b", "b"], "cell_id": ["c1", "c1", "c1", "c2"], "rows": [1, 50, 1, 50],
                              "checkups": [0, 3, 0, 3], "pairs": [10, 5, 4, 6], "abs_sum": [30.0, 10.0, 8.0, 12.0]})
        macro = (40 / 15 + 8 / 4 + 12 / 6) / 3  # three (fold, cell) units: c1 in fold a, c1 and c2 in fold b
        self.assertAlmostEqual(diagnose.share_by(table, diagnose.CHECKUP_BINS, "checkups")["contribution to macro MAE"].sum(), macro)
        self.assertAlmostEqual(diagnose.share_by(table, diagnose.ROW_BINS, "rows")["contribution to macro MAE"].sum(), macro)


if __name__ == "__main__":
    unittest.main()
