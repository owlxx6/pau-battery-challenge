"""Stress-descriptor detector: descriptors, causality, calibration, the lockbox exclusion, the hybrid's route, the packaged file and the
leave-one-domain-out evaluation. Synthetic data only."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecast import build, ood, ood_stress, ood_stress_eval, package
from src.forecast.candidates import hybrid, power_law, residual_ml
from src.forecast.schema import FEATURES
from src.forecast.test_forecast import synthetic_cells, trained_weights
from src.forecast.test_package import load_packaged, through_json

NAMES = ood_stress.FEATURE_NAMES
PREREGISTRATION = Path(__file__).resolve().parent / "ood_stress_preregistration.txt"


def history(n: int = 40, temp: float = 25.0, soc: float = 0.5, current: float = 1.0, rest: float = 0.1, hot: float = 0.0,
            high_soc: float = 0.2, high_c: float = 0.1) -> pd.DataFrame:
    """A history with constant per-row columns and cumulative hours growing with EFC (hot / high-SoC / high-C-rate hours per EFC)."""
    efc = np.arange(1, n + 1, dtype=float)
    frame = pd.DataFrame({name: np.zeros(n) for name in FEATURES})
    frame["EFC"] = efc
    frame["duration_hours"] = 1.0
    for name, value in (("t_mean", temp), ("soc_mean", soc), ("i_rms", current), ("rest_fraction", rest)):
        frame[name] = value
    for name, rate in (("hot_hours_cumulative", hot), ("high_soc_hours_cumulative", high_soc), ("high_c_rate_hours_cumulative", high_c)):
        frame[name] = rate * efc
    return frame


def neighbours_by_hand(z: np.ndarray, k: int) -> np.ndarray:
    scores = []
    for i in range(len(z)):
        distances = sorted(float(np.sqrt(np.mean((z[i] - z[j]) ** 2))) for j in range(len(z)) if j != i)
        scores.append(sum(distances[:k]) / k)
    return np.array(scores)


class DescriptorTest(unittest.TestCase):
    def test_values_follow_the_preregistered_definitions(self) -> None:
        got = ood_stress.describe(history(temp=30.0, soc=0.6, current=2.0, rest=0.3, hot=0.5, high_soc=0.25, high_c=1.0))
        np.testing.assert_allclose(got, [30.0, 0.6, 2.0, 0.3, np.log1p(0.5), np.log1p(0.25), np.log1p(1.0)])

    def test_cumulative_hours_use_the_efc_of_row_33_with_a_floor_of_one(self) -> None:
        frame = history(hot=0.0, high_soc=0.0, high_c=0.0)
        frame.loc[32, "high_soc_hours_cumulative"] = 66.0
        frame["EFC"] = np.linspace(0.1, 0.5, len(frame))  # 0.5 EFC at row 33: max(EFC, 1) = 1
        self.assertAlmostEqual(ood_stress.describe(frame)[5], np.log1p(66.0))

    def test_medians_ignore_an_outlier_row_and_non_finite_values(self) -> None:
        frame = history(temp=20.0)
        frame.loc[5, "t_mean"] = 999.0
        frame.loc[6, "soc_mean"] = np.nan
        frame.loc[7, "i_rms"] = np.inf
        got = ood_stress.describe(frame)
        np.testing.assert_allclose(got[:4], [20.0, 0.5, 1.0, 0.1])

    def test_invalid_descriptors(self) -> None:
        for label, broken in {"short": history(n=32), "empty": history(n=0), "no finite t_mean": history().assign(t_mean=np.nan),
                              "nan cumulative at row 33": history().assign(hot_hours_cumulative=lambda f: f.hot_hours_cumulative.where(f.index != 32)),
                              "negative hours": history().assign(high_soc_hours_cumulative=-1.0),
                              "nan EFC at row 33": history().assign(EFC=lambda f: f.EFC.where(f.index != 32))}.items():
            with self.subTest(label):
                self.assertFalse(np.isfinite(ood_stress.describe(broken)).all())

    def test_nothing_after_row_33_is_read(self) -> None:
        full = history(n=100, temp=24.0)
        changed = full.copy()
        changed.loc[33:, list(FEATURES)] = np.nan
        np.testing.assert_array_equal(ood_stress.describe(full), ood_stress.describe(changed))
        np.testing.assert_array_equal(ood_stress.describe(full), ood_stress.describe(full.iloc[:33]))

    def test_only_public_history_columns_are_needed(self) -> None:
        needed = [*ood_stress.MEDIAN_COLUMNS, "EFC", *ood_stress.CUMULATIVE_COLUMNS]
        full = history()
        np.testing.assert_array_equal(ood_stress.describe(full[needed]), ood_stress.describe(full))
        with self.assertRaises(KeyError):
            ood_stress.describe(full.drop(columns=["i_rms"]))
        secret = full.assign(soh_pct=0.0, domain_id="secret", cell_id="secret", point_index=7)
        np.testing.assert_array_equal(ood_stress.describe(secret), ood_stress.describe(full))


class CalibrationTest(unittest.TestCase):
    def test_threshold_is_the_95th_percentile_of_the_leave_one_cell_out_scores_and_scale_is_floored(self) -> None:
        rng = np.random.default_rng(3)
        x = rng.normal(size=(25, len(NAMES))) * [3.0, 0.2, 0.5, 0.1, 1.0, 1.0, 1.0] + [20.0, 0.5, 2.0, 0.3, 1.0, 1.0, 1.0]
        weights = ood_stress.fit_descriptors(x)
        iqr = np.percentile(x, 75, axis=0) - np.percentile(x, 25, axis=0)
        np.testing.assert_allclose(weights["scale"], np.maximum(iqr, ood_stress.SCALE_FLOOR))
        np.testing.assert_allclose(weights["center"], np.median(x, axis=0))
        z = (x - weights["center"]) / np.asarray(weights["scale"])
        np.testing.assert_allclose(weights["reference_z"], z)
        self.assertAlmostEqual(weights["threshold"], float(np.percentile(neighbours_by_hand(z, 3), 95)), places=12)
        self.assertEqual((weights["kind"], weights["k"], weights["n_rows"], weights["n_train_cells"]), ("stress_knn", 3, 33, 25))

    def test_constant_training_descriptors_fall_back_to_the_floors(self) -> None:
        weights = ood_stress.fit_descriptors(np.tile([20.0, 0.5, 1.0, 0.1, 0.2, 0.3, 0.4], (6, 1)))
        np.testing.assert_allclose(weights["scale"], ood_stress.SCALE_FLOOR)
        self.assertEqual(weights["threshold"], 1e-8)

    def test_a_score_is_the_mean_of_the_three_nearest_cells_after_standardisation(self) -> None:
        weights = {"kind": "stress_knn", "version": 1, "feature_names": list(NAMES), "n_rows": 33, "k": 3, "percentile": 95.0,
                   "center": [1.0] * 7, "scale": [2.0] * 7, "reference_z": [[float(v)] * 7 for v in (0, 1, 2, 3, 10)],
                   "threshold": 1.0, "n_train_cells": 5}
        detector = ood_stress.StressDetector(weights)
        # raw 9 -> z = (9 - 1) / 2 = 4; its RMS distances to the reference cells 3, 2, 1, 0, 10 are 1, 2, 3, 4, 6: the three nearest average 2
        self.assertAlmostEqual(detector.score(np.full(7, 9.0)), 2.0, places=12)

    def test_k_is_reduced_when_there_are_few_cells_and_two_valid_cells_are_needed(self) -> None:
        self.assertEqual(ood_stress.fit_descriptors(np.arange(21.0).reshape(3, 7))["k"], 2)
        with self.assertRaises(ValueError):
            ood_stress.fit_descriptors(np.arange(7.0).reshape(1, 7))
        valid_only = ood_stress.fit_descriptors(np.vstack([np.arange(14.0).reshape(2, 7), np.full(7, np.nan)]))
        self.assertEqual(valid_only["n_train_cells"], 2)

    def test_weights_are_json_ready_and_validated(self) -> None:
        weights = ood_stress.fit_descriptors(np.random.default_rng(0).normal(size=(10, 7)))
        clone = json.loads(json.dumps(weights, allow_nan=False))
        probe = history(temp=22.0)
        self.assertEqual(ood_stress.StressDetector(clone).classify(probe), ood_stress.StressDetector(weights).classify(probe))
        for key, value in (("kind", "other"), ("feature_names", ["a"]), ("n_rows", 65)):
            with self.assertRaises(ValueError):
                ood_stress.StressDetector({**weights, key: value})


class DetectorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.train = {f"cell_{i}": history(temp=20.0 + 0.5 * i, soc=0.45 + 0.01 * i, hot=0.02 * i, high_soc=0.2 + 0.01 * i) for i in range(12)}
        self.detector = ood_stress.StressDetector(ood_stress.fit(self.train))

    def test_training_like_cells_pass_and_far_cells_are_flagged(self) -> None:
        self.assertFalse(self.detector.classify(history(temp=23.0, soc=0.5, hot=0.1))["is_ood"])
        for far in (history(temp=60.0), history(current=9.0), history(rest=0.9), history(high_c=40.0), history(hot=30.0)):
            self.assertTrue(self.detector.classify(far)["is_ood"])

    def test_invalid_histories_are_out_of_domain_without_a_distance(self) -> None:
        for broken in (history(n=20), history().assign(t_mean=np.nan)):
            result = self.detector.classify(broken)
            self.assertTrue(result["is_ood"])
            self.assertFalse(result["sufficient_history"])
            self.assertIsNone(result["distance"])
            self.assertIs(type(result["is_ood"]), bool)

    def test_same_decision_at_any_history_length_and_after_other_calls(self) -> None:
        probe = history(n=33, temp=26.0)
        expected = self.detector.classify(probe)
        self.detector.classify(history(n=200, temp=90.0))
        self.assertEqual(self.detector.classify(history(n=150, temp=26.0)), expected)

    def test_the_fit_does_not_depend_on_private_columns_or_the_order_of_the_cells(self) -> None:
        marked = {name: frame.assign(soh_pct=-1.0, domain_id="secret") for name, frame in self.train.items()}
        reordered = dict(reversed(list(self.train.items())))
        self.assertEqual(ood_stress.fit(marked), ood_stress.fit(self.train))
        self.assertEqual(ood_stress.fit(reordered), ood_stress.fit(self.train))


class LockboxTest(unittest.TestCase):
    def test_the_stress_detector_never_sees_the_lockbox_cells(self) -> None:
        lockbox = sorted(build.lockbox_cell_ids())
        self.assertEqual(len(lockbox), 15)
        cells = {f"cell_{i}": history(temp=20.0 + i) for i in range(6)}
        cells.update({name: history(temp=80.0 + i) for i, name in enumerate(lockbox[:4])})
        with_lockbox = build.fit_detector(cells, "stress_knn")
        without = build.fit_detector({n: f for n, f in cells.items() if n not in lockbox}, "stress_knn")
        self.assertEqual(with_lockbox["n_train_cells"], 6)
        self.assertEqual(with_lockbox, without)
        self.assertNotIn("kind", build.fit_detector(cells, "knn_prefix"))  # the detector of ood.py keeps every cell it is given
        self.assertEqual(build.fit_detector(cells, "knn_prefix")["n_train_cells"], 10)
        with self.assertRaises(ValueError):
            build.fit_detector(cells, "other")

    def test_the_default_detector_is_still_the_one_of_ood_py(self) -> None:
        self.assertEqual(build.DEFAULT_DETECTOR, "knn_prefix")  # flipped only if the pre-registered acceptance rule is met

    def test_the_evaluation_leaves_the_lockbox_out(self) -> None:
        lockbox = sorted(build.lockbox_cell_ids())
        cells = {name: history(temp=20.0).assign(domain_id="domain_aaaa0000") for name in ("cell_a", "cell_b", *lockbox[:3])}
        table = ood_stress_eval.descriptor_table(cells, build.lockbox_cell_ids())
        self.assertEqual(sorted(table.index), ["cell_a", "cell_b"])


class HybridRouteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cells = synthetic_cells()
        cls.cells = cells
        cls.weights = trained_weights(cells)
        known = {name: frame[FEATURES] for name, frame in cells.items() if frame["domain_id"].iloc[0] == "domain_aaaa0000"}
        cls.ood_weights = ood_stress.fit(known)
        cls.hybrid_weights = {**cls.weights["residual_ml"], "ood": cls.ood_weights}

    def model(self):
        return hybrid.Model(self.hybrid_weights, hybrid.OODAdapter(self.ood_weights))

    def test_the_adapter_follows_the_weights(self) -> None:
        self.assertIsInstance(hybrid.OODAdapter(self.ood_weights).detector, ood_stress.StressDetector)
        old = ood.fit({name: frame[FEATURES] for name, frame in self.cells.items()})
        self.assertIsInstance(hybrid.OODAdapter(old).detector, ood.OODDetector)

    def test_a_known_cell_goes_to_residual_ml_and_a_far_cell_to_power_law(self) -> None:
        for name, expect_ood in (("cell_03", False), ("cell_09", True)):
            frame = self.cells[name]
            efc = frame["EFC"].to_numpy(float)
            model = self.model()
            for rows in (20, 33, 70, 120):
                targets = efc[rows + 5::9]
                got = hybrid.predict(model, frame[FEATURES].iloc[:rows], targets)
                self.assertTrue(np.isfinite(got).all() and ((got >= 0) & (got <= 100)).all())
            self.assertIs(model.out_of_domain, expect_ood, name)
            self.assertIsNone(model.detector_error)
            after = frame[FEATURES].iloc[:120]
            targets = efc[125:200:9]
            expected_model = (power_law.Model(self.hybrid_weights["power_law"]) if expect_ood else residual_ml.Model(self.hybrid_weights))
            expected = (power_law if expect_ood else residual_ml).predict(copy.deepcopy(expected_model), after, targets)
            np.testing.assert_allclose(hybrid.predict(copy.deepcopy(model), after, targets), expected, err_msg=name)

    def test_a_cell_with_a_missing_column_is_sent_to_power_law_and_the_error_is_kept(self) -> None:
        frame = self.cells["cell_03"][FEATURES].drop(columns=["i_rms"])
        model = self.model()
        efc = self.cells["cell_03"]["EFC"].to_numpy(float)
        with self.assertRaises(KeyError):  # power_law / residual_ml need the column too; the point here is the detector's own guard
            hybrid.predict(model, frame.iloc[:40], efc[45:60:5])
        self.assertTrue(model.out_of_domain)
        self.assertIn("KeyError", model.detector_error)


class PackagedStressHybridTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cells = synthetic_cells()
        weights = trained_weights(cells)
        known = {name: frame[FEATURES] for name, frame in cells.items() if frame["domain_id"].iloc[0] == "domain_aaaa0000"}
        cls.weights = {**weights["residual_ml"], "ood": ood_stress.fit(known)}
        cls.folder = package.assemble_folder("hybrid", Path(cls.tmp.name) / "hybrid", cls.weights)
        cls.module, cls.model = load_packaged(cls.folder)
        cls.cells = cells

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_the_folder_is_three_files_and_runs_in_a_clean_interpreter(self) -> None:
        self.assertEqual({file.name for file in self.folder.iterdir()}, {"submission.py", "requirements.txt", "weights.json"})
        code = (self.folder / "submission.py").read_text(encoding="utf-8")
        self.assertIn("ood_stress", code)
        self.assertEqual(package.imported_modules(code) - set(__import__("sys").stdlib_module_names), {"numpy"})
        self.assertEqual(len(package.smoke_test(self.folder)), 3)

    def test_the_inlined_detector_classifies_like_the_repository_detector(self) -> None:
        self.assertFalse(hasattr(self.module.ood_stress, "fit"))
        self.assertFalse(hasattr(self.module.ood_stress, "fit_descriptors"))
        inlined, original = self.module.ood_stress.StressDetector(self.weights["ood"]), ood_stress.StressDetector(self.weights["ood"])
        frame = self.cells["cell_09"][FEATURES]
        for rows in (0, 1, 33, 61, 140):
            self.assertEqual(inlined.classify(frame.iloc[:rows]), original.classify(frame.iloc[:rows]), rows)
        self.assertEqual(inlined.classify(through_json(frame.iloc[:40])), original.classify(through_json(frame.iloc[:40])))
        broken = frame.iloc[:61].copy()
        broken["t_mean"] = np.nan
        self.assertEqual(inlined.classify(broken), original.classify(broken))

    def test_predictions_equal_the_repository_modules_and_stay_in_range(self) -> None:
        reference = hybrid.Model(self.weights, hybrid.OODAdapter(self.weights["ood"]))
        for name in ("cell_03", "cell_09"):
            frame = self.cells[name]
            efc = frame["EFC"].to_numpy(float)
            packaged, repository = copy.deepcopy(self.model), copy.deepcopy(reference)
            for rows in (20, 33, 70, 120):
                targets = efc[rows + 5::9]
                got = self.module.predict(packaged, frame[FEATURES].iloc[:rows].copy(), targets.copy())
                np.testing.assert_array_equal(got, hybrid.predict(repository, frame[FEATURES].iloc[:rows].copy(), targets.copy()))
                self.assertTrue(np.isfinite(got).all() and ((got >= 0) & (got <= 100)).all())
            self.assertIs(packaged.out_of_domain, repository.out_of_domain)


class EvaluationTest(unittest.TestCase):
    @staticmethod
    def table(sizes: dict[str, int], centres: dict[str, float], seed: int = 0) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        rows = {}
        for domain, size in sizes.items():
            for i in range(size):
                rows[f"{domain}_{i:02d}"] = {"domain": domain, **dict(zip(NAMES, centres[domain] + 0.05 * rng.normal(size=len(NAMES)) * ood_stress.SCALE_FLOOR))}
        return pd.DataFrame.from_dict(rows, orient="index")

    def test_folds_are_balanced_inside_each_domain_and_reproducible(self) -> None:
        table = self.table({"domain_a": 23, "domain_b": 7}, {"domain_a": 0.0, "domain_b": 1.0})
        fold = ood_stress_eval.fold_of_cells(table)
        for domain in ("domain_a", "domain_b"):
            sizes = fold[table["domain"] == domain].value_counts()
            self.assertLessEqual(sizes.max() - sizes.min(), 1)
        pd.testing.assert_series_equal(fold, ood_stress_eval.fold_of_cells(table))

    def test_far_apart_domains_are_all_recalled_with_few_false_positives(self) -> None:
        table = self.table({"domain_a": 40, "domain_b": 12, "domain_c": 8}, {"domain_a": 0.0, "domain_b": 30.0, "domain_c": 60.0})
        summary, per_cell = ood_stress_eval.leave_one_domain_out(table)
        self.assertEqual(list(summary["held_out_domain"]), ["domain_a", "domain_b", "domain_c"])
        np.testing.assert_array_equal(summary["recall"], [1.0, 1.0, 1.0])
        self.assertTrue((summary["false_positives"] <= 0.3).all())
        self.assertEqual(len(per_cell), 3 * len(table))
        self.assertTrue(per_cell.loc[per_cell["role"] == "held out", "flagged"].all())

    def test_domains_that_look_alike_are_not_recalled(self) -> None:
        table = self.table({"domain_a": 30, "domain_b": 30}, {"domain_a": 0.0, "domain_b": 0.0})
        summary, _ = ood_stress_eval.leave_one_domain_out(table)
        self.assertTrue((summary["recall"] < 0.5).all())
        self.assertFalse(summary["passes"].any())

    def test_cross_fitting_never_judges_a_cell_by_a_detector_that_saw_it(self) -> None:
        table = self.table({"domain_a": 30}, {"domain_a": 0.0})
        table.loc["domain_a_00", list(NAMES)] = 500.0  # a far outlier inside the pool: in no fold can it be explained by the cells it was fitted with
        flags = ood_stress_eval.cross_fitted_flags(table)
        self.assertTrue(flags["domain_a_00"])
        self.assertLessEqual(int(flags.sum()), 6)  # and the 29 ordinary cells are flagged at about the calibrated rate, not wholesale

    def test_a_missing_descriptor_is_flagged(self) -> None:
        table = self.table({"domain_a": 12}, {"domain_a": 0.0})
        weights = ood_stress.fit_descriptors(ood_stress_eval.descriptors(table))
        table.iloc[0, 1] = np.nan
        self.assertTrue(ood_stress_eval.flagged(weights, table)[0])


class PreregistrationTest(unittest.TestCase):
    def test_the_text_and_the_code_state_the_same_variant(self) -> None:
        text = PREREGISTRATION.read_text(encoding="utf-8")
        for name in NAMES:
            self.assertIn(name, text)
        floors = ", ".join(repr(float(value)) for value in ood_stress.SCALE_FLOOR)
        self.assertIn(f"({floors})", text)
        self.assertIn(f"first {ood_stress.N_ROWS} rows", text)
        self.assertIn(f"k = {ood_stress.K_NEIGHBORS}", text)
        self.assertIn(f"np.percentile(leave-one-cell-out scores, {int(ood_stress.PERCENTILE)})", text)
        self.assertIn("hybrid v1 < 4.0 AND hybrid v2 <= 4.2862", text)
        self.assertEqual((ood_stress_eval.MIN_RECALL, ood_stress_eval.MAX_FALSE_POSITIVES, ood_stress_eval.FOLDS, ood_stress_eval.SEED), (0.8, 0.1, 5, 0))


if __name__ == "__main__":
    unittest.main()
