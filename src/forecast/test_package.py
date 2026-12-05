"""Packaged submission folders: one self-contained file, the same results as the repository modules, valid outputs on awkward inputs.
Synthetic data only."""
import ast
import copy
import importlib.util
import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecast import ood, package, server_check
from src.forecast.candidates import anchor_only, hybrid, per_cell_rate, power_law, residual_ml
from src.forecast.schema import FEATURES
from src.forecast.test_forecast import synthetic_cells, trained_weights

CANDIDATES = ["anchor_only", "per_cell_rate", "power_law", "residual_ml", "hybrid"]
LOG_HORIZON = 2  # column of log1p(horizon from the last check-up) in residual_ml's feature matrix
EXPECTED_FILES = {"submission.py", "requirements.txt", "weights.json"}


def hostile_ensemble() -> dict:
    """A correction of -500 points at long horizons and +500 at short ones: the output must stay in [0, 100] whatever the trees say."""
    stump = {"left": [1, -1, -1], "right": [2, -1, -1], "feature": [LOG_HORIZON, 0, 0], "threshold": [1.0, 0.0, 0.0],
             "value": [0.0, 500.0, -500.0], "depth": 1}
    return {"init": 0.0, "learning_rate": 1.0, "trees": [stump]}


def load_packaged(folder: Path):
    """Import submission.py the way the organizers' worker does and call load_model()."""
    spec = importlib.util.spec_from_file_location(f"packaged_{folder.name}", folder / "submission.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, module.load_model()


def through_json(frame: pd.DataFrame) -> pd.DataFrame:
    """The frame as the organizers' worker rebuilds it: JSON with 15 decimals, NaN as null (an all-null column becomes object dtype)."""
    return pd.DataFrame(json.loads(frame.to_json(orient="values", double_precision=15)), columns=FEATURES)


def top_level_segments(source: str) -> dict[str, str]:
    """Source text of every top-level function, class and constant, by name."""
    segments = {}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            segments[node.name] = ast.get_source_segment(source, node)
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            segments[node.targets[0].id] = ast.get_source_segment(source, node)
    return segments


class PackageHelpersTest(unittest.TestCase):
    def test_vendor_drops_the_src_fallback_and_keeps_the_local_import(self) -> None:
        source = "import numpy as np\n\ntry:\n    from common import A, B\n    import power_law\nexcept ImportError:  # repo\n    from src.forecast.common import A, B\n    from src.forecast.candidates import power_law\n\nx = 1\n"
        self.assertEqual(package.vendor(source), "import numpy as np\n\nfrom common import A, B\nimport power_law\n\nx = 1\n")

    def test_requirements_are_lower_bounds_of_the_installed_versions_and_never_pinned(self) -> None:
        text = package.inference_requirements()
        self.assertNotIn("==", text)
        self.assertTrue(all(re.fullmatch(r"[A-Za-z0-9_.-]+>=\d+(\.\d+)*\S*", line) for line in text.splitlines()), text)
        self.assertEqual({line.split(">=")[0] for line in text.splitlines()}, set(package.INFERENCE_DEPENDENCIES))

    def test_a_folder_that_imports_src_or_a_third_party_module_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "submission.py").write_text("import numpy as np\nfrom src.forecast.common import CellCache\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "src"):
                package.check_self_contained(folder)
            (folder / "submission.py").write_text("import numpy as np\nimport sklearn\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sklearn"):
                package.check_self_contained(folder)

    def test_a_folder_with_more_than_the_submission_files_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("submission.py", "requirements.txt", "common.py"):
                (folder / name).write_text("import numpy as np\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "expected"):
                package.check_self_contained(folder)

    def test_nothing_is_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "kept.txt").write_text("x", encoding="utf-8")
            with self.assertRaises(SystemExit):
                package.assemble_folder("power_law", Path(tmp), {"a": 1})
            self.assertEqual((Path(tmp) / "kept.txt").read_text(encoding="utf-8"), "x")

    def test_server_check_verdicts(self) -> None:
        self.assertTrue(server_check.verdict({"mae": 5.121, "predict_s": 1.0}, 5.121)[1])
        self.assertFalse(server_check.verdict({"mae": 5.2, "predict_s": 1.0}, 5.121)[1])
        self.assertFalse(server_check.verdict({"mae": float("nan"), "predict_s": 1.0}, None)[1])
        self.assertFalse(server_check.verdict({"error": "boom"}, None)[1])
        self.assertTrue(server_check.verdict({"mae": 3.9, "predict_s": 1.0}, None)[1])  # in-sample run: only has to be finite


class BundleTest(unittest.TestCase):
    def test_ood_keeps_the_detector_code_unchanged_and_drops_training_and_command_line(self) -> None:
        original = (package.build.CODE / "ood.py").read_text(encoding="utf-8")
        kept, needed = package.prepared("ood")
        before, after = top_level_segments(original), top_level_segments(kept)
        dropped = package.NOT_FOR_INFERENCE["ood"]
        self.assertEqual(set(before) - set(after), dropped)
        self.assertEqual({"prefix_descriptors", "describe", "_transform", "_distances", "OODDetector"} <= set(after), True)
        for name, text in after.items():
            self.assertEqual(text, before[name], f"{name} changed")  # byte for byte the detector of the repository
        self.assertEqual(package.imported_modules(kept), {"numpy"})  # no pandas, argparse, json, pathlib, src
        self.assertNotIn("__main__", kept)
        self.assertEqual(needed, [])

    def test_modules_are_inlined_dependencies_first_and_no_import_of_ours_remains(self) -> None:
        order = package.inlined_order("hybrid")
        self.assertEqual(set(order), {"common", "ood", "ood_stress", "power_law", "residual_ml"})
        self.assertLess(order.index("common"), order.index("power_law"))
        self.assertLess(order.index("power_law"), order.index("residual_ml"))
        for name in CANDIDATES:
            source = package.bundle(name)
            self.assertEqual({module for module in package.imported_modules(source) if package.module_file(module)}, set(), name)
            self.assertFalse(package.imported_modules(source) - set(__import__("sys").stdlib_module_names) - {"numpy"}, name)

    def test_a_multi_line_string_that_is_not_a_docstring_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "multi-line"):
            package.check_reindentable("x", 'TEXT = """a\nb"""\n')
        package.check_reindentable("x", '"""docstring\nover lines"""\n\ndef f():\n    """another\n    one"""\n')


class PackagedFolderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cells = synthetic_cells()
        weights = trained_weights(cells)
        weights["hybrid"] = {**weights["residual_ml"], "ood": ood.fit(cells)}
        cls.weights = weights
        cls.folders = {name: package.assemble_folder(name, Path(cls.tmp.name) / name, weights[name]) for name in CANDIDATES}
        hostile = {**weights["residual_ml"], "ensemble": hostile_ensemble(), "shrink": 1.0}
        cls.folders["residual_ml_hostile"] = package.assemble_folder("residual_ml", Path(cls.tmp.name) / "residual_ml_hostile", hostile)
        cls.loaded = {name: load_packaged(folder) for name, folder in cls.folders.items()}
        cls.frame = cells["cell_03"]

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    # ---- the folder on its own
    def test_each_folder_runs_in_a_clean_interpreter_started_elsewhere(self) -> None:
        for name, folder in self.folders.items():
            with self.subTest(name):
                self.assertEqual(len(package.smoke_test(folder)), 3)

    def test_the_folder_is_exactly_the_submission_files(self) -> None:
        for name, folder in self.folders.items():
            with self.subTest(name):
                files = {file.name for file in folder.iterdir()}
                self.assertEqual(files, EXPECTED_FILES - ({"weights.json"} if name == "anchor_only" else set()))
                code = (folder / "submission.py").read_text(encoding="utf-8")
                self.assertNotIn("import src", code)
                self.assertNotIn("from src", code)
                self.assertNotIn("pandas", package.imported_modules(code))
                if name != "anchor_only":  # anchor_only has no weights to load
                    self.assertIn("Path(__file__).resolve().parent", code)

    def test_hybrid_has_one_weights_file_with_the_detector_inside(self) -> None:
        weights = json.loads((self.folders["hybrid"] / "weights.json").read_text(encoding="utf-8"))
        self.assertIn("ood", weights)
        self.assertEqual(sorted(weights["ood"]), sorted(self.weights["hybrid"]["ood"]))

    # ---- same results as the repository modules
    def reference(self, name: str):
        weights = self.weights[name]
        return {"anchor_only": lambda: (anchor_only, anchor_only.Model()),
                "per_cell_rate": lambda: (per_cell_rate, per_cell_rate.Model(weights)),
                "power_law": lambda: (power_law, power_law.Model(weights)),
                "residual_ml": lambda: (residual_ml, residual_ml.Model(weights)),
                "hybrid": lambda: (hybrid, hybrid.Model(weights, hybrid.OODAdapter(weights["ood"])))}[name]()

    def test_the_single_file_gives_exactly_the_predictions_of_the_repository_modules(self) -> None:
        efc = self.frame["EFC"].to_numpy(float)
        for name in CANDIDATES:
            module, model = self.loaded[name]
            reference_module, reference_model = self.reference(name)
            for origin in (0, 20, 32, 40, 60, 100):
                targets = efc[origin + 1:][::7]
                if not targets.size:
                    continue
                history = self.frame[FEATURES].iloc[: origin + 1]
                with self.subTest(name=name, origin=origin):
                    packaged = module.predict(copy.deepcopy(model), history.copy(), targets.copy())
                    expected = reference_module.predict(copy.deepcopy(reference_model), history.copy(), targets.copy())
                    np.testing.assert_array_equal(packaged, expected)

    def test_the_inlined_detector_classifies_like_the_repository_detector(self) -> None:
        module, _ = self.loaded["hybrid"]
        inlined, original = module.ood.OODDetector(self.weights["hybrid"]["ood"]), ood.OODDetector(self.weights["hybrid"]["ood"])
        for rows in (0, 1, 9, 33, 61, 120):
            history = self.frame[FEATURES].iloc[:rows]
            self.assertEqual(inlined.classify(history), original.classify(history), rows)
        broken = self.frame[FEATURES].iloc[:61].copy()
        broken["t_mean"] = np.nan
        self.assertEqual(inlined.classify(broken), original.classify(broken))

    def test_hybrid_asks_the_detector_once_at_33_rows_and_never_records_an_error(self) -> None:
        module, model = self.loaded["hybrid"]
        fresh = copy.deepcopy(model)
        efc = self.frame["EFC"].to_numpy(float)
        module.predict(fresh, self.frame[FEATURES].iloc[:32].copy(), efc[40:50])
        self.assertIsNone(fresh.out_of_domain)
        module.predict(fresh, self.frame[FEATURES].iloc[:61].copy(), efc[70:80])
        self.assertIn(fresh.out_of_domain, (True, False))
        frozen = fresh.out_of_domain
        module.predict(fresh, self.frame[FEATURES].iloc[:120].copy(), efc[121:130])
        self.assertIs(fresh.out_of_domain, frozen)
        self.assertIsNone(fresh.detector_error)

    # ---- awkward inputs
    def test_interleaved_cells_cold_start_negative_lag_and_extreme_targets(self):
        histories = [self.frame[FEATURES].iloc[:65].copy() for _ in range(2)]
        histories[0][["has_cu", "soh_last_cu", "EFC_last_cu"]] = [False, np.nan, np.nan]
        histories[1]["EFC_last_cu"] = histories[1]["EFC"] + 8.8
        histories[1]["soh_last_cu"] = 90.
        for name in ("power_law", "hybrid"):
            module, pristine = self.loaded[name]
            states = [copy.deepcopy(pristine), copy.deepcopy(pristine)]
            for size in range(1, 66, 8):
                for i, frame in enumerate(histories):
                    hist = through_json(frame.iloc[:size])
                    origin = hist["EFC"].iloc[-1]
                    targets = origin + np.array([6000., 2., 2., 8.8, 1., 12000.])
                    actual = module.predict(states[i], hist, targets)
                    expected = module.predict(copy.deepcopy(pristine), hist, targets)
                    altered = hist.assign(domain_id="foreign", cell_id="other", point_index=-1, soh_pct=-999.)
                    np.testing.assert_array_equal(expected, module.predict(copy.deepcopy(pristine), altered, targets))
                    np.testing.assert_array_equal(actual, expected)
                    self.validate(name, actual, targets, hist, f"cell {i} at {size}")
                    self.assertEqual(actual[1], actual[2])

    def test_packaged_detector_fallback_reports_its_cause(self):
        from unittest.mock import Mock
        module, original = self.loaded["hybrid"]
        model = copy.deepcopy(original)
        model.detector = Mock()
        model.detector.is_out_of_domain.side_effect = ValueError("invalid calibration")
        with self.assertWarnsRegex(RuntimeWarning, "invalid calibration"):
            module.predict(model, self.frame[FEATURES].iloc[:33], np.array([100.]))
        self.assertTrue(model.out_of_domain)

    def test_private_values_are_never_converted_to_numbers(self):
        class Private:
            def __float__(self):
                raise AssertionError("an inference path accessed a private value")

        history = self.frame[FEATURES].iloc[:41]
        extra = history.assign(**{k: Private() for k in ("cell_id", "domain_id", "point_index", "soh_pct")})
        for name in ("hybrid", "power_law"):
            targets = np.array([80., 140.])
            np.testing.assert_array_equal(self.predict(name, history, targets), self.predict(name, extra, targets))

    def test_delayed_first_call_uses_same_ood_evidence_as_incremental_worker(self):
        frame = self.frame[FEATURES].iloc[:81].copy()
        frame.loc[frame.index[33:], "t_mean"] = 5000.
        targets = np.array([100., 200.])
        module, model = self.loaded["hybrid"]
        streamed, direct = copy.deepcopy(model), copy.deepcopy(model)
        for size in range(1, len(frame) + 1, 8):
            expected = module.predict(streamed, frame.iloc[:size], targets)
        self.assertFalse(streamed.out_of_domain)
        actual = module.predict(direct, frame, targets)
        self.assertIs(direct.out_of_domain, streamed.out_of_domain)
        np.testing.assert_array_equal(actual, expected)

    def test_a_repeated_cu_after_a_gap_is_one_observation_at_stride_eight(self):
        frame = self.frame[FEATURES].iloc[:17].copy()
        frame["EFC_last_cu"], frame["soh_last_cu"] = 4., 97.
        frame.loc[frame.index[8], ["EFC_last_cu", "soh_last_cu"]] = np.nan
        targets = np.array([45., 110., 400.])
        for name in ("power_law", "hybrid"):
            module, model = self.loaded[name]
            state = copy.deepcopy(model)
            for size in (1, 9, 17):
                actual = module.predict(state, frame.iloc[:size], targets)
            direct = copy.deepcopy(model)
            expected = module.predict(direct, frame, targets)
            cache = direct.cache if name == "power_law" else direct.residual.cache
            self.assertEqual(len(cache.cu_e), 1)
            np.testing.assert_array_equal(actual, expected)

    def validate(self, name: str, out, targets: np.ndarray, history: pd.DataFrame, label: str) -> None:
        out = np.asarray(out, dtype=float)
        where = f"{name} / {label}"
        self.assertEqual(out.shape, targets.shape, where)
        self.assertTrue(np.isfinite(out).all(), f"{where}: not finite")
        self.assertTrue(((out >= 0.0) & (out <= 100.0)).all(), f"{where}: outside [0, 100]: {out.min()} .. {out.max()}")
        order = np.argsort(targets, kind="stable")
        self.assertTrue((np.diff(out[order]) <= 1e-9).all(), f"{where}: SoH rises with the target EFC")
        last = history.iloc[-1]
        if bool(last["has_cu"]):  # at or after the last check-up, never above its SoH; before it, never above the first check-up
            after = targets >= float(last["EFC_last_cu"])
            self.assertTrue((out[after] <= float(last["soh_last_cu"]) + 1e-9).all(), f"{where}: above the last check-up")
            self.assertTrue((out[~after] <= 100.0).all(), where)

    def predict(self, name: str, history: pd.DataFrame, targets: np.ndarray) -> np.ndarray:
        module, model = self.loaded[name]
        return np.asarray(module.predict(copy.deepcopy(model), history.copy(), targets.copy()), dtype=float)

    def each_candidate(self, history: pd.DataFrame, targets: np.ndarray, label: str) -> None:
        for name in self.loaded:
            with self.subTest(name=name, case=label):
                self.validate(name, self.predict(name, history, targets), targets, history, label)

    def test_history_of_one_row(self) -> None:
        one = self.frame[FEATURES].iloc[:1]
        self.each_candidate(one, np.array([5.0, 50.0, 500.0]), "1 row")
        self.each_candidate(through_json(one), np.array([5.0, 50.0, 500.0]), "1 row through json")

    def test_no_check_up_so_the_anchor_is_missing(self) -> None:
        history = self.frame[FEATURES].iloc[:61].copy()
        history["has_cu"] = False
        history[["EFC_last_cu", "soh_last_cu"]] = np.nan
        targets = np.array([70.0, 150.0, 900.0])
        self.each_candidate(history, targets, "has_cu False")
        self.each_candidate(through_json(history.iloc[:1]), targets, "1 row, has_cu False, null columns")
        self.each_candidate(through_json(history), targets, "has_cu False through json")

    def test_targets_before_the_last_check_up(self) -> None:
        history = self.frame[FEATURES].iloc[:61]
        anchor = float(history["EFC_last_cu"].iloc[-1])
        targets = np.array([anchor - 30.0, anchor - 5.0, anchor - 0.01, anchor, anchor + 5.0])
        self.each_candidate(history, targets, "targets before EFC_last_cu")
        before_origin = np.array([0.5, float(history["EFC"].iloc[10]), float(history["EFC"].iloc[-1]) - 1.0])
        self.each_candidate(history, before_origin, "targets before the origin")

    def test_unsorted_targets_come_back_in_the_same_order(self) -> None:
        history = self.frame[FEATURES].iloc[:61]
        targets = np.array([300.0, 70.0, 70.0, 1500.0, 90.0, 61.5, 5000.0])
        for name in self.loaded:
            with self.subTest(name):
                shuffled = self.predict(name, history, targets)
                expected = np.empty_like(shuffled)
                order = np.argsort(targets, kind="stable")
                expected[order] = self.predict(name, history, targets[order])
                np.testing.assert_allclose(shuffled, expected, atol=1e-12)
                self.validate(name, shuffled, targets, history, "unsorted")

    def test_very_long_horizons(self) -> None:
        history = self.frame[FEATURES].iloc[:61]
        origin = float(history["EFC"].iloc[-1])
        self.each_candidate(history, origin + np.array([1.0, 100.0, 1000.0, 5000.0, 50000.0]), "horizon up to 50000 EFC")
        self.each_candidate(history.iloc[:1], np.array([5000.0, 20000.0]), "5000 EFC from a single row")

    def test_the_whole_history_every_origin(self) -> None:
        """The scorer calls predict at every 8th origin with the growing history: valid at all of them, one model per cell."""
        frame = self.frame
        efc = frame["EFC"].to_numpy(float)
        for name, (module, model) in self.loaded.items():
            with self.subTest(name):
                fresh = copy.deepcopy(model)
                for origin in range(0, len(frame), 8):
                    targets = efc[origin + 8::8]
                    targets = targets[targets > efc[origin]]
                    if not targets.size:
                        continue
                    history = frame[FEATURES].iloc[: origin + 1]
                    self.validate(name, module.predict(fresh, history.copy(), targets), targets, history, f"origin {origin}")


if __name__ == "__main__":
    unittest.main()
