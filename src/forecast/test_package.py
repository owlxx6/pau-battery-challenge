"""Packaged submission folders: self-contained, and valid outputs on the awkward inputs a server can send. Synthetic data only."""
import copy
import importlib.util
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecast import package, server_check
from src.forecast.schema import FEATURES
from src.forecast.test_forecast import synthetic_cells, trained_weights

CANDIDATES = ["anchor_only", "per_cell_rate", "power_law", "residual_ml"]
LOG_HORIZON = 2  # column of log1p(horizon from the last check-up) in residual_ml's feature matrix


def hostile_ensemble() -> dict:
    """A correction of -500 points at long horizons and +500 at short ones: the output must stay in [0, 100] whatever the trees say."""
    stump = {"left": [1, -1, -1], "right": [2, -1, -1], "feature": [LOG_HORIZON, 0, 0], "threshold": [1.0, 0.0, 0.0],
             "value": [0.0, 500.0, -500.0], "depth": 1}
    return {"init": 0.0, "learning_rate": 1.0, "trees": [stump]}


def load_packaged(folder: Path):
    """Import submission.py the way the organizers' worker does (folder first on sys.path) and call load_model()."""
    for name in ("common", "power_law"):
        sys.modules.pop(name, None)
    sys.path.insert(0, str(folder))
    try:
        spec = importlib.util.spec_from_file_location(f"packaged_{folder.name}", folder / "submission.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, module.load_model()
    finally:
        sys.path.remove(str(folder))
        for name in ("common", "power_law"):
            sys.modules.pop(name, None)


def through_json(frame: pd.DataFrame) -> pd.DataFrame:
    """The frame as the organizers' worker rebuilds it: JSON with 15 decimals, NaN as null (an all-null column becomes object dtype)."""
    return pd.DataFrame(json.loads(frame.to_json(orient="values", double_precision=15)), columns=FEATURES)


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


class PackagedFolderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cells = synthetic_cells()
        weights = trained_weights(cells)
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
                values = package.smoke_test(folder)
                self.assertEqual(len(values), 3)

    def test_files_are_the_expected_ones_and_paths_are_relative_to_the_folder(self) -> None:
        for name, folder in self.folders.items():
            with self.subTest(name):
                files = {file.name for file in folder.iterdir()}
                expected = {"submission.py", "common.py", "requirements.txt"} | ({"weights.json"} if name != "anchor_only" else set())
                self.assertTrue(expected <= files, f"{name}: {sorted(files)}")
                for code in folder.glob("*.py"):
                    self.assertNotIn("src.forecast", code.read_text(encoding="utf-8"))
                if name != "anchor_only":  # anchor_only has no weights to load
                    self.assertIn("Path(__file__).resolve().parent", (folder / "submission.py").read_text(encoding="utf-8"))

    # ---- awkward inputs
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
