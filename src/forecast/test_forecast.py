"""Forecast submissions: causality, output contract, priors, tree export, splits, shipped imports. Synthetic data only."""
import ast
import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.forecast import build, fitting, ood, protocol
from src.forecast.common import CellCache, PriorTable, ensemble_predict, make_monotone
from src.forecast.candidates import anchor_only, hybrid, per_cell_rate, power_law, residual_ml
from src.forecast.schema import FEATURES
from src.forecast.validation import split_cells

SHIPPED = ["common.py", "candidates/anchor_only.py", "candidates/per_cell_rate.py", "candidates/power_law.py", "candidates/residual_ml.py"]


def synthetic_train(seed: int = 0) -> pd.DataFrame:
    """12 cells in 3 domains; a fast start, a late knee in some cells, a check-up every 25 rows (the CU of a row can be a
    little ahead of its EFC in the big domain, as in the real file)."""
    rng = np.random.default_rng(seed)
    parts = []
    for i in range(12):
        domain = "domain_aaaa0000" if i < 7 else "domain_bbbb1111" if i < 10 else "domain_cccc2222"
        n = int(rng.integers(140, 260))
        efc = np.cumsum(rng.uniform(0.95, 1.05, n))
        soh = 100 - 0.06 * efc - 8 * (1 - np.exp(-efc / 20)) - (np.maximum(efc - 0.8 * efc[-1], 0) ** 2 * 0.05 if i % 2 else 0)
        cu_at = np.arange(0, n, 25)
        last = np.searchsorted(cu_at, np.arange(n), side="right") - 1
        efc_cu = efc[cu_at][last] + (0.5 if domain == "domain_aaaa0000" else 0.0)
        frame = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
        frame["EFC"], frame["age_days"] = efc, efc * 1.3
        frame["delta_EFC"] = np.r_[efc[0], np.diff(efc)]
        frame["has_cu"], frame["EFC_last_cu"], frame["soh_last_cu"] = True, efc_cu, soh[cu_at][last]
        for column in ("high_soc_hours_cumulative", "hot_hours_cumulative", "cold_hours_cumulative", "high_c_rate_hours_cumulative"):
            frame[column] = np.cumsum(rng.uniform(0, 1, n))
        frame["t_mean"] = 20 + 25 * (domain == "domain_bbbb1111") + rng.normal(0, 1, n)
        frame["rest_fraction"], frame["max_rest_hours"] = rng.uniform(0, 1, n), rng.uniform(0, 5, n)
        frame.insert(0, "soh_pct", soh.astype("float32"))
        frame.insert(0, "point_index", np.arange(1, n + 1))
        frame.insert(0, "domain_id", domain)
        frame.insert(0, "cell_id", f"cell_{i:02d}")
        parts.append(frame)
    return pd.concat(parts, ignore_index=True).sort_values(["cell_id", "point_index"]).reset_index(drop=True)


def scorer_pairs(efc: np.ndarray, stride: int = 8) -> list[int]:
    """Target count of every origin that has one, written out from the organizers' loop and independent of protocol.py."""
    counts = []
    for origin in range(0, len(efc), stride):
        targets = np.arange(origin + stride, len(efc), stride)
        counts.append(int((efc[targets] > efc[origin]).sum()))
    return [count for count in counts if count]


def synthetic_cells() -> dict[str, pd.DataFrame]:
    return protocol.cells_from_frame(synthetic_train())


def trained_weights(cells: dict[str, pd.DataFrame]) -> dict[str, dict]:
    quiet = lambda *_: None
    entries = fitting.prior_entries(cells)
    prior, names = fitting.make_prior(entries, 2.0)
    pl = {"strength": 0.3, "noise_scale": 4.0, "prior": prior}
    # a tiny, real ensemble (one stump) so residual_ml can run without the slow fit
    stump = {"left": [1, -1, -1], "right": [2, -1, -1], "feature": [2, 0, 0], "threshold": [1.0, 0.0, 0.0], "value": [0.0, -0.5, 0.5], "depth": 1}
    return {"per_cell_rate": {"window": 2, "max_horizon": 100, "prior": prior}, "power_law": pl,
            "residual_ml": {"power_law": pl, "ensemble": {"init": 0.0, "learning_rate": 1.0, "trees": [stump]}, "shrink": 0.5},
            "anchor_only": None, "names": names, "quiet": quiet}


class CacheTest(unittest.TestCase):
    def test_incremental_update_equals_one_shot(self) -> None:
        frame = next(iter(synthetic_cells().values()))
        history = frame[FEATURES]
        grown = CellCache()
        for n in (1, 10, 60, 61, 130, len(frame)):
            grown.update(history.iloc[:n])
        whole = CellCache().update(history)
        for a, b in zip(grown.checkups(), whole.checkups()):
            np.testing.assert_allclose(a, b)
        np.testing.assert_allclose(grown.descriptor(), whole.descriptor())
        self.assertEqual(grown.n_rows, whole.n_rows)

    def test_staleness_never_negative_even_when_the_checkup_is_ahead(self) -> None:
        frame = synthetic_cells()["cell_00"]  # domain aaaa: EFC_last_cu is 0.5 EFC ahead of its row in the synthetic data
        self.assertTrue((frame.EFC_last_cu > frame.EFC).any())
        cache = CellCache()
        for n in range(1, 120, 7):
            self.assertGreaterEqual(cache.update(frame[FEATURES].iloc[:n]).staleness(), 0.0)

    def test_a_shorter_history_starts_a_new_cell(self) -> None:
        cells = synthetic_cells()
        a, b = cells["cell_00"], cells["cell_09"]
        cache = CellCache().update(a[FEATURES])
        cache.update(b[FEATURES].iloc[:5])
        self.assertEqual(cache.n_rows, 5)
        np.testing.assert_allclose(cache.checkups()[0], CellCache().update(b[FEATURES].iloc[:5]).checkups()[0])


class ModelContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cells = synthetic_cells()
        cls.weights = trained_weights(cls.cells)
        cls.models = {"anchor_only": (anchor_only, lambda: anchor_only.Model()),
                      "per_cell_rate": (per_cell_rate, lambda: per_cell_rate.Model(cls.weights["per_cell_rate"])),
                      "power_law": (power_law, lambda: power_law.Model(cls.weights["power_law"])),
                      "residual_ml": (residual_ml, lambda: residual_ml.Model(cls.weights["residual_ml"]))}

    def test_warm_cache_equals_fresh_model_and_future_rows_are_never_seen(self) -> None:
        """predict(history up to the origin) must not depend on earlier calls: the cache only holds what the history holds."""
        frame = self.cells["cell_03"]
        history, efc = frame[FEATURES], frame["EFC"].to_numpy(float)
        for name, (module, build_model) in self.models.items():
            warm = build_model()
            for origin in range(0, len(frame), 17):
                targets = efc[origin + 1:][::9] + 0.001
                if not len(targets):
                    continue
                got = module.predict(warm, history.iloc[: origin + 1], targets)
                fresh = module.predict(build_model(), history.iloc[: origin + 1].copy(), targets)
                np.testing.assert_allclose(got, fresh, err_msg=f"{name} at origin {origin}")

    def test_output_is_finite_bounded_monotone_and_below_the_anchor(self) -> None:
        rng = np.random.default_rng(1)
        for name, (module, build_model) in self.models.items():
            for cell in ("cell_00", "cell_08", "cell_11"):
                frame = self.cells[cell]
                efc = frame["EFC"].to_numpy(float)
                model = build_model()
                for origin in (0, 1, 30, 100, len(frame) - 30):
                    targets = rng.permutation(efc[origin] + rng.uniform(1, 500, 25))  # unsorted, all after the origin
                    out = np.asarray(module.predict(model, frame[FEATURES].iloc[: origin + 1], targets))
                    self.assertEqual(out.shape, targets.shape, name)
                    self.assertTrue(np.isfinite(out).all() and (out >= 0).all() and (out <= 100).all(), name)
                    order = np.argsort(targets)
                    self.assertTrue((np.diff(out[order]) <= 1e-9).all(), f"{name}: SoH rises with the target EFC")
                    anchor_e, anchor_s = model.cache.anchor()
                    self.assertTrue((out[targets >= anchor_e] <= anchor_s + 1e-9).all(), f"{name}: above the last check-up")

    def test_no_checkup_yet_falls_back_to_a_prior_and_stays_valid(self) -> None:
        frame = self.cells["cell_02"][FEATURES].iloc[:3].copy()
        frame[["EFC_last_cu", "soh_last_cu"]] = np.nan
        frame["has_cu"] = False
        for name, (module, build_model) in self.models.items():
            out = module.predict(build_model(), frame, np.array([10.0, 100.0, 1000.0]))
            self.assertTrue(np.isfinite(out).all() and (np.diff(out) <= 1e-9).all(), name)

    def test_models_are_deepcopyable_per_cell(self) -> None:
        frame = self.cells["cell_01"]
        model = residual_ml.Model(self.weights["residual_ml"])
        residual_ml.predict(model, frame[FEATURES].iloc[:60], np.array([100.0]))
        clone = copy.deepcopy(model)
        residual_ml.predict(clone, frame[FEATURES].iloc[:90], np.array([100.0]))
        self.assertEqual(model.cache.n_rows, 60)  # the worker deep-copies the loaded model for every cell
        self.assertEqual(clone.cache.n_rows, 90)

    def test_hybrid_waits_for_33_rows_and_freezes_the_route_for_each_cell(self) -> None:
        class Detector:
            def __init__(self) -> None:
                self.history_sizes = []

            def is_out_of_domain(self, history_df) -> bool:
                self.history_sizes.append(len(history_df))
                return np.bool_(len(history_df) == 33)

        weights = self.weights["residual_ml"]
        history = self.cells["cell_03"][FEATURES]
        targets = np.array([100.0, 200.0])
        pristine = hybrid.Model(weights, Detector())
        routed = copy.deepcopy(pristine)
        residual = residual_ml.Model(weights)
        for size in (1, 32):
            prefix = history.iloc[:size]
            np.testing.assert_array_equal(hybrid.predict(routed, prefix, targets), residual_ml.predict(residual, prefix, targets))
        self.assertEqual(routed.detector.history_sizes, [])
        self.assertIsNone(routed.out_of_domain)

        for size in (33, 41):
            prefix = history.iloc[:size]
            base = power_law.Model(weights["power_law"])
            np.testing.assert_array_equal(hybrid.predict(routed, prefix, targets), power_law.predict(base, prefix, targets))
        self.assertEqual(routed.detector.history_sizes, [33])
        self.assertEqual(pristine.detector.history_sizes, [])

        in_domain = copy.deepcopy(pristine)
        for size in (41, 49):
            prefix = history.iloc[:size]
            expected = residual_ml.predict(residual_ml.Model(weights), prefix, targets)
            np.testing.assert_array_equal(hybrid.predict(in_domain, prefix, targets), expected)
        self.assertIs(in_domain.out_of_domain, False)
        self.assertEqual(in_domain.detector.history_sizes, [41])

    def test_hybrid_load_model_without_detector_weights_defaults_to_power_law(self) -> None:
        weights = self.weights["residual_ml"]
        with patch.object(hybrid, "load_json", return_value=weights):
            model = hybrid.load_model()
        history = self.cells["cell_03"][FEATURES]
        targets = np.array([200.0, 100.0])
        base = power_law.Model(weights["power_law"])
        for size in (1, 33):
            prefix = history.iloc[:size]
            np.testing.assert_array_equal(hybrid.predict(model, prefix, targets), power_law.predict(base, prefix, targets))
        self.assertIs(model.out_of_domain, True)
        self.assertIsNone(model.detector_error)

    def test_hybrid_falls_back_to_power_law_on_detector_failure(self) -> None:
        class InvalidDetector:
            def __init__(self, verdict) -> None:
                self.verdict = verdict
                self.calls = 0

            def is_out_of_domain(self, history_df):
                self.calls += 1
                if isinstance(self.verdict, Exception):
                    del history_df["EFC"]
                    raise self.verdict
                return self.verdict

        weights = self.weights["residual_ml"]
        history = self.cells["cell_03"][FEATURES]
        targets = np.array([100.0, 200.0])
        for verdict, error in ((RuntimeError("detector failed"), "RuntimeError: detector failed"),
                               (np.nan, "TypeError: expected a boolean detector decision, got nan"),
                               (0, "TypeError: expected a boolean detector decision, got 0")):
            with self.subTest(verdict=verdict):
                detector = InvalidDetector(verdict)
                model = hybrid.Model(weights, detector)
                base = power_law.Model(weights["power_law"])
                for size in (33, 41):
                    prefix = history.iloc[:size]
                    expected = power_law.predict(base, prefix, targets)
                    np.testing.assert_array_equal(hybrid.predict(model, prefix, targets), expected)
                    self.assertEqual(model.detector_error, error)
                self.assertEqual(detector.calls, 1)
                self.assertIs(model.out_of_domain, True)

    def test_hybrid_caps_targets_before_the_last_checkup_in_request_order(self) -> None:
        class FixedDetector:
            def __init__(self, out_of_domain: bool) -> None:
                self.out_of_domain = out_of_domain

            def is_out_of_domain(self, history_df) -> bool:
                return self.out_of_domain

        history = self.cells["cell_03"][FEATURES].iloc[:100].copy()
        history["EFC"] = np.arange(1.0, 101.0)
        checkup = ["EFC_last_cu", "soh_last_cu"]
        history[checkup] = np.nan
        history.loc[97:98, checkup] = [98.0, 86.12]
        history.loc[99, checkup] = [104.0, 85.0]
        history["has_cu"] = history["EFC_last_cu"].notna()
        targets = np.array([110.0, 101.0, 104.0])
        weights = self.weights["residual_ml"]

        for out_of_domain in (False, True):
            with self.subTest(out_of_domain=out_of_domain):
                detector = FixedDetector(out_of_domain)
                out = hybrid.predict(hybrid.Model(weights, detector), history, targets)
                self.assertEqual(out.shape, targets.shape)
                self.assertTrue(np.all((0.0 <= out) & (out <= 85.0)), out)
                # The first requested EFC is the largest, so its score goes first
                # even though its SoH is strictly below that of the other targets.
                self.assertLess(out[0], out[2])
                self.assertLessEqual(out[2], out[1])
                if out_of_domain:
                    np.testing.assert_array_equal(out[1:], [85.0, 85.0])

    def test_hybrid_with_real_detector_and_one_row_without_anchor(self) -> None:
        weights = {**self.weights["residual_ml"], "ood": ood.fit(self.cells)}
        with patch.object(hybrid, "load_json", return_value=weights):
            model = hybrid.load_model()
        history = self.cells["cell_03"][FEATURES].iloc[:33].copy()
        history[["EFC_last_cu", "soh_last_cu"]] = np.nan
        history["has_cu"] = False
        targets = np.array([1000.0, 100.0, 200.0])

        self.assertIsInstance(model.detector, hybrid.OODAdapter)
        for size in (1, 33):
            prefix = history.iloc[:size]
            out = hybrid.predict(model, prefix, targets)
            self.assertTrue(np.all((0.0 <= out) & (out <= 100.0)), out)
            self.assertLessEqual(out[0], out[2])
            self.assertLessEqual(out[2], out[1])
            self.assertEqual(model.residual.cache.anchor(), (0.0, 100.0))
            self.assertIsNone(model.detector_error)
            if size == 1:
                self.assertIsNone(model.out_of_domain)
            else:
                self.assertIs(model.out_of_domain, model.detector.is_out_of_domain(prefix))


class TransportNoiseTest(unittest.TestCase):
    def test_residual_features_survive_the_scorers_json_round_trip(self) -> None:
        """The scorer sends rows as JSON with 15 decimals. Cells share exact values (same check-up schedule), so a tree threshold can sit
        on one: the features must not move by that noise, or a split flips (seen on a real cell: 0.66 points)."""
        cells = synthetic_cells()
        weights = trained_weights(cells)["residual_ml"]
        for name in ("cell_00", "cell_07"):
            frame = cells[name]
            rows = json.loads(frame[FEATURES].to_json(orient="values", double_precision=15))
            direct, transported = residual_ml.Model(weights), residual_ml.Model(weights)
            for origin in (0, 20, 90):
                targets = frame["EFC"].to_numpy(float)[origin + 1:][::9]
                a, _ = residual_ml.pair_features(direct, direct.cache.update(frame[FEATURES].iloc[: origin + 1]), targets)
                b, _ = residual_ml.pair_features(transported, transported.cache.update(pd.DataFrame(rows[: origin + 1], columns=FEATURES)), targets)
                np.testing.assert_array_equal(a, b, err_msg=f"{name} origin {origin}")


class PriorAndExportTest(unittest.TestCase):
    def test_leave_one_out_removes_a_cell_from_its_own_prior(self) -> None:
        cells = synthetic_cells()
        entries = fitting.prior_entries(cells)
        prior = PriorTable(fitting.make_prior(entries, 2.0)[0])
        descriptor = prior.x[3]
        before = prior.weights(descriptor)
        prior.keep[3] = False
        after = prior.weights(descriptor)
        self.assertGreater(before[3], 0.0)
        self.assertEqual(after[3], 0.0)
        self.assertAlmostEqual(after.sum(), 1.0)

    def test_tree_export_reproduces_the_fitted_model(self) -> None:
        from sklearn.ensemble import HistGradientBoostingRegressor
        rng = np.random.default_rng(0)
        X = rng.normal(size=(600, 5))
        y = X[:, 0] * 2 - X[:, 1] ** 2 + rng.normal(0, 0.1, 600)
        model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=25, max_leaf_nodes=8, early_stopping=False, random_state=0).fit(X, y)
        np.testing.assert_allclose(ensemble_predict(fitting.export_trees(model), X), model.predict(X), atol=1e-9)

    def test_vectorised_trees_are_bit_identical_to_a_loop_over_trees(self) -> None:
        """ensemble_predict walks all trees at once (speed); its output must equal, bit for bit, one tree after the other."""
        def one_tree_at_a_time(ensemble: dict, features: np.ndarray) -> np.ndarray:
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

        from sklearn.ensemble import HistGradientBoostingRegressor
        rng = np.random.default_rng(1)
        X = rng.normal(size=(800, 6))
        y = np.sin(3 * X[:, 0]) + X[:, 1] * X[:, 2] + rng.normal(0, 0.1, 800)
        model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=60, max_leaf_nodes=15, learning_rate=0.08,
                                              early_stopping=False, random_state=0).fit(X, y)
        exported = fitting.export_trees(model)
        query = np.vstack([rng.normal(size=(300, 6)), X[:50], np.full((1, 6), np.nan)])  # training values sit on thresholds; NaN goes right
        for features in (query, query[:1], query[:0]):
            np.testing.assert_array_equal(ensemble_predict(exported, features), one_tree_at_a_time(exported, features))
        self.assertEqual(ensemble_predict({"init": 1.5, "learning_rate": 1.0, "trees": []}, query[:3]).tolist(), [1.5] * 3)

    def test_make_monotone(self) -> None:
        out = make_monotone(np.array([30.0, 10.0, 20.0]), np.array([80.0, 90.0, 95.0]))  # at t=20 the value rises above t=10
        np.testing.assert_allclose(out, [80.0, 90.0, 90.0])


class ProtocolAndSplitsTest(unittest.TestCase):
    def test_replay_walks_the_same_origins_and_pairs_as_the_scorer_loop(self) -> None:
        cells = synthetic_cells()
        replayed = protocol.replay(lambda _: (lambda history, targets: np.full(len(targets), 90.0)), cells)
        expected = [scorer_pairs(frame["EFC"].to_numpy(float)) for frame in cells.values()]
        self.assertEqual(replayed["origins"].tolist(), [len(counts) for counts in expected])
        self.assertEqual(replayed["pairs"].tolist(), [sum(counts) for counts in expected])

    def test_split_cells_are_deterministic_disjoint_and_whole_cells(self) -> None:
        frame = synthetic_train()
        a, b = split_cells(frame), split_cells(frame)
        self.assertEqual(a, b)
        for name in ("v1", "v2"):
            self.assertFalse(set(a[name]["train"]) & set(a[name]["valid"]))
            self.assertEqual(set(a[name]["train"]) | set(a[name]["valid"]), set(frame.cell_id))
        domain = frame.drop_duplicates("cell_id").set_index("cell_id").domain_id
        self.assertEqual({domain[c] for c in a["v1"]["valid"]}, set(domain))                     # every domain contributes to v1
        self.assertEqual({domain[c] for c in a["v2"]["train"]}, {"domain_aaaa0000"})              # v2 trains on the largest domain only
        self.assertEqual(a["final"]["valid"], [])


class BuildTest(unittest.TestCase):
    def test_assembled_folder_runs_standalone_and_matches_in_process(self) -> None:
        cells = synthetic_cells()
        weights = trained_weights(cells)
        frame = cells["cell_05"]
        with tempfile.TemporaryDirectory() as tmp:
            kit = Path(tmp) / "kit"
            (kit / "submissions" / "mean_rate").mkdir(parents=True)
            folders = build.assemble(Path(tmp) / "out", kit.parent / "missing_kit_is_fine", ["anchor_only", "per_cell_rate", "power_law", "residual_ml"])
            for name in ("per_cell_rate", "power_law", "residual_ml"):
                build.write_json(folders[name] / "weights.json", weights[name])
            for name, module in (("per_cell_rate", per_cell_rate), ("power_law", power_law), ("residual_ml", residual_ml)):
                spec = importlib.util.spec_from_file_location(f"shipped_{name}", folders[name] / "submission.py")
                shipped = importlib.util.module_from_spec(spec)
                import sys
                sys.path.insert(0, str(folders[name]))
                try:
                    spec.loader.exec_module(shipped)
                    model = shipped.load_model()
                finally:
                    sys.path.remove(str(folders[name]))
                targets = frame["EFC"].to_numpy(float)[80:] + 0.5
                got = shipped.predict(model, frame[FEATURES].iloc[:80], targets[::7])
                inside = module.predict(module.Model(weights[name]), frame[FEATURES].iloc[:80], targets[::7])
                np.testing.assert_allclose(got, inside, err_msg=name)


class ShippedCodeTest(unittest.TestCase):
    def test_submission_code_imports_numpy_and_its_own_modules_only(self) -> None:
        allowed = {"json", "math", "pathlib", "numpy", "common", "power_law", "src"}  # 'src' only inside the repo-package fallback
        root = Path(__file__).resolve().parent
        for relative in SHIPPED:
            tree = ast.parse((root / relative).read_text(encoding="utf-8"))
            names = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names |= {alias.name.split(".")[0] for alias in node.names}
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names.add(node.module.split(".")[0])
            self.assertTrue(names <= allowed, f"{relative} imports {sorted(names - allowed)}")


if __name__ == "__main__":
    unittest.main()
