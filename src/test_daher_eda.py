"""src.daher_eda on synthetic data in the train.parquet format (no real data, no parquet IO)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.daher_eda import analyse, cu_table, evaluation_pairs, shape_profile, two_segment

FEATURES = ["EFC", "age_days", "v_mean", "v_std", "i_mean", "i_std", "i_rms", "t_mean", "t_min", "t_max", "t_delta", "soc_mean", "soc_std",
            "soc_delta", "rest_fraction", "charge_Ah", "discharge_Ah", "max_rest_hours", "duration_hours", "delta_EFC",
            "high_soc_hours_cumulative", "hot_hours_cumulative", "cold_hours_cumulative", "high_c_rate_hours_cumulative", "has_cu",
            "soh_last_cu", "EFC_last_cu"]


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


class ProtocolTest(unittest.TestCase):
    def test_pairs_follow_the_scorer_loop(self) -> None:
        origins, horizons, counts = evaluation_pairs(np.arange(21, dtype=float))  # rows 0..20, stride 8
        self.assertEqual(origins.tolist(), [0, 8])  # origin 16 has no target row (24 > 20)
        self.assertEqual(counts.tolist(), [2, 1])
        np.testing.assert_allclose(horizons[0], [8, 16])
        np.testing.assert_allclose(horizons[1], [8])

    def test_targets_with_the_origin_efc_are_dropped(self) -> None:
        efc = np.arange(20, dtype=float)
        efc[8:] = efc[0]  # rows 8.. all have the origin's EFC: nothing to predict from origin 0
        origins, _, counts = evaluation_pairs(efc)
        self.assertEqual((len(origins), len(counts)), (0, 0))  # every target has the origin's EFC: no pair at all
        efc[16] = 5.0  # one target with a larger EFC: only origin 0 and origin 8 can reach it
        origins, _, counts = evaluation_pairs(efc)
        self.assertEqual((origins.tolist(), counts.tolist()), ([0, 8], [1, 1]))


class ShapeTest(unittest.TestCase):
    def test_two_segment_finds_the_breakpoint(self) -> None:
        x = np.arange(200, dtype=float)
        y = np.where(x < 140, 100 - 0.1 * x, 100 - 0.1 * 140 - 1.0 * (x - 140))
        fit = two_segment(x, y, margin=10)
        self.assertAlmostEqual(fit["break_efc"], 140, delta=3)
        self.assertAlmostEqual(fit["rate_before"], 0.1, places=2)
        self.assertAlmostEqual(fit["rate_after"], 1.0, places=1)

    def test_shape_labels(self) -> None:
        x = np.arange(300, dtype=float)
        self.assertEqual(shape_profile(x, 100 - 0.05 * x)["shape"], "near-linear")
        self.assertEqual(shape_profile(x, 100 - 0.01 * x - 8 * (1 - np.exp(-x / 15)))["shape"], "fast start")
        knee = 100 - 0.05 * x - np.maximum(x - 240, 0) ** 2 * 0.05
        self.assertIn("knee", shape_profile(x, knee)["shape"])


class AnalyseTest(unittest.TestCase):
    def test_checkpoints_table(self) -> None:
        cu = cu_table(synthetic_train())
        self.assertTrue((cu["gap_efc"].dropna() > 0).all())

    def test_report_figures_and_side_files(self) -> None:
        d = synthetic_train()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            report = analyse(d, FEATURES, "synthetic", out).read_text(encoding="utf-8")
            self.assertEqual(len(list((out / "figures").glob("*.png"))), 8)
            for section in ("0. THE KIT", "1. INVENTORY", "2. CELLS", "3. SoH CHECKPOINTS", "4. PREDICTION TASK", "5. OPERATING CONDITIONS",
                            "6. CURVE SHAPES", "7. LEAKAGE AUDIT", "8. INTEGRATION PLAN"):
                self.assertIn(section, report)
            self.assertEqual(report.count("[figure "), 8)
            self.assertIn("NOT strictly causal", report)  # the synthetic anchor is a little ahead of its row, like the real one
            self.assertTrue((out / "open_questions.txt").exists() and (out / "contract.txt").exists())


if __name__ == "__main__":
    unittest.main()
