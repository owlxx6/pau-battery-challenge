"""Standalone cascade: conformal quantile, cell-level calibration with no leak, complete predictions."""
import unittest

import numpy as np

from src.cascade import Calibration, apply_cascade, conformal_quantile, fit_cascade
from src.features import build_dataset
from src.run import experiment_features, load_experiments
from src.test_eda import synthetic_dataset


class ConformalTest(unittest.TestCase):
    def test_quantile_rank(self) -> None:
        scores = np.arange(1, 20, dtype=float)  # n = 19: ceil(20 * 0.9) = 18th smallest
        self.assertEqual(conformal_quantile(scores, 0.1), 18.0)
        self.assertEqual(conformal_quantile(np.arange(1, 5, dtype=float), 0.1), np.inf)  # too few scores

    def test_bins_follow_the_prediction(self) -> None:
        predictions = np.linspace(0, 1, 300)
        residuals = predictions * 0.1  # error grows with the predicted value
        calibration = Calibration.fit(predictions, residuals)
        widths = calibration.half_width(np.array([0.05, 0.5, 0.95]))
        self.assertTrue(widths[0] < widths[1] < widths[2])


class CascadeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        measurements, targets = synthetic_dataset()
        cls.dataset, columns = build_dataset(measurements, targets, ["base"], 120.0)
        cls.exp1 = load_experiments(["configs/experiments/ridge.yaml"])[0]
        cls.exp2 = load_experiments(["configs/experiments/lgbm.yaml"])[0]
        cls.feats1 = experiment_features(cls.exp1, columns)
        cls.feats2 = experiment_features(cls.exp2, columns)
        cells = sorted(cls.dataset["cell_id"].unique())
        cls.train, cls.test = cells[:-1], cells[-1:]

    def fit(self, dataset):
        return fit_cascade(dataset, "SoH", self.exp1, self.feats1, self.exp2, self.feats2, self.train, {"kind": "loco"})

    def test_calibration_and_threshold_never_see_the_scored_cell(self) -> None:
        cascade = self.fit(self.dataset)
        self.assertTrue(set(cascade["level1"]["inner"]["cell_id"]) <= set(self.train))
        corrupted = self.dataset.copy()
        corrupted.loc[corrupted["cell_id"].isin(self.test), "SoH"] *= 10  # wreck the test labels
        again = self.fit(corrupted)
        self.assertEqual(again["tau"], cascade["tau"])
        np.testing.assert_allclose(again["level1"]["calibration"].quantiles, cascade["level1"]["calibration"].quantiles)

    def test_every_row_gets_a_prediction(self) -> None:
        cascade = self.fit(self.dataset)
        rows = self.dataset[self.dataset["cell_id"].isin(self.test)]
        out = apply_cascade(cascade, rows)
        self.assertEqual(len(out), len(rows))
        self.assertFalse(out["pred"].isna().any())
        self.assertTrue(set(out["route"]) <= {"L1", "L2"})
        self.assertTrue((out["lower"] <= out["pred"]).all() and (out["pred"] <= out["upper"]).all())
        self.assertTrue(out.loc[out["route"] == "L1", "pred2"].isna().all())  # level 2 runs only when routed


if __name__ == "__main__":
    unittest.main()
