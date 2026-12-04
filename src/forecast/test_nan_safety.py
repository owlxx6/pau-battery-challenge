"""NaN in the stress columns of the history must not turn a forecast into NaN (the scorer stops a run on a non-finite prediction).
Synthetic data only."""
import copy
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecast import fitting, ood, package
from src.forecast.candidates import hybrid, power_law, residual_ml
from src.forecast.common import STRESS_ROWS, CellCache, PriorTable
from src.forecast.schema import FEATURES
from src.forecast.test_forecast import synthetic_cells, trained_weights
from src.forecast.test_package import load_packaged, through_json

MEDIAN_COLUMNS = ["t_mean", "soc_mean", "soc_std", "i_rms", "rest_fraction"]  # the five columns whose median over the first rows is a descriptor


class DescriptorTest(unittest.TestCase):
    def test_on_clean_columns_the_medians_are_exactly_np_median(self) -> None:
        for name, frame in synthetic_cells().items():
            cache = CellCache()
            for n in (1, 5, 60, 150, len(frame)):
                cache.update(frame[FEATURES].iloc[:n])
                expected = np.array([float(np.median(frame[c].to_numpy(float)[:min(n, STRESS_ROWS)])) for c in MEDIAN_COLUMNS])
                np.testing.assert_array_equal(cache.descriptor()[:5], expected, err_msg=f"{name} at {n} rows")

    def test_nan_rows_are_ignored(self) -> None:
        frame = synthetic_cells()["cell_03"][FEATURES].iloc[:60].copy()
        frame.loc[frame.index[[3, 10]], "t_mean"] = np.nan
        expected = float(np.median(frame["t_mean"].to_numpy(float)[~np.isnan(frame["t_mean"].to_numpy(float))]))
        self.assertEqual(CellCache().update(frame).descriptor()[0], expected)

    def test_an_all_nan_column_gives_nan_for_that_component_only_and_no_warning(self) -> None:
        for position, column in enumerate(MEDIAN_COLUMNS):
            frame = synthetic_cells()["cell_03"][FEATURES].iloc[:60].copy()
            frame[column] = np.nan
            cache = CellCache().update(frame)
            with warnings.catch_warnings():
                warnings.simplefilter("error")  # np.nanmedian would raise an all-NaN RuntimeWarning here
                descriptor = cache.descriptor()
            self.assertTrue(np.isnan(descriptor[position]), column)
            self.assertTrue(np.isfinite(np.delete(descriptor, position)).all(), column)

    def test_a_missing_component_counts_as_an_average_one_in_the_prior(self) -> None:
        cells = synthetic_cells()
        entries = fitting.prior_entries(cells)
        prior = PriorTable(fitting.make_prior(entries, 1.0)[0])
        descriptor = CellCache().update(cells["cell_03"][FEATURES].iloc[:120]).descriptor()
        missing, neutral = descriptor.copy(), descriptor.copy()
        missing[2], neutral[2] = np.nan, prior.center[2]
        np.testing.assert_array_equal(prior.weights(missing), prior.weights(neutral))
        for descriptor in (missing, np.full(len(descriptor), np.nan)):
            for value in (prior.weights(descriptor).sum(), *prior.theta_prior(descriptor)[0], prior.rate_prior(descriptor), prior.noise_prior(descriptor)):
                self.assertTrue(np.isfinite(value))


class FinitePredictionsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cells = synthetic_cells()
        weights = trained_weights(cells)
        weights["hybrid"] = {**weights["residual_ml"], "ood": ood.fit(cells)}
        reference = {"power_law": lambda: (power_law, power_law.Model(weights["power_law"])),
                     "residual_ml": lambda: (residual_ml, residual_ml.Model(weights["residual_ml"])),
                     "hybrid": lambda: (hybrid, hybrid.Model(weights["hybrid"], hybrid.OODAdapter(weights["hybrid"]["ood"])))}
        packaged = {name: load_packaged(package.assemble_folder(name, Path(cls.tmp.name) / name, weights[name])) for name in reference}
        cls.candidates = {**{f"{name} (repository)": make() for name, make in reference.items()},
                          **{f"{name} (packaged)": modules for name, modules in packaged.items()}}
        cls.frame = cells["cell_03"][FEATURES]

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def histories(self):
        """(label, history, columns that are NaN): partial, whole-column, and the JSON form of the scorer (null, object dtype)."""
        for columns in [[c] for c in MEDIAN_COLUMNS] + [MEDIAN_COLUMNS]:
            label = "+".join(columns)
            for rows in (1, 20, 61, 150):
                base = self.frame.iloc[:rows].copy()
                partial = base.copy()
                partial.loc[partial.index[[min(2, rows - 1)]], columns] = np.nan
                whole = base.copy()
                whole[columns] = np.nan
                yield f"{label}: one NaN row, {rows} rows", partial, columns
                yield f"{label}: whole column, {rows} rows", whole, columns
                yield f"{label}: whole column through json, {rows} rows", through_json(whole), columns

    def test_every_candidate_returns_finite_valid_forecasts(self) -> None:
        targets = np.array([5.0, 70.0, 150.0, 900.0, 5000.0])
        for label, history, _ in self.histories():
            for name, (module, model) in self.candidates.items():
                with self.subTest(candidate=name, case=label):
                    out = np.asarray(module.predict(copy.deepcopy(model), history.copy(), targets.copy()), float)
                    self.assertTrue(np.isfinite(out).all(), f"not finite: {out}")
                    self.assertTrue(((out >= 0) & (out <= 100)).all())
                    self.assertTrue((np.diff(out) <= 1e-9).all())

    def test_the_hybrid_neither_fails_nor_loses_the_route_when_stress_columns_are_missing(self) -> None:
        targets = np.array([100.0, 400.0])
        for name in ("hybrid (repository)", "hybrid (packaged)"):
            module, model = self.candidates[name]
            for column in MEDIAN_COLUMNS:
                history = self.frame.iloc[:61].copy()
                history[column] = np.nan
                fresh = copy.deepcopy(model)
                module.predict(fresh, history, targets)
                with self.subTest(candidate=name, column=column):
                    self.assertIsNone(fresh.detector_error)
                    self.assertIn(fresh.out_of_domain, (True, False))
                    if column in ("t_mean", "soc_mean"):  # the detector cannot judge a cell without them: the safe route, power_law
                        self.assertTrue(fresh.out_of_domain)


if __name__ == "__main__":
    unittest.main()
