"""Leakage tests, run automatically on EVERY registered feature set, on synthetic data only.

    python -m unittest discover -s src -p "test_*.py" -v
"""
import unittest

import numpy as np
import pandas as pd

import src.plugins._example  # noqa: F401  (keeps the example plugin tested)
from src.features import FEATURE_SETS, build_features, observable_at
from src.plugins import load_plugins

WINDOW_S = 120.0


def synthetic_measurements(n_cells: int = 3, n_cycles: int = 14, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for cell in range(n_cells):
        for cycle in range(1, n_cycles + 1 - cell):  # cells of different lengths
            duration = 3600.0 * (1.0 - 0.02 * cycle)  # fading capacity => shorter discharge
            time_s = np.arange(0.0, duration, 15.0)
            parts.append(pd.DataFrame({
                "cell_id": f"C{cell}",
                "cycle": cycle,
                "time_s": time_s,
                "voltage_V": 4.1 - 0.0003 * time_s - 0.01 * cycle + rng.normal(0, 1e-3, time_s.size),
                "current_A": -2.0 + rng.normal(0, 1e-3, time_s.size),
                "temperature_C": 24 + 0.002 * time_s + rng.normal(0, 0.05, time_s.size),
            }))
    return pd.concat(parts, ignore_index=True)


def features(measurements: pd.DataFrame, name: str) -> pd.DataFrame:
    frame, _ = build_features(measurements, [name], WINDOW_S)
    return frame.set_index(["cell_id", "cycle"]).sort_index()


def corrupt(measurements: pd.DataFrame, mask: pd.Series, seed: int = 1) -> pd.DataFrame:
    out = measurements.copy()
    rng = np.random.default_rng(seed)
    for column in ["voltage_V", "current_A", "temperature_C"]:
        out.loc[mask, column] = rng.normal(0, 100, int(mask.sum()))
    return out


class FirewallTest(unittest.TestCase):
    def test_observable_rows_never_exceed_cutoff(self) -> None:
        measurements = synthetic_measurements()
        for cutoff in (1, 5, 12):
            seen = observable_at(measurements, cutoff, WINDOW_S)
            self.assertTrue((seen.cycle <= cutoff).all())
            self.assertTrue((seen.loc[seen.cycle == cutoff, "time_s"] <= WINDOW_S).all())


class LeakageOnEveryFeatureSet(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        load_plugins()
        cls.measurements = synthetic_measurements()
        cls.full = {name: features(cls.measurements, name) for name in FEATURE_SETS}

    def assert_rows_equal(self, got: pd.DataFrame, expected: pd.DataFrame, message: str) -> None:
        common = expected.index.intersection(got.index)
        self.assertEqual(len(common), len(expected), f"{message}: rows missing")
        np.testing.assert_allclose(got.loc[common].to_numpy(float), expected.loc[common].to_numpy(float),
                                   equal_nan=True, err_msg=message)

    def test_truncating_future_cycles_changes_nothing(self) -> None:
        for name, full in self.full.items():
            for cutoff in (1, 4, 9, 13):
                with self.subTest(feature_set=name, cutoff=cutoff):
                    truncated = features(self.measurements[self.measurements.cycle <= cutoff], name)
                    expected = full[full.index.get_level_values("cycle") == cutoff]
                    self.assert_rows_equal(truncated, expected, f"{name} at cycle {cutoff} depends on later cycles")

    def test_corrupting_future_cycles_changes_nothing(self) -> None:
        cutoff = 6
        corrupted = corrupt(self.measurements, self.measurements.cycle > cutoff)
        for name, full in self.full.items():
            with self.subTest(feature_set=name):
                expected = full[full.index.get_level_values("cycle") <= cutoff]
                self.assert_rows_equal(features(corrupted, name), expected, f"{name} reads cycles > {cutoff}")

    def test_late_part_of_current_cycle_is_never_read(self) -> None:
        # The discharge length encodes the capacity (= SoH target): rows must not see past the window.
        cutoff = 5
        late = (self.measurements.cycle == cutoff) & (self.measurements.time_s > WINDOW_S)
        corrupted = corrupt(self.measurements, late)
        shortened = self.measurements[~late]
        for name, full in self.full.items():
            with self.subTest(feature_set=name):
                expected = full[full.index.get_level_values("cycle") == cutoff]
                for variant, data in (("corrupted", corrupted), ("shortened", shortened)):
                    got = features(data, name)
                    self.assert_rows_equal(got[got.index.get_level_values("cycle") == cutoff], expected,
                                           f"{name} reads the cutoff cycle beyond {WINDOW_S}s ({variant})")

    def test_contract_numeric_deterministic_no_mutation(self) -> None:
        for name, full in self.full.items():
            with self.subTest(feature_set=name):
                before = self.measurements.copy()
                again = features(self.measurements, name)
                pd.testing.assert_frame_equal(self.measurements, before, obj=f"{name} mutated its input")
                pd.testing.assert_frame_equal(again, full, obj=f"{name} is not deterministic")
                self.assertTrue(all(pd.api.types.is_numeric_dtype(t) for t in full.dtypes),
                                f"{name} returns non-numeric columns")


if __name__ == "__main__":
    unittest.main()
