"""Leakage tests for features.py. Run: python -m unittest src.test_features -v"""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import FEATURE_COLUMNS, build_features

FEATURE_CONFIG = {"v_at_s": 60.0, "drop_window_s": [10.0, 105.0], "early_window_s": 105.0}


def synthetic_measurements(n_cells: int = 3, n_cycles: int = 12, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for cell in range(n_cells):
        for cycle in range(1, n_cycles + 1):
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


def row(features: pd.DataFrame, cell: str, cycle: int) -> np.ndarray:
    return features.loc[(features.cell_id == cell) & (features.cycle == cycle), FEATURE_COLUMNS].to_numpy(dtype=float)


class NoFutureLeakage(unittest.TestCase):
    def setUp(self) -> None:
        self.measurements = synthetic_measurements()
        self.full = build_features(self.measurements, FEATURE_CONFIG)

    def test_truncating_future_cycles_does_not_change_row(self) -> None:
        for cutoff in range(1, 13):
            observed = self.measurements[self.measurements.cycle <= cutoff]
            truncated = build_features(observed, FEATURE_CONFIG)
            for cell in observed.cell_id.unique():
                np.testing.assert_allclose(row(truncated, cell, cutoff), row(self.full, cell, cutoff),
                                           err_msg=f"{cell} cycle {cutoff} depends on cycles > {cutoff}")

    def test_corrupting_future_cycles_does_not_change_past_rows(self) -> None:
        cutoff = 6
        corrupted = self.measurements.copy()
        future = corrupted.cycle > cutoff
        rng = np.random.default_rng(1)
        for column in ["voltage_V", "current_A", "temperature_C"]:
            corrupted.loc[future, column] = rng.normal(0, 100, future.sum())
        features = build_features(corrupted, FEATURE_CONFIG)
        past = self.full.cycle <= cutoff
        np.testing.assert_allclose(features.loc[past, FEATURE_COLUMNS].to_numpy(float),
                                   self.full.loc[past, FEATURE_COLUMNS].to_numpy(float))

    def test_late_part_of_current_cycle_is_not_used(self) -> None:
        cutoff = 5
        corrupted = self.measurements.copy()
        late = (corrupted.cycle == cutoff) & (corrupted.time_s > FEATURE_CONFIG["early_window_s"])
        corrupted.loc[late, ["voltage_V", "current_A", "temperature_C"]] = 999.0
        features = build_features(corrupted, FEATURE_CONFIG)
        np.testing.assert_allclose(row(features, "C0", cutoff), row(self.full, "C0", cutoff),
                                   err_msg="row uses the current cycle beyond the early window")

    def test_shortening_current_cycle_does_not_change_row(self) -> None:
        # Capacity (target) is encoded in discharge length: a row must not see it.
        cutoff = 4
        shortened = self.measurements[~((self.measurements.cycle == cutoff) & (self.measurements.time_s > 1000))]
        features = build_features(shortened, FEATURE_CONFIG)
        np.testing.assert_allclose(row(features, "C1", cutoff), row(self.full, "C1", cutoff))


NASA_FILE = Path("data/raw/nasa/B0005.mat")


@unittest.skipUnless(NASA_FILE.exists(), "NASA data not available locally")
class NoFutureLeakageOnNasa(unittest.TestCase):
    def test_truncation_on_real_cell(self) -> None:
        from src.load import load_nasa
        measurements, _ = load_nasa({"data_dir": str(NASA_FILE.parent), "cells": ["B0005"],
                                     "nominal_capacity_Ah": 2.0, "eol_soh": 0.7})
        full = build_features(measurements, FEATURE_CONFIG)
        for cutoff in (1, 50, 120):
            truncated = build_features(measurements[measurements.cycle <= cutoff], FEATURE_CONFIG)
            np.testing.assert_allclose(row(truncated, "B0005", cutoff), row(full, "B0005", cutoff))


if __name__ == "__main__":
    unittest.main()
