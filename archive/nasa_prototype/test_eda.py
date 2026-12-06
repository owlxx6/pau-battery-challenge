"""Smoke test: src.eda runs end to end on a synthetic dataset in the common format (no real data needed)."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.eda import run_eda
from src.load import targets_from_capacity

CONFIG = {"dataset": "synthetic", "nominal_capacity_Ah": 2.0, "eol_soh": 0.7, "observable_window_s": 120,
          "split": {"kind": "loco"}, "tracker": {"kind": "none"}}


def synthetic_dataset(n_cells: int = 5, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cells of different lengths and fade rates; the last one never reaches end of life (censored)."""
    rng = np.random.default_rng(seed)
    parts, capacity = [], []
    for cell in range(n_cells):
        fade = 0.004 if cell < n_cells - 1 else 0.0015
        for cycle in range(1, 70 + 10 * cell):
            cap = 1.9 * (1 - fade * cycle) + rng.normal(0, 0.003)
            t = np.arange(0.0, 3600.0 * cap / 2.0, 20.0)
            parts.append(pd.DataFrame({
                "cell_id": f"S{cell}", "cycle": cycle, "time_s": t,
                "voltage_V": 4.1 - 2e-4 * t - 1e-3 * cycle + rng.normal(0, 2e-3, t.size),
                "current_A": -2.0 + rng.normal(0, 1e-3, t.size),
                "temperature_C": 24 + 1.5e-3 * t + 0.01 * cycle + rng.normal(0, 0.05, t.size),
            }))
            capacity.append((f"S{cell}", cycle, cap))
    measurements = pd.concat(parts, ignore_index=True)
    targets = targets_from_capacity(pd.DataFrame(capacity, columns=["cell_id", "cycle", "capacity_Ah"]), CONFIG)
    return measurements, targets


class EdaSmokeTest(unittest.TestCase):
    def test_report_figures_decisions_and_experiment(self) -> None:
        measurements, targets = synthetic_dataset()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "eda"
            args = SimpleNamespace(out=out, experiment_out=Path(tmp) / "eda_selected.yaml", energy_repeats=3,
                                   tracker="none", skip_cv=False)
            out.mkdir()
            report = run_eda(measurements, targets, CONFIG, args).read_text(encoding="utf-8")
            figures = sorted((out / "figures").glob("*.png"))
            self.assertGreaterEqual(len(figures), 13)
            for figure in figures:  # every figure is referenced in report.md with an explaining sentence
                self.assertIn(f"figures/{figure.name}", report)
            self.assertEqual(report.count("*Figure "), len(figures))
            decisions = pd.read_csv(out / "feature_decisions.csv")
            self.assertTrue(set(decisions["decision"]) <= {"KEEP", "DROP", "MAYBE"})
            self.assertEqual(decisions.loc[decisions["feature"] == "cycle", "decision"].item(), "KEEP")
            experiment = args.experiment_out.read_text(encoding="utf-8")
            kept = decisions.loc[(decisions["decision"] == "KEEP") & (decisions["feature"] != "cycle"), "feature"]
            for feature in kept:
                self.assertIn(feature, experiment)
            self.assertTrue((out / "cv" / "nested_predictions.csv").exists())  # leak-free nested selection CV
            self.assertIn("nested", report)


if __name__ == "__main__":
    unittest.main()
