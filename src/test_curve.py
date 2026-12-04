"""Data-efficiency curve: subsampling rules and an end-to-end run on synthetic data."""
import unittest

from src.curve import parse_fractions, run_curve, subsample_cells
from src.energy import make_tracker
from src.features import build_dataset
from src.run import load_experiments
from src.test_eda import CONFIG, synthetic_dataset


class SubsampleTest(unittest.TestCase):
    def test_size_and_pool(self) -> None:
        pool = [f"C{i}" for i in range(10)]
        for fraction, expected in ((0.1, 1), (0.25, 3), (0.5, 5), (1.0, 10), (0.01, 1)):
            subset = subsample_cells(pool, fraction, seed=0)
            self.assertEqual(len(subset), expected)
            self.assertTrue(set(subset) <= set(pool))

    def test_seeds_change_the_subset_but_are_reproducible(self) -> None:
        pool = [f"C{i}" for i in range(10)]
        self.assertEqual(subsample_cells(pool, 0.3, seed=1), subsample_cells(pool, 0.3, seed=1))
        self.assertGreater(len({tuple(subsample_cells(pool, 0.3, seed=s)) for s in range(10)}), 1)

    def test_stratified_keeps_every_condition(self) -> None:
        pool = [f"C{i}" for i in range(12)]
        conditions = {c: ("hot" if i < 8 else "cold") for i, c in enumerate(pool)}
        for seed in range(5):
            subset = subsample_cells(pool, 0.25, seed, conditions)  # 3 cells: 2 hot + 1 cold
            self.assertEqual(len(subset), 3)
            self.assertEqual(sorted(conditions[c] for c in subset), ["cold", "hot", "hot"])

    def test_full_data_always_in_fractions(self) -> None:
        self.assertEqual(parse_fractions("0.5,0.1"), [0.1, 0.5, 1.0])


class CurveEndToEnd(unittest.TestCase):
    def test_rows_per_fraction_and_seed(self) -> None:
        measurements, targets = synthetic_dataset()
        dataset, columns = build_dataset(measurements, targets, ["base"], 120.0)
        experiments = load_experiments(["configs/experiments/ridge.yaml"])
        rows = run_curve(dataset, columns, CONFIG, experiments, [0.5, 1.0], repeats=2, conditions=None,
                         tracker=make_tracker({"kind": "none"}), energy_cap=5, base_row={"run_id": "test"})
        keys = {(r["target"], r["fraction"], r["seed"]) for r in rows}
        for target in ("SoH", "RUL"):
            self.assertIn((target, 0.5, 0), keys)
            self.assertIn((target, 0.5, 1), keys)
            self.assertIn((target, 1.0, 0), keys)
        self.assertTrue(all(r["mode"] == "curve" and r["mae"] >= 0 for r in rows))
        self.assertTrue(all(r["fraction_used"] <= 1.0 for r in rows))


if __name__ == "__main__":
    unittest.main()
