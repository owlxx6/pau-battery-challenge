"""Defence material: accuracy rates, per-forecast records, learning-curve sampling, frugality arithmetic and sampling, demo choices, report
formatting. Synthetic data only (the real runs need the Daher files)."""
import contextlib
import io
import json
import sys
import tempfile
import textwrap
import types
import unittest
import unittest.mock
from pathlib import Path

import numpy as np
import pandas as pd

from src.defense import accuracy, demo, frugality, learning_curve, plots, records, report
from src.forecast import build, protocol
from src.forecast.test_forecast import scorer_pairs, synthetic_train


def recs(rows: list[tuple]) -> pd.DataFrame:
    """records frame from (cell_id, domain, horizon, abs_error) tuples."""
    frame = pd.DataFrame(rows, columns=["cell_id", "domain", "horizon", "abs_error"])
    frame["soh_true"], frame["soh_pred"] = 90.0, 90.0 + frame["abs_error"]
    return frame


class AccuracyTest(unittest.TestCase):
    def test_buckets_are_closed_on_the_right_and_a_non_positive_horizon_is_refused(self) -> None:
        got = list(accuracy.bucket_of([0.5, 50, 50.01, 150, 150.5, 300, 300.01, 1e6]))
        self.assertEqual(got, ["0-50", "0-50", "50-150", "50-150", "150-300", "150-300", ">300", ">300"])
        for bad in (0.0, -3.0):
            with self.assertRaises(ValueError):
                accuracy.bucket_of([10.0, bad])

    def test_summary_values_pooled_and_macro_cell(self) -> None:
        records_ = recs([("A", "aaaa", 10, 1.0), ("A", "aaaa", 60, 3.0), ("A", "aaaa", 200, 6.0), ("A", "aaaa", 400, 0.5),
                         ("B", "bbbb", 10, 4.0), ("B", "bbbb", 10, 10.0)])
        table = accuracy.summarize(records_).set_index(["domain", "horizon_bucket"])
        whole = table.loc[("ALL", "ALL")]
        self.assertEqual((whole["forecasts"], whole["cells"]), (6, 2))
        self.assertAlmostEqual(whole["mae"], 24.5 / 6)
        self.assertAlmostEqual(whole["within2_pct"], 100 * 2 / 6)
        self.assertAlmostEqual(whole["within5_pct"], 100 * 4 / 6)
        self.assertAlmostEqual(whole["mae_macro_cell"], (10.5 / 4 + 14.0 / 2) / 2)  # the official score: a mean over cells
        self.assertAlmostEqual(whole["within2_macro_cell_pct"], 100 * (2 / 4 + 0) / 2)
        self.assertAlmostEqual(whole["within5_macro_cell_pct"], 100 * (3 / 4 + 1 / 2) / 2)
        self.assertAlmostEqual(table.loc[("ALL", "0-50"), "mae"], (1 + 4 + 10) / 3)
        self.assertEqual(table.loc[("ALL", "0-50"), "cells"], 2)
        self.assertAlmostEqual(table.loc[("aaaa", ">300"), "within2_pct"], 100.0)
        self.assertAlmostEqual(table.loc[("bbbb", "ALL"), "mae_macro_cell"], 7.0)

    def test_empty_combinations_are_left_out_and_every_forecast_is_counted_once_per_axis(self) -> None:
        records_ = recs([("A", "aaaa", 10, 1.0), ("B", "bbbb", 70, 2.0), ("B", "bbbb", 500, 2.0)])
        table = accuracy.summarize(records_)
        self.assertNotIn(("aaaa", "50-150"), set(zip(table["domain"], table["horizon_bucket"])))
        by_bucket = table[(table["domain"] == "ALL") & (table["horizon_bucket"] != "ALL")]["forecasts"].sum()
        by_domain = table[(table["domain"] != "ALL") & (table["horizon_bucket"] == "ALL")]["forecasts"].sum()
        self.assertEqual((by_bucket, by_domain), (3, 3))

    def test_per_cell_table(self) -> None:
        records_ = recs([("A", "aaaa", 10, 1.0), ("A", "aaaa", 60, 6.0), ("B", "bbbb", 10, 4.0)])
        table = accuracy.per_cell_table(records_, {"A": "power_law", "B": ""}).set_index("cell_id")
        self.assertEqual((table.loc["A", "forecasts"], table.loc["A", "route"]), (2, "power_law"))
        self.assertAlmostEqual(table.loc["A", "mae"], 3.5)
        self.assertAlmostEqual(table.loc["A", "within2_pct"], 50.0)
        self.assertAlmostEqual(table.loc["B", "within5_pct"], 100.0)


class RecordsTest(unittest.TestCase):
    def test_the_replay_follows_the_scorers_loop_and_keeps_every_forecast(self) -> None:
        cells = protocol.cells_from_frame(synthetic_train())
        module = types.SimpleNamespace(predict=lambda model, history, targets: np.full(len(targets), 90.0))
        model = types.SimpleNamespace(out_of_domain=None)
        got, routes = records.replay_records(module, model, cells)
        for name, frame in cells.items():
            expected = sum(scorer_pairs(frame["EFC"].to_numpy(float)))  # written out from the organizers' loop, independent of protocol.py
            self.assertEqual(int((got["cell_id"] == name).sum()), expected, name)
        self.assertTrue((got["horizon"] > 0).all())
        np.testing.assert_allclose(got["abs_error"], (got["soh_pred"] - got["soh_true"]).abs())
        self.assertEqual(set(routes.values()), {""})
        self.assertEqual(got["domain"].iloc[0], "aaaa")

    def test_the_route_of_a_hybrid_is_read_at_the_end_of_the_cell(self) -> None:
        class Stateful:
            out_of_domain = None

        def predict(model, history, targets):
            if len(history) >= 33:
                model.out_of_domain = bool(len(history) % 2)
            return np.full(len(targets), 90.0)

        cells = {name: frame for name, frame in protocol.cells_from_frame(synthetic_train()).items() if name in ("cell_00", "cell_09")}
        _, routes = records.replay_records(types.SimpleNamespace(predict=predict), Stateful(), cells)
        self.assertEqual(set(routes), {"cell_00", "cell_09"})
        self.assertTrue(set(routes.values()) <= {"power_law", "residual_ml"})

    def test_the_replay_must_equal_the_official_report(self) -> None:
        got = recs([("A", "aaaa", 10, 1.0), ("A", "aaaa", 60, 3.0), ("B", "bbbb", 10, 4.0)])
        macro = (2.0 + 4.0) / 2
        self.assertEqual(records.check_against_official(got, {"mae_macro": macro + 5e-7, "pairs": 3}, "x"), macro)
        with self.assertRaisesRegex(RuntimeError, "differs|gives"):
            records.check_against_official(got, {"mae_macro": macro + 1e-3, "pairs": 3}, "x")
        with self.assertRaises(RuntimeError):
            records.check_against_official(got, {"mae_macro": macro, "pairs": 4}, "x")

    def test_short_domain(self) -> None:
        self.assertEqual(records.short_domain("domain_b346a28175ee4f3c"), "b346")


def pool_frame() -> pd.DataFrame:
    """60 cells in 3 domains; 15 of them carry the lockbox ids (domain b346 of the real file, here 'domain_a')."""
    lockbox = sorted(build.lockbox_cell_ids())
    rows = []
    for i in range(60):
        name = lockbox[i] if i < 15 else f"cell_{i:02d}"
        domain = "domain_aaaa" if i < 45 else "domain_bbbb" if i < 54 else "domain_cccc"
        rows.append({"cell_id": name, "domain_id": domain})
    return pd.DataFrame(rows)


class LearningCurveTest(unittest.TestCase):
    def test_the_pool_never_holds_a_lockbox_cell(self) -> None:
        frame = pool_frame()
        lockbox = build.lockbox_cell_ids()
        for split in ("v1", "v2"):
            pool = learning_curve.training_pool(frame, split)
            self.assertFalse(set(pool) & lockbox)
            self.assertTrue(pool)

    def test_draws_are_whole_cells_of_the_pool_stratified_and_reproducible(self) -> None:
        frame = pool_frame()
        domain = frame.set_index("cell_id")["domain_id"]
        pool = learning_curve.training_pool(frame, "v1")
        sizes = {fraction: len(learning_curve.draw(pool, domain, fraction, 0, "v1")) for fraction in (0.25, 0.5, 0.75, 1.0)}
        self.assertEqual(sizes, {fraction: int(round(fraction * len(pool))) for fraction in (0.25, 0.5, 0.75, 1.0)})
        first = learning_curve.draw(pool, domain, 0.5, 1, "v1")
        self.assertEqual(first, learning_curve.draw(pool, domain, 0.5, 1, "v1"))
        self.assertNotEqual(first, learning_curve.draw(pool, domain, 0.5, 2, "v1"))
        self.assertTrue(set(first) <= set(pool) and len(set(first)) == len(first))
        self.assertEqual(set(domain[first]), set(domain[pool]))  # every domain keeps at least one cell
        self.assertEqual(learning_curve.draw(pool, domain, 1.0, 0, "v1"), sorted(pool))

    def test_the_tasks_are_the_planned_fits(self) -> None:
        frame = pool_frame()
        with tempfile.TemporaryDirectory() as tmp:
            tasks = learning_curve.build_tasks(frame, Path(tmp) / "d.parquet", Path("e.py"), Path("v"), Path("kit"))
        self.assertEqual(len(tasks), 2 * (3 * 3 + 1))  # two splits x (three partial fractions x three seeds + the whole pool)
        lockbox = build.lockbox_cell_ids()
        for task in tasks:
            self.assertFalse(set(task["train"]) & lockbox)
            self.assertEqual(task["seed"] == -1, task["fraction"] == 1.0)
        self.assertEqual([len(task["train"]) for task in tasks], sorted((len(task["train"]) for task in tasks), reverse=True))

    def test_summary_is_mean_and_spread_over_the_seeds(self) -> None:
        runs = pd.DataFrame({"split": ["v1"] * 4, "fraction": [0.5, 0.5, 0.5, 1.0], "seed": [0, 1, 2, -1], "n_cells": [45, 45, 45, 90],
                             "mae_official": [5.0, 6.0, 7.0, 4.0], "train_s": [1.0, 2.0, 3.0, 9.0]})
        table = learning_curve.summarize(runs, {"v1": 5.1215}).set_index("fraction")
        self.assertAlmostEqual(table.loc[0.5, "mae_mean"], 6.0)
        self.assertAlmostEqual(table.loc[0.5, "mae_std"], 1.0)
        self.assertEqual((table.loc[0.5, "runs"], table.loc[1.0, "runs"]), (3, 1))
        self.assertTrue(np.isnan(table.loc[1.0, "mae_std"]))
        self.assertAlmostEqual(table.loc[1.0, "reference_mae_submission"], 5.1215)


def fake_frugality_runs() -> pd.DataFrame:
    """Rounds of official runs with the same jitter for the three models (a round shares the state of the machine), and the training runs."""
    runs = []
    for model, seconds, ram in (("mean_rate", 4.0, 90.0), ("power_law", 6.0, 100.0), ("hybrid", 12.0, 150.0)):
        for split, scale in (("v1", 1.0), ("v2", 0.5)):
            for repeat, jitter in enumerate((0.0, 0.2, -0.2)):
                runs.append({"model": model, "stage": f"predict_{split}", "repeat": repeat, "predict_s": scale * seconds + jitter, "forecasts": 1000,
                             "mae": 1.0, "worker_peak_ram_mb": ram + repeat, "scorer_peak_ram_mb": 300.0, "worker_cpu_s": scale * seconds * 0.9})
        runs.append({"model": model, "stage": "train_v1", "repeat": 0, "train_cells": 90, "wall_s": 100.0 * seconds, "cpu_s": 150.0 * seconds, "peak_ram_mb": 800.0})
    return pd.DataFrame(runs)


def fake_sizes() -> dict:
    return {model: {"weights_kb": 1.0 + 100.0 * (model == "hybrid"), "code_kb": 2.0} for model in frugality.MODELS}


class StratifiedDrawTest(unittest.TestCase):
    pool = [f"c{i:02d}" for i in range(40)]
    domain = pd.Series(["a"] * 30 + ["b"] * 6 + ["c"] * 4, index=pool)

    def test_the_draws_are_those_of_the_function_it_was_moved_from(self) -> None:
        # recorded with the former src/defense/data_curve.py before it was removed: the learning curve keeps its draws
        self.assertEqual(learning_curve.stratified_draw(self.pool, self.domain, 10, np.random.default_rng(7)),
                         ["c06", "c15", "c17", "c21", "c23", "c24", "c26", "c27", "c34", "c36"])
        self.assertEqual(learning_curve.stratified_draw(self.pool, self.domain, 25, np.random.default_rng(3)),
                         ["c00", "c01", "c02", "c03", "c04", "c06", "c07", "c09", "c11", "c13", "c14", "c15", "c17", "c19", "c20", "c21", "c22", "c24", "c29",
                          "c31", "c32", "c33", "c35", "c37", "c38"])

    def test_a_draw_has_the_asked_size_whole_distinct_cells_and_every_domain_when_it_can(self) -> None:
        for n in (3, 7, 20, 40):
            got = learning_curve.stratified_draw(self.pool, self.domain, n, np.random.default_rng(n))
            self.assertEqual((len(got), len(set(got)), got == sorted(got)), (n, n, True))
            self.assertTrue(set(got) <= set(self.pool))
            self.assertEqual(set(self.domain[got]), {"a", "b", "c"})


STUB_SCORER = textwrap.dedent('''
    import json, subprocess, sys, time
    if sys.argv[1:2] == ["--worker"]:  # the scorer's own command line holds "--worker" too, after "--": only the worker has it first
        block = bytearray(120 * 1024 * 1024)  # touch 120 MB so that the sampler has something to see
        for i in range(0, len(block), 4096):
            block[i] = 1
        time.sleep(0.6)
    else:
        args = sys.argv
        report = args[args.index("--report") + 1]
        command = args[args.index("--") + 1:]
        subprocess.run(command, check=True)
        json.dump({"inference_seconds": 0.5, "n_pairs": 3, "mae_macro_cell_pts": 1.0}, open(report, "w"))
''')


class FrugalityTest(unittest.TestCase):
    def test_energy_assumptions(self) -> None:
        self.assertAlmostEqual(frugality.energy_upper_wh(45.0, 3600.0), 45.0)
        self.assertAlmostEqual(frugality.energy_upper_wh(45.0, 100.0), 1.25)
        self.assertAlmostEqual(frugality.energy_share_wh(45.0, 3600.0, 22), 45.0 / 22)
        self.assertLess(frugality.energy_share_wh(45.0, 100.0, 22), frugality.energy_upper_wh(45.0, 100.0))

    def test_peak_bytes_prefers_the_os_peak_and_falls_back_to_the_resident_set(self) -> None:
        self.assertEqual(frugality.peak_bytes(types.SimpleNamespace(peak_wset=5, rss=3)), 5)
        self.assertEqual(frugality.peak_bytes(types.SimpleNamespace(rss=3)), 3)

    def test_the_worker_is_sampled_while_the_scorer_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "evaluate_future_soh.py"
            stub.write_text(STUB_SCORER, encoding="utf-8")
            run = frugality.monitored_official_run(stub, Path(tmp), Path(tmp) / "submission.py", Path(tmp) / "report.json")
        self.assertEqual((run["predict_s"], run["forecasts"], run["mae"]), (0.5, 3, 1.0))
        self.assertGreater(run["worker_peak_ram_mb"], 100)  # the 120 MB of the worker, not those of the scorer around it
        self.assertGreater(run["scorer_peak_ram_mb"], 0)

    def test_a_failing_scorer_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "evaluate_future_soh.py"
            stub.write_text("raise SystemExit('boom')\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "official scorer failed"):
                frugality.monitored_official_run(stub, Path(tmp), Path(tmp) / "s.py", Path(tmp) / "r.json")

    def test_the_summary_nets_out_the_harness_and_keeps_the_worst_ram(self) -> None:
        table = frugality.summarize(fake_frugality_runs(), fake_sizes(), tdp_w=45.0, logical_cpus=22).set_index("model")
        self.assertAlmostEqual(table.loc["power_law", "predict_v1_s"], 6.0)
        self.assertAlmostEqual(table.loc["power_law", "predict_v1_net_of_harness_s"], 2.0)
        self.assertAlmostEqual(table.loc["mean_rate", "predict_v2_net_of_harness_s"], 0.0)
        self.assertAlmostEqual(table.loc["hybrid", "predict_v1_peak_ram_mb"], 152.0)
        self.assertAlmostEqual(table.loc["hybrid", "predict_v1_wh_upper"], 45.0 * 12.0 / 3600)
        self.assertAlmostEqual(table.loc["power_law", "train_wh_share"], 45.0 * 900.0 / 22 / 3600)
        self.assertAlmostEqual(table.loc["power_law", "predict_v1_mwh_per_1000_forecasts_upper"], 1e6 * 45.0 * 6.0 / 3600 / 1000)

    def test_sizes_are_read_from_the_build_folder_and_the_single_file_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for model in frugality.MODELS:
                (Path(tmp) / model).mkdir()
                (Path(tmp) / model / "weights.json").write_text(json.dumps({"x": list(range(100))}), encoding="utf-8")
            (Path(tmp) / "mean_rate" / "submission.py").write_text("x = 1\n", encoding="utf-8")
            kit = frugality.model_sizes(Path(tmp), "mean_rate")
            bundled = frugality.model_sizes(Path(tmp), "power_law")
            kit_bytes = len((Path(tmp) / "mean_rate" / "submission.py").read_bytes())
        self.assertAlmostEqual(kit["code_kb"], kit_bytes / 1024)
        self.assertGreater(bundled["code_kb"], 10)  # the whole power_law + common.py in one file
        self.assertGreater(bundled["weights_kb"], 0.3)


class DemoTest(unittest.TestCase):
    def test_median_cell_is_a_rule_not_a_choice(self) -> None:
        rows = [{"model": "power_law", "split": "v2", "domain": "d18b", "cell_id": f"c{i}", "mae": mae} for i, mae in enumerate((5.0, 1.0, 3.0, 9.0, 7.0))]
        rows += [{"model": "hybrid", "split": "v2", "domain": "d18b", "cell_id": "other", "mae": 0.1}, {"model": "power_law", "split": "v1", "domain": "d18b", "cell_id": "v1cell", "mae": 3.0}]
        table = pd.DataFrame(rows)
        self.assertEqual(demo.median_cell(table, "d18b", "v2"), "c0")  # sorted maes 1, 3, 5, 7, 9 -> 5
        self.assertEqual(demo.median_cell(table.iloc[:4], "d18b", "v2"), "c0")  # even count: the upper median (3 of 1, 3, 5, 9 -> 5)
        with self.assertRaises(ValueError):
            demo.median_cell(table, "e304", "v2")

    def test_the_origin_is_30_percent_of_the_rows_on_the_scorers_grid(self) -> None:
        self.assertEqual(demo.origin_row(1000), 296)
        self.assertEqual(demo.origin_row(100), 24)
        self.assertEqual(demo.origin_row(100) % 8, 0)

    def test_the_forecast_starts_after_the_origin_and_shows_the_model_only_the_past(self) -> None:
        frame = protocol.cells_from_frame(synthetic_train())["cell_01"]
        seen = []

        def predict(model, history, targets):
            seen.append(len(history))
            model.out_of_domain = True
            return np.full(len(targets), 80.0)

        origin = demo.origin_row(len(frame))
        targets, predicted, route = demo.forecast_from_origin(frame, origin, types.SimpleNamespace(predict=predict), types.SimpleNamespace(out_of_domain=None))
        self.assertEqual(seen, [origin + 1])
        self.assertTrue((targets > origin).all() and (targets % 1 == 0).all())
        self.assertTrue((frame["EFC"].to_numpy()[targets] > frame["EFC"].to_numpy()[origin]).all())
        self.assertEqual((route, len(predicted)), ("power_law", len(targets)))


def write_synthetic_results(folder: Path, hybrid_v2_scale: float = 1.3) -> None:
    """Every file the report reads, produced by the real code paths on small synthetic records."""
    base = {"mean_rate": {"v1": 10.0, "v2": 9.0}, "power_law": {"v1": 1.0, "v2": 1.0}, "hybrid": {"v1": 0.7, "v2": hybrid_v2_scale}}
    members = {"v1": [("c1", "b346"), ("c2", "b346"), ("c3", "d18b"), ("c4", "e304")], "v2": [("c5", "d18b"), ("c6", "e304")]}
    longs, scores, cells = [], [], []
    for model, scale in base.items():
        for split, cell_list in members.items():
            # the k-th cell has k times as many forecasts as the first, which is the shortest and the hardest (errors x1.5)
            got = recs([(cell, domain, h, scale[split] * (0.5 + h / 300.0) * (1.5 if k == 0 else 1.0)) for k, (cell, domain) in enumerate(cell_list)
                        for h in (10.0, 40.0, 80.0, 200.0, 400.0, 600.0) * (k + 1)])
            table = accuracy.summarize(got).assign(model=model, split=split)
            whole = table[(table.domain == "ALL") & (table.horizon_bucket == "ALL")].iloc[0]
            longs.append(table)
            scores.append({"model": model, "split": split, "official_mae": whole["mae_macro_cell"], "replay_mae": whole["mae_macro_cell"], "forecasts": len(got),
                           "cells": len(cell_list), "predict_s": 1.0})
            cells.append(accuracy.per_cell_table(got, {cell: "power_law" for cell, _ in cell_list}).assign(model=model, split=split))
    pd.concat(longs).to_csv(folder / "accuracy_long.csv", index=False)
    pd.DataFrame(scores).to_csv(folder / "official_scores.csv", index=False)
    pd.concat(cells).to_csv(folder / "per_cell.csv", index=False)
    runs = pd.DataFrame([{"split": split, "fraction": fraction, "seed": seed, "n_cells": int(100 * fraction), "mae_official": 6.0 - 1.5 * fraction + 0.1 * seed, "train_s": 10.0 * fraction}
                         for split in ("v1", "v2") for fraction in (0.25, 0.5, 0.75, 1.0) for seed in ((0, 1, 2) if fraction < 1 else (-1,))])
    runs.to_csv(folder / "learning_curve_runs.csv", index=False)
    learning_curve.summarize(runs, {"v1": 5.1215, "v2": 4.2862}).to_csv(folder / "learning_curve.csv", index=False)
    frugality.summarize(fake_frugality_runs(), fake_sizes(), 45.0, 22).to_csv(folder / "frugality.csv", index=False)
    (folder / "frugality_machine.json").write_text(json.dumps({"cpu": "Test CPU", "logical_cpus": 22, "physical_cores": 16, "ram_gb": 31.4, "os": "Windows",
                                                               "python": "3.11.9", "tdp_w_assumed": 45.0, "plugged_in": False, "battery_percent": 40}), encoding="utf-8")
    pd.DataFrame([{"domain": d, "split": s, "cell_id": "cell_0123456789ab", "origin_efc": 361.2, "power_law_mae": 2.6, "power_law_within5_pct": 90.0,
                   "hybrid_mae": 3.1, "hybrid_within5_pct": 88.0, "hybrid_route": "power_law"} for d, s in (("b346", "v1"), ("d18b", "v2"), ("e304", "v2"))]
                  ).to_csv(folder / "demo_cells.csv", index=False)


class ReportTest(unittest.TestCase):
    def test_the_report_is_built_from_the_files_with_its_figures_and_sections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            write_synthetic_results(Path(tmp))
            text = report.build_report(Path(tmp))
        for section in ("## À retenir", "## 1. Chiffres clés", "## 2. Précision par domaine et par horizon", "## 3. Plus de données aident-elles ?", "## 4. Frugalité",
                        "## 5. Démonstration sur trois cellules", "## 6. Limites honnêtes", "## 7. Reproduire"):
            self.assertIn(section, text)
        for figure in report.FIGURES:
            self.assertIn(f"]({figure})", text)
        self.assertIn("8,6", text)  # the out-of-domain limit: leave-one-domain-out MAE of power_law
        self.assertIn("batterie", text)  # the machine file says the laptop was not plugged in
        self.assertEqual([line[:2] for line in text.splitlines() if line[:2] in {"1.", "2.", "3.", "4.", "5."}], ["1.", "2.", "3.", "4.", "5."])  # five takeaways
        self.assertNotRegex(text, r"\bnan\b")

    def test_a_takeaway_is_refused_when_the_numbers_say_otherwise(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            write_synthetic_results(Path(tmp), hybrid_v2_scale=0.5)  # the hybrid now beats power_law on v2
            with self.assertRaisesRegex(ValueError, "hybrid"):
                report.build_report(Path(tmp))

    def test_tables_use_a_decimal_comma_and_net_times_near_zero_are_not_negative(self) -> None:
        self.assertEqual(report.net_time(-0.4), "≈ 0")
        self.assertEqual(report.net_time(2.34), "2,3")
        text = report.table(["a", "b"], [["x", plots.fr(1.5, 1)]])
        self.assertEqual(text.splitlines()[1], "|---|---:|")
        self.assertIn("| x | 1,5 |", text)

    def test_the_command_line_needs_the_figures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            write_synthetic_results(Path(tmp))
            with unittest.mock.patch.object(sys, "argv", ["report", "--results", tmp]):
                with self.assertRaises(SystemExit):
                    report.main()
            for figure in report.FIGURES:
                (Path(tmp) / figure).write_bytes(b"png")
            with unittest.mock.patch.object(sys, "argv", ["report", "--results", tmp]), contextlib.redirect_stdout(io.StringIO()):
                report.main()
            self.assertTrue((Path(tmp) / "defence_report.md").read_text(encoding="utf-8").startswith("# Prévision"))


class FormattingTest(unittest.TestCase):
    def test_decimal_comma(self) -> None:
        self.assertEqual(plots.fr(3.14159, 2), "3,14")
        self.assertEqual(plots.fr(-0.5, 1), "-0,5")
        self.assertEqual(plots.fr(86.04, 0), "86")


if __name__ == "__main__":
    unittest.main()
