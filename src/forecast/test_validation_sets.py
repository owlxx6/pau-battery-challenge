"""Fixed validation sets and the lockbox's scorer guard. Synthetic inputs only."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.forecast import cv, score, validation


class FixedValidationTest(unittest.TestCase):
    def test_stress_study_filters_before_fitting_the_physics_and_residual(self):
        from src.forecast import build
        frames = {"safe": object(), "reserved": object()}
        with (
            patch.object(build, "lockbox_cell_ids", return_value={"reserved"}),
            patch.object(build.fitting, "prior_entries", return_value={}) as prior,
            patch.object(build.fitting, "tune_power_law", return_value={}),
            patch.object(build.fitting, "fit_residual", return_value={}) as residual,
            patch.object(build, "fit_detector", return_value={}) as detector,
        ):
            build.train_split("v1", frames, ["hybrid"], log=lambda *_: None, detector="stress_knn")
        for fit in (prior, residual, detector):
            self.assertEqual(set(fit.call_args.args[0]), {"safe"})

    def test_cv_and_lodo_exclude_reserved_cells_and_reject_legacy_caches(self):
        frame = pd.DataFrame({"cell_id": list("abcdefghijklmnop"), "domain_id": ["x"] * 10 + ["y"] * 6})
        fixed = cv.split_folds(frame)
        locked = sorted(set(fixed[0]["train"]) & set(fixed[1]["train"]))[0]
        with patch.object(cv.build, "lockbox_cell_ids", return_value={locked}):
            folds = cv.all_folds(frame)
            for fold in folds:
                cv.validate_partition(fold)
                self.assertNotIn(locked, fold["train"] + fold["valid"])
            self.assertEqual([f["valid"] for f in folds[:2]], [f["valid"] for f in fixed])
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                val = out / "data" / folds[0]["name"]
                val.mkdir(parents=True)
                frame.to_parquet(val / "test.parquet")
                with self.assertRaisesRegex(ValueError, "cached validation"):
                    cv.write_fold_data(frame, folds[0], out / "schema.json", out)
                path = out / "results"
                path.mkdir()
                (path / "power_law__v1.json").write_text("{}")
                with self.assertRaisesRegex(ValueError, "cached training"):
                    cv.run_task({"out": out, "fold": folds[0], "candidate": "power_law"})
                with self.assertRaisesRegex(ValueError, "unverified"):
                    cv.load_results(out)

    def test_materializes_whole_cells_and_preserves_the_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = root / "train.parquet"
            frame = pd.DataFrame({"cell_id": ["a", "b", "a"], "domain_id": ["x", "x", "x"], "EFC": [1, 1, 2]})
            frame.to_parquet(train, index=False)
            schema = root / "schema.json"
            schema.write_bytes(b'{"features":["EFC"]}\n')
            (root / "smoke.json").write_text(json.dumps({"domains": {"x": ["a"]}}), encoding="utf-8")
            with patch.object(validation, "FIXED_SETS", root):
                validation.write_fixed_validation(train, schema, root, "smoke")
            together = root / "smoke"
            self.assertEqual({path.name for path in together.iterdir()}, {"schema.json", "test.parquet"})
            self.assertEqual((together / "schema.json").read_bytes(), schema.read_bytes())
            self.assertEqual(pd.read_parquet(together / "test.parquet")["EFC"].tolist(), [1, 2])

    def test_lockbox_weights_exclude_both_lockbox_and_v1_validation_cells(self):
        splits = {"v1": {"train": ["a", "b", "d"], "valid": ["c"]}, "v2": {"valid": ["d"]}}
        frame = pd.DataFrame()
        with patch.object(validation, "fixed_cell_ids", side_effect=[{"a"}, {"b"}]):
            self.assertEqual(validation.lockbox_split(frame, splits), {"train": ["b", "d"], "valid": ["a"]})
        for selected, label in (("c", "v1"), ("d", "v2"), ("b", "smoke")):
            with self.subTest(split=label), patch.object(validation, "fixed_cell_ids", side_effect=[{selected}, {"b"}]):
                with self.assertRaisesRegex(ValueError, label):
                    validation.lockbox_split(frame, splits)


class LockboxGuardTest(unittest.TestCase):
    def test_known_validation_never_uses_all_cell_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "custom_candidate"
            folder.mkdir()
            (folder / "weights.json").write_text("{}")
            for split in ("v1", "v2"):
                with self.assertRaisesRegex(FileNotFoundError, f"weights_{split}"):
                    score.evaluate(folder, split, Path("missing.py"), Path(tmp))

    def test_mixed_or_renamed_validation_is_rejected_before_loading_model(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(score.build, "lockbox_cell_ids", return_value={"reserved"}):
            folder = Path(tmp) / "v1"
            folder.mkdir()
            parquet = folder / "test.parquet"
            pd.DataFrame({"cell_id": ["allowed", "reserved"]}).to_parquet(parquet)
            with self.assertRaisesRegex(ValueError, "lockbox"):
                score.run_official(Path("kit.py"), folder, Path("submission.py"), folder / "report.json")
            alias = parquet.rename(folder / "renamed.parquet")
            with self.assertRaisesRegex(ValueError, "lockbox"):
                score.replay_folder(Path("missing.py"), alias)

    def test_direct_and_cli_entry_points_refuse_to_start_without_final(self):
        with patch.object(score.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "--final"):
                score.run_official(Path("kit.py"), Path("data/valid/lockbox"), Path("submission.py"), Path("report.json"))
            run.assert_not_called()
        with patch.object(sys, "argv", ["score", "candidate", "--splits", "lockbox"]):
            with self.assertRaises(SystemExit) as error:
                score.main()
            self.assertEqual(error.exception.code, 2)

    def test_final_invocation_and_official_attempt_are_appended(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = root / "report.json"
            report.write_text("{}", encoding="utf-8")
            log = root / "audit" / "final-runs.jsonl"
            argv = ["score", "candidate", "--splits", "lockbox", "--final", "--evaluator", str(root / "missing.py")]
            with patch.object(score, "FINAL_AUDIT", log), patch.object(sys, "argv", argv):
                with self.assertRaisesRegex(SystemExit, "not found"):
                    score.main()
                with patch.object(score.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as run:
                    score.run_official(Path("kit.py"), root / "lockbox", Path("submission.py"), report, final=True)
                    run.assert_called_once()
            records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([entry["event"] for entry in records], ["invocation", "official_attempt"])
            self.assertTrue(all(entry["timestamp_utc"].endswith("+00:00") for entry in records))

    def test_final_score_cannot_fall_back_to_all_cells_weights(self):
        with self.assertRaisesRegex(FileNotFoundError, "weights_lockbox.json"):
            score.evaluate(Path("candidate"), "lockbox", Path("kit.py"), Path("data/valid"), final=True)
