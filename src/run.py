"""One command: config -> features -> models -> per-cell scores, cost and energy -> results/log.csv

    python -m src.run --config configs/nasa.json
    python -m src.run --config configs/nasa.json --models ridge,lgbm --targets SoH
    python -m src.run --config configs/nasa.json --sweep-k
    python -m src.run --config configs/nasa.json --tracker none
"""
import argparse
import importlib
import json
import pickle
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import FEATURE_COLUMNS, build_dataset
from src.load import load
from src.metrics import macro_average, per_cell_scores
from src.models import make_model
from src.splits import k_cell_subsets, make_splits


# ---------------------------------------------------------------- energy trackers
# Interface: start(), stop(), measure(name) -> context manager yielding a dict that holds
# energy_kWh and co2_kg once the block exits. Swap with config {"tracker": {"kind": ...}}:
# "codecarbon", "none", or "package.module:ClassName" for an organizer-provided tool.
class NullTracker:
    name = "none"

    def __init__(self, **_):
        pass

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    @contextmanager
    def measure(self, task: str):
        result = {"energy_kWh": np.nan, "co2_kg": np.nan}
        yield result


class CodeCarbonTracker:
    """codecarbon offline tracker: no network call, carbon intensity from the country mix.
    On Windows without RAPL access, CPU power is estimated from TDP x utilisation."""
    name = "codecarbon"

    def __init__(self, country_iso_code: str = "FRA", tracking_mode: str = "process", measure_power_secs: float = 1):
        from codecarbon import OfflineEmissionsTracker
        self.tracker = OfflineEmissionsTracker(
            country_iso_code=country_iso_code, tracking_mode=tracking_mode,
            measure_power_secs=measure_power_secs, output_methods=[], log_level="error",
        )  # output_methods=[]: we log ourselves, no emissions.csv side file

    def start(self) -> None:
        self.tracker.start()

    def stop(self) -> None:
        self.tracker.stop()

    @contextmanager
    def measure(self, task: str):
        result = {"energy_kWh": np.nan, "co2_kg": np.nan}
        self.tracker.start_task(task)
        try:
            yield result
        finally:
            data = self.tracker.stop_task()
            result["energy_kWh"], result["co2_kg"] = float(data.energy_consumed), float(data.emissions)


def make_tracker(tracker_config: dict):
    config = dict(tracker_config or {})
    kind = config.pop("kind", "codecarbon")
    if kind == "none":
        return NullTracker()
    if kind == "codecarbon":
        return CodeCarbonTracker(**config)
    module_name, class_name = kind.split(":")
    return getattr(importlib.import_module(module_name), class_name)(**config)


# ---------------------------------------------------------------- helpers
def git_hash() -> str:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "nocommit"
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "app", "configs"],
                           capture_output=True, text=True).stdout.strip()
    return f"{commit}-dirty" if dirty else commit


def append_log(rows: list[dict], log_path: Path) -> None:
    new = pd.DataFrame(rows)
    if log_path.exists():
        new = pd.concat([pd.read_csv(log_path), new], ignore_index=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(log_path, index=False)


def fit_and_predict(dataset: pd.DataFrame, features: list[str], target: str, model_name: str, config: dict,
                    train_cells: list[str], test_cells: list[str], tracker) -> dict | None:
    labelled = dataset[dataset[target].notna()]  # drops right-censored RUL rows
    train = labelled[labelled.cell_id.isin(train_cells)]
    test = labelled[labelled.cell_id.isin(test_cells)]
    if train.empty or test.empty:
        return None
    model = make_model(model_name, target, config.get("model_params"))

    with tracker.measure(f"train:{target}:{model_name}") as train_energy:
        start = time.perf_counter()
        model.fit(train[features], train[target].to_numpy())
        train_time = time.perf_counter() - start
    with tracker.measure(f"infer:{target}:{model_name}") as infer_energy:
        start = time.perf_counter()
        y_pred = model.predict(test[features])
        if target == "RUL":
            y_pred = np.clip(y_pred, 0, None)  # physical bound; explain() reports the unclipped model output
        infer_time = time.perf_counter() - start

    predictions = test[["cell_id", "cycle"]].assign(y_true=test[target].to_numpy(), y_pred=y_pred)
    return {
        "model": model, "predictions": predictions, "test": test,
        "train_time_s": train_time, "infer_time_s": infer_time, "n_train": len(train), "n_test": len(test),
        "model_size_kB": len(pickle.dumps(model)) / 1024,  # serialized size = size on disk
        "energy_train_kWh": train_energy["energy_kWh"], "energy_infer_kWh": infer_energy["energy_kWh"],
        "co2_kg": np.nansum([train_energy["co2_kg"], infer_energy["co2_kg"]]),
    }


def explain_frame(fit: dict, features: list[str]) -> pd.DataFrame:
    """[cell_id, cycle, base, contrib_<feature>...]; prefix avoids clashing with the `cycle` feature."""
    contributions = fit["model"].explain(fit["test"][features])
    contributions = contributions.rename(columns={c: f"contrib_{c}" for c in features})
    return pd.concat([fit["test"][["cell_id", "cycle"]], contributions], axis=1)


def cost_summary(fits: list[dict]) -> dict:
    n_test = sum(f["n_test"] for f in fits)
    return {
        "n_fits": len(fits),
        "n_train_rows_mean": float(np.mean([f["n_train"] for f in fits])),
        "n_test_rows": n_test,
        "train_time_s": float(np.mean([f["train_time_s"] for f in fits])),  # per fit
        "infer_time_per_sample_ms": 1000 * sum(f["infer_time_s"] for f in fits) / n_test,
        "model_size_kB": float(np.mean([f["model_size_kB"] for f in fits])),
        "energy_train_kWh": float(np.mean([f["energy_train_kWh"] for f in fits])),  # per fit
        "energy_infer_kWh_per_sample": float(sum(f["energy_infer_kWh"] for f in fits) / n_test),
        "energy_total_kWh": float(sum(f["energy_train_kWh"] + f["energy_infer_kWh"] for f in fits)),
        "co2_total_kg": float(sum(f["co2_kg"] for f in fits)),
    }


# ---------------------------------------------------------------- experiments
def run_cv(dataset, features, config, targets, models, tracker, run_dir: Path, base_row: dict) -> list[dict]:
    splits = make_splits(sorted(dataset.cell_id.unique()), config.get("split", {"kind": "loco"}))
    rows = []
    for target in targets:
        for model_name in models:
            fits = [f for train_cells, test_cells in splits
                    if (f := fit_and_predict(dataset, features, target, model_name, config, train_cells, test_cells, tracker))]
            if not fits:
                continue
            predictions = pd.concat([f["predictions"] for f in fits], ignore_index=True)
            explanations = pd.concat([explain_frame(f, features) for f in fits], ignore_index=True)
            predictions.to_csv(run_dir / f"preds_{target}_{model_name}.csv", index=False)
            explanations.to_csv(run_dir / f"explain_{target}_{model_name}.csv", index=False)
            cell_scores = per_cell_scores(predictions)
            rows.append({**base_row, "mode": "cv", "target": target, "model": model_name, "k": np.nan,
                         **macro_average(cell_scores), "per_cell": cell_scores.round(5).to_json(orient="index"),
                         **cost_summary(fits)})
    return rows


def run_sweep_k(dataset, features, config, targets, models, tracker, run_dir: Path, base_row: dict) -> list[dict]:
    sweep = config.get("sweep_k", {})
    splits = make_splits(sorted(dataset.cell_id.unique()), config.get("split", {"kind": "loco"}))
    rows = []
    for target in targets:
        for model_name in models:
            by_k: dict[int, list[tuple[dict, pd.DataFrame]]] = {}
            for train_cells, test_cells in splits:  # test set fixed, training pool subsampled
                subsets = k_cell_subsets(train_cells, sweep.get("ks", [1, 2, 3]), sweep.get("repeats", 5), sweep.get("seed", 0))
                for k, subset_list in subsets.items():
                    for subset in subset_list:
                        fit = fit_and_predict(dataset, features, target, model_name, config, subset, test_cells, tracker)
                        if fit:
                            by_k.setdefault(k, []).append((fit, per_cell_scores(fit["predictions"])))
            for k, results in sorted(by_k.items()):
                all_scores = pd.concat([scores for _, scores in results])
                # macro: average repeats within each test cell first, then across test cells
                cell_means = all_scores.groupby(level="cell_id").mean()
                rows.append({**base_row, "mode": "sweep_k", "target": target, "model": model_name, "k": k,
                             **macro_average(cell_means), "mae_std": float(all_scores["mae"].std(ddof=0)),
                             "per_cell": cell_means.round(5).to_json(orient="index"),
                             **cost_summary([fit for fit, _ in results])})
    pd.DataFrame(rows).to_csv(run_dir / "sweep_k.csv", index=False)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--models", help="comma list, overrides config")
    parser.add_argument("--targets", help="comma list, overrides config")
    parser.add_argument("--tracker", help="tracker kind, overrides config (codecarbon | none | module:Class)")
    parser.add_argument("--sweep-k", action="store_true", help="k-cell data-efficiency experiment")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    models = args.models.split(",") if args.models else config["models"]
    targets = args.targets.split(",") if args.targets else config["targets"]
    tracker_config = {**config.get("tracker", {}), **({"kind": args.tracker} if args.tracker else {})}
    features = config.get("features", {}).get("columns", FEATURE_COLUMNS)

    results_dir = Path(config.get("results_dir", "results"))
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = results_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    tracker = make_tracker(tracker_config)
    tracker.start()
    try:
        start = time.perf_counter()
        with tracker.measure("data") as data_energy:
            measurements, targets_table = load(config)
            dataset = build_dataset(measurements, targets_table, config.get("features"))
        data_time = time.perf_counter() - start
        dataset.to_csv(run_dir / "dataset.csv", index=False)
        base_row = {
            "date": datetime.now().isoformat(timespec="seconds"), "run_id": run_id, "git_hash": git_hash(),
            "dataset": config["dataset"], "split": json.dumps(config.get("split", {"kind": "loco"})),
            "tracker": getattr(tracker, "name", tracker_config.get("kind")),
            "data_prep_time_s": data_time, "data_prep_energy_kWh": data_energy["energy_kWh"],
            "config": json.dumps(config, separators=(",", ":")),
        }
        experiment = run_sweep_k if args.sweep_k else run_cv
        rows = experiment(dataset, features, config, targets, models, tracker, run_dir, base_row)
    finally:
        tracker.stop()

    append_log(rows, results_dir / "log.csv")
    columns = ["mode", "target", "model", "k", "mae", "rmse", "mape", "bias", "train_time_s",
               "infer_time_per_sample_ms", "model_size_kB", "energy_total_kWh"]
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.4g}".format):
        print(pd.DataFrame(rows)[columns].to_string(index=False))
    print(f"\nrun {run_id}: {len(rows)} rows appended to {results_dir / 'log.csv'}, artifacts in {run_dir}")


if __name__ == "__main__":
    main()
