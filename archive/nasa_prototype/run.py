"""One command: data config + experiments -> features -> models -> per-cell scores, cost, energy -> results/log.csv

    python -m src.run cv      --config configs/<data>.yaml --experiment configs/experiments/ridge.yaml
    python -m src.run cv      --config configs/<data>.yaml --experiment configs/experiments      (all, skips _*)
    python -m src.run sweep-k --config configs/<data>.yaml --experiment configs/experiments/lgbm.yaml
    python -m src.run predict --config configs/<data>.yaml --experiment a.yaml [b.yaml] --test-cells C1,C2
    --tracker none: wall time only | --energy-repeats N: fits per energy measurement | --allow-dirty
The data config (dataset, paths, EOL, split, tracker) is shared; an experiment YAML = one idea
(model, feature sets, target, params). Teammates add experiments and plugins, never edit this file.

Energy/time is logged per stage: prep (load + features, once), train (one fit) and infer (one
predict call), the last two measured as N repeated calls / N, plus run_total (whole command).
"""
import argparse
import json
import pickle
import subprocess
import glob
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from src.energy import make_tracker, measure_repeated
from src.features import DEFAULT_OBSERVABLE_WINDOW_S, build_dataset, get_feature_set
from src.load import drop_post_eol_rul, load
from src.metrics import macro_average, per_cell_scores
from src.models import get_model_builder, make_model
from src.splits import k_cell_subsets, make_splits
from src.submission import write_submission


# ---------------------------------------------------------------- helpers
def working_tree_dirty() -> bool:
    """True if tracked files changed or untracked, non-excluded files exist (git status --porcelain)."""
    try:
        status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return True  # no git: the run cannot be tied to a commit
    return bool(status.strip())


def git_author() -> str:
    """Who ran it, for the bake-off table: git config user.name."""
    try:
        name = subprocess.run(["git", "config", "user.name"], capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
    return name or "unknown"


def git_hash() -> str:
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "nocommit"
    return f"{commit}-dirty" if working_tree_dirty() else commit


def append_log(rows: list[dict], log_path: Path) -> None:
    new = pd.DataFrame(rows)
    if log_path.exists():
        new = pd.concat([pd.read_csv(log_path), new], ignore_index=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(log_path, index=False)


FILL_ME = "FILL ME"  # placeholder used in configs/_data_template.json


def read_config(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    config = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    todo = sorted(key for key, value in config.items() if value == FILL_ME)
    if todo:
        raise SystemExit(f"{path}: fill these keys first: {todo} (see the _comments in configs/_data_template.json)")
    return config


EXPERIMENT_KEYS = {"model", "features", "columns", "target", "params", "notes", "energy_repeats"}


def load_experiments(specs: list[str]) -> list[dict]:
    """Experiment YAML files, folders or glob patterns (folders and globs skip files starting with "_")."""
    files: list[Path] = []
    for spec in specs:
        path = Path(spec)
        if path.is_dir():
            files += sorted(f for f in path.glob("*.yaml") if not f.name.startswith("_"))
        elif any(ch in spec for ch in "*?["):
            files += sorted(Path(f) for f in glob.glob(spec) if not Path(f).name.startswith("_"))
        else:
            files.append(path)
    if not files:
        raise SystemExit(f"no experiment file found in {specs}")
    experiments = []
    for file in files:
        spec = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
        unknown = set(spec) - EXPERIMENT_KEYS
        if unknown or "model" not in spec:
            raise SystemExit(f"{file}: needs `model`, allowed keys {sorted(EXPERIMENT_KEYS)}, unknown {sorted(unknown)}")
        targets = spec.get("target", ["SoH", "RUL"])
        experiment = {
            "name": file.stem, "file": file.as_posix(), "model": spec["model"],
            "feature_sets": list(spec.get("features", ["base"])),
            "targets": [targets] if isinstance(targets, str) else list(targets),
            "params": spec.get("params") or {}, "notes": spec.get("notes", ""),
            "energy_repeats": spec.get("energy_repeats"),
            # optional: keep only these columns of the feature sets (e.g. written by src.eda); cycle is always kept
            "columns": None if spec.get("columns") is None else list(spec["columns"]),
        }
        if set(experiment["targets"]) - {"SoH", "RUL"}:
            raise SystemExit(f"{file}: target must be SoH and/or RUL")
        try:  # fail fast on unknown names
            get_model_builder(experiment["model"])
            for name in experiment["feature_sets"]:
                get_feature_set(name)
        except ValueError as error:
            raise SystemExit(f"{file}: {error}") from None
        experiments.append(experiment)
    names = [e["name"] for e in experiments]
    if len(set(names)) != len(names):
        raise SystemExit(f"duplicate experiment names: {names}")
    return experiments


def prepare_dataset(config: dict, feature_sets: list[str]) -> tuple[pd.DataFrame, dict[str, list[str]], dict]:
    """Single feature code path for cv, sweep-k and predict: each feature set is computed once per run.
    Returns (dataset, {feature set: columns}, prep info for the log)."""
    measurements, targets = load(config)
    targets, rul_dropped = drop_post_eol_rul(targets)
    print(f"RUL rows dropped after first EOL cycle, per cell: {rul_dropped}")
    window = config.get("observable_window_s", DEFAULT_OBSERVABLE_WINDOW_S)
    dataset, columns = build_dataset(measurements, targets, feature_sets, window)
    return dataset, columns, {"rul_rows_dropped": json.dumps(rul_dropped), "observable_window_s": window}


def experiment_features(experiment: dict, columns: dict[str, list[str]]) -> list[str]:
    available = [c for name in experiment["feature_sets"] for c in columns[name]]
    if experiment.get("columns") is None:
        return ["cycle"] + available
    unknown = sorted(set(experiment["columns"]) - set(available) - {"cycle"})
    if unknown:
        raise SystemExit(f"{experiment['file']}: columns {unknown} are not produced by feature sets "
                         f"{experiment['feature_sets']}")
    return ["cycle"] + [c for c in available if c in experiment["columns"]]  # feature-set order, stable


def experiment_fields(experiment: dict) -> dict:
    return {"experiment": experiment["name"], "experiment_file": experiment["file"], "model": experiment["model"],
            "feature_sets": ",".join(experiment["feature_sets"]), "params": json.dumps(experiment["params"]),
            "columns": "" if experiment.get("columns") is None else ",".join(experiment["columns"]),
            "notes": experiment["notes"]}


def labelled_cells(dataset: pd.DataFrame) -> list[str]:
    has_label = dataset[["SoH", "RUL"]].notna().any(axis=1)
    return sorted(dataset.loc[has_label, "cell_id"].unique())


def split_rows(dataset: pd.DataFrame, target: str, train_cells: list[str], test_cells: list[str],
               require_labels: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train = labelled rows of train_cells (drops censored / post-EOL RUL rows).
    Test = rows of test_cells, only labelled ones when require_labels (scoring)."""
    labelled = dataset[dataset[target].notna()]
    train = labelled[labelled.cell_id.isin(train_cells)]
    test = labelled if require_labels else dataset
    return train, test[test.cell_id.isin(test_cells)]


def fit_model(experiment: dict, target: str, train: pd.DataFrame, features: list[str]):
    model = make_model(experiment["model"], target, experiment["params"])
    return model.fit(train[features], train[target].to_numpy(), groups=train["cell_id"].to_numpy())


def predict(model, X: pd.DataFrame, target: str) -> np.ndarray:
    y_pred = model.predict(X)
    return np.clip(y_pred, 0, None) if target == "RUL" else y_pred  # physical bound; explain() is unclipped


def fit_and_predict(dataset, features, target, experiment, train_cells, test_cells,
                    require_labels: bool = True) -> dict | None:
    train, test = split_rows(dataset, target, train_cells, test_cells, require_labels)
    if train.empty or test.empty:
        return None
    model = fit_model(experiment, target, train, features)
    predictions = test[["cell_id", "cycle"]].assign(y_true=test[target].to_numpy(),
                                                    y_pred=predict(model, test[features], target))
    return {"model": model, "predictions": predictions, "test": test, "n_train": len(train), "n_test": len(test)}


def benchmark(dataset, features, target, experiment, train_cells, test_cells, tracker, repeats: int) -> dict:
    """Cost of ONE fit and ONE predict call (on every row of test_cells), each from `repeats` repeated calls."""
    repeats = experiment["energy_repeats"] or repeats
    train, test = split_rows(dataset, target, train_cells, test_cells, require_labels=False)
    X_test = test[features]
    label = f"{target}:{experiment['name']}"
    train_cost = measure_repeated(tracker, f"train:{label}", lambda: fit_model(experiment, target, train, features), repeats)
    model = fit_model(experiment, target, train, features)
    infer_cost = measure_repeated(tracker, f"infer:{label}", lambda: predict(model, X_test, target), repeats)
    return {
        "energy_repeats": repeats, "bench_train_rows": len(train), "bench_test_rows": len(test),
        "model_size_kB": len(pickle.dumps(model)) / 1024,  # serialized size = size on disk
        **{f"train_{k}": v for k, v in train_cost.items()},
        **{f"infer_{k}": v for k, v in infer_cost.items()},
        "infer_kWh_per_sample": infer_cost["kWh"] / len(test),
        "infer_ms_per_sample": 1000 * infer_cost["wall_s"] / len(test),
    }


def explain_frame(fit: dict, features: list[str]) -> pd.DataFrame:
    """[cell_id, cycle, base, method, contrib_<feature>...]; prefix avoids clashing with the `cycle` feature."""
    contributions = fit["model"].explain(fit["test"][features])
    contributions = contributions.rename(columns={c: f"contrib_{c}" for c in features})
    return pd.concat([fit["test"][["cell_id", "cycle"]], contributions], axis=1)


# ---------------------------------------------------------------- experiments
def run_cv(dataset, columns, config, experiments, tracker, repeats, run_dir: Path, base_row: dict) -> list[dict]:
    splits = make_splits(labelled_cells(dataset), config.get("split", {"kind": "loco"}))
    rows = []
    for experiment in experiments:
        features = experiment_features(experiment, columns)
        for target in experiment["targets"]:
            fits = [(f, split) for split in splits
                    if (f := fit_and_predict(dataset, features, target, experiment, *split))]
            if not fits:
                continue
            predictions = pd.concat([f["predictions"] for f, _ in fits], ignore_index=True)
            explanations = pd.concat([explain_frame(f, features) for f, _ in fits], ignore_index=True)
            predictions.to_csv(run_dir / f"preds_{target}_{experiment['name']}.csv", index=False)
            explanations.to_csv(run_dir / f"explain_{target}_{experiment['name']}.csv", index=False)
            cell_scores = per_cell_scores(predictions)
            # energy benchmark on the first scored fold: same train/test sizes as a real CV fit
            cost = benchmark(dataset, features, target, experiment, *fits[0][1], tracker, repeats)
            rows.append({**base_row, "mode": "cv", "target": target, **experiment_fields(experiment), "k": np.nan,
                         **macro_average(cell_scores), "per_cell": cell_scores.round(5).to_json(orient="index"),
                         "n_fits": len(fits), "n_test_rows": len(predictions), **cost})
    return rows


def run_sweep_k(dataset, columns, config, experiments, tracker, repeats, run_dir: Path, base_row: dict) -> list[dict]:
    sweep = config.get("sweep_k", {})
    splits = make_splits(labelled_cells(dataset), config.get("split", {"kind": "loco"}))
    rows = []
    for experiment in experiments:
        features = experiment_features(experiment, columns)
        for target in experiment["targets"]:
            by_k: dict[int, list[tuple[pd.DataFrame, tuple]]] = {}
            for train_cells, test_cells in splits:  # test set fixed, training pool subsampled
                subsets = k_cell_subsets(train_cells, sweep.get("ks", [1, 2, 3]), sweep.get("repeats", 5), sweep.get("seed", 0))
                for k, subset_list in subsets.items():
                    for subset in subset_list:
                        fit = fit_and_predict(dataset, features, target, experiment, subset, test_cells)
                        if fit:
                            by_k.setdefault(k, []).append((per_cell_scores(fit["predictions"]), (subset, test_cells)))
            for k, results in sorted(by_k.items()):
                all_scores = pd.concat([scores for scores, _ in results])
                # macro: average repeats within each test cell first, then across test cells
                cell_means = all_scores.groupby(level="cell_id").mean()
                cost = benchmark(dataset, features, target, experiment, *results[0][1], tracker, repeats)
                rows.append({**base_row, "mode": "sweep_k", "target": target, **experiment_fields(experiment), "k": k,
                             **macro_average(cell_means), "mae_std": float(all_scores["mae"].std(ddof=0)),
                             "per_cell": cell_means.round(5).to_json(orient="index"), "n_fits": len(results), **cost})
    pd.DataFrame(rows).to_csv(run_dir / "sweep_k.csv", index=False)
    return rows


def parse_cells(value: str) -> list[str]:
    """Comma-separated ids, or a file: one id per line, or a CSV with a cell_id column."""
    path = Path(value)
    if not path.is_file():
        return [c.strip() for c in value.split(",") if c.strip()]
    if path.suffix.lower() == ".csv":
        return sorted(pd.read_csv(path)["cell_id"].astype(str).unique())
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_predict(dataset, columns, config, experiments, tracker, repeats, run_dir: Path, base_row: dict,
                test_cells: list[str], models_dir: Path) -> list[dict]:
    """Fit on every labelled cell outside test_cells, predict every cycle of test_cells, save the pipeline.
    Each target comes from the one experiment that declares it."""
    unknown = sorted(set(test_cells) - set(dataset.cell_id))
    if unknown:
        raise SystemExit(f"--test-cells not found in the data: {unknown}")
    train_cells = [c for c in labelled_cells(dataset) if c not in test_cells]
    submission = dataset.loc[dataset.cell_id.isin(test_cells), ["cell_id", "cycle"]].reset_index(drop=True)
    pipeline = {"run_id": base_row["run_id"], "git_hash": base_row["git_hash"], "train_cells": train_cells,
                "observable_window_s": base_row["observable_window_s"], "targets": {}}
    rows = []
    for target in ["SoH", "RUL"]:
        owners = [e for e in experiments if target in e["targets"]]
        if len(owners) > 1:
            raise SystemExit(f"{target} is predicted by several experiments: {[e['name'] for e in owners]}")
        if not owners:
            submission[f"{target}_pred"] = np.nan
            continue
        experiment = owners[0]
        features = experiment_features(experiment, columns)
        fit = fit_and_predict(dataset, features, target, experiment, train_cells, test_cells, require_labels=False)
        if fit is None:
            raise SystemExit(f"no labelled training rows for {target}")
        pipeline["targets"][target] = {"experiment": experiment, "features": features, "model": fit["model"]}
        submission = submission.merge(
            fit["predictions"][["cell_id", "cycle", "y_pred"]].rename(columns={"y_pred": f"{target}_pred"}),
            on=["cell_id", "cycle"], how="left")
        scored = fit["predictions"].dropna(subset=["y_true"])  # scores only if test labels exist
        scores = macro_average(per_cell_scores(scored)) if len(scored) else {}
        cost = benchmark(dataset, features, target, experiment, train_cells, test_cells, tracker, repeats)
        rows.append({**base_row, "mode": "predict", "target": target, **experiment_fields(experiment), "k": np.nan,
                     "train_cells": ",".join(train_cells), "test_cells": ",".join(test_cells),
                     **scores, "n_fits": 1, "n_test_rows": len(fit["predictions"]), **cost})

    run_id = base_row["run_id"]
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, models_dir / f"{run_id}.joblib")
    path = write_submission(submission, Path(config.get("results_dir", "results")) / f"predictions_{run_id}.csv")
    print(f"pipeline -> {models_dir / f'{run_id}.joblib'}\nsubmission -> {path} ({len(submission)} rows)")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", nargs="?", default="cv", choices=["cv", "sweep-k", "predict"])
    parser.add_argument("--config", required=True, type=Path, help="data config (.json or .yaml)")
    parser.add_argument("--experiment", required=True, nargs="+",
                        help="experiment YAML file(s), folder(s) or glob pattern(s)")
    parser.add_argument("--tracker", help="tracker kind, overrides config (codecarbon | none | module:Class)")
    parser.add_argument("--energy-repeats", type=int, help="fits/predicts per energy measurement (default 200)")
    parser.add_argument("--test-cells", help="predict: comma-separated cell ids, or a .txt/.csv file of ids")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="log even with uncommitted changes (row's git_hash gets a -dirty suffix)")
    args = parser.parse_args()
    if working_tree_dirty() and not args.allow_dirty:
        parser.exit(2, "refusing to run: working tree is dirty, so results could not be tied to a commit.\n"
                       "Commit your changes, or pass --allow-dirty for a scratch run.\n")
    if args.mode == "predict" and not args.test_cells:
        parser.error("predict needs --test-cells")

    config = read_config(args.config)
    experiments = load_experiments(args.experiment)
    if args.mode == "predict":
        for target in ("SoH", "RUL"):
            owners = [e["name"] for e in experiments if target in e["targets"]]
            if len(owners) > 1:
                parser.error(f"predict: {target} is declared by several experiments {owners}; pass one per target")
    feature_sets = list(dict.fromkeys(name for e in experiments for name in e["feature_sets"]))
    tracker_config = {**config.get("tracker", {}), **({"kind": args.tracker} if args.tracker else {})}
    repeats = args.energy_repeats or config.get("energy", {}).get("repeats", 200)

    results_dir = Path(config.get("results_dir", "results"))
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = results_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({"data": config, "experiments": experiments}, indent=2),
                                         encoding="utf-8")

    # Two tracker instances: codecarbon cannot nest tasks, and run_total must wrap the stage tasks.
    total_tracker, tracker = make_tracker(tracker_config), make_tracker(tracker_config)
    total_tracker.start()
    tracker.start()
    try:
        with total_tracker.measure("run_total") as total:
            with tracker.measure("prep") as prep:
                dataset, columns, prep_info = prepare_dataset(config, feature_sets)
            dataset.to_csv(run_dir / "dataset.csv", index=False)
            base_row = {
                "date": datetime.now().isoformat(timespec="seconds"), "run_id": run_id,
                "git_hash": git_hash(), "author": git_author(),
                "dataset": config["dataset"], "split": json.dumps(config.get("split", {"kind": "loco"})),
                "tracker": getattr(tracker, "name", tracker_config.get("kind")), **prep_info,
                "data_config": args.config.as_posix(),
            }
            if args.mode == "predict":
                rows = run_predict(dataset, columns, config, experiments, tracker, repeats, run_dir, base_row,
                                   parse_cells(args.test_cells), Path(config.get("models_dir", "models")))
            else:
                experiment = run_sweep_k if args.mode == "sweep-k" else run_cv
                rows = experiment(dataset, columns, config, experiments, tracker, repeats, run_dir, base_row)
    finally:
        tracker.stop()
        total_tracker.stop()

    stage_costs = {**{f"prep_{k}": v for k, v in prep.items()}, **{f"run_total_{k}": v for k, v in total.items()}}
    rows = [{**row, **stage_costs} for row in rows]
    append_log(rows, results_dir / "log.csv")

    table = pd.DataFrame(rows)
    shown = [c for c in ["mode", "target", "experiment", "k", "mae", "rmse", "bias", "train_kWh", "train_wall_s",
                         "infer_kWh_per_sample", "infer_ms_per_sample", "model_size_kB"] if c in table]
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.4g}".format):
        print(table[shown].to_string(index=False))
    print(f"\nstages: prep {prep['kWh']:.3g} kWh / {prep['gCO2']:.3g} gCO2 / {prep['wall_s']:.2f} s | "
          f"run total {total['kWh']:.3g} kWh / {total['gCO2']:.3g} gCO2 / {total['wall_s']:.1f} s "
          f"(train/infer per call: N={repeats} repeats / N)")
    print(f"run {run_id}: {len(rows)} rows appended to {results_dir / 'log.csv'}, artifacts in {run_dir}")


if __name__ == "__main__":
    main()
