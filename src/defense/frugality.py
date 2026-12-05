"""Frugality: predict time, peak RAM, training time, model size and an energy estimate, for the kit baseline, power_law and the hybrid.

    python -m src.defense.frugality [--out results/defence] [--repeats 5] [--tdp 45]

Prediction: the organizers' evaluate_future_soh.py runs --repeats rounds on data/valid/<split> with the weights of src.forecast.build (the
measure behind the "predict" seconds of src.forecast.server_check, taken from this interpreter); a round runs the three models one after
the other, so that they see the same state of the machine. The worker, the submission's own process, is sampled every 50 ms: its peak
working set (RAM) and its CPU seconds. predict_s is the scorer's inference_seconds and includes the harness (JSON transport, pandas
concatenation): mean_rate, which computes almost nothing, is the floor, and the net time of a model is the median over the rounds of its
time minus the floor of the same round. A laptop on battery is slower and less steady: the machine file says whether it was plugged in.
Training: src.forecast.build.train_split in a fresh process on the v1 training cells without the lockbox cells (90 cells): wall time,
CPU time and peak RAM (data loading included).
Size: weights.json of the final fit, and the single-file submission.py of src.forecast.package (the kit's own file for mean_rate).
Energy is an ASSUMPTION, not a measurement: the CPU package draws its TDP (--tdp, in W) while the process works. Upper bound = TDP x wall
time (the whole package busy). Lower bound = TDP x CPU time / logical CPUs (the process's share of the package). Writes frugality.csv
(one row per model), frugality_runs.csv (every run) and frugality_machine.json.
"""
import argparse
import contextlib
import json
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import psutil

from src.defense.records import submission_for
from src.forecast import build, package, protocol, score
from src.forecast.validation import split_cells

MODELS = ("mean_rate", "power_law", "hybrid")
SPLITS = ("v1", "v2")
FLOOR_MODEL = "mean_rate"
POLL_SECONDS = 0.05
MEGABYTE = 1024 ** 2


def peak_bytes(info) -> int:
    """Peak working set where the OS keeps it (Windows), the current resident set otherwise."""
    return int(getattr(info, "peak_wset", None) or info.rss)


def energy_upper_wh(tdp_w: float, wall_s: float) -> float:
    """The whole package at its TDP for the whole run."""
    return tdp_w * wall_s / 3600.0


def energy_share_wh(tdp_w: float, cpu_s: float, logical_cpus: int) -> float:
    """The process's share of the package power: TDP x CPU seconds / logical CPUs."""
    return tdp_w * cpu_s / logical_cpus / 3600.0


def cpu_name() -> str:
    if sys.platform == "win32":
        try:
            result = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"],
                                    capture_output=True, text=True, timeout=30)
            if result.returncode == 0 and result.stdout.strip():
                return " ".join(result.stdout.split())
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or platform.machine()


def monitored_official_run(evaluator: Path, valid_dir: Path, submission: Path, report: Path) -> dict:
    """One run of the organizers' scorer on a split, with the worker's RAM and CPU sampled while it runs (the command of src.forecast.score)."""
    score.require_final(valid_dir, False)
    command = [sys.executable, "-I", "-B", str(evaluator), "--data-dir", str(valid_dir), "--report", str(report), "--",
               sys.executable, "-I", "-B", str(evaluator), "--worker", str(submission)]
    worker_peak = scorer_peak = 0
    worker_cpu = 0.0
    with tempfile.TemporaryFile() as errors:
        with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=errors) as scorer:
            main = psutil.Process(scorer.pid)
            while scorer.poll() is None:
                try:
                    scorer_peak = max(scorer_peak, peak_bytes(main.memory_info()))
                    for child in main.children(recursive=True):
                        if "--worker" in child.cmdline():
                            worker_peak = max(worker_peak, peak_bytes(child.memory_info()))
                            times = child.cpu_times()
                            worker_cpu = max(worker_cpu, times.user + times.system)
                except psutil.Error:
                    pass  # the process ended between two calls
                time.sleep(POLL_SECONDS)
        if scorer.returncode:
            errors.seek(0)
            raise RuntimeError(f"official scorer failed on {submission}:\n{errors.read().decode('utf-8', 'replace')[-2000:]}")
    result = json.loads(report.read_text(encoding="utf-8"))
    return {"predict_s": float(result["inference_seconds"]), "forecasts": int(result["n_pairs"]), "mae": float(result["mae_macro_cell_pts"]),
            "worker_peak_ram_mb": worker_peak / MEGABYTE, "scorer_peak_ram_mb": scorer_peak / MEGABYTE, "worker_cpu_s": worker_cpu}


def measure_predict(split: str, submissions: Path, evaluator: Path, valid: Path, repeats: int) -> list[dict]:
    """`repeats` rounds; in a round every model runs once on the split, in the order of MODELS."""
    runs = []
    with contextlib.ExitStack() as stack:
        submission = {model: stack.enter_context(submission_for(submissions / model, split)) for model in MODELS}
        for repeat in range(repeats):
            for model in MODELS:
                with tempfile.TemporaryDirectory(prefix="defence_report_") as tmp:
                    run = monitored_official_run(evaluator, valid / split, submission[model], Path(tmp) / "report.json")
                runs.append({"model": model, "stage": f"predict_{split}", "repeat": repeat, **run})
                print(f"  round {repeat + 1} {split} {model:10s}: predict {run['predict_s']:.2f} s, worker peak {run['worker_peak_ram_mb']:.0f} MB, "
                      f"worker CPU {run['worker_cpu_s']:.1f} s", flush=True)
    return runs


def training_child(model: str, data: Path) -> dict:
    """Runs in a fresh process: the repository's own training procedure on the v1 training cells without the lockbox cells."""
    frame = pd.read_parquet(data)
    cells = protocol.cells_from_frame(frame)
    lockbox = build.lockbox_cell_ids()
    train = {name: cells[name] for name in split_cells(frame)["v1"]["train"] if name not in lockbox}
    cpu_before, started = time.process_time(), time.perf_counter()
    build.train_split("v1", train, [model], log=lambda *_: None)
    wall, cpu = time.perf_counter() - started, time.process_time() - cpu_before
    return {"train_cells": len(train), "wall_s": wall, "cpu_s": cpu, "peak_ram_mb": peak_bytes(psutil.Process().memory_info()) / MEGABYTE}


def measure_training(model: str, data: Path) -> dict:
    result = subprocess.run([sys.executable, "-B", "-m", "src.defense.frugality", "--train-child", model, "--data", str(data)],
                            capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(f"training of {model} failed:\n{result.stderr[-2000:]}")
    measured = json.loads(result.stdout.strip().splitlines()[-1])
    print(f"  {model:10s} training: {measured['wall_s']:.1f} s wall, {measured['cpu_s']:.1f} s CPU, peak {measured['peak_ram_mb']:.0f} MB", flush=True)
    return {"model": model, "stage": "train_v1", "repeat": 0, **measured}


def model_sizes(submissions: Path, model: str) -> dict:
    folder = submissions / model
    code = (folder / "submission.py").read_bytes() if model == FLOOR_MODEL else package.bundle(model).encode("utf-8")
    return {"weights_kb": (folder / "weights.json").stat().st_size / 1024, "code_kb": len(code) / 1024}


def summarize(runs: pd.DataFrame, sizes: dict[str, dict], tdp_w: float, logical_cpus: int) -> pd.DataFrame:
    """One row per model from the individual runs: medians of times, maxima of RAM, energy bounds."""
    floor = {stage: group.set_index("repeat")["predict_s"] for stage, group in runs[runs["model"] == FLOOR_MODEL].groupby("stage") if stage.startswith("predict")}
    rows = []
    for model in MODELS:
        row = {"model": model, **sizes[model]}
        train = runs[(runs["model"] == model) & (runs["stage"] == "train_v1")].iloc[0]
        row.update(train_cells=int(train["train_cells"]), train_wall_s=train["wall_s"], train_cpu_s=train["cpu_s"], train_peak_ram_mb=train["peak_ram_mb"],
                   train_wh_upper=energy_upper_wh(tdp_w, train["wall_s"]), train_wh_share=energy_share_wh(tdp_w, train["cpu_s"], logical_cpus))
        for split in SPLITS:
            stage = f"predict_{split}"
            part = runs[(runs["model"] == model) & (runs["stage"] == stage)]
            wall, cpu = part["predict_s"].median(), part["worker_cpu_s"].median()
            row.update({f"predict_{split}_s": wall, f"predict_{split}_min_s": part["predict_s"].min(), f"predict_{split}_max_s": part["predict_s"].max(),
                        f"predict_{split}_net_of_harness_s": float((part.set_index("repeat")["predict_s"] - floor[stage]).median()), f"predict_{split}_worker_cpu_s": cpu,
                        f"predict_{split}_peak_ram_mb": part["worker_peak_ram_mb"].max(), f"predict_{split}_forecasts": int(part["forecasts"].iloc[0]),
                        f"predict_{split}_wh_upper": energy_upper_wh(tdp_w, wall), f"predict_{split}_wh_share": energy_share_wh(tdp_w, cpu, logical_cpus)})
            row[f"predict_{split}_mwh_per_1000_forecasts_upper"] = 1e6 * row[f"predict_{split}_wh_upper"] / row[f"predict_{split}_forecasts"]
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/raw/daher/train.parquet"))
    parser.add_argument("--submissions", type=Path, default=Path("results/forecast/submissions"))
    parser.add_argument("--valid", type=Path, default=Path("data/valid"))
    parser.add_argument("--evaluator", type=Path, default=Path("data/raw/daher/kit/evaluate_future_soh.py"))
    parser.add_argument("--out", type=Path, default=Path("results/defence"))
    parser.add_argument("--repeats", type=int, default=5, help="rounds of official scorer runs per split (every round runs the three models)")
    parser.add_argument("--tdp", type=float, default=45.0, help="CPU package power assumed while the process works, in watts")
    parser.add_argument("--train-child", choices=MODELS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.train_child:
        print(json.dumps(training_child(args.train_child, args.data)))
        return
    args.out.mkdir(parents=True, exist_ok=True)
    battery = psutil.sensors_battery()
    machine = {"cpu": cpu_name(), "logical_cpus": psutil.cpu_count(logical=True), "physical_cores": psutil.cpu_count(logical=False),
               "ram_gb": round(psutil.virtual_memory().total / 1024 ** 3, 1), "os": platform.platform(), "python": platform.python_version(),
               "tdp_w_assumed": args.tdp, "plugged_in": None if battery is None else bool(battery.power_plugged),
               "battery_percent": None if battery is None else round(battery.percent)}
    print("machine:", machine, flush=True)
    runs = []
    for split in SPLITS:
        runs += measure_predict(split, args.submissions, args.evaluator, args.valid, args.repeats)
    for model in MODELS:
        runs.append(measure_training(model, args.data))
    table = pd.DataFrame(runs)
    table.to_csv(args.out / "frugality_runs.csv", index=False)
    summary = summarize(table, {model: model_sizes(args.submissions, model) for model in MODELS}, args.tdp, machine["logical_cpus"])
    summary.to_csv(args.out / "frugality.csv", index=False)
    (args.out / "frugality_machine.json").write_text(json.dumps(machine, indent=1), encoding="utf-8")
    print(summary.round(3).T.to_string(header=False))


if __name__ == "__main__":
    main()
