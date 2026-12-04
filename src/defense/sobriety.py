"""Sobriety: training and prediction cost of power_law and hybrid (wall time, CPU time, energy), on the v1 split.

    python -m src.defense.sobriety --submissions results/forecast/submissions --out results/defense

Training = the repository's own procedure (src.forecast.build.train_split) on the 105 v1 training cells: power_law alone, then the
hybrid (power_law + residual_ml trees + OOD detector). Prediction = the organizers' loop on the 26 v1 held-out cells with the
weights_v1.json of the build folders. Each stage runs --repeats times and the cost of ONE run is reported.

Energy, two estimates of the same thing:
- codecarbon (src.energy, offline, France mix, tracking_mode="process"): on Windows without RAPL, CPU power is TDP x utilisation.
- TDP x CPU time: cpu_s / logical CPUs x TDP (45 W for the i5-12450H, --tdp), i.e. the process's share of the package power.
Both are approximations of the CPU only (no GPU is used); they are given as an order of magnitude, not as a measurement.
"""
import argparse
import os
import platform
import time
from pathlib import Path

import pandas as pd
import psutil

from src.defense.pairs import load_cells, load_submission, replay_pairs
from src.energy import make_tracker
from src.forecast import build, protocol
from src.forecast.validation import split_cells


def measure(tracker, stage: str, fn, repeats: int, tdp: float) -> dict:
    process = psutil.Process()
    before = process.cpu_times()
    with tracker.measure(stage) as cost:
        for _ in range(repeats):
            fn()
    after = process.cpu_times()
    cpu_s = (after.user - before.user + after.system - before.system) / repeats
    wall_s = cost["wall_s"] / repeats
    logical = psutil.cpu_count(logical=True)
    return {"stage": stage, "wall_s": wall_s, "cpu_s": cpu_s, "cpu_util_pct_of_one_core": 100 * cpu_s / wall_s,
            "codecarbon_Wh": 1000 * cost["kWh"] / repeats, "codecarbon_gCO2": cost["gCO2"] / repeats,
            "tdp_estimate_Wh": cpu_s / logical * tdp / 3600}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/raw/daher/train.parquet"))
    parser.add_argument("--submissions", type=Path, default=Path("results/forecast/submissions"))
    parser.add_argument("--valid", type=Path, default=Path("data/valid"))
    parser.add_argument("--out", type=Path, default=Path("results/defense"))
    parser.add_argument("--repeats-train", type=int, default=1)
    parser.add_argument("--repeats-predict", type=int, default=3)
    parser.add_argument("--tdp", type=float, default=45.0, help="CPU package power in watts (i5-12450H base power: 45 W)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    train = pd.read_parquet(args.data)
    cells = protocol.cells_from_frame(train)
    v1 = split_cells(train)["v1"]
    train_cells = {c: cells[c] for c in v1["train"]}
    valid_cells = load_cells(args.valid / "v1" / "test.parquet")
    tracker = make_tracker({"kind": "codecarbon"})
    tracker.start()
    rows = []
    try:
        for candidate in ("power_law", "hybrid"):
            row = measure(tracker, f"{candidate}/train", lambda: build.train_split("v1", train_cells, [candidate], log=lambda *_: None),
                          args.repeats_train, args.tdp)
            rows.append({"candidate": candidate, **row})
            print(rows[-1], flush=True)
            folder = args.submissions / candidate
            module, model = load_submission(folder, folder / "weights_v1.json")
            row = measure(tracker, f"{candidate}/predict", lambda: replay_pairs(module, model, valid_cells), args.repeats_predict, args.tdp)
            rows.append({"candidate": candidate, **row})
            print(rows[-1], flush=True)
    finally:
        tracker.stop()
    table = pd.DataFrame(rows)
    table["machine"] = f"{platform.processor() or platform.machine()}, {psutil.cpu_count(logical=True)} logical CPUs, {os.name}"
    table.to_csv(args.out / "sobriety.csv", index=False)
    print(table.drop(columns=["machine"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
