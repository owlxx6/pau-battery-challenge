"""Bake-off table: merge everyone's results/log.csv, one table per (dataset, target), sorted by MAE.

    python -m src.compare                                   # results/log.csv
    python -m src.compare results/log.csv logs/*.csv        # several teammates' logs (files or globs)
    python -m src.compare --all --include-dirty --mode sweep_k

By default: CV rows only, committed runs only (git hash without -dirty), latest run per
(experiment, author). Saves results/compare_<dataset>_<target>.csv and results/compare.png
(error vs training energy).
"""
import argparse
import glob
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # file output only, no window
import matplotlib.pyplot as plt  # noqa: E402

COLUMNS = {  # log column -> table header
    "experiment": "experiment", "author": "author", "git_hash": "git", "mae": "MAE", "rmse": "RMSE", "bias": "bias",
    "train_kWh": "train_kWh/fit", "infer_kWh_per_sample": "infer_kWh/sample", "model_size_kB": "size_kB",
    "train_wall_s": "train_s/fit", "date": "date",
}


def read_logs(specs: list[str]) -> pd.DataFrame:
    files = [Path(f) for spec in specs for f in (sorted(glob.glob(spec)) if any(c in spec for c in "*?[") else [spec])]
    missing = [str(f) for f in files if not f.exists()]
    if missing or not files:
        raise SystemExit(f"log file(s) not found: {missing or specs}")
    log = pd.concat([pd.read_csv(f).assign(log_file=f.as_posix()) for f in files], ignore_index=True)
    # rows written before the bake-off fields existed
    if "experiment" not in log:
        log["experiment"] = np.nan
    log["experiment"] = log["experiment"].fillna(log["model"])
    log["author"] = log["author"].fillna("unknown") if "author" in log else "unknown"
    for column in COLUMNS:
        if column not in log:
            log[column] = np.nan
    # the same log passed twice, or copied between teammates
    return log.drop_duplicates(subset=["run_id", "author", "experiment", "target", "mode", "k"])


def select(log: pd.DataFrame, mode: str, include_dirty: bool, keep_all: bool) -> pd.DataFrame:
    rows = log[log["mode"] == mode]
    if not include_dirty:  # committed runs only: a plain hash, not "<hash>-dirty" nor "nocommit"
        rows = rows[rows["git_hash"].astype(str).str.fullmatch(r"[0-9a-f]{7,40}")]
    if not keep_all:
        rows = rows.sort_values("date").drop_duplicates(["dataset", "target", "experiment", "author", "k"], keep="last")
    return rows


def plot(tables: dict[tuple[str, str], pd.DataFrame], path: Path) -> None:
    fig, axes = plt.subplots(1, len(tables), figsize=(6 * len(tables), 4.5), squeeze=False)
    for ax, ((dataset, target), table) in zip(axes[0], tables.items()):
        for author, group in table.groupby("author"):
            ax.scatter(group["train_kWh"], group["mae"], s=40, label=author)
            for _, row in group.iterrows():
                ax.annotate(row["experiment"], (row["train_kWh"], row["mae"]), fontsize=7,
                            xytext=(4, 3), textcoords="offset points")
        if (table["train_kWh"] > 0).any():
            ax.set_xscale("log")
        ax.set_title(f"{dataset} | {target}", fontsize=10)
        ax.set_xlabel("training energy per fit (kWh, log)")
        ax.set_ylabel("MAE (macro over held-out cells)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7, frameon=False, title="author", title_fontsize=7)
    fig.suptitle("Error vs energy: lower-left is better", fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="*", default=["results/log.csv"], help="log.csv files or glob patterns")
    parser.add_argument("--mode", default="cv", choices=["cv", "sweep_k", "predict"])
    parser.add_argument("--include-dirty", action="store_true", help="also rank runs made with uncommitted changes")
    parser.add_argument("--all", action="store_true", help="every run, not only the latest per experiment and author")
    parser.add_argument("--out", type=Path, default=Path("results"), help="folder for the tables and compare.png")
    args = parser.parse_args()

    rows = select(read_logs(args.logs), args.mode, args.include_dirty, args.all)
    if rows.empty:
        raise SystemExit("no matching rows (committed runs only by default: use --include-dirty for scratch runs)")

    tables = {}
    for (dataset, target), group in rows.groupby(["dataset", "target"], sort=True):
        if args.mode == "sweep_k":  # data-efficiency curves: read each experiment across k
            columns, order = list(COLUMNS) + ["k"], ["experiment", "author", "k"]
        else:
            columns, order = list(COLUMNS), ["mae", "train_kWh"]
        tables[(dataset, target)] = group.sort_values(order)[columns].reset_index(drop=True)

    for (dataset, target), table in tables.items():
        print(f"\n== {dataset} | {target} | {args.mode} | {len(table)} rows, sorted by MAE ==")
        with pd.option_context("display.width", 220, "display.max_columns", 20, "display.float_format", "{:.4g}".format):
            print(table.rename(columns=COLUMNS).to_string(index=False))
        table.rename(columns=COLUMNS).to_csv(args.out / f"compare_{dataset}_{target}.csv", index=False)
    plot(tables, args.out / "compare.png")
    print(f"\nsaved {len(tables)} table(s) and {args.out / 'compare.png'}")


if __name__ == "__main__":
    main()
