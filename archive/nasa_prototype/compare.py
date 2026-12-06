"""Bake-off table: merge everyone's results/log.csv, one table per (dataset, target), sorted by MAE.

    python -m src.compare                                   # results/log.csv
    python -m src.compare results/log.csv logs/*.csv        # several teammates' logs (files or globs)
    python -m src.compare --all --include-dirty --mode sweep_k

By default: CV rows only, committed runs only (git hash without -dirty), latest run per
(experiment, author). Saves results/compare_<dataset>_<target>.csv and results/compare.png
(error vs training energy); other modes save compare_<mode>_*.csv and compare_<mode>.png.
"""
import argparse
import glob
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # file output only, no window
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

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


def _label_offsets(ax, xs: np.ndarray, ys: np.ndarray, step_px: float = 10.0) -> list[float]:
    """Vertical label offsets (points) so that labels of nearby points do not overlap."""
    ax.autoscale_view()
    pixels = ax.transData.transform(np.c_[xs, ys])
    placed: list[tuple[float, float]] = []
    offsets = [0.0] * len(xs)
    for i in np.lexsort((pixels[:, 1], pixels[:, 0])):
        x, y = pixels[i]
        dy = 3.0
        while any(abs(x - px) < 70 and abs(y + dy - py) < step_px for px, py in placed):
            dy += step_px
        placed.append((x, y + dy))
        offsets[i] = dy
    return offsets


def plot(tables: dict[tuple[str, str], pd.DataFrame], path: Path, title: str) -> None:
    authors = sorted({a for table in tables.values() for a in table["author"]})
    colors = {author: f"C{i % 10}" for i, author in enumerate(authors)}
    fig, axes = plt.subplots(1, len(tables), figsize=(6 * len(tables), 4.8), squeeze=False)
    for ax, ((dataset, target), table) in zip(axes[0], tables.items()):
        table = table.dropna(subset=["train_kWh", "mae"])
        ax.scatter(table["train_kWh"], table["mae"], s=40, c=[colors[a] for a in table["author"]])
        energy = table["train_kWh"][table["train_kWh"] > 0]
        log_x = len(energy) > 1 and energy.max() / energy.min() > 10  # log only when it spans a decade
        if log_x:
            ax.set_xscale("log")
        labels = table["experiment"] + (" k=" + table["k"].astype(int).astype(str) if "k" in table else "")
        offsets = _label_offsets(ax, table["train_kWh"].to_numpy(float), table["mae"].to_numpy(float))
        for label, x, y, dy in zip(labels, table["train_kWh"], table["mae"], offsets):
            leader = dict(arrowstyle="-", lw=0.5, color="0.6") if dy > 3 else None  # displaced label: link it
            ax.annotate(label, (x, y), fontsize=7, xytext=(5, dy), textcoords="offset points", arrowprops=leader)
        ax.set_title(f"{dataset} | {target}", fontsize=10)
        ax.set_xlabel(f"training energy per fit (kWh{', log' if log_x else ''})")
        ax.set_ylabel("MAE (macro over held-out cells)")
        ax.spines[["top", "right"]].set_visible(False)
    handles = [Line2D([], [], marker="o", linestyle="", color=colors[a], label=a) for a in authors]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(authors), 6), fontsize=8, frameon=False,
               title="author", title_fontsize=8)  # outside the panels: never mistaken for a data point
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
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

    # cv keeps the documented names; other modes get their own files, so they never overwrite the cv ones
    prefix = "compare" if args.mode == "cv" else f"compare_{args.mode}"
    sort_note = "per experiment and k" if args.mode == "sweep_k" else "sorted by MAE"
    for (dataset, target), table in tables.items():
        print(f"\n== {dataset} | {target} | {args.mode} | {len(table)} rows, {sort_note} ==")
        with pd.option_context("display.width", 220, "display.max_columns", 20, "display.float_format", "{:.4g}".format):
            print(table.rename(columns=COLUMNS).to_string(index=False))
        table.rename(columns=COLUMNS).to_csv(args.out / f"{prefix}_{dataset}_{target}.csv", index=False)
    title = "Error vs energy per k training cells" if args.mode == "sweep_k" else "Error vs energy: lower-left is better"
    plot(tables, args.out / f"{prefix}.png", title)
    print(f"\nsaved {len(tables)} table(s) as {args.out / prefix}_<dataset>_<target>.csv and {args.out / prefix}.png")


if __name__ == "__main__":
    main()
