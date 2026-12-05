"""The two data figures of the defence report: accuracy by horizon, and the learning curve of power_law.

    python -m src.defense.plots [--results results/defence]

fig1_precision_horizon.png : per split (rows) the share of forecasts within +/-2 and +/-5 SoH points (all the forecasts pooled) and the MAE of
    the cells (mean over cells of the cell's MAE, as the official score; log scale), for each model, by horizon bucket (EFC between the origin
    and the target), from accuracy_long.csv.
fig2_learning_curve.png : official macro MAE of power_law against the share of training cells, v1 and v2, mean and spread over the seeds, from
    learning_curve_runs.csv and learning_curve.csv.
The demo figure comes from src.defense.demo.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, ScalarFormatter  # noqa: E402

from src.defense.accuracy import BUCKET_LABELS, MODELS  # noqa: E402

COLORS = {"mean_rate": "#8c8c8c", "power_law": "#1f77b4", "hybrid": "#d62728"}
LABELS = {"mean_rate": "mean_rate (kit)", "power_law": "power_law", "hybrid": "hybride"}
SPLIT_TITLES = {"v1": "v1 : nouvelles cellules, domaines connus", "v2": "v2 : domaines absents de l'entraînement"}
COLUMNS = (("within2_pct", "% des prévisions à ±2 points", (0, 105)), ("within5_pct", "% des prévisions à ±5 points", (0, 105)),
           ("mae_macro_cell", "MAE par cellule (points de SoH, échelle log)", None))


def fr(value: float, digits: int = 1) -> str:
    """A number with a decimal comma, as in the report."""
    return f"{value:.{digits}f}".replace(".", ",")


def precision_figure(accuracy: pd.DataFrame, out: Path) -> Path:
    data = accuracy[(accuracy["domain"] == "ALL") & accuracy["horizon_bucket"].isin(BUCKET_LABELS)]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.4))
    x = np.arange(len(BUCKET_LABELS))
    width = 0.26
    for row, split in enumerate(("v1", "v2")):
        for column, (metric, label, limits) in enumerate(COLUMNS):
            ax = axes[row, column]
            for i, model in enumerate(MODELS):
                part = data[(data["model"] == model) & (data["split"] == split)].set_index("horizon_bucket").reindex(BUCKET_LABELS)
                bars = ax.bar(x + (i - 1) * width, part[metric].to_numpy(float), width, color=COLORS[model], label=LABELS[model])
                digits = 1 if metric.startswith("mae") else 0
                ax.bar_label(bars, labels=[fr(v, digits) for v in part[metric]], padding=1.5, fontsize=7)
            ax.set_xticks(x, BUCKET_LABELS)
            ax.set_xlabel("horizon (EFC entre l'origine et la cible)", fontsize=9)
            ax.set_ylabel(label, fontsize=9)
            ax.grid(axis="y", alpha=0.3)
            if limits:
                ax.set_ylim(*limits)
            else:
                ax.set_yscale("log")
                ax.set_ylim(1, 80)
                ax.yaxis.set_major_formatter(ScalarFormatter())
                ax.set_yticks([1, 2, 5, 10, 20, 50])
                ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: fr(value, 0)))
            if column == 0:
                ax.set_title(SPLIT_TITLES[split], loc="left", fontsize=10, fontweight="bold")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.suptitle("Précision des prévisions de SoH selon l'horizon (scoreur officiel)\ntaux : part de toutes les prévisions regroupées · MAE : moyenne des cellules, comme le score officiel", fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    path = out / "fig1_precision_horizon.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def learning_curve_figure(runs: pd.DataFrame, curve: pd.DataFrame, out: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, split in zip(axes, ("v1", "v2")):
        part = curve[curve["split"] == split].sort_values("fraction")
        points = runs[runs["split"] == split]
        ax.scatter(100 * points["fraction"], points["mae_official"], color="0.65", s=18, zorder=2, label="un tirage de cellules")
        ax.errorbar(100 * part["fraction"], part["mae_mean"], yerr=part["mae_std"].fillna(0), color=COLORS["power_law"], marker="o", lw=2, capsize=4,
                    zorder=3, label="moyenne ± écart-type (3 graines)")
        for _, row in part.iterrows():
            ax.annotate(f"{fr(row['mae_mean'], 2)} ({row['n_cells']:.0f} cellules)", (100 * row["fraction"], row["mae_mean"]), textcoords="offset points",
                        xytext=(9, 9), ha="left", fontsize=8, bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.85}, zorder=5)
        if "reference_mae_submission" in part and part["reference_mae_submission"].notna().any():
            reference = float(part["reference_mae_submission"].iloc[0])
            ax.axhline(reference, color=COLORS["hybrid"], ls="--", lw=1.2, label=f"soumission (poids officiels) : {fr(reference, 2)}")
        ax.set_xticks([25, 50, 75, 100], ["25 %", "50 %", "75 %", "100 %"])
        ax.set_xlim(18, 115)
        ax.set_xlabel("part des cellules d'entraînement utilisées (sans le lockbox)", fontsize=9)
        ax.set_ylabel("MAE macro cellule, scoreur officiel (points)", fontsize=9)
        ax.set_title(SPLIT_TITLES[split], fontsize=10)
        ax.margins(y=0.25)
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("power_law : l'erreur selon la quantité de données d'entraînement", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = out / "fig2_learning_curve.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results/defence"))
    args = parser.parse_args()
    paths = [precision_figure(pd.read_csv(args.results / "accuracy_long.csv"), args.results)]
    if (args.results / "learning_curve.csv").exists():
        paths.append(learning_curve_figure(pd.read_csv(args.results / "learning_curve_runs.csv"), pd.read_csv(args.results / "learning_curve.csv"), args.results))
    print("figures:", ", ".join(str(path) for path in paths))


if __name__ == "__main__":
    main()
