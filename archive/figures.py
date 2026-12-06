"""The three report figures, from the CSVs of bands.py, data_curve.py and sobriety.py.

    python -m src.defense.figures --results results/defense --out reports
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = {"power_law": "#1f77b4", "hybrid": "#d62728"}
LABELS = {"power_law": "power_law", "hybrid": "hybride"}


def fig_bands(results: Path, out: Path) -> None:
    bands = pd.read_csv(results / "bands.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, split, title in zip(axes, ("v1", "v2"), ("v1 : nouvelles cellules, domaines connus", "v2 : domaines absents de l'entraînement")):
        sub = bands[bands.split == split].set_index("candidate")
        x = np.arange(2)
        for i, candidate in enumerate(("power_law", "hybrid")):
            values = [sub.loc[candidate, "pairs_within_2"], sub.loc[candidate, "pairs_within_5"]]
            bars = ax.bar(x + (i - 0.5) * 0.38, values, 0.36, color=COLORS[candidate],
                          label=f"{LABELS[candidate]} (MAE {sub.loc[candidate, 'official_mae']:.2f})")
            ax.bar_label(bars, fmt="%.0f %%", padding=2, fontsize=9)
        ax.set_xticks(x, ["à ±2 points", "à ±5 points"])
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(frameon=False, fontsize=9, loc="upper left")
    axes[0].set_ylabel("% des prévisions (paires origine-cible)")
    fig.suptitle("Part des prévisions de SoH à moins de 2 et 5 points de la référence (scoreur officiel)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "fig1_bandes_precision.png", dpi=150)
    plt.close(fig)


def fig_curve(results: Path, out: Path) -> None:
    curve = pd.read_csv(results / "curve" / "curve.csv")
    tasks = pd.read_csv(results / "curve" / "curve_tasks.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    position = {size: i for i, size in enumerate(curve["size"].astype(str))}
    for size, group in tasks.groupby(tasks["size"].astype(str)):
        ax.scatter(np.full(len(group), position[size]), group["mae"], color="0.7", s=12, zorder=2)
    x = np.arange(len(curve))
    ax.errorbar(x, curve["mae_mean"], yerr=curve["mae_std"], color=COLORS["power_law"], marker="o", capsize=4, lw=2,
                zorder=3, label="moyenne ± écart-type (15 plis)")
    for i, row in curve.iterrows():
        ax.annotate(f"{row['mae_mean']:.2f}", (i, row["mae_mean"]), textcoords="offset points", xytext=(8, 4), fontsize=9)
    labels = [f"{s}" if s != "all" else f"toutes\n(~{n:.0f})" for s, n in zip(curve["size"].astype(str), curve["n_train"])]
    ax.set_xticks(x, labels)
    ax.set_xlabel("nombre de cellules d'entraînement")
    ax.set_ylabel("MAE macro cellule (points de SoH)")
    ax.set_title("power_law : erreur selon la quantité de données\n(validation croisée 5 plis × 3 graines, cellules entières)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig2_courbe_donnees.png", dpi=150)
    plt.close(fig)


def fig_sobriety(results: Path, out: Path) -> None:
    cost = pd.read_csv(results / "sobriety.csv")
    bands = pd.read_csv(results / "bands.csv").set_index(["candidate", "split"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    stages = ("train", "predict")
    x = np.arange(len(stages))
    for i, candidate in enumerate(("power_law", "hybrid")):
        sub = cost[cost.candidate == candidate].set_index("stage")
        values = [sub.loc[f"{candidate}/{s}", "wall_s"] for s in stages]
        bars = axes[0].bar(x + (i - 0.5) * 0.38, values, 0.36, color=COLORS[candidate], label=LABELS[candidate])
        axes[0].bar_label(bars, fmt="%.1f s", padding=2, fontsize=9)
        energy = sub["tdp_estimate_Wh"].sum()
        axes[1].scatter(energy, bands.loc[(candidate, "v1"), "official_mae"], color=COLORS[candidate], marker="o", s=70,
                        label=f"{LABELS[candidate]} v1")
        axes[1].scatter(energy, bands.loc[(candidate, "v2"), "official_mae"], color=COLORS[candidate], marker="s", s=70,
                        facecolor="white", label=f"{LABELS[candidate]} v2")
    axes[0].set_xticks(x, ["entraînement\n(105 cellules)", "prédiction\n(26 cellules v1)"])
    axes[0].set_ylabel("temps (s)")
    axes[0].set_title("Temps de calcul, même machine (CPU)", fontsize=10)
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.3)
    axes[1].set_xlim(0, None)
    axes[1].set_xlabel("énergie entraînement + prédiction (Wh, TDP × temps CPU)")
    axes[1].set_ylabel("MAE macro cellule (points)")
    axes[1].set_title("Précision contre coût (en bas à gauche = meilleur)", fontsize=10)
    axes[1].grid(alpha=0.3)
    axes[1].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig3_sobriete.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/defense"))
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fig_bands(args.results, args.out)
    fig_curve(args.results, args.out)
    fig_sobriety(args.results, args.out)
    print(f"figures in {args.out}")


if __name__ == "__main__":
    main()
