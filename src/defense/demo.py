"""Demo: forecasts of power_law and of the hybrid against the true SoH, for three cells, one per domain.

    python -m src.defense.demo [--results results/defence]

The cells are not picked by hand: for each domain, the validation cell whose power_law MAE is the median of the domain's cells (per_cell.csv of
src.defense.accuracy). b346 is shown on v1 (a known domain), d18b and e304 on v2 (domains absent from the training cells, models fitted on b346
only). The origin is at 30 % of the rows of the cell, on the scorer's grid (a multiple of 8). From there each model forecasts the SoH at every
4th later row, seeing only the rows up to the origin, with the weights of its split. Black dots are the check-ups known at the origin. Writes
fig3_demo_forecasts.png and demo_cells.csv.
"""
import argparse
import copy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.defense.plots import COLORS, LABELS, fr  # noqa: E402
from src.defense.records import load_submission, submission_for  # noqa: E402
from src.forecast import protocol  # noqa: E402
from src.forecast.schema import FEATURES, TARGET  # noqa: E402

DOMAIN_SPLIT = {"b346": "v1", "d18b": "v2", "e304": "v2"}
MODELS = ("power_law", "hybrid")
ORIGIN_SHARE = 0.30
ORIGIN_STRIDE = 8
PLOT_STRIDE = 4


def median_cell(per_cell: pd.DataFrame, domain: str, split: str, model: str = "power_law") -> str:
    """The cell of the domain with the median MAE of `model` on the split (the upper one when the count is even)."""
    part = per_cell[(per_cell["model"] == model) & (per_cell["split"] == split) & (per_cell["domain"] == domain)].sort_values(["mae", "cell_id"])
    if part.empty:
        raise ValueError(f"no {model} cell of domain {domain} on {split}")
    return str(part["cell_id"].iloc[len(part) // 2])


def origin_row(n_rows: int) -> int:
    """30 % of the rows, rounded down to the scorer's origin grid."""
    return int(ORIGIN_SHARE * n_rows) // ORIGIN_STRIDE * ORIGIN_STRIDE


def forecast_from_origin(frame: pd.DataFrame, origin: int, module, model) -> tuple[np.ndarray, np.ndarray, str]:
    """(target EFC, forecast, route) from the history up to the origin: every PLOT_STRIDE-th later row whose EFC exceeds the origin's."""
    efc = frame["EFC"].to_numpy(float)
    targets = np.arange(origin + PLOT_STRIDE, len(frame), PLOT_STRIDE)
    targets = targets[efc[targets] > efc[origin]]
    state = copy.deepcopy(model)
    predicted = np.asarray(module.predict(state, frame[FEATURES].iloc[: origin + 1], efc[targets]), float)
    route = getattr(state, "out_of_domain", None)
    return targets, predicted, "" if route is None else ("power_law" if route else "residual_ml")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results/defence"))
    parser.add_argument("--submissions", type=Path, default=Path("results/forecast/submissions"))
    parser.add_argument("--valid", type=Path, default=Path("data/valid"))
    args = parser.parse_args()
    per_cell = pd.read_csv(args.results / "per_cell.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    rows = []
    for ax, (domain, split) in zip(axes, DOMAIN_SPLIT.items()):
        name = median_cell(per_cell, domain, split)
        frame = protocol.cells_from_frame(pd.read_parquet(args.valid / split / "test.parquet"), {name})[name]
        origin = origin_row(len(frame))
        efc, truth = frame["EFC"].to_numpy(float), frame[TARGET].to_numpy(float)
        ax.plot(efc, truth, color="0.6", lw=1.6, label="SoH réel")
        known = frame.iloc[: origin + 1].drop_duplicates(["EFC_last_cu", "soh_last_cu"])
        ax.scatter(known["EFC_last_cu"], known["soh_last_cu"], color="black", s=14, zorder=4, label="contrôles connus à l'origine")
        ax.axvline(efc[origin], color="black", ls=":", lw=1)
        row = {"domain": domain, "split": split, "cell_id": name, "rows": len(frame), "origin_row": origin, "origin_efc": float(efc[origin])}
        for model_name in MODELS:
            with submission_for(args.submissions / model_name, split) as submission:
                module, model = load_submission(submission)
                targets, predicted, route = forecast_from_origin(frame, origin, module, model)
            error = np.abs(predicted - truth[targets])
            ax.plot(efc[targets], predicted, color=COLORS[model_name], lw=1.8, label=f"{LABELS[model_name]} (MAE {fr(error.mean(), 1)})")
            row.update({f"{model_name}_mae": float(error.mean()), f"{model_name}_within5_pct": 100 * float((error <= 5).mean())})
            if route:
                row["hybrid_route"] = route
        known_domain = "domaine connu" if split == "v1" else "domaine absent de l'entraînement"
        ax.set_title(f"{domain} · cellule {name.removeprefix('cell_')[:6]} ({split}, {known_domain})\n"
                     f"origine à EFC {efc[origin]:.0f} ; hybride aiguillé vers {row['hybrid_route']}", fontsize=9)
        ax.set_xlabel("EFC")
        ax.set_ylabel("SoH (%)")
        ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=8, loc="lower left")
        rows.append(row)
    fig.suptitle("Prévisions du SoH à partir de 30 % de la vie de la cellule (une cellule médiane par domaine)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = args.results / "fig3_demo_forecasts.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(args.results / "demo_cells.csv", index=False)
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print(f"figure: {path}")


if __name__ == "__main__":
    main()
