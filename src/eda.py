"""Exploratory data analysis on the common format: labelled figures, written findings, feature selection.

    python -m src.eda --config configs/<data>.yaml --out results/eda/<dataset>/

Uses only the adapter's two tables (measurements, targets) and the registered per-cycle feature sets,
so it runs unchanged on any dataset that has an adapter. Writes into --out: report.md, figures/*.png
(150 dpi), tables/*.csv, feature_decisions.{csv,md}, eda_selected.yaml (experiment with the KEEP
features) and cv/ (nested-selection cross-validation). Nothing is written outside --out.
"""
import argparse
import json
import textwrap
import time
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import squareform

matplotlib.use("Agg")  # files only
import matplotlib.pyplot as plt  # noqa: E402

from src.energy import make_tracker  # noqa: E402
from src.features import DEFAULT_OBSERVABLE_WINDOW_S, FEATURE_SETS, build_features  # noqa: E402
from src.load import drop_post_eol_rul, load  # noqa: E402
from src.plugins import load_plugins  # noqa: E402
from src.metrics import macro_average, per_cell_scores  # noqa: E402
from src.run import benchmark, fit_and_predict, fit_model, git_hash, labelled_cells, read_config  # noqa: E402
from src.splits import make_splits  # noqa: E402

DPI = 150
OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#000000", "#F0E442"]
LINESTYLES = ["-", "--", ":", "-."]
REDUNDANT_RHO = 0.9    # |Spearman| at or above which two features carry the same information
STRONG_PARTIAL = 0.2   # |partial rho given age| for KEEP
WEAK_PARTIAL = 0.1     # below this: no signal beyond age
STABLE_SIGNS = 0.75    # share of cells with the pooled sign for KEEP (on every target)
STABLE_CV = 1.0        # max std/|mean| of per-cell slopes for KEEP (consistent effect size)
MIN_ROWS = 10          # fewer rows: correlation not computed
ENERGY_NOISE = 0.25    # run-to-run spread of the energy estimate: smaller differences are reported as comparable
ENERGY_BUDGET_S = 2.0  # wall time of work per energy measurement in the cv comparison
SIGNALS = ["voltage_V", "current_A", "temperature_C"]


# ---------------------------------------------------------------- report and figure helpers
class Report:
    """report.md builder: every figure is saved with a sentence that explains it."""

    def __init__(self, out: Path):
        self.out, self.lines, self.n_figures = out, [], 0
        (out / "figures").mkdir(parents=True, exist_ok=True)
        (out / "tables").mkdir(parents=True, exist_ok=True)

    def section(self, title: str) -> None:
        self.lines += ["", f"## {title}", ""]

    def text(self, sentence: str) -> None:
        self.lines += [sentence, ""]

    def figure(self, fig, name: str, sentence: str) -> None:
        self.n_figures += 1
        path = self.out / "figures" / f"{self.n_figures:02d}_{name}.png"
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
        plt.close(fig)
        self.lines += [f"![{name}](figures/{path.name})", "", f"*Figure {self.n_figures}.* {sentence}", ""]

    def table(self, df: pd.DataFrame, name: str, digits: int = 3) -> None:
        df.to_csv(self.out / "tables" / f"{name}.csv", index=False)
        self.lines += [markdown_table(df, digits), ""]

    def write(self, header: list[str]) -> Path:
        path = self.out / "report.md"
        path.write_text("\n".join(header + self.lines) + "\n", encoding="utf-8")
        return path


def markdown_table(df: pd.DataFrame, digits: int = 3) -> str:
    def cell(value) -> str:
        if isinstance(value, (float, np.floating)):
            return "" if np.isnan(value) else f"{value:.{digits}g}"
        return str(value).replace("|", "\\|")
    rows = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    rows += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(rows)


def cell_palette(cells: list[str]) -> dict[str, str]:
    """Same color for a cell in every figure; Okabe-Ito (colorblind-safe), viridis beyond 8 cells."""
    if len(cells) <= len(OKABE_ITO):
        return dict(zip(cells, OKABE_ITO))
    return {c: matplotlib.colors.to_hex(plt.cm.viridis(i / max(len(cells) - 1, 1))) for i, c in enumerate(cells)}


def titled(ax_or_fig, title: str, width: int = 95) -> None:
    text = textwrap.fill(title, width)
    if hasattr(ax_or_fig, "suptitle"):
        ax_or_fig.suptitle(text, fontsize=11)
    else:
        ax_or_fig.set_title(text, fontsize=11)


def cell_legend(ax, n_cells: int, **kwargs) -> None:
    if n_cells > 12:  # many cells: legend outside the axes so it never covers the data
        kwargs.update(loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.legend(fontsize=7, frameon=False, ncol=max(1, int(np.ceil(n_cells / 20))), **kwargs)


def tidy(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)


def span(low: float, high: float, fmt: str = ".2g", unit: str = "") -> str:
    """'2.0 A' when both ends agree at the shown precision, else '1.9–2.1 A'."""
    a, b = format(low, fmt), format(high, fmt)
    return f"{a}{unit}" if a == b else f"{a}–{b}{unit}"


def fmt_cells(names: list[str], limit: int = 6) -> str:
    names = list(names)
    return ", ".join(names[:limit]) + (f" and {len(names) - limit} more" if len(names) > limit else "") if names else "none"


# ---------------------------------------------------------------- statistics
def spearman(a: pd.Series, b: pd.Series) -> float:
    d = pd.DataFrame({"a": a, "b": b}).dropna()
    if len(d) < MIN_ROWS or d["a"].nunique() < 3 or d["b"].nunique() < 3:
        return np.nan
    return float(d.corr("spearman").iloc[0, 1])


def partial_spearman(x: pd.Series, y: pd.Series, *controls: pd.Series) -> float:
    """Spearman correlation of x and y after removing the (rank-linear) effect of the controls (cycle age, ...)."""
    d = pd.DataFrame({"x": x, "y": y, **{f"z{i}": z for i, z in enumerate(controls)}}).dropna()
    if len(d) < MIN_ROWS or d.nunique().min() < 3:
        return np.nan
    r = d.rank()
    design = np.c_[np.ones(len(r)), r[[f"z{i}" for i in range(len(controls))]].to_numpy()]
    rx = r["x"] - design @ np.linalg.lstsq(design, r["x"], rcond=None)[0]
    ry = r["y"] - design @ np.linalg.lstsq(design, r["y"], rcond=None)[0]
    if rx.std() < 1e-12 or ry.std() < 1e-12:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def two_segment_knee(cycles: np.ndarray, soh: np.ndarray, min_points: int = 20) -> dict:
    """Best two-segment linear fit (prefix sums, O(n)). Knee if fade after >= 1.5x fade before."""
    n = len(cycles)
    empty = {"knee_cycle": np.nan, "fade_before": np.nan, "fade_after": np.nan, "has_knee": False}
    if n < min_points:
        return empty
    x, y = cycles.astype(float), pd.Series(soh).rolling(5, center=True, min_periods=1).median().to_numpy()
    cx, cy, cxx, cxy, cyy = (np.r_[0, np.cumsum(v)] for v in (x, y, x * x, x * y, y * y))

    def fit(i: int, j: int) -> tuple[float, float]:  # rows [i, j): slope, SSE
        m = j - i
        sx, sy, sxx, sxy, syy = cx[j] - cx[i], cy[j] - cy[i], cxx[j] - cxx[i], cxy[j] - cxy[i], cyy[j] - cyy[i]
        var_x = sxx - sx * sx / m
        slope = (sxy - sx * sy / m) / var_x if var_x > 0 else 0.0
        sse = (syy - sy * sy / m) - slope * (sxy - sx * sy / m)
        return slope, sse

    margin = max(5, n // 10)
    best = min(range(margin, n - margin), key=lambda k: fit(0, k)[1] + fit(k, n)[1])
    before, after = fit(0, best)[0], fit(best, n)[0]
    fade_before, fade_after = -before * 100, -after * 100  # SoH points lost per 100 cycles
    has_knee = fade_after > 0 and fade_after >= 1.5 * max(fade_before, 1e-9)
    return {"knee_cycle": float(x[best]), "fade_before": fade_before, "fade_after": fade_after, "has_knee": bool(has_knee)}


# ---------------------------------------------------------------- per-cell tables
def cycle_table(m: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    """One row per (cell, cycle): sampling, duration, temperature, current, SoH."""
    g = m.groupby(["cell_id", "cycle"], sort=True)
    per_cycle = pd.DataFrame({
        "n_samples": g.size(),
        "duration_s": g["time_s"].max() - g["time_s"].min(),
        "temp_mean_C": g["temperature_C"].mean(),
        "current_median_A": g["current_A"].median(),
    }).reset_index()
    return per_cycle.merge(targets[["cell_id", "cycle", "SoH"]], on=["cell_id", "cycle"], how="left")


def eol_cycles(targets: pd.DataFrame, eol_soh: float | None) -> pd.Series:
    """First cycle at end of life per cell (NaN if never reached), from SoH threshold or RUL == 0."""
    if eol_soh is not None:
        below = targets[targets["SoH"] < eol_soh]
    else:
        below = targets[targets["RUL"] <= 0]
    return below.groupby("cell_id")["cycle"].min().reindex(sorted(targets["cell_id"].unique()))


def neighbour_spikes(values: np.ndarray, same_prev: np.ndarray, same_next: np.ndarray, scale: float, k: float = 8.0) -> np.ndarray:
    """Single-sample spikes: far from both neighbours in the same direction, neighbours agree with each other."""
    prev = np.r_[np.nan, values[:-1]]
    nxt = np.r_[values[1:], np.nan]
    d_prev, d_next = values - prev, values - nxt
    big = np.minimum(np.abs(d_prev), np.abs(d_next)) > k * scale
    same_direction = np.sign(d_prev) == np.sign(d_next)
    neighbours_agree = np.abs(nxt - prev) < 0.5 * np.minimum(np.abs(d_prev), np.abs(d_next))
    return same_prev & same_next & big & same_direction & neighbours_agree


# ---------------------------------------------------------------- sections
def section_inventory(rep: Report, m, targets, per_cycle, cells, colors, eol, conditions) -> dict:
    rep.section("1. Inventory")
    optional = [c for c in m.columns if c not in {"cell_id", "cycle", "time_s", *SIGNALS}]
    rows = []
    for cell in cells:
        mc, pc = m[m["cell_id"] == cell], per_cycle[per_cycle["cell_id"] == cell]
        dt = mc.groupby("cycle")["time_s"].diff()
        median_dt = float(dt[dt > 0].median()) if (dt > 0).any() else np.nan
        discharge = mc.loc[mc["current_A"] < 0, "current_A"]
        rows.append({
            "cell": cell, "cycles": pc["cycle"].nunique(),
            "labelled_cycles": int(pc["SoH"].notna().sum()), "samples": len(mc),
            "sampling_Hz": 1 / median_dt if median_dt and median_dt > 0 else np.nan,
            "cycle_duration_s": float(pc["duration_s"].median()),
            "temp_min_C": float(mc["temperature_C"].min()), "temp_mean_C": float(mc["temperature_C"].mean()),
            "temp_max_C": float(mc["temperature_C"].max()),
            "discharge_current_A": float(discharge.abs().median()) if len(discharge) else np.nan,
            "condition": conditions[cell], "missing_values": int(mc[SIGNALS].isna().sum().sum()),
            "eol_cycle": eol.get(cell, np.nan), "reaches_eol": bool(pd.notna(eol.get(cell, np.nan))),
        })
    inventory = pd.DataFrame(rows)
    censored = inventory.loc[~inventory["reaches_eol"], "cell"].tolist()
    n_missing = int(inventory["missing_values"].sum())

    fig, ax = plt.subplots(figsize=(max(6, 0.45 * len(cells) + 3), 4))
    for i, row in inventory.iterrows():
        ax.bar(i, row["cycles"], color=colors[row["cell"]], hatch=None if row["reaches_eol"] else "//",
               edgecolor="0.25", label=f"{row['cell']} ({row['condition']})")
        if row["reaches_eol"]:
            ax.plot(i, row["eol_cycle"], marker="v", color="black", markersize=7)
    ax.plot([], [], marker="v", color="black", linestyle="", label="end-of-life cycle")
    ax.bar(0, 0, color="white", edgecolor="0.25", hatch="//", label="never reaches EOL (hatched)")
    ax.set_xticks(range(len(cells)), cells, rotation=45 if len(cells) > 8 else 0, ha="right" if len(cells) > 8 else "center")
    ax.set_xlabel("cell")
    ax.set_ylabel("cycles recorded (count)")
    cell_legend(ax, len(cells) + 2, loc="upper left", bbox_to_anchor=(1.01, 1))
    tidy(ax)
    titled(ax, f"{len(cells)} cells with {inventory['cycles'].min()}–{inventory['cycles'].max()} cycles each; "
               f"{len(censored)} never reach end of life" + (f" ({fmt_cells(censored)})" if censored else ""))
    temps = f"cell temperature {span(inventory['temp_mean_C'].min(), inventory['temp_mean_C'].max(), '.0f', ' °C')} on average"
    if "ambient_C" in m:
        temps = f"ambient {span(m['ambient_C'].min(), m['ambient_C'].max(), '.0f', ' °C')}, " + temps
    currents = inventory["discharge_current_A"]
    findings = (f"The data holds {len(cells)} cells and {inventory['cycles'].sum()} cycles "
                f"({inventory['cycles'].min()}–{inventory['cycles'].max()} per cell), sampled at "
                f"{span(inventory['sampling_Hz'].min(), inventory['sampling_Hz'].max(), '.2g', ' Hz')}. "
                f"Operating conditions: {temps}, discharge current {span(currents.min(), currents.max(), '.2g', ' A')} "
                f"({len(set(conditions.values()))} distinct condition group(s)). "
                f"Signals: {', '.join(SIGNALS + optional)}; {n_missing} missing values. "
                f"{len(censored)} cell(s) never reach end of life: {fmt_cells(censored)}.")
    rep.text(findings)
    rep.table(inventory.drop(columns=["reaches_eol"]), "inventory")
    rep.figure(fig, "inventory_cycles", "Cycles recorded per cell (bar) and the cycle where each cell crosses "
               "end of life (triangle). Hatched cells are right-censored: their lifetime is only a lower bound.")
    key = (f"{len(cells)} cells, {inventory['cycles'].sum()} cycles; {len(set(conditions.values()))} operating "
           f"condition group(s); {len(censored)} cell(s) never reach end of life ({fmt_cells(censored)}).")
    return {"inventory": inventory, "censored": censored, "finding": key}


def section_quality(rep: Report, m, per_cycle, cells, colors) -> dict:
    rep.section("2. Signal quality")
    cell, cycle = m["cell_id"].to_numpy(), m["cycle"].to_numpy()
    time_s = m["time_s"].to_numpy()
    same_prev = np.r_[False, (cell[1:] == cell[:-1]) & (cycle[1:] == cycle[:-1])]
    same_next = np.r_[same_prev[1:], False]
    dt = np.where(same_prev, time_s - np.r_[np.nan, time_s[:-1]], np.nan)
    frame = pd.DataFrame({"cell_id": cell, "dt": dt})
    median_dt = frame[frame["dt"] > 0].groupby("cell_id")["dt"].median()
    frame["gap"] = frame["dt"] > 5 * frame["cell_id"].map(median_dt)
    frame["backwards"] = frame["dt"] < 0
    for signal in SIGNALS:
        values = m[signal].to_numpy(float)
        step = np.where(same_prev, values - np.r_[np.nan, values[:-1]], np.nan)
        scale = pd.Series(np.abs(step)).groupby(cell).transform("median").to_numpy() * 1.4826
        scale = np.where(scale > 0, scale, np.nanmedian(np.abs(step)) + 1e-9)
        frame[f"spike_{signal}"] = neighbour_spikes(values, same_prev, same_next, scale)
        frame[f"nan_{signal}"] = np.isnan(values)
    rows = []
    for c in cells:
        f, pc = frame[frame["cell_id"] == c], per_cycle[per_cycle["cell_id"] == c].sort_values("cycle")
        flat = m[m["cell_id"] == c].groupby("cycle")["voltage_V"].agg(["std", "size"])
        soh = pc.set_index("cycle")["SoH"].dropna()
        jumps = soh.diff()
        noise = 1.4826 * (jumps - jumps.median()).abs().median() if len(jumps) > 2 else 0.0
        bump_threshold = max(0.01, 5 * noise)
        residual = soh - soh.rolling(5, center=True, min_periods=3).median()
        outlier_threshold = max(0.02, 5 * 1.4826 * residual.abs().median()) if len(residual) else np.inf
        cycles = np.sort(pc["cycle"].unique())
        rows.append({
            "cell": c, "time_gaps": int(f["gap"].sum()), "time_backwards": int(f["backwards"].sum()),
            "spikes": int(f[[f"spike_{s}" for s in SIGNALS]].to_numpy().sum()),
            "missing_values": int(f[[f"nan_{s}" for s in SIGNALS]].to_numpy().sum()),
            "flat_voltage_cycles": int(((flat["std"] == 0) & (flat["size"] >= 5)).sum()),
            "missing_cycle_numbers": int(np.clip(np.diff(cycles) - 1, 0, None).sum()) if len(cycles) > 1 else 0,
            "truncated_cycles": int((pc["n_samples"] < 0.25 * pc["n_samples"].median()).sum()),
            "soh_outliers": int((residual.abs() > outlier_threshold).sum()),
            "regeneration_bumps": int((jumps > bump_threshold).sum()),
            "largest_bump_SoH": float(jumps.max()) if len(jumps) > 1 else np.nan,
            "_bumps": jumps[jumps > bump_threshold].index.tolist(),
            "_outliers": residual[residual.abs() > outlier_threshold].index.tolist(),
        })
    quality = pd.DataFrame(rows)
    issues = ["time_gaps", "time_backwards", "spikes", "missing_values", "flat_voltage_cycles",
              "missing_cycle_numbers", "truncated_cycles", "soh_outliers", "regeneration_bumps"]
    quality["flags"] = quality[issues].apply(lambda r: ", ".join(i for i in issues if r[i] > 0) or "none", axis=1)
    flagged = quality.loc[quality["flags"] != "none", "cell"].tolist()
    bumped = quality.loc[quality["regeneration_bumps"] > 0, "cell"].tolist()
    totals = quality[issues].sum().sort_values(ascending=False)
    top_issue = totals.index[0] if totals.iloc[0] > 0 else None

    counts = quality.set_index("cell")[issues]
    fig, ax = plt.subplots(figsize=(10, 0.4 * len(cells) + 2.2))
    ax.imshow(np.log1p(counts.to_numpy(float)), cmap="Greys", aspect="auto", vmin=0)
    for (i, j), value in np.ndenumerate(counts.to_numpy()):
        ax.text(j, i, str(value), ha="center", va="center", fontsize=8,
                color="white" if np.log1p(value) > 0.6 * np.log1p(counts.to_numpy().max() or 1) else "black")
    ax.set_xticks(range(len(issues)), [i.replace("_", " ") for i in issues], rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(cells)), cells)
    for label in ax.get_yticklabels():
        label.set_color(colors[label.get_text()])
    ax.set_xlabel("issue type (count of samples, cycles or events)")
    ax.set_ylabel("cell")
    ax.plot([], [], "s", color="0.4", label="darker = more occurrences (log scale)")
    ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    titled(ax, f"{len(flagged)} of {len(cells)} cells have at least one data-quality flag"
               + (f"; most frequent: {top_issue.replace('_', ' ')} ({int(totals.iloc[0])})" if top_issue else ""))

    fig2, ax2 = plt.subplots(figsize=(9, 4.5))
    for _, row in quality.iterrows():
        pc = per_cycle[per_cycle["cell_id"] == row["cell"]].set_index("cycle")["SoH"].dropna()
        ax2.plot(pc.index, pc.to_numpy(), color=colors[row["cell"]], lw=1, label=row["cell"])
        ax2.plot(row["_bumps"], pc.reindex(row["_bumps"]).to_numpy(), "^", color=colors[row["cell"]],
                 markeredgecolor="black", markersize=6)
        ax2.plot(row["_outliers"], pc.reindex(row["_outliers"]).to_numpy(), "x", color="black", markersize=6)
    ax2.plot([], [], "^", color="0.6", markeredgecolor="black", label="regeneration bump")
    ax2.plot([], [], "x", color="black", label="SoH outlier")
    ax2.set_xlabel("cycle (count)")
    ax2.set_ylabel("SoH (fraction of reference capacity)")
    cell_legend(ax2, len(cells) + 2, loc="upper right")
    tidy(ax2)
    largest = quality["largest_bump_SoH"].max()
    title2 = (f"Capacity jumps back up after rests in {len(bumped)} of {len(cells)} cells "
              f"(largest jump +{largest:.1%} SoH)" if bumped else "No capacity regeneration jump found in any cell")
    titled(ax2, title2)

    findings = (f"{len(flagged)} of {len(cells)} cells carry at least one flag ({fmt_cells(flagged)}). "
                + (f"Capacity regeneration bumps (SoH rising by at least 1 point from one cycle to the next) "
                   f"appear in {fmt_cells(bumped)}, largest +{largest:.1%}: features and models must tolerate "
                   f"non-monotone SoH. " if bumped else "No capacity regeneration bump was found. ")
                + (f"The most frequent issue is {top_issue.replace('_', ' ')} ({int(totals.iloc[0])} occurrences)."
                   if top_issue else "No sampling gap, spike, dropout or missing value was found."))
    rep.text(findings)
    rep.table(quality.drop(columns=["_bumps", "_outliers"]), "quality")
    rep.figure(fig, "quality_flags", "Count of each data-quality issue per cell: time gaps (> 5x the cell's "
               "median sampling step), single-sample spikes, missing values, flat voltage, skipped cycle "
               "numbers, truncated cycles (< 25% of the usual samples), SoH outliers and regeneration bumps.")
    rep.figure(fig2, "quality_regeneration", "SoH per cycle with regeneration bumps (triangles, a jump up "
               "after a rest) and SoH outliers (crosses, far from the local median) marked on each cell.")
    key = ((f"Capacity regeneration bumps in {len(bumped)} of {len(cells)} cells (up to +{largest:.1%} SoH); "
            if bumped else "No regeneration bump; ")
           + (f"most frequent issue: {top_issue.replace('_', ' ')}." if top_issue else "no other data-quality issue."))
    return {"quality": quality, "finding": key}


def section_degradation(rep: Report, per_cycle, cells, colors, conditions, eol, eol_soh) -> dict:
    rep.section("3. Degradation")
    styles = {c: LINESTYLES[i % len(LINESTYLES)] for i, c in enumerate(sorted(set(conditions.values())))}
    knees, lifetimes = [], []
    fig, ax = plt.subplots(figsize=(9, 5))
    for cell in cells:
        pc = per_cycle[(per_cycle["cell_id"] == cell) & per_cycle["SoH"].notna()].sort_values("cycle")
        if pc.empty:
            continue
        ax.plot(pc["cycle"], pc["SoH"], color=colors[cell], linestyle=styles[conditions[cell]], lw=1.4,
                label=f"{cell} ({conditions[cell]})")
        knee = two_segment_knee(pc["cycle"].to_numpy(), pc["SoH"].to_numpy())
        knees.append({"cell": cell, **knee})
        if knee["has_knee"]:
            y = np.interp(knee["knee_cycle"], pc["cycle"], pc["SoH"])
            ax.plot(knee["knee_cycle"], y, "D", color=colors[cell], markeredgecolor="black", markersize=7)
        reached = pd.notna(eol.get(cell, np.nan))
        lifetimes.append({"cell": cell, "lifetime_cycles": eol[cell] if reached else pc["cycle"].max(),
                          "censored": not reached, "soh_start": pc["SoH"].iloc[0], "soh_end": pc["SoH"].iloc[-1]})
    if eol_soh is not None:
        ax.axhline(eol_soh, color="black", linestyle="--", lw=1, label=f"end of life ({eol_soh:.0%} SoH)")
    ax.plot([], [], "D", color="0.6", markeredgecolor="black", label="knee (fade speeds up)")
    ax.set_xlabel("cycle (count)")
    ax.set_ylabel("SoH (fraction of reference capacity)")
    cell_legend(ax, len(cells) + 2, loc="lower left")
    tidy(ax)
    knees, lifetimes = pd.DataFrame(knees), pd.DataFrame(lifetimes)
    reached = lifetimes[~lifetimes["censored"]]
    with_knee = knees.loc[knees["has_knee"], "cell"].tolist()
    eol_text = (f"{len(reached)} cross {eol_soh:.0%} between cycles {reached['lifetime_cycles'].min():.0f} and "
                f"{reached['lifetime_cycles'].max():.0f}" if eol_soh is not None and len(reached) else
                f"{len(reached)} reach end of life")
    titled(ax, f"All {len(lifetimes)} cells fade from {lifetimes['soh_start'].min():.0%}–{lifetimes['soh_start'].max():.0%} "
               f"to {lifetimes['soh_end'].min():.0%}–{lifetimes['soh_end'].max():.0%} SoH; {eol_text}; "
               f"{len(with_knee)} show{'s' if len(with_knee) == 1 else ''} a knee")

    fig2, ax2 = plt.subplots(figsize=(max(6, 0.45 * len(lifetimes) + 3), 4))
    order = lifetimes.sort_values("lifetime_cycles").reset_index(drop=True)
    if len(order) <= 15:
        for i, row in order.iterrows():
            ax2.barh(i, row["lifetime_cycles"], color=colors[row["cell"]], edgecolor="0.25",
                     hatch="//" if row["censored"] else None, label=row["cell"])
            ax2.text(row["lifetime_cycles"], i, (" > " if row["censored"] else " ") + f"{row['lifetime_cycles']:.0f}",
                     va="center", fontsize=8)
        ax2.set_yticks(range(len(order)), order["cell"])
        ax2.set_ylabel("cell")
        ax2.set_xlabel("lifetime to end of life (cycles; hatched = still alive, lower bound)")
    else:
        ax2.hist(reached["lifetime_cycles"], bins=15, color=OKABE_ITO[0], edgecolor="white", label="reached EOL")
        for value in order.loc[order["censored"], "lifetime_cycles"]:
            ax2.axvline(value, color="0.5", lw=0.8, linestyle=":")
        ax2.plot([], [], color="0.5", linestyle=":", label="censored (lower bound)")
        ax2.set_xlabel("lifetime to end of life (cycles)")
        ax2.set_ylabel("cells (count)")
    cell_legend(ax2, len(order), loc="lower right")
    tidy(ax2)
    median_life = reached["lifetime_cycles"].median() if len(reached) else np.nan
    titled(ax2, (f"Lifetimes range {reached['lifetime_cycles'].min():.0f}–{reached['lifetime_cycles'].max():.0f} cycles "
                 f"(median {median_life:.0f}) among cells that reach end of life; {int(lifetimes['censored'].sum())} censored")
           if len(reached) else "No cell reaches end of life: all lifetimes are lower bounds")

    knee_text = (f"A knee (fade at least 1.5x faster after a breakpoint) appears in {fmt_cells(with_knee)}"
                 + (f", at cycles {', '.join(f'{k:.0f}' for k in knees.loc[knees['has_knee'], 'knee_cycle'])}." if with_knee else ".")
                 if with_knee else "No cell shows a clear knee: fade is close to linear over the recorded cycles.")
    spread = (reached["lifetime_cycles"].max() / reached["lifetime_cycles"].min()) if len(reached) > 1 else np.nan
    findings = (f"SoH falls from {lifetimes['soh_start'].min():.0%}–{lifetimes['soh_start'].max():.0%} to "
                f"{lifetimes['soh_end'].min():.0%}–{lifetimes['soh_end'].max():.0%}"
                + (f"; lifetimes differ by a factor {spread:.1f} between cells, so RUL must be learned per cell, not as one curve. "
                   if pd.notna(spread) else ". ") + knee_text)
    rep.text(findings)
    rep.table(knees.merge(lifetimes, on="cell"), "degradation")
    rep.figure(fig, "degradation_soh", "SoH against cycle for every cell (color = cell, line style = operating "
               "condition), with the end-of-life threshold (dashed) and the knee of each cell (diamond) found "
               "by the best two-segment linear fit.")
    rep.figure(fig2, "degradation_lifetimes", "Lifetime of each cell in cycles to the end-of-life threshold. "
               "Censored cells never reach it, so their bar is a lower bound.")
    return {"knees": knees, "lifetimes": lifetimes, "finding": findings.split(". ")[0] + ". " + knee_text}


def section_raw_signals(rep: Report, m, cells, colors, conditions, lifetimes, window) -> dict:
    rep.section("4. Raw signal evolution")
    order = lifetimes.sort_values("lifetime_cycles")["cell"].tolist()
    picks = list(dict.fromkeys([order[0], order[len(order) // 2], order[-1]])) if order else []
    early = m[m["time_s"] <= (window if window is not None else m["time_s"].max())]
    t_ref = min(60.0, (window or 120.0) / 2)
    results = {}
    for signal, unit, name in (("voltage_V", "V", "voltage"), ("temperature_C", "°C", "temperature")):
        fig, axes = plt.subplots(1, len(picks), figsize=(4.6 * len(picks), 4), squeeze=False, sharey=True)
        deltas = []
        for ax, cell in zip(axes[0], picks):
            mc = early[early["cell_id"] == cell]
            cycles = np.sort(mc["cycle"].unique())
            chosen = list(dict.fromkeys(cycles[min(int(q * (len(cycles) - 1)), len(cycles) - 1)] for q in (0, .25, .5, .75, 1)))
            values_at_ref = []
            for k, cyc in enumerate(chosen):
                curve = mc[mc["cycle"] == cyc].sort_values("time_s")
                frac = (cyc - cycles[0]) / max(cycles[-1] - cycles[0], 1)
                ax.plot(curve["time_s"], curve[signal], color=plt.cm.viridis(0.9 * k / max(len(chosen) - 1, 1)), lw=1.4,
                        label=f"cycle {cyc} ({frac:.0%} of life)")
                if signal == "voltage_V":
                    values_at_ref.append(np.interp(t_ref, curve["time_s"], curve[signal]) if len(curve) else np.nan)
                else:
                    values_at_ref.append(curve[signal].iloc[-1] - curve[signal].iloc[0] if len(curve) else np.nan)
            deltas.append(values_at_ref[-1] - values_at_ref[0])
            ax.set_title(f"{cell} ({conditions[cell]})", fontsize=9, color=colors[cell])
            ax.set_xlabel("time since discharge start (s)")
            ax.legend(fontsize=7, frameon=False)
            tidy(ax)
        axes[0][0].set_ylabel(f"{name} ({unit})")
        deltas = np.array(deltas, dtype=float)
        if signal == "voltage_V":
            mv = deltas * 1000
            verb = "sags" if (mv < 0).all() else "rises" if (mv > 0).all() else "shifts"
            size = span(np.abs(mv).min(), np.abs(mv).max(), ".0f", " mV") if verb != "shifts" else span(mv.min(), mv.max(), "+.0f", " mV")
            title = f"Early-discharge voltage {verb} with age: {size} at {t_ref:.0f} s between the first and last cycle"
            sentence = (f"Voltage over the first {window:g} s of discharge at 0/25/50/75/100% of life for the "
                        f"shortest-, median- and longest-lived cells ({', '.join(picks)}). The curve {verb} by "
                        f"{size} at {t_ref:.0f} s from the first to the last cycle: the early window already "
                        "carries the ageing signal that voltage features exploit.")
        else:
            verb = "grows" if (deltas > 0).all() else "shrinks" if (deltas < 0).all() else "changes"
            size = span(np.abs(deltas).min(), np.abs(deltas).max(), ".2f", " °C") if verb != "changes" else span(deltas.min(), deltas.max(), "+.2f", " °C")
            title = f"Temperature rise over the early window {verb} with age: by {size} between the first and last cycle"
            sentence = (f"Temperature over the same early window and cycles. The in-window temperature rise "
                        f"{verb} by {size} between the first and last cycle, a small signal next to the "
                        "cycle-to-cycle noise of the thermocouple.")
        titled(fig, title)
        fig.tight_layout()
        results[name] = (fig, sentence, deltas)
    findings = results["voltage"][1].split(". ")[1].rstrip(".").replace("The curve", "Early-discharge voltage") + "."
    rep.text(f"Representative cells: {', '.join(picks)} (shortest, median and longest lifetime). " + findings)
    rep.figure(results["voltage"][0], "raw_voltage", results["voltage"][1])
    rep.figure(results["temperature"][0], "raw_temperature", results["temperature"][1])
    return {"picks": picks, "finding": findings}


# ---------------------------------------------------------------- selection statistics (pure, reused per CV fold)
def available_targets(data: pd.DataFrame) -> list[str]:
    return [t for t in ("SoH", "RUL") if data[t].notna().sum() >= MIN_ROWS]


def target_correlations(data: pd.DataFrame, features: list[str]) -> tuple[pd.DataFrame, dict, list[str]]:
    """Spearman with each target: pooled, partial given cycle age, and per cell."""
    targets = available_targets(data)
    rows, per_cell = [], {}
    for f in features:
        row = {"feature": f}
        for t in targets:
            row[f"rho_{t}"] = spearman(data[f], data[t])
            row[f"partial_{t}"] = np.nan if f == "cycle" else partial_spearman(data[f], data[t], data["cycle"])
            cell_rho = pd.Series({c: spearman(g[f], g[t]) for c, g in data.groupby("cell_id")}, dtype=float)
            per_cell[(f, t)] = cell_rho
            valid = cell_rho.dropna()
            row[f"rho_{t}_cell_min"] = valid.min() if len(valid) else np.nan
            row[f"rho_{t}_cell_max"] = valid.max() if len(valid) else np.nan
        rows.append(row)
    return pd.DataFrame(rows), per_cell, targets


def redundancy_clusters(data: pd.DataFrame, all_features: list[str]) -> dict:
    """Hierarchical clusters of |Spearman| between features. cycle is left out: redundancy with age is
    what the partial correlation measures."""
    features = [f for f in all_features if f != "cycle"]
    corr = data[features].corr("spearman").fillna(0.0)
    distance = (1 - corr.abs()).clip(lower=0).to_numpy().copy()  # pandas 3 arrays are read-only
    np.fill_diagonal(distance, 0.0)
    if len(features) > 1:
        tree = linkage(squareform(distance, checks=False), method="average")
        clusters = fcluster(tree, t=1 - REDUNDANT_RHO, criterion="distance")
    else:
        tree, clusters = None, np.ones(len(features), dtype=int)
    return {"features": features, "corr": corr, "tree": tree, "clusters": clusters,
            "cluster_of": {"cycle": 0, **dict(zip(features, (int(c) for c in clusters)))}}


def stability_table(data: pd.DataFrame, features: list[str], per_cell: dict, corr: pd.DataFrame) -> pd.DataFrame:
    """Per feature: share of cells with the pooled sign (each target) and spread of per-cell slopes vs SoH."""
    rows = []
    for f in features:
        pooled = corr.set_index("feature").loc[f]
        row = {"feature": f}
        for t in ("SoH", "RUL"):
            if (f, t) not in per_cell:
                continue
            valid = per_cell[(f, t)].dropna()
            row[f"sign_agreement_{t}"] = float((np.sign(valid) == np.sign(pooled[f"rho_{t}"])).mean()) if len(valid) else np.nan
        std = data[f].std()
        slopes = []
        for _, g in data.groupby("cell_id"):
            g = g[[f, "SoH"]].dropna()
            if len(g) >= MIN_ROWS and g[f].std() > 0 and std > 0:
                slopes.append(np.polyfit((g[f] - data[f].mean()) / std, g["SoH"], 1)[0])
        row["slope_mean"] = float(np.mean(slopes)) if slopes else np.nan
        row["slope_std"] = float(np.std(slopes)) if len(slopes) > 1 else np.nan
        row["slope_cv"] = row["slope_std"] / abs(row["slope_mean"]) if slopes and abs(row["slope_mean"]) > 1e-12 else np.nan
        row["cells_used"] = len(slopes)
        rows.append(row)
    return pd.DataFrame(rows)


def select_features(data: pd.DataFrame, features: list[str], set_of: dict, set_cost: dict, n_set: dict) -> pd.DataFrame:
    """The full selection (sections 5-8) on the given rows only: used per training fold for a leak-free CV."""
    corr, per_cell, _ = target_correlations(data, features)
    redundancy = redundancy_clusters(data, features)
    stability = stability_table(data, features, per_cell, corr)
    return decide(data, features, corr, stability, redundancy["cluster_of"], redundancy["corr"], set_of, set_cost, n_set)


def section_features(rep: Report, data, features, cells, colors) -> dict:
    rep.section("5. Features vs targets")
    corr, per_cell, targets = target_correlations(data, features)
    order = corr.assign(key=corr["partial_SoH"].abs().fillna(-1)).sort_values("key")["feature"].tolist()

    fig, axes = plt.subplots(1, len(targets), figsize=(5.5 * len(targets), 0.32 * len(features) + 2), squeeze=False, sharey=True)
    for ax, t in zip(axes[0], targets):
        c = corr.set_index("feature").loc[order]
        y = np.arange(len(order))
        ax.barh(y - 0.2, c[f"rho_{t}"], height=0.4, color="0.7", label="pooled Spearman ρ")
        ax.barh(y + 0.2, c[f"partial_{t}"].fillna(0), height=0.4, color=OKABE_ITO[0], label="partial ρ given cycle age")
        ax.axvline(0, color="black", lw=0.8)
        for x in (-STRONG_PARTIAL, STRONG_PARTIAL):
            ax.axvline(x, color=OKABE_ITO[3], lw=0.8, linestyle=":")
        ax.set_yticks(y, order)
        ax.set_xlabel(f"correlation with {t} (Spearman ρ, unitless)")
        ax.set_xlim(-1.05, 1.05)
        ax.legend(fontsize=7, frameon=False, loc="lower right")
        tidy(ax)
    axes[0][0].set_ylabel("feature")
    best = corr[corr["feature"] != "cycle"].assign(a=lambda d: d["partial_SoH"].abs()).sort_values("a", ascending=False)
    strong = int((best["partial_SoH"].abs() >= STRONG_PARTIAL).sum())
    top = best.iloc[0] if len(best) else None
    lost = int(((best["rho_SoH"].abs() >= 0.5) & (best["partial_SoH"].abs() < WEAK_PARTIAL)).sum())
    titled(fig, (f"Beyond age, {top['feature']} adds the most signal on SoH (partial ρ {top['partial_SoH']:+.2f}); "
                 f"{strong} of {len(best)} features keep |partial ρ| ≥ {STRONG_PARTIAL}"
                 + (f"; {lost} strongly correlated ones carry almost nothing beyond age" if lost else "")
                 ) if top is not None else "No feature to analyse")
    fig.tight_layout()

    fig2, ax2 = plt.subplots(figsize=(7.5, 0.32 * len(features) + 2))
    flips = []
    for i, f in enumerate(order):
        rho = per_cell[(f, "SoH")]
        for c, value in rho.items():
            ax2.plot(value, i, "o", color=colors[c], markersize=6, alpha=0.9, label=c if i == 0 else None)
        pooled = corr.set_index("feature").loc[f, "rho_SoH"]
        ax2.plot(pooled, i, "D", color="black", markersize=6, label="pooled" if i == 0 else None, markerfacecolor="none")
        valid = rho.dropna()
        if len(valid) > 1 and (np.sign(valid) != np.sign(valid.iloc[0])).any():
            flips.append(f)
    ax2.axvline(0, color="black", lw=0.8)
    ax2.set_yticks(range(len(order)), order)
    ax2.set_xlim(-1.05, 1.05)
    ax2.set_xlabel("Spearman ρ with SoH, per cell (unitless)")
    ax2.set_ylabel("feature")
    cell_legend(ax2, len(cells) + 1, loc="upper left", bbox_to_anchor=(1.01, 1))
    tidy(ax2)
    titled(ax2, (f"{len(features) - len(flips)} of {len(features)} features keep the same sign vs SoH in every cell; "
                 f"{fmt_cells(flips)} flip between cells" if flips else
                 f"All {len(features)} features keep the same sign vs SoH in every cell"))

    top_features = best["feature"].head(4).tolist()
    fig3, axes3 = plt.subplots(1, max(len(top_features), 1), figsize=(4.2 * max(len(top_features), 1), 3.8), squeeze=False, sharey=True)
    for ax, f in zip(axes3[0], top_features):
        for c, g in data.groupby("cell_id"):
            ax.scatter(g[f], g["SoH"], s=8, color=colors[c], alpha=0.7, label=c)
        p = corr.set_index("feature").loc[f, "partial_SoH"]
        ax.set_title(f"{f} (partial ρ {p:+.2f})", fontsize=9)
        ax.set_xlabel(f"{f} (feature units)")
        tidy(ax)
    axes3[0][0].set_ylabel("SoH (fraction of reference capacity)")
    cell_legend(axes3[0][-1], len(cells), loc="best")
    titled(fig3, "Strongest features beyond age against SoH, colored by cell: "
                 + ", ".join(f"{f} ({corr.set_index('feature').loc[f, 'partial_SoH']:+.2f})" for f in top_features))
    fig3.tight_layout()

    findings = (f"{strong} of {len(best)} features keep a partial correlation |ρ| ≥ {STRONG_PARTIAL} with SoH once cycle "
                f"age is controlled for; the strongest is {top['feature']} ({top['partial_SoH']:+.2f}). "
                + (f"{lost} feature(s) correlate strongly with SoH (|ρ| ≥ 0.5) but add almost nothing beyond age. "
                   if lost else "Every feature that correlates strongly with SoH still adds something beyond age. ")
                + (f"{fmt_cells(flips)} change sign between cells, so a model cannot rely on them." if flips else
                   "No feature changes sign between cells.")) if top is not None else "No feature to analyse."
    rep.text(findings)
    rep.table(corr, "feature_target_correlation")
    rep.figure(fig, "features_partial", "Pooled Spearman ρ (grey) against partial ρ controlling for cycle age (blue), "
               f"for SoH and RUL. Dotted lines mark |ρ| = {STRONG_PARTIAL}. In battery data nearly everything "
               "correlates with age, so the partial ρ is what a feature adds.")
    rep.figure(fig2, "features_per_cell", "Spearman ρ with SoH computed inside each cell (colored dots) and on all "
               "cells pooled (open diamond). A feature whose dots straddle zero only works in some cells.")
    rep.figure(fig3, "features_scatter", "The four features with the highest |partial ρ| with SoH, plotted "
               "against SoH and colored by cell: separated clouds mean cell-specific offsets.")
    return {"corr": corr, "per_cell": per_cell, "targets": targets, "finding": findings.split(". ")[0] + "."}


def section_redundancy(rep: Report, data, all_features) -> dict:
    rep.section("6. Redundancy")
    red = redundancy_clusters(data, all_features)
    features, corr, tree, clusters, cluster_of = red["features"], red["corr"], red["tree"], red["clusters"], red["cluster_of"]
    fig = plt.figure(figsize=(0.5 * len(features) + 4, 0.5 * len(features) + 4.5))
    if tree is not None:
        ax_d = fig.add_axes((0.15, 0.78, 0.7, 0.15))
        leaves = dendrogram(tree, labels=features, ax=ax_d, color_threshold=1 - REDUNDANT_RHO,
                            above_threshold_color="0.6", no_labels=True)["ivl"]
        ax_d.axhline(1 - REDUNDANT_RHO, color=OKABE_ITO[3], lw=0.8, linestyle=":")
        ax_d.set_ylabel("1 - |ρ|")
        ax_d.spines[["top", "right", "bottom"]].set_visible(False)
        ax_d.set_xticks([])
    else:
        leaves = features
    ax = fig.add_axes((0.15, 0.1, 0.7, 0.66))
    ordered = corr.loc[leaves, leaves]
    image = ax.imshow(ordered.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    if len(features) <= 16:
        for (i, j), value in np.ndenumerate(ordered.to_numpy()):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(value) > 0.7 else "black")
    ax.set_xticks(range(len(leaves)), leaves, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(leaves)), leaves, fontsize=8)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046)
    colorbar.set_label("Spearman ρ between features (unitless)")
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).abs().stack()
    pair = upper.idxmax() if len(upper) else None
    n_clusters = len(set(clusters))
    multi = {k: [f for f in features if cluster_of[f] == k] for k in set(clusters)}
    multi = [v for v in multi.values() if len(v) > 1]
    fig.suptitle(textwrap.fill(f"{len(features)} features form {n_clusters} information clusters at |ρ| ≥ {REDUNDANT_RHO}"
                               + (f"; {pair[0]} and {pair[1]} are near-duplicates (|ρ| = {upper.max():.2f})" if pair else ""), 90),
                 fontsize=11, y=0.99)
    findings = (f"At |ρ| ≥ {REDUNDANT_RHO}, the {len(features)} features (cycle excluded: its overlap with every "
                f"feature is what the partial correlation removes) collapse into {n_clusters} clusters. "
                + ("Redundant groups: " + "; ".join("{" + ", ".join(v) + "}" for v in multi) + ". Keeping one feature per "
                   "group loses no information and cuts extraction cost." if multi else "No two features are redundant."))
    rep.text(findings)
    rep.table(pd.DataFrame({"feature": features, "cluster": clusters}), "redundancy_clusters")
    rep.figure(fig, "redundancy", "Spearman correlation between features, ordered by hierarchical clustering "
               f"(average linkage on 1 - |ρ|). The dotted line on the dendrogram is the |ρ| = {REDUNDANT_RHO} cut.")
    key = (f"{len(features)} features form {n_clusters} information clusters; "
           + ("; ".join("{" + ", ".join(v) + "}" for v in multi) + " are redundant groups." if multi else "none is redundant."))
    return {"cluster_of": cluster_of, "corr": corr, "finding": key}


def section_stability(rep: Report, data, features, cells, colors, per_cell, corr) -> dict:
    rep.section("7. Stability across cells")
    stability = stability_table(data, features, per_cell, corr)
    matrix = pd.DataFrame({f: per_cell[(f, "SoH")] for f in features}).T.reindex(columns=cells)
    fig, ax = plt.subplots(figsize=(0.6 * len(cells) + 4, 0.35 * len(features) + 2))
    image = ax.imshow(matrix.to_numpy(float), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    if len(cells) <= 16:
        for (i, j), value in np.ndenumerate(matrix.to_numpy(float)):
            ax.text(j, i, "" if np.isnan(value) else f"{value:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(value) > 0.7 else "black")
    ax.set_xticks(range(len(cells)), cells, rotation=45 if len(cells) > 8 else 0, ha="right" if len(cells) > 8 else "center")
    for label in ax.get_xticklabels():
        label.set_color(colors[label.get_text()])
    ax.set_yticks(range(len(features)), features)
    ax.set_xlabel("cell")
    ax.set_ylabel("feature")
    fig.colorbar(image, ax=ax, fraction=0.046).set_label("Spearman ρ with SoH inside the cell (unitless)")
    ranked = stability[stability["feature"] != "cycle"].sort_values(["sign_agreement_SoH", "slope_cv"], ascending=[False, True])
    most, least = (ranked.iloc[0], ranked.iloc[-1]) if len(ranked) else (None, None)
    titled(ax, (f"Most consistent across cells: {most['feature']} (pooled sign in {most['sign_agreement_SoH']:.0%} of cells, "
                f"slope CV {most['slope_cv']:.2f}); least: {least['feature']} ({least['sign_agreement_SoH']:.0%}, "
                f"CV {least['slope_cv']:.2f})") if most is not None else "Stability of each feature across cells")
    findings = (f"{int((stability['sign_agreement_SoH'] >= 1).sum())} of {len(features)} features have the pooled sign "
                f"in every cell. Slope variation across cells (CV = std / |mean| of per-cell slopes) ranges from "
                f"{stability['slope_cv'].min():.2f} to {stability['slope_cv'].max():.2f}: a high CV means the feature's "
                "effect size depends on the cell.")
    rep.text(findings)
    rep.table(stability, "stability")
    rep.figure(fig, "stability", "Spearman ρ between each feature and SoH computed inside each cell. A stable "
               "feature keeps the same color (sign) along its row; cell names use the same colors as in all figures.")
    return {"stability": stability, "finding": findings.split(". ")[0] + "."}


def decide(data, features, corr, stability, cluster_of, redundancy_corr, set_of, set_cost, n_set) -> pd.DataFrame:
    c, s = corr.set_index("feature"), stability.set_index("feature")
    rows = []
    for f in features:
        partials = [abs(c.loc[f, k]) for k in ("partial_SoH", "partial_RUL") if k in c and pd.notna(c.loc[f, k])]
        agreements = [s.loc[f, k] for k in ("sign_agreement_SoH", "sign_agreement_RUL") if k in s and pd.notna(s.loc[f, k])]
        agreement = min(agreements) if agreements else 0.0  # weakest target: a feature must hold on every target
        rows.append({"feature": f, "set": set_of[f], "rho_SoH": c.loc[f, "rho_SoH"],
                     "rho_RUL": c.loc[f, "rho_RUL"] if "rho_RUL" in c else np.nan,
                     "partial_SoH": c.loc[f, "partial_SoH"],
                     "partial_RUL": c.loc[f, "partial_RUL"] if "partial_RUL" in c else np.nan,
                     "max_partial": max(partials) if partials else 0.0, "sign_agreement": agreement,
                     "slope_cv": s.loc[f, "slope_cv"], "cluster": int(cluster_of[f]),
                     "set_build_s": set_cost.get(set_of[f], 0.0),
                     "cost_s_per_feature": set_cost.get(set_of[f], 0.0) / max(n_set.get(set_of[f], 1), 1),
                     "score": (np.mean(partials) if partials else 0.0) * agreement})
    table = pd.DataFrame(rows)
    targets = [t for t in ("SoH", "RUL") if data[t].notna().sum() >= MIN_ROWS]
    decisions, reasons, beyond = [], [], []
    for _, row in table.iterrows():
        members = table[table["cluster"] == row["cluster"]]
        if row["feature"] == "cycle":
            leader = "cycle"
        else:  # highest score; near-ties (within 0.02) go to the cheaper feature
            top = members["score"].max()
            leader = members[members["score"] >= top - 0.02].sort_values(["cost_s_per_feature", "score"],
                                                                           ascending=[True, False])["feature"].iloc[0]
        strong, weak = row["max_partial"] >= STRONG_PARTIAL, row["max_partial"] >= WEAK_PARTIAL
        signs_ok = row["sign_agreement"] >= STABLE_SIGNS
        size_ok = pd.notna(row["slope_cv"]) and row["slope_cv"] <= STABLE_CV
        evidence = (f"|partial ρ| {row['max_partial']:.2f}, pooled sign in {row['sign_agreement']:.0%} of cells "
                    f"on every target, slope CV {row['slope_cv']:.2f}")
        extra = np.nan
        if row["feature"] == "cycle":
            decision, reason = "KEEP", "age: always included by the framework (baseline and history depend on it)"
        elif row["feature"] != leader:
            # pooled ρ hides per-cell offsets: check what the feature adds beyond age AND the cluster's kept feature
            extra = max((abs(v) for v in (partial_spearman(data[row["feature"]], data[t], data["cycle"], data[leader])
                                          for t in targets) if pd.notna(v)), default=0.0)
            rho = abs(redundancy_corr.loc[row["feature"], leader])
            if extra >= STRONG_PARTIAL and signs_ok and size_ok:
                decision = "MAYBE"
                reason = (f"correlated with {leader} (|ρ| = {rho:.2f}) yet adds |partial ρ| {extra:.2f} beyond age and "
                          f"{leader}: one per cluster is kept, test it in a bake-off experiment")
            elif extra >= STRONG_PARTIAL:
                decision = "DROP"
                reason = f"redundant with {leader} (|ρ| = {rho:.2f}) and unstable across cells: {evidence}"
            else:
                decision = "DROP"
                reason = f"redundant with {leader} (|ρ| = {rho:.2f}): adds only |partial ρ| {extra:.2f} beyond age and {leader}"
        else:
            if strong and signs_ok and size_ok:
                decision, reason = "KEEP", f"adds stable signal beyond age: {evidence}"
            elif weak and row["sign_agreement"] >= 0.5 and (signs_ok or size_ok):
                decision, reason = "MAYBE", f"partial evidence ({evidence}); worth a bake-off experiment"
            elif not weak:
                decision, reason = "DROP", f"little signal beyond age (|partial ρ| {row['max_partial']:.2f} < {WEAK_PARTIAL})"
            else:
                decision, reason = "DROP", f"unstable across cells: {evidence}"
        decisions.append(decision)
        reasons.append(reason)
        beyond.append(extra)
    return table.assign(beyond_leader=beyond, decision=decisions, reason=reasons)


def model_params() -> dict[str, dict]:
    """ridge / lgbm params from the committed reference experiments, so the comparison matches them."""
    folder = Path("configs/experiments")
    return {name: (yaml.safe_load((folder / f"{name}.yaml").read_text(encoding="utf-8")) or {}).get("params", {})
            if (folder / f"{name}.yaml").exists() else {} for name in ("ridge", "lgbm")}


def nested_selection_cv(args, config, data, features, set_of, set_cost, n_set, fold_selections) -> tuple[pd.DataFrame, dict]:
    """CV where the selection is redone on the training cells of each fold: held-out cells never choose features."""
    targets = available_targets(data)
    splits = make_splits(labelled_cells(data), config.get("split", {"kind": "loco"}))
    params = model_params()
    tracker = make_tracker({**config.get("tracker", {}), **({"kind": args.tracker} if args.tracker else {})})
    tracker.start()
    predictions, selection_cost = [], []
    try:
        for i, (train_cells, test_cells) in enumerate(splits):
            with tracker.measure(f"selection:fold{i}") as cost:
                fold = select_features(data[data["cell_id"].isin(train_cells)], features, set_of, set_cost, n_set)
            selection_cost.append(cost)
            keep = fold.loc[(fold["decision"] == "KEEP") & (fold["feature"] != "cycle"), "feature"].tolist()
            maybe = fold.loc[fold["decision"] == "MAYBE", "feature"].tolist()
            fold_selections.append({"fold": i, "test_cells": ",".join(test_cells), "keep": keep, "maybe": maybe})
            variants = {"all": features, "selected": ["cycle"] + keep, "selected+maybe": ["cycle"] + keep + maybe}
            for model in ("ridge", "lgbm"):
                experiment = {"name": model, "model": model, "params": params[model], "energy_repeats": None}
                for target in targets:
                    for variant, columns in variants.items():
                        fit = fit_and_predict(data, columns, target, experiment, train_cells, test_cells)
                        if fit:
                            predictions.append(fit["predictions"].assign(model=model, variant=variant, target=target,
                                                                         fold=i, n_features=len(columns)))
        # energy: one benchmark per (model, variant) on the first fold with that fold's selection, ~2 s of work each
        first = fold_selections[0]
        costs = {}
        for model in ("ridge", "lgbm"):
            for variant, columns in {"all": features, "selected": ["cycle"] + first["keep"],
                                     "selected+maybe": ["cycle"] + first["keep"] + first["maybe"]}.items():
                experiment = {"name": f"{variant}_{model}", "model": model, "params": params[model]}
                labelled = data[data["cell_id"].isin(splits[0][0]) & data[targets[0]].notna()]
                start = time.perf_counter()
                fit_model(experiment, targets[0], labelled, columns)
                experiment["energy_repeats"] = int(np.clip(np.ceil(ENERGY_BUDGET_S / max(time.perf_counter() - start, 1e-4)),
                                                           5, args.energy_repeats))
                costs[(model, variant)] = benchmark(data, columns, targets[0], experiment, *splits[0], tracker, args.energy_repeats)
    finally:
        tracker.stop()
    preds = pd.concat(predictions, ignore_index=True)
    rows = []
    for (model, variant, target), group in preds.groupby(["model", "variant", "target"], sort=False):
        cost = costs[(model, variant)]
        rows.append({"model": model, "features": variant, "target": target,
                     "n_features": f"{group.groupby('fold')['n_features'].first().min()}–{group.groupby('fold')['n_features'].first().max()}"
                     if group["n_features"].nunique() > 1 else str(group["n_features"].iloc[0]),
                     **macro_average(per_cell_scores(group[["cell_id", "y_true", "y_pred"]])),
                     "train_kWh": cost["train_kWh"], "train_wall_s": cost["train_wall_s"],
                     "infer_kWh_per_sample": cost["infer_kWh_per_sample"], "energy_repeats": cost["energy_repeats"]})
    overhead = {"selection_s_per_fold": float(np.mean([c["wall_s"] for c in selection_cost])),
                "selection_kWh_per_fold": float(np.mean([c["kWh"] for c in selection_cost])), "folds": len(splits)}
    (args.out / "cv").mkdir(parents=True, exist_ok=True)
    preds.to_csv(args.out / "cv" / "nested_predictions.csv", index=False)
    return pd.DataFrame(rows), overhead


def section_decision(rep: Report, args, config, data, columns, features, decisions, set_of, set_cost, n_set) -> dict:
    rep.section("8. Feature decision table")
    kept = decisions.loc[(decisions["decision"] == "KEEP") & (decisions["feature"] != "cycle"), "feature"].tolist()
    maybe = decisions.loc[decisions["decision"] == "MAYBE", "feature"].tolist()
    targets = available_targets(data)

    comparison, overhead, fold_selections = None, None, []
    if not args.skip_cv:
        comparison, overhead = nested_selection_cv(args, config, data, features, set_of, set_cost, n_set, fold_selections)
        n_folds = len(fold_selections)
        decisions["kept_in_folds"] = decisions["feature"].map(
            lambda f: "all" if f == "cycle" else f"{sum(f in s['keep'] for s in fold_selections)}/{n_folds}")
        decisions["maybe_in_folds"] = decisions["feature"].map(
            lambda f: "" if f == "cycle" else f"{sum(f in s['maybe'] for s in fold_selections)}/{n_folds}")
    shown = decisions[[c for c in ["feature", "set", "rho_SoH", "partial_SoH", "partial_RUL", "sign_agreement", "slope_cv",
                                   "cluster", "beyond_leader", "cost_s_per_feature", "kept_in_folds", "decision", "reason"]
                       if c in decisions]]
    decisions.to_csv(args.out / "feature_decisions.csv", index=False)
    (args.out / "feature_decisions.md").write_text(markdown_table(shown, 3) + "\n", encoding="utf-8")
    rep.text(f"Rule: at most one feature per redundancy cluster (the one with the highest mean |partial ρ| x sign "
             f"agreement, cheaper on near-ties); KEEP if |partial ρ| ≥ {STRONG_PARTIAL} on SoH or RUL, the pooled sign "
             f"holds in ≥ {STABLE_SIGNS:.0%} of cells on every target and per-cell slopes agree (CV ≤ {STABLE_CV}); "
             f"MAYBE for partial evidence, or for a cluster member that still adds |partial ρ| ≥ {STRONG_PARTIAL} beyond "
             f"age and the cluster's kept feature (column beyond_leader); DROP otherwise. cycle is always kept. "
             f"This table uses all labelled cells (it describes the dataset); kept_in_folds shows how often the same "
             f"rule, rerun on each CV training fold, keeps the feature. Result on all cells: {len(kept)} kept besides "
             f"cycle ({fmt_cells(kept)}), {len(maybe)} maybe, {int((decisions['decision'] == 'DROP').sum())} dropped.")
    rep.table(shown, "feature_decisions_report")

    selected_sets = [name for name, cols in columns.items() if any(c in kept for c in cols)] or list(columns)[:1]
    spec = {"model": "ridge", "features": selected_sets, "columns": kept, "target": targets, "params": model_params()["ridge"],
            "notes": f"written by src.eda on {datetime.now():%Y-%m-%d} from dataset '{config['dataset']}': KEEP features only"}
    args.experiment_out.parent.mkdir(parents=True, exist_ok=True)
    maybe_note = f"# MAYBE features (not selected, worth a bake-off experiment): {maybe}\n" if maybe else ""
    args.experiment_out.write_text(maybe_note + yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    rep.text(f"Selected experiment written to `{args.experiment_out.as_posix()}` (ridge, features {kept or 'cycle only'}): "
             f"run it with `python -m src.run cv --config <data config> --experiment {args.experiment_out.as_posix()}`.")
    if comparison is None:
        return {"kept": kept, "comparison": None, "finding": f"{len(kept)} feature(s) kept besides cycle ({fmt_cells(kept)})."}

    variants = [v for v in ("all", "selected", "selected+maybe") if v in set(comparison["features"])]
    if not any(s["maybe"] for s in fold_selections):  # identical to "selected": not worth a bar
        variants = [v for v in variants if v != "selected+maybe"]
        comparison = comparison[comparison["features"].isin(variants)]

    def value(model: str, variant: str, target: str, column: str = "mae") -> float:
        row = comparison[(comparison["model"] == model) & (comparison["features"] == variant) & (comparison["target"] == target)]
        return float(row[column].iloc[0]) if len(row) else np.nan

    def delta(model: str, target: str, variant: str, column: str = "mae") -> float:
        a, b = value(model, "all", target, column), value(model, variant, target, column)
        return b / a - 1 if a and not np.isnan(a) and not np.isnan(b) else np.nan

    def energy_text(change: float) -> str:
        return "n/a" if np.isnan(change) else ("comparable" if abs(change) < ENERGY_NOISE else f"{change:+.0%}")

    fig, axes = plt.subplots(1, len(targets) + 1, figsize=(4.6 * (len(targets) + 1), 4))
    width, x = 0.8 / len(variants), np.arange(2)
    shade = {"all": "0.7", "selected": OKABE_ITO[0], "selected+maybe": OKABE_ITO[1]}
    for ax, metric, label in [(axes[i], t, f"{t} MAE (macro over held-out cells; {'SoH fraction' if t == 'SoH' else 'cycles'})")
                              for i, t in enumerate(targets)] + [(axes[-1], "train_kWh", "training energy per fit (kWh)")]:
        for k, variant in enumerate(variants):
            values = [value(m, variant, targets[0] if metric == "train_kWh" else metric, "train_kWh" if metric == "train_kWh" else "mae")
                      for m in ("ridge", "lgbm")]
            n = comparison.loc[comparison["features"] == variant, "n_features"].iloc[0]
            ax.bar(x + (k - (len(variants) - 1) / 2) * width, values, width, color=shade[variant], edgecolor="0.25",
                   label=f"{variant} features ({n})")
        ax.set_xticks(x, ["ridge", "lgbm"])
        ax.set_xlabel("model")
        ax.set_ylabel(label)
        tidy(ax)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=len(variants), fontsize=8, frameon=False)

    verdicts, recommend = [], []
    for model in ("ridge", "lgbm"):
        changes = {t: delta(model, t, "selected") for t in targets}
        worse = {t: c for t, c in changes.items() if c > 0.02}
        change_text = ", ".join(f"{t} {c:+.0%}" for t, c in changes.items())
        if worse:
            why = (" Regularized Ridge already handles redundancy: its L2 penalty shares weight across correlated "
                   "features, so removing them only discards information." if model == "ridge" else
                   " LightGBM already picks features through its splits, so pre-selection adds nothing.")
            verdicts.append(f"For {model}, nested selection loses to all features ({change_text}).{why}")
            recommend.append(f"{model}: all features")
        else:
            verdicts.append(f"For {model}, nested selection matches or beats all features ({change_text}) with fewer "
                            f"features; training energy {energy_text(delta(model, targets[0], 'selected', 'train_kWh'))}.")
            recommend.append(f"{model}: selected features")
    soh = targets[0]
    titled(fig, f"Nested selection vs all {len(features)} features: {soh} MAE {delta('ridge', soh, 'selected'):+.0%} (ridge), "
                f"{delta('lgbm', soh, 'selected'):+.0%} (lgbm); use {', '.join(recommend)}")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    plus = ""
    if "selected+maybe" in variants:
        plus = (" With the MAYBE features added (also chosen per fold): "
                + "; ".join(f"{m} " + ", ".join(f"{t} {delta(m, t, 'selected+maybe'):+.0%}" for t in targets)
                            for m in ("ridge", "lgbm")) + ".")
    rep.text(f"Honest comparison: the selection rule above is rerun inside each of the {overhead['folds']} training folds "
             f"(nested), so the held-out cells never influence which features are chosen; the descriptive table above is "
             f"not used for scoring. " + " ".join(verdicts) + plus
             + f" Selection overhead: {overhead['selection_s_per_fold']:.2f} s per fold. Energy: about {ENERGY_BUDGET_S:g} s "
             f"of work per measurement; differences under ±{ENERGY_NOISE:.0%} are within run-to-run noise.")
    rep.table(comparison, "cv_comparison")
    folds = pd.DataFrame([{"fold": s["fold"], "test_cells": s["test_cells"], "keep": ", ".join(s["keep"]) or "-",
                           "maybe": ", ".join(s["maybe"]) or "-"} for s in fold_selections])
    rep.table(folds, "nested_fold_selection")
    rep.figure(fig, "cv_comparison", "Macro MAE per target and training energy per fit with all features (grey), the "
               "features selected inside each training fold (blue)" + (" and the fold's KEEP + MAYBE (orange)"
               if "selected+maybe" in variants else "") + ", for ridge and lgbm. Lower is better on every panel.")
    finding = (f"{len(kept)} feature(s) kept on all cells ({fmt_cells(kept)}). "
               + " ".join(v.split(".")[0] + "." for v in verdicts))
    return {"kept": kept, "comparison": comparison, "finding": finding}


# ---------------------------------------------------------------- driver
def run_eda(measurements: pd.DataFrame, targets: pd.DataFrame, config: dict, args) -> Path:
    started, timings = time.perf_counter(), {}
    rep = Report(args.out)
    m = measurements.assign(cell_id=measurements["cell_id"].astype(str))
    m = m.sort_values(["cell_id", "cycle", "time_s"], kind="stable").reset_index(drop=True)
    targets = targets.assign(cell_id=targets["cell_id"].astype(str))
    targets_rul, _ = drop_post_eol_rul(targets)  # same RUL cleaning as the training pipeline
    cells = sorted(m["cell_id"].unique())
    colors = cell_palette(cells)
    eol_soh = config.get("eol_soh")
    window = config.get("observable_window_s", DEFAULT_OBSERVABLE_WINDOW_S)
    per_cycle = cycle_table(m, targets)
    eol = eol_cycles(targets, eol_soh).to_dict()
    discharge = m[m["current_A"] < 0].groupby("cell_id")["current_A"].median().abs()
    temp = (m.groupby("cell_id")["ambient_C"].median() if "ambient_C" in m else m.groupby("cell_id")["temperature_C"].mean())
    conditions = {c: f"{temp.get(c, np.nan):.0f} °C, {discharge.get(c, np.nan):.1f} A" for c in cells}

    def step(name, fn, *a):
        t = time.perf_counter()
        out = fn(*a)
        timings[name] = time.perf_counter() - t
        print(f"[eda] {name}: {timings[name]:.1f} s")
        return out

    s1 = step("1 inventory", section_inventory, rep, m, targets, per_cycle, cells, colors, eol, conditions)
    s2 = step("2 quality", section_quality, rep, m, per_cycle, cells, colors)
    s3 = step("3 degradation", section_degradation, rep, per_cycle, cells, colors, conditions, eol, eol_soh)
    s4 = step("4 raw signals", section_raw_signals, rep, m, cells, colors, conditions, s3["lifetimes"], window)

    t = time.perf_counter()
    load_plugins()
    columns, set_cost, frames = {}, {}, []
    for name in FEATURE_SETS:  # each registered per-cycle set, timed separately for the cost column
        t_set = time.perf_counter()
        frame, cols = build_features(m, [name], window)
        set_cost[name] = time.perf_counter() - t_set
        columns.update(cols)
        frames.append(frame.set_index(["cell_id", "cycle"]))
    data = pd.concat(frames, axis=1).reset_index()
    data = data.merge(targets[["cell_id", "cycle", "SoH"]], on=["cell_id", "cycle"], how="left")
    data = data.merge(targets_rul[["cell_id", "cycle", "RUL"]], on=["cell_id", "cycle"], how="left")
    features = ["cycle"] + [c for cols in columns.values() for c in cols]
    set_of = {"cycle": "framework", **{c: name for name, cols in columns.items() for c in cols}}
    n_set = {name: len(cols) for name, cols in columns.items()}
    timings["features (build)"] = time.perf_counter() - t
    print(f"[eda] features built: {len(features)} from {list(columns)} in {timings['features (build)']:.1f} s")

    s5 = step("5 features vs targets", section_features, rep, data, features, cells, colors)
    s6 = step("6 redundancy", section_redundancy, rep, data, features)
    s7 = step("7 stability", section_stability, rep, data, features, cells, colors, s5["per_cell"], s5["corr"])
    decisions = decide(data, features, s5["corr"], s7["stability"], s6["cluster_of"], s6["corr"], set_of, set_cost, n_set)
    s8 = step("8 decision + nested cv", section_decision, rep, args, config, data, columns, features, decisions,
              set_of, set_cost, n_set)

    total = time.perf_counter() - started
    header = [f"# EDA report: {config['dataset']}", "",
              f"Generated {datetime.now():%Y-%m-%d %H:%M} by `python -m src.eda` at commit {git_hash()}; "
              f"{len(cells)} cells, {len(features)} features ({', '.join(columns)}); runtime {total:.0f} s "
              f"({', '.join(f'{k} {v:.1f} s' for k, v in timings.items())}).", "",
              "## Key findings", ""]
    header += [f"- **{name}.** {s['finding']}" for name, s in (("Inventory", s1), ("Quality", s2), ("Degradation", s3),
                                                               ("Raw signals", s4), ("Features", s5), ("Redundancy", s6),
                                                               ("Stability", s7), ("Selection", s8))]
    path = rep.write(header)
    print(f"[eda] report -> {path} ({rep.n_figures} figures), total {total:.1f} s")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path, help="data config (.json or .yaml)")
    parser.add_argument("--out", required=True, type=Path, help="output folder, e.g. results/eda/<dataset>/")
    parser.add_argument("--experiment-out", type=Path,
                        help="where to write the KEEP-features experiment (default: <out>/eda_selected.yaml, git-excluded)")
    parser.add_argument("--energy-repeats", type=int, default=200,
                        help="max fits per energy measurement in the cv comparison (fewer for slow models: ~2 s of work)")
    parser.add_argument("--tracker", help="tracker kind for the cv comparison (codecarbon | none | module:Class)")
    parser.add_argument("--skip-cv", action="store_true", help="skip the all-vs-selected cross-validation")
    args = parser.parse_args()
    args.experiment_out = args.experiment_out or args.out / "eda_selected.yaml"  # results/ is excluded: tree stays clean
    config = read_config(args.config)
    args.out.mkdir(parents=True, exist_ok=True)
    measurements, targets = load(config)
    run_eda(measurements, targets, config, args)


if __name__ == "__main__":
    main()
