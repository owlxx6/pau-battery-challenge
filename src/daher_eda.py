"""Exploration of the Daher starter kit and of train.parquet. Exploration only: no model is trained here.

    python -m src.daher_eda --data data/raw/daher/train.parquet --out results/daher_eda/
        [--kit <starter kit folder>] [--baseline name=report.json ...]

Writes into --out: report.txt (sections 0-8), open_questions.txt (for the organizers), contract.txt (proposed
history/predict contract), figures/*.png (150 dpi) and tables/*.csv. Only pandas, numpy, scipy and matplotlib are used.
The raw data stays where it is (data/ is git-excluded); nothing from the data is written outside --out.

The official evaluation protocol is re-implemented here (evaluation_pairs) only to describe the task: it mirrors the
organizers' evaluate_future_soh.py (origin every `stride` rows, targets every `stride` rows after the origin).
"""
import argparse
import hashlib
import json
import textwrap
import time
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist

matplotlib.use("Agg")  # files only
import matplotlib.pyplot as plt  # noqa: E402

DPI = 150
STRIDE = 8                 # default origin and target stride of the organizers' evaluator
OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#000000", "#F0E442"]
EARLY_FRAC = 0.15          # the first 15% of a cell's EFC range is the "start"; the knee is searched after it
FAST_START_RATIO = 2.0     # fast start: start fade rate at least this multiple of the rest-of-life rate
KNEE_RATIO = 1.5           # knee: fade rate after the breakpoint / before it
KNEE_REL = 0.5             # and rate after - rate before at least this share of the cell's average fade rate (scale-free)
KNEE_GAIN = 0.25           # and at least this share of the single-line squared error removed by the breakpoint
MIN_CU_SHAPE = 8           # checkpoints needed before a curve shape is classified
MIN_ROWS_SHAPE = 100
RECOVERY_PTS = 0.5         # SoH rising by more than this between two check-ups counts as a recovery
CUMULATIVE = ["EFC", "age_days", "high_soc_hours_cumulative", "hot_hours_cumulative", "cold_hours_cumulative",
              "high_c_rate_hours_cumulative"]
IDENTITY = ["cell_id", "domain_id", "point_index"]

COLUMN_MEANING = {
    "cell_id": "pseudonymised cell id", "domain_id": "opaque id of the source corpus (use for validation groups)",
    "point_index": "position in the merged series before the PCHIP filter (gaps possible)",
    "soh_pct": "TARGET: SoH interpolated (PCHIP between check-ups), in %", "EFC": "cumulative equivalent full cycles at the end of the summary",
    "age_days": "cumulative calendar age, days", "delta_EFC": "EFC added during the summary", "duration_hours": "summary duration, hours",
    "v_mean": "mean voltage, V", "v_std": "voltage standard deviation, V", "i_mean": "mean current, A", "i_std": "current standard deviation, A",
    "i_rms": "RMS current, A", "t_mean": "mean temperature, degC", "t_min": "minimum temperature, degC", "t_max": "maximum temperature, degC",
    "t_delta": "temperature change over the summary, degC", "soc_mean": "mean state of charge, fraction", "soc_std": "SoC standard deviation, fraction",
    "soc_delta": "SoC change over the summary, fraction", "rest_fraction": "share of the summary spent at rest",
    "charge_Ah": "charge throughput, Ah", "discharge_Ah": "discharge throughput, Ah", "max_rest_hours": "longest rest in the summary, hours",
    "high_soc_hours_cumulative": "cumulative hours at high SoC", "hot_hours_cumulative": "cumulative hours in hot conditions",
    "cold_hours_cumulative": "cumulative hours in cold conditions", "high_c_rate_hours_cumulative": "cumulative hours at high C-rate",
    "has_cu": "a check-up (CU) is available at the end of this summary", "soh_last_cu": "SoH at the last available CU, %",
    "EFC_last_cu": "EFC of that CU",
}

KIT_NOTES = {
    "for_students/DOCUMENTATION_ETUDIANTS_v2.md": (
        "Brief (French). Task: forecast a cell's SoH (%) at future EFC from the summaries up to an origin; documents the 27 features, the\n"
        "load_model/predict interface and the score (macro-cell MAE in SoH points). Slots Sat 20:00 and Sun 09:00, code Sun 12:00, defence Sun 15:00."),
    "for_students/evaluate_future_soh.py": (
        "OFFICIAL SCORER. Reads test.parquet + schema.json from --data-dir, runs the submission as a worker process (load_model once, deepcopy\n"
        "per cell), sends the history incrementally, asks predictions every 8 rows at +8, +16, ... rows (as EFC). Out: MAE per cell, mean over\n"
        "cells, per domain, prediction seconds, n_origins, n_pairs (report json)."),
    "for_students/evaluate_submissions.py": (
        "Batch runner: per folder in submissions/ it builds a venv (system site packages), pip installs requirements.txt (binary wheels only),\n"
        "runs the scorer (1 h timeouts) and writes classement.csv ranked by MAE and by inference time. Needs test.parquet next to it."),
    "for_students/schema.json": (
        "Data contract: the 27 feature names in order (= history_df columns at inference), the 3 metadata columns, target soh_pct in %,\n"
        "efc_per_step 1.0, and the server-only files (test.parquet, cell_split_audit, cell_id_key)."),
    "for_students/train.parquet": (
        "Only data shipped: 148,218 rows x 31 columns, 131 cells, 3 domains. No test file: the examiners keep it, so the scorer cannot run\n"
        "as shipped, only on a validation set carved from whole train cells."),
    "for_students/submissions/mean_rate/submission.py": (
        "Baseline: SoH = SoH of the last check-up - rate x (target EFC - EFC of that check-up), one global rate (points per EFC),\n"
        "100 at EFC 0 without check-up. In: history_df, target_efc. Out: 1-D array of SoH in %. Unbounded: from a 100 % anchor it goes below 0 after\n"
        "~1,270 EFC (100 / 0.0787)."),
    "for_students/submissions/mean_rate/weights.json": ("The single fitted number: rate_points_per_efc = 0.0786612 (mean of per-cell mean fade rates; reproduced "
                                                          "exactly with their formula on all 131 train cells, so it was fitted on every cell)."),
    "for_students/train_mean_rate.py": (
        "Fits that rate: mean over cells of the mean of -dSoH/dEFC on the PCHIP series; writes weights.json. Windows bug: the final print of\n"
        "an arrow character raises UnicodeEncodeError on a cp1252 console, after the file is written (use PYTHONIOENCODING=utf-8)."),
    "for_students/submissions/gru_simple/submission.py": (
        "GRU baseline: encodes the last 32 rows of 11 features (EFC, age, delta_EFC, v_mean, i_rms, t_mean, soc_mean, rest_fraction, has_cu,\n"
        "soh_last_cu, EFC_last_cu), adds a log-horizon input, small MLP head -> SoH in %. Needs torch (not installed here)."),
    "for_students/train_gru_simple.py": (
        "Trains that GRU: 128 random (origin, target) pairs per cell, 3 epochs, L1 loss, median/scale normalisation on train; writes\n"
        "weights.pt. Imports submissions.gru_simple.submission (needs the kit folder on sys.path)."),
    "for_students/submissions/gru_simple/weights.pt": "GRU weights + normalisation buffers (25 kB).",
    "for_students/submissions/gru_simple/requirements.txt": "numpy, torch.",
    "for_students/submissions/mean_rate/requirements.txt": "numpy.",
}

OVERLAP = [
    ("src/metrics.py: MAE per cell, macro over cells", "evaluate_future_soh.py: same macro-cell MAE, on (origin, target) pairs, in points",
     "use THEIRS for every official number; keep ours only for analysis"),
    ("src/load.py + src/adapters/", "none (their code is pd.read_parquet)", "ours is needed: nothing to reuse"),
    ("src/splits.py: leave-one-cell-out, group k-fold, fixed cells", "none; the brief suggests whole-cell holdouts and domain_id groups",
     "keep ours; a domain holdout is the 'fixed' split with that domain's cells"),
    ("src/submission.py + run.py predict (CSV, joblib)", "submission.py with load_model()/predict(): a Python interface, no CSV",
     "ours is obsolete for this challenge"),
    ("src/energy.py (kWh, gCO2)", "only cumulative prediction seconds", "keep ours (jury criterion); measure around predict() locally"),
    ("src/curve.py, src/cascade.py, src/eda.py", "none", "ours; curve is reusable as is (domain_id as condition_column)"),
]


# ---------------------------------------------------------------- report and figure helpers
class Report:
    """Plain-text report: paragraphs, tables, figure references; figures saved as 150 dpi PNG with a caption."""

    def __init__(self, out: Path):
        self.out, self.lines, self.n_figures = out, [], 0
        (out / "figures").mkdir(parents=True, exist_ok=True)
        (out / "tables").mkdir(parents=True, exist_ok=True)

    def section(self, title: str) -> None:
        self.lines += ["", title, "=" * len(title)]

    def para(self, text: str) -> None:
        self.lines += [textwrap.fill(text, 118), ""]

    def raw(self, text: str) -> None:
        self.lines += [text, ""]

    def table(self, df: pd.DataFrame, name: str | None = None, digits: int = 3) -> None:
        if name:
            df.to_csv(self.out / "tables" / f"{name}.csv", index=False)
        with pd.option_context("display.width", 200, "display.max_columns", 30, "display.max_colwidth", 60,
                               "display.float_format", lambda v: f"{v:.{digits}g}"):
            self.lines += [df.to_string(index=False), ""]

    def figure(self, fig, name: str, caption: str) -> None:
        self.n_figures += 1
        path = self.out / "figures" / f"{self.n_figures:02d}_{name}.png"
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
        plt.close(fig)
        self.lines += [textwrap.fill(f"[figure {self.n_figures}] figures/{path.name}: {caption}", 118, subsequent_indent="    "), ""]


def short(domain: str) -> str:
    return domain.removeprefix("domain_")[:4]


def domain_colors(d: pd.DataFrame) -> dict[str, str]:
    order = d.groupby("domain_id").cell_id.nunique().sort_values(ascending=False).index
    return {dom: OKABE_ITO[i % len(OKABE_ITO)] for i, dom in enumerate(order)}


def tidy(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)


def titled(fig, title: str) -> None:
    fig.suptitle(textwrap.fill(title, 100), fontsize=11)


def domain_legend(fig, colors: dict[str, str], counts: pd.Series, extra=None, **kwargs) -> None:
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", linestyle="", color=c, label=f"domain {short(dom)} ({counts.get(dom, 0)} cells)")
               for dom, c in colors.items()] + list(extra or [])
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 5), fontsize=8, frameon=False, **kwargs)


# ---------------------------------------------------------------- data
def load_train(path: Path) -> pd.DataFrame:
    d = pd.read_parquet(path)
    return d.sort_values(["cell_id", "point_index"], kind="stable").reset_index(drop=True)


def load_features(path: Path, d: pd.DataFrame) -> list[str]:
    schema = path.with_name("schema.json")
    if schema.exists():
        features = json.loads(schema.read_text(encoding="utf-8-sig"))["features"]
    else:
        features = [c for c in d.columns if c not in IDENTITY + ["soh_pct"]]
    missing = [c for c in features if c not in d.columns]
    if missing:
        raise SystemExit(f"features missing from the data: {missing}")
    return features


def cu_table(d: pd.DataFrame) -> pd.DataFrame:
    """One row per check-up (CU): the (EFC_last_cu, soh_last_cu) pairs seen in a cell, ordered by EFC."""
    cu = (d.drop_duplicates(["cell_id", "EFC_last_cu", "soh_last_cu"])[["cell_id", "domain_id", "EFC_last_cu", "soh_last_cu"]]
          .sort_values(["cell_id", "EFC_last_cu"]).reset_index(drop=True))
    by = cu.groupby("cell_id")
    cu["gap_efc"] = by["EFC_last_cu"].diff()
    cu["dsoh"] = by["soh_last_cu"].diff()
    return cu


def evaluation_pairs(efc: np.ndarray, stride: int = STRIDE) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """The organizers' protocol on one cell: origin rows (every `stride` rows) that have at least one target, the
    horizons (EFC target - EFC origin) of their targets (rows origin+stride, origin+2*stride, ... with EFC > origin's),
    and the target counts per origin."""
    n, origins, horizons = len(efc), [], []
    for origin in range(0, n, stride):
        targets = np.arange(origin + stride, n, stride)
        targets = targets[efc[targets] > efc[origin]]
        if targets.size:
            origins.append(origin)
            horizons.append(efc[targets] - efc[origin])
    return np.array(origins, dtype=int), horizons, np.array([h.size for h in horizons], dtype=int)


def two_segment(x: np.ndarray, y: np.ndarray, margin: int) -> dict:
    """Best two-segment linear fit by squared error (prefix sums, O(n)). Rates are SoH points lost per EFC."""
    n = len(x)
    sums = [np.r_[0.0, np.cumsum(v)] for v in (x, y, x * x, x * y, y * y)]

    def fit(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m = (hi - lo).astype(float)
        sx, sy, sxx, sxy, syy = (s[hi] - s[lo] for s in sums)
        var, cov = sxx - sx * sx / m, sxy - sx * sy / m
        slope = np.divide(cov, var, out=np.zeros_like(cov), where=var > 1e-12)
        return slope, (syy - sy * sy / m) - slope * cov

    k = np.arange(margin, n - margin + 1)
    s1, e1 = fit(np.zeros_like(k), k)
    s2, e2 = fit(k, np.full_like(k, n))
    _, e0 = fit(np.array([0]), np.array([n]))
    best = int(np.argmin(e1 + e2))
    gain = float(1 - (e1[best] + e2[best]) / e0[0]) if e0[0] > 1e-12 else 0.0
    return {"break_efc": float(x[k[best]]), "rate_before": float(-s1[best]), "rate_after": float(-s2[best]), "gain": gain}


def shape_profile(efc: np.ndarray, soh: np.ndarray) -> dict:
    """Scale-free shape descriptors of one cell: average fade rate, fast start (first EFC_FRAC of the range vs the rest) and a
    knee (best two-segment fit searched AFTER the start, so a fast start is not mistaken for a break). Rates: SoH points per EFC."""
    span = float(efc[-1] - efc[0])
    overall = float((soh[0] - soh[-1]) / span) if span > 0 else 0.0
    cut = int(np.searchsorted(efc, efc[0] + EARLY_FRAC * span))
    cut = min(max(cut, 2), len(efc) - 12)
    early = float((soh[0] - soh[cut]) / max(efc[cut] - efc[0], 1e-9))
    rest = float((soh[cut] - soh[-1]) / max(efc[-1] - efc[cut], 1e-9))
    tail = two_segment(efc[cut:], soh[cut:], margin=max(10, (len(efc) - cut) // 10))
    fast_start = early >= FAST_START_RATIO * max(rest, 1e-9)
    knee = (tail["gain"] >= KNEE_GAIN and tail["rate_after"] >= KNEE_RATIO * max(tail["rate_before"], 1e-9)
            and tail["rate_after"] - tail["rate_before"] >= KNEE_REL * overall)
    label = "knee + fast start" if knee and fast_start else "knee" if knee else "fast start" if fast_start else "near-linear"
    return {"overall_rate": overall, "early_rate": early, "rest_rate": rest, **tail, "shape": label}


def farthest_points(z: np.ndarray, candidates: np.ndarray, k: int) -> list[int]:
    """Deterministic spread: start from the candidate closest to the centre, then repeatedly add the farthest one."""
    chosen = [int(candidates[np.argmin(np.linalg.norm(z[candidates] - z[candidates].mean(axis=0), axis=1))])]
    while len(chosen) < min(k, len(candidates)):
        distance = cdist(z[candidates], z[chosen]).min(axis=1)
        chosen.append(int(candidates[int(np.argmax(distance))]))
    return chosen


# ---------------------------------------------------------------- section 0: kit
def section_kit(rep: Report, kit: Path | None, baselines: dict[str, Path]) -> list[str]:
    rep.section("0. THE KIT")
    if kit and kit.exists():
        rows = []
        for path in sorted(p for p in kit.rglob("*") if p.is_file()):
            relative = path.relative_to(kit).as_posix()
            rows.append({"file": relative, "bytes": path.stat().st_size,
                         "sha256": hashlib.sha256(path.read_bytes()).hexdigest()[:12],
                         "note": "bytecode: ignored, never run" if path.suffix == ".pyc" else ""})
        rep.table(pd.DataFrame(rows), "kit_files")
    else:
        rep.para("(kit folder not given: file listing skipped)")
    for name, note in KIT_NOTES.items():
        rep.raw(f"{name}\n    " + note.replace("\n", "\n    "))
    rep.para("Reading of the scorer, exactly: per cell, rows sorted by point_index; origins are rows 0, 8, 16, ...; for each origin the targets "
             "are rows origin+8, origin+16, ... up to the END of the series, kept only if their EFC exceeds the origin's EFC; the model receives "
             "history_df = the 27 feature columns of rows 0..origin (no cell_id, domain_id, point_index or soh_pct) and the ABSOLUTE target EFC "
             "values, and returns SoH in PERCENT (90.0 = 90 %), one finite value per target, in the same order. Error = |prediction - soh_pct| "
             "(the PCHIP series), averaged over the pairs of a cell, then over cells (macro), in SoH points; also reported per domain, with the "
             "cumulative prediction time.")
    if baselines:
        rows = []
        for name, path in baselines.items():
            report = json.loads(path.read_text(encoding="utf-8"))
            rows.append({"run": name, "MAE_macro_pts": report["mae_macro_cell_pts"], "cells": report["n_cells"], "origins": report["n_origins"],
                         "pairs": report["n_pairs"], "predict_s": report["inference_seconds"],
                         **{f"MAE_{short(k)}": v for k, v in report["mae_by_domain_pts"].items()}})
        rep.raw("Baseline mean_rate, run through THEIR unmodified scorer on validation sets made of whole train cells (the kit has no test.parquet, so "
                "'as shipped' is impossible; v1 = 20% of the cells of each domain held out, v2 = train on the big domain only and score the two small ones):")
        rep.table(pd.DataFrame(rows), "baseline_runs", digits=4)
        spreads = []
        for row in rows:
            by_domain = {k: v for k, v in row.items() if k.startswith("MAE_") and k != "MAE_macro_pts" and pd.notna(v)}
            if len(by_domain) > 1:
                low, high = min(by_domain, key=by_domain.get), max(by_domain, key=by_domain.get)
                spreads.append(f"{row['run']}: {by_domain[low]:.1f} pts on {low[4:]} to {by_domain[high]:.1f} on {high[4:]}")
        if spreads:
            rep.para("The error of the same one-parameter model depends strongly on the domain (" + "; ".join(spreads) + "): a single global fade "
                     "rate cannot suit conditions this different, and the per-domain score the server reports will show it.")
    rep.raw("Overlap between their kit and our modules (reuse the official protocol where they define it):")
    rep.table(pd.DataFrame(OVERLAP, columns=["our module", "their equivalent", "decision"]))
    finding = "The kit holds one data file and no test file: their scorer is the official protocol and cannot run as shipped (only on whole train cells held out)."
    if baselines:
        best = {r["run"]: r["MAE_macro_pts"] for r in rows}
        finding += " mean_rate scores " + ", ".join(f"{v:.1f} pts ({k})" for k, v in best.items()) + "; torch is missing, so gru_simple was not run."
    return [finding]


# ---------------------------------------------------------------- section 1: inventory
def section_inventory(rep: Report, d: pd.DataFrame, features: list[str], colors) -> list[str]:
    rep.section("1. INVENTORY")
    miss = d.isna().sum()
    role = {c: ("input (schema.features)" if c in features else "metadata, server-side" if c in IDENTITY else "target, score-only" if c == "soh_pct" else "?")
            for c in d.columns}
    numeric = d.select_dtypes(include=["number", "bool"]).astype(float)
    inv = pd.DataFrame({"column": d.columns, "dtype": [str(t) for t in d.dtypes], "role": [role[c] for c in d.columns],
                        "n_missing": miss.to_numpy(), "n_unique": d.nunique().to_numpy(),
                        "min": [numeric[c].min() if c in numeric else np.nan for c in d.columns],
                        "median": [numeric[c].median() if c in numeric else np.nan for c in d.columns],
                        "max": [numeric[c].max() if c in numeric else np.nan for c in d.columns],
                        "meaning": [COLUMN_MEANING.get(c, "") for c in d.columns]})
    rep.table(inv.drop(columns="meaning"), "inventory")
    rep.raw("Meaning of the columns:\n" + "\n".join(f"  {c:<30s} {COLUMN_MEANING.get(c, '')}" for c in d.columns))
    efc_step = d.groupby("cell_id")["EFC"].diff()
    point_gap = d.groupby("cell_id")["point_index"].diff()
    constant = [c for c in d.columns if d[c].nunique() == 1]
    finite = np.isfinite(numeric.to_numpy()).all()
    facts = (f"Shape {d.shape[0]:,} rows x {d.shape[1]} columns = 3 identity columns (cell_id, domain_id, point_index), the target soh_pct (%) "
             f"and the {len(features)} schema features (EFC ... EFC_last_cu). Missing values: {int(miss.sum())}; infinite values: "
             f"{'none' if finite else 'present'}; constant columns: {', '.join(constant) or 'none'}. Key (cell_id, point_index) is unique: "
             f"{not d.duplicated(['cell_id', 'point_index']).any()}; consecutive point_index differ by 1 in {(point_gap == 1).mean():.1%} of the "
             f"steps; EFC does not increase between {int((efc_step <= 0).sum())} consecutive rows (equal EFC). id columns: cell_id "
             f"({d.cell_id.nunique()} values), domain_id ({d.domain_id.nunique()} values), point_index (row position inside the cell, "
             f"starts at {int(d.groupby('cell_id').point_index.min().min())}-{int(d.groupby('cell_id').point_index.min().max())}).")
    rep.para(facts)
    if "has_cu" in d and d["has_cu"].all():
        rep.para("has_cu is True on every training row and soh_last_cu / EFC_last_cu are never missing, although the brief says they are "
                 "missing before the first check-up: every training cell already starts at its first check-up, so the missing-anchor case "
                 "never appears in training (open question 3).")
    counts = d.groupby("domain_id").cell_id.nunique()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    order = list(colors)
    axes[0].bar([short(x) for x in order], [counts[x] for x in order], color=[colors[x] for x in order])
    for i, x in enumerate(order):
        axes[0].text(i, counts[x], str(counts[x]), ha="center", va="bottom")
    axes[0].set_xlabel("domain (opaque id, first 4 characters)")
    axes[0].set_ylabel("cells (count)")
    rows = d.groupby(["domain_id", "cell_id"]).size()
    rng = np.random.default_rng(0)
    for i, x in enumerate(order):
        values = rows.loc[x].to_numpy()
        axes[1].scatter(i + rng.uniform(-0.18, 0.18, len(values)), values, s=14, color=colors[x], alpha=0.8)
    axes[1].set_yscale("log")
    axes[1].set_xticks(range(len(order)), [short(x) for x in order])
    axes[1].set_xlabel("domain")
    axes[1].set_ylabel("rows per cell (count, log scale)")
    for ax in axes:
        tidy(ax)
    titled(fig, f"{d.cell_id.nunique()} cells in {len(order)} domains ({' / '.join(str(counts[x]) for x in order)}); a cell has between "
                f"{rows.min():,} and {rows.max():,} rows")
    fig.tight_layout()
    rep.figure(fig, "inventory", "Cells per domain (left) and rows per cell (right, one dot per cell). One row is about one EFC, so a cell's "
               "row count is roughly its length in cycles.")
    return [f"{d.shape[0]:,} rows x {d.shape[1]} columns, no missing value, {d.cell_id.nunique()} cells in {len(order)} domains; the kit has no test file."]


# ---------------------------------------------------------------- section 2: cells
def section_cells(rep: Report, d: pd.DataFrame, cu: pd.DataFrame, colors) -> tuple[pd.DataFrame, list[str]]:
    rep.section("2. CELLS")
    g = d.groupby("cell_id", sort=True)
    cells = pd.DataFrame({"domain_id": g.domain_id.first(), "rows": g.size(), "efc_max": g.EFC.max(), "age_days": g.age_days.max(),
                          "soh_first": g.soh_pct.first(), "soh_last": g.soh_pct.last(), "soh_min": g.soh_pct.min(),
                          "n_cu": cu.groupby("cell_id").size()})
    cells.reset_index().to_csv(rep.out / "tables" / "cells.csv", index=False)
    per_domain = cells.groupby("domain_id").agg(cells=("rows", "size"), rows_total=("rows", "sum"), rows_median=("rows", "median"),
                                                 rows_max=("rows", "max"), efc_max_median=("efc_max", "median"),
                                                 age_days_median=("age_days", "median"), soh_last_median=("soh_last", "median"),
                                                 cus_median=("n_cu", "median")).reset_index()
    per_domain["domain_id"] = per_domain["domain_id"].map(short)
    rep.table(per_domain, "cells_per_domain")
    sizes = " + ".join(f"{n}" for n in per_domain.sort_values("cells", ascending=False)["cells"])
    above = int((cells.soh_last > 80).sum())
    below = len(cells) - above
    rep.para(f"{len(cells)} trajectories = {sizes} cells in the three domains: '115 + 10 + 6' is the number of CELLS per domain in train.parquet. "
             f"{below} of {len(cells)} cells end below 80 % SoH (median final SoH {cells.soh_last.median():.0f} %, lowest {cells.soh_min.min():.0f} %): "
             f"the trajectories cover most of the useful life and run well past a typical 80 % end-of-life threshold.")
    rep.para("'131 trajectories for 228 cells' cannot be settled from this kit. Two readings, both UNVERIFIED: (a) 228 = 131 public train cells "
             "+ 97 hidden test cells (the scorer reports a per-domain score, so the test has domains); (b) 228 = 76 conditions x 3 replicates "
             "(see section 5: the number of condition groups cannot be recovered from the data). Open question 1.")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for dom, c in colors.items():
        sub = cells[cells.domain_id == dom]
        ax.scatter(sub.efc_max, sub.soh_last, s=22, color=c, alpha=0.85, label=f"domain {short(dom)} ({len(sub)} cells)")
    ax.axhline(80, color="0.4", linestyle="--", lw=1, label="80 % SoH")
    ax.set_xscale("log")
    ax.set_xlabel("last EFC of the cell (log scale)")
    ax.set_ylabel("SoH at the last row (%)")
    ax.legend(fontsize=8, frameon=False)
    tidy(ax)
    titled(fig, f"{below} of {len(cells)} cells are aged below 80 % SoH (median final SoH {cells.soh_last.median():.0f} %): trajectories run well past a typical end of life")
    fig.tight_layout()
    rep.figure(fig, "cells_end_of_life", "How far each cell was aged (last EFC) and where its SoH ended (last row, PCHIP target).")
    return cells, [f"{len(cells)} cells = 115 + 10 + 6 per domain; {below} end below 80 % SoH (median final {cells.soh_last.median():.0f} %, lowest "
                   f"{cells.soh_min.min():.0f} %); 228 vs 131 is not explained by the kit."]


# ---------------------------------------------------------------- section 3: checkpoints
def section_checkpoints(rep: Report, d: pd.DataFrame, cu: pd.DataFrame, cells: pd.DataFrame, colors) -> list[str]:
    rep.section("3. SoH CHECKPOINTS (check-ups, CU)")
    gaps = cu["gap_efc"].dropna()
    per_cell = cu.groupby("cell_id").agg(n_cu=("EFC_last_cu", "size"), gap_median=("gap_efc", "median"), gap_max=("gap_efc", "max"))
    stale = (d["EFC"] - d["EFC_last_cu"])
    quantiles = [0.05, 0.25, 0.5, 0.75, 0.95]
    table = pd.DataFrame({"": ["CUs per cell", "EFC between two CUs", "EFC since the last CU (all rows)"],
                          **{f"p{int(q * 100)}": [per_cell.n_cu.quantile(q), gaps.quantile(q), stale.quantile(q)] for q in quantiles},
                          "max": [per_cell.n_cu.max(), gaps.max(), stale.max()]})
    rep.table(table, "checkpoints")
    by_domain = cu.groupby("domain_id").agg(cus=("EFC_last_cu", "size"), gap_median=("gap_efc", "median"), gap_p95=("gap_efc", lambda s: s.quantile(0.95)))
    by_domain["cus_per_cell_median"] = per_cell.join(cells.domain_id).groupby("domain_id").n_cu.median()
    by_domain.index = by_domain.index.map(short)
    rep.table(by_domain.reset_index(), "checkpoints_by_domain")
    regular = float((per_cell.gap_max / per_cell.gap_median.replace(0, np.nan) < 2).mean())
    rep.para(f"A check-up is a (EFC_last_cu, soh_last_cu) pair; cells have {int(per_cell.n_cu.min())} to {int(per_cell.n_cu.max())} of them "
             f"(median {per_cell.n_cu.median():.0f}), spaced {gaps.median():.0f} EFC apart at the median (5th-95th percentile "
             f"{gaps.quantile(0.05):.0f}-{gaps.quantile(0.95):.0f}). Between two check-ups the SoH is NOT measured: soh_pct there is a PCHIP "
             f"interpolation that uses the next check-up. At a typical row the last check-up is {stale.median():.0f} EFC old (95th percentile "
             f"{stale.quantile(0.95):.0f}); {regular:.0%} of the cells have a near-regular schedule (largest gap < 2x the median gap).")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    top = float(gaps.quantile(0.995))
    edges = np.geomspace(max(gaps.min(), 1), top, 40)
    for dom, c in colors.items():
        axes[0].hist(cu.loc[cu.domain_id == dom, "gap_efc"].dropna().clip(upper=top), bins=edges, color=c, alpha=0.6, label=f"domain {short(dom)}")
        axes[1].hist(per_cell.join(cells.domain_id).query("domain_id == @dom").n_cu, bins=np.arange(0, per_cell.n_cu.max() + 4, 3), color=c, alpha=0.6)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("EFC between two consecutive CUs (log scale)")
    axes[0].set_ylabel("check-up intervals (count)")
    axes[0].legend(fontsize=8, frameon=False)
    axes[1].set_xlabel("check-ups per cell (count)")
    axes[1].set_ylabel("cells (count)")
    for dom, c in colors.items():
        values = stale[d.domain_id == dom].clip(upper=stale.quantile(0.995))
        axes[2].hist(values, bins=60, color=c, alpha=0.6)
    axes[2].set_xlabel("EFC since the last CU, at every row")
    axes[2].set_ylabel("rows (count)")
    for ax in axes:
        tidy(ax)
    titled(fig, f"Check-ups come every {gaps.median():.0f} EFC at the median ({int(per_cell.n_cu.min())}-{int(per_cell.n_cu.max())} per cell); "
                f"the last known SoH is {stale.median():.0f} EFC old at a typical row")
    fig.tight_layout()
    rep.figure(fig, "checkpoints", "Left: EFC gap between consecutive check-ups, by domain. Middle: check-ups per cell. Right: age of the "
               "last check-up (EFC since it) over all rows, i.e. how stale the anchor is.")
    return [f"{int(per_cell.n_cu.min())}-{int(per_cell.n_cu.max())} CUs per cell (median {per_cell.n_cu.median():.0f}), {gaps.median():.0f} EFC apart "
            f"at the median; the anchor is {stale.median():.0f} EFC old at a typical row."]


# ---------------------------------------------------------------- section 4: prediction task
def section_task(rep: Report, d: pd.DataFrame, colors, cells: pd.DataFrame) -> tuple[list[str], dict]:
    rep.section("4. PREDICTION TASK (protocol of the scorer, stride 8, replayed on the 131 train cells)")
    rep.para("The replay below is my re-implementation of their loop (evaluation_pairs). Check done when this module was written: on the two local "
             "validation sets (v1: 26 cells, v2: 16 cells) it gives the same n_origins and n_pairs as their scorer (4137 / 561,292 and 2227 / 208,694).")
    pair_rows, horizon_parts, weight_parts, stale_origin, per_origin_parts = [], [], [], [], []
    for cell, g in d.groupby("cell_id", sort=True):
        efc = g["EFC"].to_numpy(float)
        stale = (g["EFC"] - g["EFC_last_cu"]).to_numpy(float)
        origins, horizons, counts = evaluation_pairs(efc)
        n_pairs = int(counts.sum())
        pair_rows.append({"cell_id": cell, "domain_id": g.domain_id.iloc[0], "rows": len(g), "origins": len(origins), "pairs": n_pairs,
                          "horizon_max": float(max((h.max() for h in horizons), default=0.0))})
        if n_pairs:
            horizon_parts.append(np.concatenate(horizons))
            weight_parts.append(np.full(n_pairs, 1.0 / n_pairs))  # weight of one pair in the macro-cell mean (before the 1/N of cells)
            stale_origin.append(stale[origins])
            per_origin_parts.append(counts)
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(rep.out / "tables" / "evaluation_pairs_per_cell.csv", index=False)
    horizon, weight = np.concatenate(horizon_parts), np.concatenate(weight_parts)
    weight = weight / weight.sum()
    per_origin = np.concatenate(per_origin_parts)
    origin_stale = np.concatenate(stale_origin)

    def weighted_quantile(q: float) -> float:
        order = np.argsort(horizon)
        cumulative = np.cumsum(weight[order])
        return float(horizon[order][np.searchsorted(cumulative, q)])

    share = lambda h: float(weight[horizon > h].sum())
    summary = pd.DataFrame({"": ["pairs per cell", "origins per cell", "targets (horizons) per origin"],
                            "min": [pairs.pairs.min(), pairs.origins.min(), per_origin.min()],
                            "median": [pairs.pairs.median(), pairs.origins.median(), np.median(per_origin)],
                            "mean": [pairs.pairs.mean(), pairs.origins.mean(), per_origin.mean()],
                            "max": [pairs.pairs.max(), pairs.origins.max(), per_origin.max()]})
    rep.table(summary, "task_counts")
    buckets = pd.DataFrame({"horizon (EFC)": ["<= 50", "50-200", "200-500", "500-1000", "> 1000"],
                            "share of pairs": [float(np.mean(horizon <= 50)), float(np.mean((horizon > 50) & (horizon <= 200))),
                                               float(np.mean((horizon > 200) & (horizon <= 500))), float(np.mean((horizon > 500) & (horizon <= 1000))),
                                               float(np.mean(horizon > 1000))],
                            "share of the score weight": [1 - share(50), share(50) - share(200), share(200) - share(500), share(500) - share(1000), share(1000)]})
    rep.table(buckets, "task_horizon_buckets")
    weighted_median = weighted_quantile(0.5)
    rep.para(f"Horizons are 8, 16, 24, ... rows after the origin, i.e. about 8, 16, 24 ... EFC, all the way to the END of the cell, so the horizon "
             f"is NOT bounded: over the {len(horizon):,} pairs of the 131 train cells, the median horizon is {np.median(horizon):.0f} EFC and the "
             f"longest {horizon.max():.0f}. Per pair, long cells count less (each cell averages its own pairs), so the score weight is shorter-range "
             f"than the raw pair counts: {np.mean(horizon > 1000):.0%} of the pairs but {share(1000):.0%} of the weight lie beyond 1000 EFC. In "
             f"score weight: {1 - share(50):.0%} within 50 EFC, {share(200):.0%} beyond 200 EFC (weighted median horizon {weighted_median:.0f} EFC), "
             f"{share(500):.0%} beyond 500 EFC. The task is a forecast over tens to hundreds of EFC, not next-cycle prediction. An origin asks for "
             f"{np.median(per_origin):.0f} targets at the median (up to {per_origin.max()}); the first origin (row 0) has a history of one row. "
             f"At the evaluated origins the last check-up is {np.median(origin_stale):.0f} EFC old (median).")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    edges = np.geomspace(max(horizon.min(), 1), horizon.max(), 50)
    axes[0].hist(horizon, bins=edges, weights=np.full(len(horizon), 1 / len(horizon)), color=OKABE_ITO[0], alpha=0.6, label="share of pairs")
    axes[0].hist(horizon, bins=edges, weights=weight, color=OKABE_ITO[3], alpha=0.6, label="share of the score weight (macro over cells)")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("horizon = target EFC - origin EFC (log scale)")
    axes[0].set_ylabel("share")
    axes[0].legend(fontsize=8, frameon=False)
    for dom, c in colors.items():
        axes[1].scatter(pairs.loc[pairs.domain_id == dom, "rows"], pairs.loc[pairs.domain_id == dom, "pairs"], s=14, color=c, label=f"domain {short(dom)}")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("rows in the cell (log scale)")
    axes[1].set_ylabel("evaluated (origin, target) pairs (log scale)")
    axes[1].legend(fontsize=8, frameon=False)
    axes[2].hist(per_origin, bins=60, color=OKABE_ITO[2], alpha=0.8)
    axes[2].set_xlabel("targets asked at one origin (count)")
    axes[2].set_ylabel("origins (count)")
    for ax in axes:
        tidy(ax)
    titled(fig, f"Half of the score weight is at horizons above {weighted_median:.0f} EFC and {share(500):.0%} above 500 EFC: a long-range forecast, "
                f"not next-cycle prediction")
    fig.tight_layout()
    rep.figure(fig, "task", "Left: horizons of the evaluated pairs, by pair and by score weight (each cell counts once). Middle: pairs "
               "grow with the square of a cell's length. Right: number of target EFC asked at one origin.")
    return ([f"stride 8 on the train cells: {len(horizon):,} pairs, horizons unbounded (up to {horizon.max():.0f} EFC); weighted median horizon "
             f"{weighted_median:.0f} EFC, {1 - share(50):.0%} of the score weight within 50 EFC, {share(500):.0%} beyond 500 EFC."],
            {"pairs": pairs, "share_500": share(500)})


# ---------------------------------------------------------------- section 5: conditions
def cell_descriptors(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby("cell_id", sort=True)
    last = g.last()
    hours = (last["age_days"] * 24).where(last["age_days"] > 0)
    desc = pd.DataFrame({
        "t_mean_median": g["t_mean"].median(), "t_max_p95": g["t_max"].quantile(0.95), "i_rms_median": g["i_rms"].median(),
        "soc_mean_median": g["soc_mean"].median(), "soc_std_median": g["soc_std"].median(), "rest_fraction_median": g["rest_fraction"].median(),
        "hot_share": last["hot_hours_cumulative"] / hours, "cold_share": last["cold_hours_cumulative"] / hours,
        "high_soc_share": last["high_soc_hours_cumulative"] / hours, "high_c_share": last["high_c_rate_hours_cumulative"] / hours,
        "efc_per_day": last["EFC"] / last["age_days"].where(last["age_days"] > 0)})
    return desc.fillna(0.0)


def section_conditions(rep: Report, d: pd.DataFrame, cells: pd.DataFrame, colors) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    rep.section("5. OPERATING CONDITIONS")
    desc = cell_descriptors(d)
    desc.reset_index().to_csv(rep.out / "tables" / "cell_descriptors.csv", index=False)
    z = ((desc - desc.mean()) / desc.std().replace(0, 1)).to_numpy()
    dom = cells.loc[desc.index, "domain_id"].to_numpy()
    dist = cdist(z, z)
    np.fill_diagonal(dist, np.inf)
    same = np.where(dom[:, None] == dom[None, :], dist, np.inf).min(axis=1)
    other = np.where(dom[:, None] != dom[None, :], dist, np.inf).min(axis=1)
    tree = linkage(z, "average")
    cuts = pd.DataFrame([{"distance cut": t, "groups": len(set(fcluster(tree, t, "distance"))),
                          "singletons": int((pd.Series(fcluster(tree, t, "distance")).value_counts() == 1).sum())} for t in (0.5, 1.0, 1.5, 2.0, 3.0)])
    novelty = pd.DataFrame({"domain": [short(x) for x in colors], "cells": [int((dom == x).sum()) for x in colors],
                            "median_nearest_same_domain": [float(np.median(same[(dom == x)][np.isfinite(same[dom == x])])) if np.isfinite(same[dom == x]).any() else np.nan for x in colors],
                            "median_nearest_other_domain": [float(np.median(other[dom == x])) for x in colors],
                            "t_mean_median_degC": [float(desc.loc[dom == x, "t_mean_median"].median()) for x in colors],
                            "hot_share_median": [float(desc.loc[dom == x, "hot_share"].median()) for x in colors],
                            "rest_fraction_median": [float(desc.loc[dom == x, "rest_fraction_median"].median()) for x in colors]})
    rep.table(novelty, "conditions_by_domain")
    rep.table(cuts, "conditions_clustering")
    rep.para("The kit has NO condition column, so '76 conditions' cannot be read from the data. I describe each cell by 11 stress descriptors "
             "(median/percentile of temperature, current, SoC, rest share, and the cumulative hot/cold/high-SoC/high-C-rate hours per hour of "
             f"life, EFC per day) and cluster them: the number of groups depends only on the cut ({' / '.join(str(g) for g in cuts.groups)} groups "
             "for cuts 0.5 / 1 / 1.5 / 2 / 3), so no number of conditions, 76 included, can be recovered or refuted this way. What is "
             f"robust: the domains sit far apart in condition space (a cell's nearest neighbour in ANOTHER domain is {np.median(other):.1f} "
             f"standardised units away, in its own domain {np.median(same[np.isfinite(same)]):.1f})." + (
                 f" The smaller domain {short(list(colors)[1])} has a median cell temperature of {novelty.t_mean_median_degC.iloc[1]:.0f} degC "
                 f"({novelty.hot_share_median.iloc[1]:.0%} of its life hot) against {novelty.t_mean_median_degC.iloc[0]:.0f} degC for the largest one, "
                 f"and its cells' nearest neighbour in the same domain is {novelty.median_nearest_same_domain.iloc[1]:.1f} away, vs "
                 f"{novelty.median_nearest_other_domain.iloc[1]:.1f} for another domain: a new cell of that domain is not a near-copy of a known one."
                 if len(colors) > 1 else ""))
    rep.para("Test conditions never seen in train: cannot be answered without the test file. The only evidence available is how different the "
             "domains are from each other (above); section 0 shows the score itself depends strongly on the domain. Open question 1.")
    u, s, vt = np.linalg.svd(z - z.mean(axis=0), full_matrices=False)
    pc = (u * s)[:, :2]
    explained = (s ** 2 / np.sum(s ** 2))[:2]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for x, c in colors.items():
        m = dom == x
        axes[0].scatter(pc[m, 0], pc[m, 1], s=26, color=c, alpha=0.85, label=f"domain {short(x)} ({int(m.sum())} cells)")
    axes[0].set_xlabel(f"principal component 1 ({explained[0]:.0%} of the variance of the 11 descriptors)")
    axes[0].set_ylabel(f"principal component 2 ({explained[1]:.0%})")
    axes[0].legend(fontsize=8, frameon=False)
    width = 0.38
    xs = np.arange(len(colors))
    axes[1].bar(xs - width / 2, novelty.median_nearest_same_domain.fillna(0), width, color="0.6", label="nearest cell, same domain")
    axes[1].bar(xs + width / 2, novelty.median_nearest_other_domain, width, color=[colors[x] for x in colors], edgecolor="0.2", label="nearest cell, another domain")
    axes[1].set_xticks(xs, [short(x) for x in colors])
    axes[1].set_xlabel("domain")
    axes[1].set_ylabel("median distance (standardised descriptors)")
    axes[1].legend(fontsize=8, frameon=False)
    for ax in axes:
        tidy(ax)
    titled(fig, f"Domains are far apart in condition space (nearest cell in another domain {np.median(other):.1f} vs {np.median(same[np.isfinite(same)]):.1f} "
                f"within the domain): conditions unseen in train are a real risk")
    fig.tight_layout()
    rep.figure(fig, "conditions", "Left: cells in the plane of the first two principal components of their stress descriptors. Right: median "
               "distance from a cell to its nearest cell in the same domain (grey) and in another domain (colour).")
    return desc, z, [f"no condition column; condition groups depend on the clustering cut ({cuts.groups.min()}-{cuts.groups.max()}), so 76 is neither "
                     f"recovered nor refuted; domains are far apart ({np.median(other):.1f} vs {np.median(same[np.isfinite(same)]):.1f}), unseen test conditions are a risk."]


# ---------------------------------------------------------------- section 6: curve shapes
def section_shapes(rep: Report, d: pd.DataFrame, cu: pd.DataFrame, cells: pd.DataFrame, desc: pd.DataFrame, z: np.ndarray, colors) -> list[str]:
    rep.section("6. CURVE SHAPES")
    rows = []
    for cell, g in d.groupby("cell_id", sort=True):
        n_cu = int(cells.loc[cell, "n_cu"])
        fit = {"overall_rate": np.nan, "early_rate": np.nan, "rest_rate": np.nan, "break_efc": np.nan, "rate_before": np.nan,
               "rate_after": np.nan, "gain": np.nan, "shape": f"not classified (< {MIN_CU_SHAPE} CUs or < {MIN_ROWS_SHAPE} rows)"}
        if n_cu >= MIN_CU_SHAPE and len(g) >= MIN_ROWS_SHAPE:
            fit = shape_profile(g["EFC"].to_numpy(float), g["soh_pct"].to_numpy(float))
        rows.append({"cell_id": cell, "domain_id": g.domain_id.iloc[0], "rows": len(g), "n_cu": n_cu, **fit})
    shapes = pd.DataFrame(rows)
    shapes.to_csv(rep.out / "tables" / "shapes.csv", index=False)
    classified = shapes[~shapes["shape"].str.startswith("not classified")]
    counts = classified.groupby(["shape", "domain_id"]).size().unstack(fill_value=0)
    counts.columns = [short(c) for c in counts.columns]
    counts["total"] = counts.sum(axis=1)
    rep.table(counts.reset_index(), "shape_counts")
    knees = classified[classified["shape"].str.contains("knee")]
    fast = classified[classified["shape"].str.contains("fast start")]
    # recovery after rest would show as the measured SoH going UP between two consecutive check-ups
    recovery = cu["dsoh"] > RECOVERY_PTS
    n_intervals, any_rise = int(cu["dsoh"].notna().sum()), int((cu["dsoh"] > 0).sum())
    median_fall = float(cu["dsoh"].median())
    largest_rise = float(cu["dsoh"].max())
    rep.para(f"Heuristic classification of the {len(classified)} cells with at least {MIN_CU_SHAPE} check-ups and {MIN_ROWS_SHAPE} rows, scale-free so long "
             f"and short cells are treated alike. FAST START: the SoH falls at least {FAST_START_RATIO:g}x faster over the first {EARLY_FRAC:.0%} of the "
             f"cell's EFC range than over the rest. KNEE: after that start, the best two-segment linear fit has a fade rate after the breakpoint at "
             f"least {KNEE_RATIO:g}x the rate before, higher by at least {KNEE_REL:.0%} of the cell's average fade rate, and the breakpoint removes at "
             f"least {KNEE_GAIN:.0%} of the single-line error. A cell can show both. Result: {len(knees)} of {len(classified)} classified cells "
             f"({len(knees) / max(len(classified), 1):.0%}) show a knee ({int((classified['shape'] == 'knee + fast start').sum())} of them with a fast "
             f"start too), {len(fast)} show a fast start ({int((classified['shape'] == 'fast start').sum())} without a knee) and "
             f"{int((classified['shape'] == 'near-linear').sum())} are near-linear. {len(shapes) - len(classified)} cells are too short or have too few "
             f"check-ups to be classified. Thresholds are mine: treat the counts as an order of magnitude, and note that a cell whose test life ends "
             f"before its knee cannot show one.")
    rep.para(f"Recovery after rest: not visible. The SoH measured at check-ups is practically monotone: {any_rise} of {n_intervals} check-up intervals "
             f"show any rise ({int(recovery.sum())} above {RECOVERY_PTS} pt, largest +{largest_rise:.2f} pt) against a median change of {median_fall:.2f} pt "
             f"per interval. Between check-ups soh_pct is a PCHIP curve through those monotone points, so it is monotone too, and a monotone "
             f"(non-increasing) constraint on the forecast is supported by the data. Limit: a recovery that appears and fades between two check-ups "
             f"cannot be seen in this table.")
    # 12 cells spread over the condition space (farthest point sampling), classified ones only
    candidates = np.where(~shapes["shape"].str.startswith("not classified").to_numpy())[0]
    chosen = farthest_points(z, candidates, 12)
    fig, axes = plt.subplots(3, 4, figsize=(16, 9.5))
    for ax, i in zip(axes.ravel(), chosen):
        cell = desc.index[i]
        g = d[d.cell_id == cell]
        row = shapes[shapes.cell_id == cell].iloc[0]
        color = colors[row.domain_id]
        ax.plot(g["EFC"], g["soh_pct"], color=color, lw=1.4)
        points = cu[cu.cell_id == cell]
        ax.plot(points["EFC_last_cu"], points["soh_last_cu"], "o", color="black", markersize=3)
        if "knee" in row["shape"]:
            ax.plot(row.break_efc, np.interp(row.break_efc, g["EFC"], g["soh_pct"]), "D", color="white", markeredgecolor="black", markersize=8)
        ax.set_title(f"cell {cell[-4:]}, {short(row.domain_id)}: {row['shape']}", fontsize=9)
        ax.set_xlabel("EFC")
        ax.set_ylabel("SoH (%)")
        tidy(ax)
    from matplotlib.lines import Line2D
    extra = [Line2D([], [], marker="o", linestyle="", color="black", markersize=4, label="check-up (measured SoH)"),
             Line2D([], [], marker="D", linestyle="", color="white", markeredgecolor="black", label="knee found")]
    domain_legend(fig, colors, cells.groupby("domain_id").size(), extra)
    titled(fig, f"{len(knees)} of {len(classified)} classified cells show a knee and {len(fast)} a fast start; trajectories range from straight lines "
                f"to sharp bends (12 cells spread over the condition space)")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    rep.figure(fig, "curve_shapes", "SoH (PCHIP target) against EFC for 12 cells picked to span the condition space; black dots are the measured "
               "check-ups, the white diamond the knee when one is found.")
    fig2, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for dom, c in colors.items():
        sub = classified[classified.domain_id == dom]
        axes[0].scatter(sub.rate_before * 100, sub.rate_after * 100, s=22, color=c, alpha=0.85)
    top = float(np.nanmax(classified[["rate_before", "rate_after"]].to_numpy()) * 100) if len(classified) else 1.0
    xs = np.linspace(0, top, 10)
    axes[0].plot(xs, xs, color="0.5", lw=1, label="same rate before and after")
    axes[0].plot(xs, KNEE_RATIO * xs, color=OKABE_ITO[3], lw=1, linestyle="--", label=f"{KNEE_RATIO}x faster after (knee)")
    axes[0].set_xlabel("fade rate before the breakpoint (SoH points per 100 EFC)")
    axes[0].set_ylabel("fade rate after (SoH points per 100 EFC)")
    axes[0].legend(fontsize=8, frameon=False)
    order = list(counts.index)
    axes[1].barh(range(len(order)), counts["total"], color=OKABE_ITO[0])
    axes[1].set_yticks(range(len(order)), order)
    axes[1].set_xlabel("classified cells (count)")
    axes[2].hist(cu["dsoh"].dropna().clip(-5, 5), bins=np.linspace(-5, 5, 60), color=OKABE_ITO[2], alpha=0.85)
    axes[2].axvline(0, color="black", lw=1, label="no change")
    axes[2].set_xlabel("SoH change between two consecutive check-ups (points; values beyond +-5 are clipped)")
    axes[2].set_ylabel("check-up intervals (count)")
    axes[2].legend(fontsize=8, frameon=False)
    for ax in axes:
        tidy(ax)
    titled(fig2, f"{len(knees)} of {len(classified)} cells have a knee; SoH at check-ups only falls (a rise appears in {any_rise} of {n_intervals} intervals)")
    fig2.tight_layout()
    rep.figure(fig2, "shape_summary", "Left: fade rate after against before the best breakpoint, one dot per classified cell, coloured by domain. "
               "Middle: class counts. Right: SoH change between consecutive check-ups; a recovery after rest would be mass to the right of zero.")
    return [f"{len(knees)} of {len(classified)} classified cells ({len(knees) / max(len(classified), 1):.0%}) show a knee and {len(fast)} a fast start "
            f"(heuristic thresholds, {len(shapes) - len(classified)} cells too short to classify); no recovery after rest: SoH at check-ups rises in "
            f"only {any_rise} of {n_intervals} intervals (max +{largest_rise:.2f} pt), so it is monotone."]


# ---------------------------------------------------------------- section 7: leakage audit
def section_leakage(rep: Report, d: pd.DataFrame, features: list[str], colors) -> list[str]:
    rep.section("7. LEAKAGE AUDIT")
    by = d.groupby("cell_id")
    tol = 1e-6
    cu_back = int((by["EFC_last_cu"].diff() < -tol).sum())
    soh_cu_jump = int(((by["soh_last_cu"].diff().abs() > tol) & (by["EFC_last_cu"].diff().abs() <= tol)).sum())
    cumulative_back = {c: int((by[c].diff() < -1e-4).sum()) for c in CUMULATIVE}
    delta_gap = (by["EFC"].diff() - d["delta_EFC"]).abs()
    gap = (d["soh_pct"] - d["soh_last_cu"])
    stale = d["EFC"] - d["EFC_last_cu"]  # negative = the last check-up is AHEAD of the row's EFC
    ahead = stale < -tol
    n_ahead, share_ahead, max_ahead = int(ahead.sum()), float(ahead.mean()), float((-stale[ahead]).max()) if ahead.any() else 0.0
    ahead_domains = ", ".join(sorted({short(x) for x in d.loc[ahead, "domain_id"]})) or "none"
    first_row = d.groupby(["cell_id", "EFC_last_cu"]).agg(first_efc=("EFC", "min")).reset_index()
    early_cu = int((first_row["EFC_last_cu"] > first_row["first_efc"] + tol).sum())
    labels = ["< 0 (CU ahead of the row)", "0-1.5", "1.5-5", "5-20", "20-100", "> 100"]
    buckets = pd.cut(stale, [-np.inf, -tol, 1.5, 5, 20, 100, np.inf], labels=labels)
    bucket_table = pd.DataFrame({"EFC since last CU": labels, "rows": buckets.value_counts().reindex(labels).to_numpy(),
                                 "median |soh_pct - soh_last_cu| (pts)": gap.abs().groupby(buckets, observed=False).median().reindex(labels).to_numpy(),
                                 "p90 (pts)": gap.abs().groupby(buckets, observed=False).quantile(0.9).reindex(labels).to_numpy()})
    rep.table(bucket_table, "anchor_vs_target")
    current_error, stale_error = float(gap.abs()[(stale >= -tol) & (stale <= 1.5)].median()), float(gap.abs()[stale > 100].median())
    fingerprint = d.groupby("cell_id")["soh_pct"].apply(lambda s: hashlib.md5(np.round(s.to_numpy(float), 4).tobytes()).hexdigest())
    duplicate_cells = int(fingerprint.duplicated().sum())
    audit = pd.DataFrame([
        ("cell_id, domain_id, point_index", "SCORE-ONLY / not an input", "the scorer reads them but sends only group[features]: history_df has the 27 feature columns"),
        ("soh_pct", "SCORE-ONLY (target)", "PCHIP between check-ups: uses the NEXT check-up, so it carries future information; never an input, "
                                           "and never lagged as one (an autoregressive soh_pct input does not exist at inference)"),
        ("soh_last_cu, EFC_last_cu, has_cu", "ALLOWED input (provided at inference) but NOT strictly causal",
         f"EFC_last_cu is AHEAD of the row's EFC on {n_ahead} rows ({share_ahead:.1%}; domain(s): {ahead_domains}), by up to {max_ahead:.1f} EFC "
         f"(median {float((-stale[ahead]).median()) if ahead.any() else 0:.1f}); {early_cu} of {len(first_row)} check-ups are first shown on a row BEFORE "
         f"their own EFC. EFC_last_cu decreases on {cu_back} steps; soh_last_cu changes without a new CU on {soh_cu_jump} rows"),
        ("EFC, age_days, *_hours_cumulative", "SAFE input (cumulative, causal)",
         "non-decreasing steps violated: " + ", ".join(f"{c} {n}" for c, n in cumulative_back.items())),
        ("delta_EFC", "SAFE input", f"matches the EFC step (median |diff| {delta_gap.median():.4f}, max {delta_gap.max():.3f})"),
        ("the other 17 summary columns", "SAFE input", "per-interval statistics of the row itself; no future information visible in the data"),
        ("target_efc (argument of predict)", "SAFE input", "absolute future EFC: the future EFC grid is known, nothing else about the future"),
        ("row order / random row splits", "RISK in OUR validation", "rows of one cell are strongly dependent and the target of a row uses the next check-up: split by WHOLE cells (or domain)"),
        ("duplicated cells across cells", "checked", f"{duplicate_cells} cells share an identical soh_pct series with another cell"),
    ], columns=["column / item", "verdict", "evidence"])
    rep.table(audit, "leakage_audit")
    rep.para(f"Verdict: only the 27 schema features (and the target EFC) may feed a model; soh_pct, the ids and point_index are score-only. One real "
             f"finding: the anchor is NOT strictly causal in train. On {n_ahead} rows ({share_ahead:.1%}, domain(s) {ahead_domains}) the last check-up's EFC is up to "
             f"{max_ahead:.1f} EFC AHEAD of the row, so soh_last_cu there is a SoH measured slightly after the row. It is a provided input, so using it is "
             f"allowed, and a look-ahead of at most ~9 EFC is small against horizons of hundreds of EFC; but (a) 'EFC since the last CU' can be "
             f"negative, clip it at 0, and (b) if the test rows are built the same way, the first target of an origin (8 EFC ahead) can sit next to a "
             f"check-up that is already visible. Other causality checks pass (cumulative columns never decrease, no CU change without a new EFC_last_cu). "
             f"The anchor alone is a strong predictor at short range and a poor one at long range: the median error of soh_last_cu against the target "
             f"is {current_error:.2f} points when the check-up is current and {stale_error:.1f} points when it is more than 100 EFC old.")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    edges = np.array([0, 1.5, 5, 20, 100, 300, 1000, 5000], dtype=float)
    mids = np.sqrt(np.maximum(edges[:-1], 0.5) * edges[1:])
    for dom, c in colors.items():
        m = d.domain_id == dom
        cut = pd.cut(stale[m].clip(lower=0), edges, include_lowest=True)
        med = gap.abs()[m].groupby(cut, observed=False).median()
        axes[0].plot(mids, med.reindex(cut.cat.categories).to_numpy(), "-o", color=c, markersize=4, label=f"domain {short(dom)}")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("EFC since the last check-up (log scale)")
    axes[0].set_ylabel("median |soh_pct - soh_last_cu| (SoH points)")
    axes[0].legend(fontsize=8, frameon=False)
    axes[1].hist(gap.clip(-15, 15), bins=np.linspace(-15, 15, 80), color=OKABE_ITO[0], alpha=0.85)
    axes[1].set_xlabel("soh_pct - soh_last_cu (SoH points; the target minus the anchor; clipped at +-15)")
    axes[1].set_ylabel("rows (count)")
    for ax in axes:
        tidy(ax)
    titled(fig, f"The last check-up is a good anchor ({current_error:.2f} pt off when current) and drifts to {stale_error:.1f} pt off after 100 EFC: "
                f"the model's job is the drift")
    fig.tight_layout()
    rep.figure(fig, "anchor_vs_target", "Left: how far the target is from the last check-up's SoH as that check-up ages, by domain (rows where the "
               "check-up is ahead of the row count as age 0). Right: distribution of target minus anchor over all rows (negative = the cell has "
               "degraded since the check-up).")
    return [f"only the 27 features are model inputs (soh_pct/ids are score-only); the anchor is NOT strictly causal: the last check-up is up to "
            f"{max_ahead:.1f} EFC ahead of the row on {share_ahead:.1%} of rows (domain {ahead_domains}); anchor error {current_error:.2f} pt when "
            f"current, {stale_error:.1f} pt beyond 100 EFC."]


# ---------------------------------------------------------------- static sections
INTEGRATION = """\
8. INTEGRATION PLAN (no run.py / splits.py / metrics.py / leak-test change)
==========================================================================
What does NOT fit our pipeline, and why:
  - src/load.py describes RAW samples (time_s, voltage_V, current_A, temperature_C per sample); Daher gives ONE summary row per ~1 EFC with 27 features.
  - the target differs: we predict SoH of the current cycle (nowcast); the challenge forecasts SoH at FUTURE EFC (horizons unbounded, up to thousands
    of EFC; about half of the score weight is beyond a few hundred EFC). One training row per (cell, cycle) becomes one per (cell, origin, target).
  - RUL is not asked; the interface is a Python module (load_model/predict), not a CSV.
Minimal plan, new files only:
  0. data config: copy configs/_data_template.json to configs/daher.json with dataset=daher, data_dir=data/raw/daher, condition_column=domain_id,
     split={"kind": "group_kfold", "k": 5} (131 cells: leave-one-cell-out is too slow), observable_window_s=null (the summary row is the whole cycle);
     nominal_capacity_Ah and eol_soh must not stay "FILL ME" (the guard refuses) but are unused: SoH is given.
  1. src/adapters/daher.py (registered adapter, data config dataset=daher): each summary row becomes one pseudo-cycle with ONE pseudo-sample
     (time_s=0, voltage_V=v_mean, current_A=i_mean, temperature_C=t_mean) and the other 24 features as optional columns; targets: SoH = soh_pct/100.
     domain_id stays a column, so src.curve can use it as condition_column and src.splits' 'fixed' split gives a domain holdout.
  2. a summary-based feature set with register_cycle_features (rolling/cumulative causal features, plus the anchor: soh_last_cu, EFC since the last CU,
     slope between the last two CUs). The existing leakage tests then run on it automatically.
  3. src/forecast.py (new module, same pattern as curve/cascade): builds (origin, horizon) pairs with the scorer's protocol, fits registered models on
     [features at the origin, horizon], logs scores + kWh to results/log.csv.
  4. Local scoring with THEIR evaluate_future_soh.py on a validation folder built from whole held-out train cells (and from a held-out domain),
     never with our own metric for official numbers.
  5. A self-contained submission folder (submission.py + weights + requirements.txt): the server only gets that folder, so the needed code is vendored
     into it; predict() is called by the worker once per origin with the FULL history each time, so derived features should be cached in the model
     object (one cell at a time; the worker deep-copies the model per cell).
Open risk: the kit's bytecode is cpython-314 and requirements install with --only-binary: check wheels for our packages on that Python (open question 5).
"""

OPEN_QUESTIONS = """\
QUESTIONS FOR THE ORGANIZERS (Discord)
1. Test set: same three domain ids as train or new domains? How many test cells per domain (228 - 131 = 97 hidden cells?) and are there operating
   conditions in test that do not appear in train? Where do '76 conditions' and '228 cells' come from (the kit has no condition column)?
2. Scoring strides on the server: the scorer defaults to origin and target stride 8 and goes to the END of each cell, so horizons are unbounded and long
   cells dominate. Is that the schedule used on the server (the brief mentions a 'calendrier detaille' that stays server-side)?
3. Missing anchors: the brief says soh_last_cu / EFC_last_cu are missing before the first check-up and must be handled, but every TRAIN row has has_cu=True.
   Can test rows have has_cu=False? How often, and does each test cell start at EFC about 1 like in train?
4. Are predictions outside [0, 100] accepted? The scorer only checks that values are finite, and the mean_rate baseline goes below 0 after ~1,270 EFC
   from a 100 % anchor; will the server clip or reject such values?
5. Server Python and packages: the shipped bytecode is cpython-314 and requirements are installed with --only-binary. Which Python version, and are
   numpy, pandas, scikit-learn, lightgbm and torch available as wheels (internet during pip install)? Is the model loaded on CPU or on one of the two L40S?
6. Energy: the brief reports cumulative prediction time only. Will energy or CO2 be measured (and with which tool), or should we report our own measurement
   in the note?
7. Consecutive rows with the same EFC (597 pairs in train): targets whose EFC does not exceed the origin's are dropped by the scorer; is the same
   filter used on the server?
8. train_mean_rate.py raises UnicodeEncodeError on a Windows console (arrow character in the final print) after writing weights.json; harmless, FYI.
9. In train, EFC_last_cu is AHEAD of the row's own EFC on 1,662 rows (1.1%, all in the largest domain), by up to 8.8 EFC: the 'last accessible check-up'
   is sometimes shown a few EFC before it happens. Is the test built the same way? Should 'EFC - EFC_last_cu' be allowed to be negative?
10. SoH at check-ups practically never recovers after rest in train (3 of 1,786 intervals rise, max +0.8 pt): can we assume a monotone non-increasing SoH
   in test, or could some test cells (other conditions or domains) show recovery?
"""

CONTRACT = """\
PROPOSED CONTRACT (matches the organizers' submission.py interface)

history(cell, t) -> pandas.DataFrame
    The rows of ONE cell up to and including the origin row t, chronological (ordered by point_index), with exactly the 27 columns of
    schema.json["features"] in that order, and nothing else: no cell_id, domain_id, point_index, soh_pct. The last row defines the origin.
    In our validation: history = cell_rows.sort_values("point_index")[FEATURES].iloc[: t + 1]

predict(history, cycles) -> numpy.ndarray
    history: the table above. cycles: absolute target EFC values (floats, each > EFC of the last history row), any order.
    Returns a 1-D float array, same length and SAME ORDER as cycles, SoH in PERCENT (90.0 means 90 %), finite.
    In the submission it is the organizers' signature:  predict(model, history_df, target_efc)  and  load_model() called once.

Rules we hold ourselves to
    - state: only inside the object returned by load_model() (it is deep-copied for every cell); no cross-cell global state;
    - causality: a prediction uses only rows of `history` and the requested EFC (the leak tests of src/test_features.py apply to every feature set);
      the anchor can be a few EFC ahead of its row (up to ~9 in train): clip 'EFC - EFC_last_cu' at 0;
    - files: weights and helpers are loaded relative to Path(__file__).resolve().parent; requirements.txt lists inference dependencies only;
    - cost: predict() is called once per origin with the full history, so per-cell features must be cached, not recomputed from scratch;
    - validation: whole cells (or a whole domain) held out, scored by THEIR evaluate_future_soh.py on a folder with schema.json + test.parquet.
"""


# ---------------------------------------------------------------- driver
def run(data: Path, out: Path, kit: Path | None, baselines: dict[str, Path]) -> Path:
    d = load_train(data)
    return analyse(d, load_features(data, d), data.name, out, kit, baselines)


def analyse(d: pd.DataFrame, features: list[str], source: str, out: Path, kit: Path | None = None,
            baselines: dict[str, Path] | None = None) -> Path:
    """All sections on a frame in the train.parquet format (sorted by cell_id, point_index)."""
    baselines = baselines or {}
    started = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    colors = domain_colors(d)
    rep = Report(out)
    key: list[tuple[str, list[str]]] = []

    cu = cu_table(d)
    key.append(("0 kit", section_kit(rep, kit, baselines)))
    key.append(("1 inventory", section_inventory(rep, d, features, colors)))
    cells, found = section_cells(rep, d, cu, colors)
    key.append(("2 cells", found))
    key.append(("3 checkpoints", section_checkpoints(rep, d, cu, cells, colors)))
    found, _ = section_task(rep, d, colors, cells)
    key.append(("4 task", found))
    desc, z, found = section_conditions(rep, d, cells, colors)
    key.append(("5 conditions", found))
    key.append(("6 shapes", section_shapes(rep, d, cu, cells, desc, z, colors)))
    key.append(("7 leakage", section_leakage(rep, d, features, colors)))
    rep.lines += [""] + INTEGRATION.splitlines()

    header = [f"DAHER STARTER KIT: EXPLORATION REPORT ({datetime.now():%Y-%m-%d %H:%M}, src.daher_eda, {time.perf_counter() - started:.0f} s)",
              f"data: {source} ({len(d):,} rows, {d.cell_id.nunique()} cells); exploration only, no model trained.", "", "KEY FACTS"]
    header += [textwrap.fill(f"  [{name}] " + " ".join(lines), 118, subsequent_indent="      ") for name, lines in key]
    (out / "report.txt").write_text("\n".join(header + rep.lines) + "\n", encoding="utf-8")
    (out / "open_questions.txt").write_text(OPEN_QUESTIONS, encoding="utf-8")
    (out / "contract.txt").write_text(CONTRACT, encoding="utf-8")
    print(f"report -> {out / 'report.txt'} ({rep.n_figures} figures), {time.perf_counter() - started:.1f} s")
    return out / "report.txt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, type=Path, help="train.parquet (schema.json is read next to it when present)")
    parser.add_argument("--out", required=True, type=Path, help="output folder, e.g. results/daher_eda/")
    parser.add_argument("--kit", type=Path, help="starter kit folder: files are listed and hashed, never executed")
    parser.add_argument("--baseline", action="append", default=[], metavar="NAME=REPORT.JSON",
                        help="report.json written by the organizers' scorer, to include in section 0 (repeatable)")
    args = parser.parse_args()
    baselines = {item.split("=", 1)[0]: Path(item.split("=", 1)[1]) for item in args.baseline}
    run(args.data, args.out, args.kit, baselines)


if __name__ == "__main__":
    main()
