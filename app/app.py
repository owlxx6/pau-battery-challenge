"""Battery health prototype. Launch from the repo root: streamlit run app/app.py

Reads the artifacts written by `python -m src.run` (no retraining in the UI).
Predictions shown for a cell come from the fold where that cell was held out.
Uncertainty band = 90th percentile of |error| on the OTHER cells (leave-cell-out calibration).
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BAND_QUANTILE = 0.9

st.set_page_config(page_title="Battery SoH / RUL", layout="wide")


@st.cache_data(ttl=30)
def list_cv_runs() -> list[str]:
    runs = [p for p in (RESULTS / "runs").glob("*") if any(p.glob("preds_*.csv")) and not (p / "sweep_k.csv").exists()]
    return sorted((p.name for p in runs), reverse=True)


@st.cache_data
def load_run(run_id: str, target: str, model: str) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    run_dir = RESULTS / "runs" / run_id
    preds, explain = run_dir / f"preds_{target}_{model}.csv", run_dir / f"explain_{target}_{model}.csv"
    if not preds.exists():
        return None
    return pd.read_csv(preds), pd.read_csv(explain)


@st.cache_data(ttl=30)
def load_log() -> pd.DataFrame:
    path = RESULTS / "log.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def band_halfwidth(preds: pd.DataFrame, cell: str) -> float:
    others = preds[preds.cell_id != cell]
    return float(np.quantile(np.abs(others.y_pred - others.y_true), BAND_QUANTILE)) if len(others) else np.nan


def models_in_run(run_id: str) -> list[str]:
    names = {p.stem.split("_", 2)[2] for p in (RESULTS / "runs" / run_id).glob("preds_SoH_*.csv")}
    order = ["ridge", "lgbm", "elasticnet", "median_life"]
    return sorted(names, key=lambda n: order.index(n) if n in order else len(order))


runs = list_cv_runs()
if not runs:
    st.error("No run found. Run first: python -m src.run --config configs/nasa.json")
    st.stop()

with st.sidebar:
    st.header("Settings")
    run_id = st.selectbox("Run", runs)
    model = st.selectbox("Model", models_in_run(run_id))
    soh = load_run(run_id, "SoH", model)
    rul = load_run(run_id, "RUL", model)
    cells = sorted(soh[0].cell_id.unique())
    cell = st.selectbox("Cell (held out during training)", cells)
    cell_soh = soh[0][soh[0].cell_id == cell].sort_values("cycle")
    cycle = st.slider("Observed up to cycle", int(cell_soh.cycle.min()), int(cell_soh.cycle.max()), int(cell_soh.cycle.max()))

config = json.loads((RESULTS / "runs" / run_id / "config.json").read_text(encoding="utf-8"))
st.title(f"Cell {cell}: state of health and remaining life")
st.caption(f"Model **{model}** · run {run_id} · predictions made without ever training on {cell}")

# ---------------------------------------------------------------- SoH chart + RUL
left, right = st.columns([3, 1])
soh_band = band_halfwidth(soh[0], cell)
with left:
    observed = cell_soh[cell_soh.cycle <= cycle]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(cell_soh.cycle, cell_soh.y_true, color="0.6", lw=1, label="measured SoH")
    ax.plot(observed.cycle, observed.y_pred, color="C0", lw=2, label=f"predicted SoH ({model})")
    ax.fill_between(observed.cycle, observed.y_pred - soh_band, observed.y_pred + soh_band, color="C0", alpha=0.18,
                    label=f"{int(BAND_QUANTILE * 100)}% band (±{soh_band:.3f}, from other cells)")
    ax.axhline(config["eol_soh"], color="C3", ls="--", lw=1, label=f"end of life ({config['eol_soh']:.0%})")
    ax.axvline(cycle, color="0.3", ls=":", lw=1)
    ax.set_xlabel("cycle")
    ax.set_ylabel("SoH (capacity / nominal)")
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig, clear_figure=True)

with right:
    now = cell_soh[cell_soh.cycle == cycle].iloc[0]
    st.metric("SoH at this cycle", f"{now.y_pred:.1%}", f"{now.y_pred - now.y_true:+.1%} vs measured", delta_color="off")
    rul_rows = rul[0][(rul[0].cell_id == cell) & (rul[0].cycle == cycle)] if rul else pd.DataFrame()
    if len(rul_rows):
        rul_band = band_halfwidth(rul[0], cell)
        rul_now = rul_rows.iloc[0]
        st.metric("Estimated RUL", f"{rul_now.y_pred:.0f} cycles", f"true {rul_now.y_true:.0f}", delta_color="off")
        st.caption(f"{int(BAND_QUANTILE * 100)}% band: {max(rul_now.y_pred - rul_band, 0):.0f} – {rul_now.y_pred + rul_band:.0f} cycles")
    else:
        st.metric("Estimated RUL", "n/a")
        st.caption("This cell never reached end of life in the data (censored), so RUL was not trained or scored on it.")

# ---------------------------------------------------------------- explanation
st.subheader("Why this prediction")
explain = soh[1]
row = explain[(explain.cell_id == cell) & (explain.cycle == cycle)].iloc[0]
contributions = row.filter(like="contrib_").astype(float).rename(lambda c: c.removeprefix("contrib_"))
top = contributions.reindex(contributions.abs().sort_values(ascending=False).index).head(6)[::-1]
fig, ax = plt.subplots(figsize=(7, 2.8))
ax.barh(top.index, top.values, color=["C2" if v > 0 else "C3" for v in top.values])
ax.axvline(0, color="0.3", lw=0.8)
ax.set_xlabel("contribution to predicted SoH (base %.3f)" % float(row["base"]))
ax.spines[["top", "right"]].set_visible(False)
explain_left, explain_right = st.columns([2, 1])
explain_left.pyplot(fig, clear_figure=True)
explain_right.markdown(
    "Green raises the predicted SoH, red lowers it. Base + all contributions = prediction exactly "
    "(standardized coefficients for linear models, TreeSHAP for LightGBM)."
)

# ---------------------------------------------------------------- cost panel
st.subheader("Compute and energy cost")
log = load_log()
cost = log[(log.run_id == run_id) & (log.model == model)] if not log.empty else pd.DataFrame()
if cost.empty:
    st.info("No cost entry in results/log.csv for this run.")
else:
    soh_cost = cost[cost.target == "SoH"].iloc[0]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Training time / fit", f"{soh_cost.train_time_s * 1000:.1f} ms")
    c2.metric("Inference / sample", f"{soh_cost.infer_time_per_sample_ms * 1000:.1f} µs")
    c3.metric("Model size", f"{soh_cost.model_size_kB:.1f} kB")
    c4.metric("Energy / training", f"{soh_cost.energy_train_kWh * 1e6:.2f} mWh")
    c5.metric("CO₂ (whole SoH eval)", f"{soh_cost.co2_total_kg * 1e6:.2f} mg")
    st.caption(f"Measured with {soh_cost.tracker} (CPU power estimated on this machine; country mix: "
               f"{config.get('tracker', {}).get('country_iso_code', 'n/a')}). Scores for {model}: "
               f"SoH MAE {soh_cost.mae:.3f} macro over held-out cells.")
    with st.expander("All models in this run"):
        columns = ["target", "model", "mae", "rmse", "bias", "train_time_s", "infer_time_per_sample_ms",
                   "model_size_kB", "energy_total_kWh"]
        st.dataframe(log[log.run_id == run_id][columns], hide_index=True)
