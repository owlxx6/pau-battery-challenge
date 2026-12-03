"""EXAMPLE plugin: copy this file to src/plugins/<your_idea>.py and edit it.

Files starting with "_" are not auto-loaded, so this example never shows up in runs
(the tests import it explicitly to check that it keeps working).

Bake-off workflow:
  1. src/plugins/<your_idea>.py       one @register_model and/or one @register_features
  2. configs/experiments/<name>.yaml  copy configs/experiments/_template.yaml
  3. python -m unittest discover -s src -p "test_*.py"   leakage + model contract tests
  4. commit, then: python -m src.run cv --config <data config> --experiment configs/experiments/<name>.yaml
Never edit load.py / splits.py / metrics.py / run.py: the pipeline is shared and locked.
"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import register_features
from src.models import register_model


# ---------------------------------------------------------------- a model: ONE decorated function
@register_model("example_knn")
def build(cfg: dict):
    """Return any sklearn-compatible estimator (fit / predict). It is built inside each training fold.

    cfg = the experiment's `params` (here: n_neighbors), plus cfg["target"] ("SoH" or "RUL")
    and cfg["feature_names"] (column order of X). A GPR would be built the same way.
    Explanations: linear and LightGBM models get exact ones; others (like this KNN) get an
    approximate occlusion explanation, or define an explain(X) method on your estimator.
    """
    return make_pipeline(
        SimpleImputer(strategy="median"),   # fitted on the training fold only (inside the pipeline)
        StandardScaler(),
        KNeighborsRegressor(n_neighbors=cfg.get("n_neighbors", 10), weights="distance"),
    )


# ---------------------------------------------------------------- a feature set: ONE decorated function
@register_features("example_trend")
def compute(measurements: pd.DataFrame, cutoff: int) -> pd.DataFrame:
    """Slope of the voltage at 30 s over the last 10 cycles: a fading cell sags faster.

    `measurements` holds ONLY what is observable at `cutoff` (the framework cuts it for you):
    every completed cycle < cutoff, plus the first seconds of the cutoff cycle, for the cells
    that reach `cutoff`. Columns: cell_id (categorical: use observed=True in groupby), cycle,
    time_s, voltage_V, current_A, temperature_C (+ optional ones from the adapter).
    Return one row per cell (index = cell_id), one numeric column per feature,
    names unique across feature sets.
    """
    cells = measurements.loc[measurements["cycle"] == cutoff, "cell_id"].unique()
    recent = measurements[(measurements["cycle"] > cutoff - 10) & (measurements["time_s"] <= 30)]
    v30 = recent.groupby(["cell_id", "cycle"], observed=True)["voltage_V"].last().reset_index()

    def slope(group: pd.DataFrame) -> float:
        return float(np.polyfit(group["cycle"], group["voltage_V"], 1)[0]) if len(group) >= 3 else np.nan

    trend = v30.groupby("cell_id", observed=True)[["cycle", "voltage_V"]].apply(slope)
    return pd.DataFrame({"v30_slope_10cyc": trend}).reindex(cells)
