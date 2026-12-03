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

from src.features import register_cycle_features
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


# ---------------------------------------------------------------- a feature set: O(n) per-cycle API
def trend(now: pd.DataFrame, past: pd.DataFrame) -> pd.DataFrame:
    """History features, built with CAUSAL ops only (each row sees its own cycle and earlier ones).

    now  = summarize() on the observable start of each cycle, index (cell_id, cycle), sorted.
           Row c is observable at cutoff c, so earlier rows of `now` are legitimate history too.
    past = summarize() on each FULL cycle, already shifted by one: row c holds cycle c-1.
    Return a DataFrame on the same index as `now`, one numeric column per feature.
    """
    slopes = []
    for _, v30 in now["v30"].groupby(level="cell_id", sort=False):
        cycle = pd.Series(v30.index.get_level_values("cycle").astype(float), index=v30.index)
        window = dict(window=10, min_periods=3)  # trailing window: the last 10 cycles, current one included
        slopes.append(v30.rolling(**window).cov(cycle) / cycle.rolling(**window).var())
    return pd.DataFrame({"v30_slope_10cyc": pd.concat(slopes)}, index=now.index)


@register_cycle_features("example_trend", combine=trend)
def summarize(cycle: pd.DataFrame) -> dict[str, float]:
    """Stats of ONE cycle of ONE cell, from that cycle's rows only (sorted by time_s).

    Columns: cell_id, cycle, time_s, voltage_V, current_A, temperature_C (+ optional adapter ones).
    Here: the voltage 30 s into the discharge. Slope over the last 10 cycles: a fading cell sags faster.
    """
    early = cycle[cycle["time_s"] <= 30]
    return {"v30": float(early["voltage_V"].iloc[-1]) if len(early) else np.nan}


# Quick prototype alternative, O(n^2) in cycles (one call per cutoff on the observable data):
#   @register_features("name")
#   def compute(measurements: pd.DataFrame, cutoff: int) -> pd.DataFrame:  # one row per cell_id
