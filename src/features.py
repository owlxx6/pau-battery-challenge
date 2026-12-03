"""One feature row per (cell_id, cycle cutoff), using only data observed up to that cutoff.

Causality rules (enforced by src/test_features.py):
- history features use completed cycles strictly before the cutoff (shifted cumulative ops);
- current-cycle features use only the first `early_window_s` seconds of the cutoff cycle,
  so a row never sees the full current discharge, whose length is the capacity (= the SoH target).
"""
import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "cycle",            # age in cycles
    "cum_Ah_prev",      # Ah discharged in all completed previous cycles
    "v_at_s",           # voltage at `v_at_s` seconds into the discharge
    "v_drop",           # V(t0) - V(t1) over drop_window_s: internal resistance proxy
    "v_at_s_delta",     # v_at_s minus the cell's own first-cycle value (cell-normalised drift)
    "v_drop_delta",     # same for v_drop
    "temp_mean",        # temperature stats over the early window
    "temp_max",
    "temp_rise",
]


def _interp(time_s: np.ndarray, values: np.ndarray, at: float) -> float:
    if time_s.size == 0 or at < time_s[0] or at > time_s[-1]:
        return np.nan
    return float(np.interp(at, time_s, values))


def _cycle_summary(group: pd.DataFrame, v_at_s: float, drop_window_s: tuple[float, float],
                   early_window_s: float) -> pd.Series:
    group = group.sort_values("time_s")
    time_s = group["time_s"].to_numpy()
    voltage = group["voltage_V"].to_numpy()
    current = group["current_A"].to_numpy()
    early = time_s <= early_window_s
    temperature = group["temperature_C"].to_numpy()[early]
    t0, t1 = drop_window_s
    return pd.Series({
        # Full-cycle throughput: only ever used shifted by one cycle (see build_features).
        "cycle_Ah": float(np.trapezoid(np.abs(current), time_s) / 3600.0) if time_s.size > 1 else 0.0,
        "v_at_s": _interp(time_s, voltage, v_at_s),
        "v_drop": _interp(time_s, voltage, t0) - _interp(time_s, voltage, t1),
        "temp_mean": float(temperature.mean()) if temperature.size else np.nan,
        "temp_max": float(temperature.max()) if temperature.size else np.nan,
        "temp_rise": float(temperature[-1] - temperature[0]) if temperature.size else np.nan,
    })


def build_features(measurements: pd.DataFrame, feature_config: dict | None = None) -> pd.DataFrame:
    config = feature_config or {}
    v_at_s = config.get("v_at_s", 60.0)
    drop_window_s = tuple(config.get("drop_window_s", (10.0, 105.0)))
    early_window_s = config.get("early_window_s", max(v_at_s, drop_window_s[1]))
    if max(v_at_s, drop_window_s[1]) > early_window_s:
        raise ValueError("v_at_s and drop_window_s must lie inside early_window_s")

    per_cycle = (
        measurements.groupby(["cell_id", "cycle"], sort=True)[["time_s", "voltage_V", "current_A", "temperature_C"]]
        .apply(_cycle_summary, v_at_s=v_at_s, drop_window_s=drop_window_s, early_window_s=early_window_s)
        .reset_index()
        .sort_values(["cell_id", "cycle"])
    )
    by_cell = per_cycle.groupby("cell_id", sort=False)
    # Shift by one: cycle c only knows the throughput of cycles < c.
    per_cycle["cum_Ah_prev"] = by_cell["cycle_Ah"].transform(lambda s: s.cumsum().shift(1, fill_value=0.0))
    # Reference = the cell's first observed cycle, which is always in the past of any cutoff.
    per_cycle["v_at_s_delta"] = per_cycle["v_at_s"] - by_cell["v_at_s"].transform("first")
    per_cycle["v_drop_delta"] = per_cycle["v_drop"] - by_cell["v_drop"].transform("first")
    return per_cycle[["cell_id"] + FEATURE_COLUMNS].reset_index(drop=True)


def build_dataset(measurements: pd.DataFrame, targets: pd.DataFrame, feature_config: dict | None = None) -> pd.DataFrame:
    features = build_features(measurements, feature_config)
    return features.merge(targets, on=["cell_id", "cycle"], how="inner", validate="one_to_one")
