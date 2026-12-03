"""Feature sets: one row per (cell_id, cycle cutoff), from data observable at that cutoff only.

Add a feature set with ONE decorated function, in your own file src/plugins/<name>.py:

    from src.features import register_features

    @register_features("dqdv")
    def compute(measurements: pd.DataFrame, cutoff: int) -> pd.DataFrame:
        ...  # return one row per cell_id (index = cell_id), one numeric column per feature

Leak firewall: `measurements` only holds what is observable at `cutoff` (see observable_at):
completed cycles < cutoff in full, plus the first `observable_window_s` seconds of the cutoff cycle,
for the cells that reach that cycle. Rows are sorted by cell_id, cycle, time_s; cell_id is categorical.
src/test_features.py runs the leakage tests on every registered feature set automatically.
`cycle` (the cutoff itself, i.e. age) is always added as a feature by the framework.
"""
from collections.abc import Callable

import numpy as np
import pandas as pd

FEATURE_SETS: dict[str, Callable[[pd.DataFrame, int], pd.DataFrame]] = {}
RESERVED_COLUMNS = {"cell_id", "cycle", "SoH", "RUL", "base"}
DEFAULT_OBSERVABLE_WINDOW_S = 120.0


def register_features(name: str):
    def decorator(fn):
        if name in FEATURE_SETS:
            raise ValueError(f"feature set {name!r} is already registered")
        FEATURE_SETS[name] = fn
        return fn
    return decorator


def get_feature_set(name: str):
    if name not in FEATURE_SETS:
        from src.plugins import load_plugins
        load_plugins()
    if name not in FEATURE_SETS:
        raise ValueError(f"unknown feature set {name!r}, registered: {sorted(FEATURE_SETS)}")
    return FEATURE_SETS[name]


# ---------------------------------------------------------------- framework
def cell_codes(cell_id: pd.Series) -> tuple[np.ndarray, pd.Index]:
    """Integer code per row + labels (free for the categorical cell_id the framework passes)."""
    if isinstance(cell_id.dtype, pd.CategoricalDtype):
        return cell_id.cat.codes.to_numpy(), cell_id.cat.categories
    codes, labels = pd.factorize(cell_id)
    return codes, pd.Index(labels)


def observable_at(measurements: pd.DataFrame, cutoff: int, window_s: float | None) -> pd.DataFrame:
    """Everything a model may see when predicting at `cutoff`. window_s=None: whole cutoff cycle observable."""
    codes, _ = cell_codes(measurements["cell_id"])
    cycle, time_s = measurements["cycle"].to_numpy(), measurements["time_s"].to_numpy()
    in_cutoff_cycle = cycle == cutoff
    reaches_cutoff = np.isin(codes, np.unique(codes[in_cutoff_cycle]))
    if window_s is not None:
        in_cutoff_cycle &= time_s <= window_s
    return measurements[reaches_cutoff & ((cycle < cutoff) | in_cutoff_cycle)]


def _check_output(name: str, out: pd.DataFrame, cells: np.ndarray) -> pd.DataFrame:
    if not isinstance(out, pd.DataFrame):
        raise TypeError(f"feature set {name!r} must return a DataFrame, got {type(out).__name__}")
    if "cell_id" in out.columns:
        out = out.set_index("cell_id")
    if set(out.index) != set(cells) or out.index.duplicated().any():
        raise ValueError(f"feature set {name!r} must return exactly one row per observed cell")
    clash = RESERVED_COLUMNS & set(out.columns)
    if clash:
        raise ValueError(f"feature set {name!r} uses reserved column names {sorted(clash)}")
    return out


def build_features(measurements: pd.DataFrame, feature_sets: list[str],
                   window_s: float | None = DEFAULT_OBSERVABLE_WINDOW_S) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Returns ([cell_id, cycle, <features>...], {set name: its columns}). Each set is computed once."""
    measurements = measurements.sort_values(["cell_id", "cycle", "time_s"], kind="stable").reset_index(drop=True)
    # categorical cell_id: integer codes make the 1-call-per-cutoff loop cheap (no string hashing/copies)
    measurements["cell_id"] = measurements["cell_id"].astype("category")
    functions = {name: get_feature_set(name) for name in dict.fromkeys(feature_sets)}
    parts: dict[str, list[pd.DataFrame]] = {name: [] for name in functions}
    for cutoff in sorted(measurements["cycle"].unique()):
        observed = observable_at(measurements, cutoff, window_s)
        cells = observed.loc[observed["cycle"] == cutoff, "cell_id"].unique()
        for name, fn in functions.items():
            out = _check_output(name, fn(observed, int(cutoff)), cells)
            parts[name].append(out.assign(cycle=int(cutoff)).rename_axis("cell_id").reset_index())

    frame = None
    columns: dict[str, list[str]] = {}
    for name, frames in parts.items():
        block = pd.concat(frames, ignore_index=True)
        columns[name] = [c for c in block.columns if c not in ("cell_id", "cycle")]
        overlap = set(columns[name]) & set(frame.columns if frame is not None else [])
        if overlap:
            raise ValueError(f"feature set {name!r} redefines columns {sorted(overlap)}")
        frame = block if frame is None else frame.merge(block, on=["cell_id", "cycle"], how="outer")
    frame["cell_id"] = frame["cell_id"].astype(str)
    return frame.sort_values(["cell_id", "cycle"]).reset_index(drop=True), columns


def build_dataset(measurements: pd.DataFrame, targets: pd.DataFrame, feature_sets: list[str],
                  window_s: float | None = DEFAULT_OBSERVABLE_WINDOW_S) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Features for every observed (cell, cycle); targets left-joined (NaN for unlabelled test cells)."""
    features, columns = build_features(measurements, feature_sets, window_s)
    dataset = features.merge(targets, on=["cell_id", "cycle"], how="left", validate="one_to_one")
    return dataset, columns


# ---------------------------------------------------------------- built-in feature set
V_AT_S = 60.0                 # voltage read 60 s into the discharge
DROP_WINDOW_S = (10.0, 105.0)  # V(10 s) - V(105 s): internal resistance proxy
TEMP_WINDOW_S = 105.0          # temperature stats over the first 105 s
READ_WINDOW_S = 120.0          # samples used for the above, same on every cycle (needs observable window >= 120 s)


def _early_window_stats(codes: np.ndarray, t: np.ndarray, v: np.ndarray, temp_all: np.ndarray) -> dict[int, dict]:
    """Per cell code, from the early part of one cycle per cell (arrays sorted by cell, time)."""
    records = {}
    for code in np.unique(codes):
        sel = codes == code
        ti, vi = t[sel], v[sel]
        temp = temp_all[sel][ti <= TEMP_WINDOW_S]

        def interp(at: float) -> float:
            return float(np.interp(at, ti, vi)) if ti.size and ti[0] <= at <= ti[-1] else np.nan

        records[int(code)] = {
            "v_at_s": interp(V_AT_S),
            "v_drop": interp(DROP_WINDOW_S[0]) - interp(DROP_WINDOW_S[1]),
            "temp_mean": temp.mean() if temp.size else np.nan,
            "temp_max": temp.max() if temp.size else np.nan,
            "temp_rise": temp[-1] - temp[0] if temp.size else np.nan,
        }
    return records


@register_features("base")
def base_features(measurements: pd.DataFrame, cutoff: int) -> pd.DataFrame:
    codes, labels = cell_codes(measurements["cell_id"])
    cycle, t = measurements["cycle"].to_numpy(), measurements["time_s"].to_numpy()
    v, temp = measurements["voltage_V"].to_numpy(), measurements["temperature_C"].to_numpy()
    current = np.abs(measurements["current_A"].to_numpy())

    # Ah discharged in completed cycles: trapezoid of |I| dt, never across a cycle or cell boundary
    past = cycle < cutoff
    same_cycle = past[1:] & (codes[1:] == codes[:-1]) & (cycle[1:] == cycle[:-1])
    segment = np.where(same_cycle, 0.5 * (current[1:] + current[:-1]) * (t[1:] - t[:-1]), 0.0) / 3600.0
    cum_ah = np.bincount(codes[1:], weights=segment, minlength=len(labels)) if codes.size > 1 else np.zeros(len(labels))

    early = t <= READ_WINDOW_S
    block_start = np.r_[True, codes[1:] != codes[:-1]]   # rows sorted by cell, cycle: first row = first cycle
    first_cycle = np.zeros(len(labels), dtype=cycle.dtype)
    first_cycle[codes[block_start]] = cycle[block_start]
    now_rows, first_rows = (cycle == cutoff) & early, (cycle == first_cycle[codes]) & early
    current_stats = _early_window_stats(codes[now_rows], t[now_rows], v[now_rows], temp[now_rows])
    reference = _early_window_stats(codes[first_rows], t[first_rows], v[first_rows], temp[first_rows])

    rows = {}
    nan = {"v_at_s": np.nan, "v_drop": np.nan, "temp_mean": np.nan, "temp_max": np.nan, "temp_rise": np.nan}
    for code in np.unique(codes[cycle == cutoff]):
        now, ref = current_stats.get(int(code), nan), reference.get(int(code), nan)
        rows[labels[code]] = {  # column order matters for tie-breaking in LightGBM / ElasticNet: keep it stable
            "cum_Ah_prev": cum_ah[code], "v_at_s": now["v_at_s"], "v_drop": now["v_drop"],
            # drift vs the cell's own first cycle (always in the past, or the cutoff cycle itself)
            "v_at_s_delta": now["v_at_s"] - ref["v_at_s"], "v_drop_delta": now["v_drop"] - ref["v_drop"],
            "temp_mean": now["temp_mean"], "temp_max": now["temp_max"], "temp_rise": now["temp_rise"],
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("cell_id")
