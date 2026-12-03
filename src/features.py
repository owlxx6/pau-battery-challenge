"""Feature sets: one row per (cell_id, cycle cutoff), from data observable at that cutoff only.

Preferred, O(n) in cycles: a per-cycle feature set, in your own file src/plugins/<name>.py:

    from src.features import register_cycle_features

    def combine(now: pd.DataFrame, past: pd.DataFrame) -> pd.DataFrame:   # optional
        ...  # history features with CAUSAL ops only, see below

    @register_cycle_features("dqdv", combine=combine)
    def summarize(cycle: pd.DataFrame) -> dict[str, float]:
        ...  # stats of ONE cycle (one cell), from that cycle's rows only

The framework calls summarize() once per cycle on the observable window (first
`observable_window_s` seconds) -> `now`, and once on the full cycle -> `past`, shifted by one
cycle per cell, so row c of `past` holds cycle c-1. Both are indexed by (cell_id, cycle), sorted.
combine() returns a frame on the same index. Allowed along cycles, per cell
(groupby(level="cell_id")): cumsum, cummax, expanding, trailing rolling, shift(k >= 0), first row.
Never: whole-group mean/transform, bfill, shift(-k), centered windows (the leak tests catch them).
Without combine, the features are the `now` stats.

Simple but O(n^2), for quick prototypes: a per-cutoff feature set

    @register_features("name")
    def compute(measurements: pd.DataFrame, cutoff: int) -> pd.DataFrame:  # one row per cell_id

where `measurements` only holds what is observable at `cutoff` (see observable_at), cell_id categorical.

src/test_features.py runs the leakage tests on every registered feature set automatically.
`cycle` (the cutoff itself, i.e. age) is always added as a feature by the framework.
"""
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

RESERVED_COLUMNS = {"cell_id", "cycle", "SoH", "RUL", "base"}
DEFAULT_OBSERVABLE_WINDOW_S = 120.0


@dataclass(frozen=True)
class FeatureSet:
    summarize: Callable[[pd.DataFrame], dict] | None = None                      # per-cycle sets
    combine: Callable[[pd.DataFrame, pd.DataFrame], pd.DataFrame] | None = None  # per-cycle sets
    compute: Callable[[pd.DataFrame, int], pd.DataFrame] | None = None           # per-cutoff sets


FEATURE_SETS: dict[str, FeatureSet] = {}


def _register(name: str, feature_set: FeatureSet) -> None:
    if name in FEATURE_SETS:
        raise ValueError(f"feature set {name!r} is already registered")
    FEATURE_SETS[name] = feature_set


def register_cycle_features(name: str, combine: Callable | None = None):
    def decorator(summarize):
        _register(name, FeatureSet(summarize=summarize, combine=combine))
        return summarize
    return decorator


def register_features(name: str):
    def decorator(compute):
        _register(name, FeatureSet(compute=compute))
        return compute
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


def _per_cutoff_block(measurements: pd.DataFrame, name: str, compute: Callable, window_s: float | None) -> pd.DataFrame:
    """O(n^2): one call per cutoff on the observable data."""
    parts = []
    for cutoff in sorted(measurements["cycle"].unique()):
        observed = observable_at(measurements, cutoff, window_s)
        cells = observed.loc[observed["cycle"] == cutoff, "cell_id"].unique()
        out = _check_output(name, compute(observed, int(cutoff)), cells)
        parts.append(out.assign(cycle=int(cutoff)).rename_axis("cell_id").reset_index())
    return pd.concat(parts, ignore_index=True)


def _cycle_blocks(measurements: pd.DataFrame, window_s: float | None) -> pd.DataFrame:
    """One row per (cell, cycle): row range [start, stop) and end of the observable window."""
    codes, labels = cell_codes(measurements["cell_id"])
    cycle, time_s = measurements["cycle"].to_numpy(), measurements["time_s"].to_numpy()
    starts = np.flatnonzero(np.r_[True, (codes[1:] != codes[:-1]) | (cycle[1:] != cycle[:-1])])
    stops = np.r_[starts[1:], len(cycle)]
    if window_s is None:
        window_stops = stops
    else:  # time is sorted within a cycle
        window_stops = np.array([s + np.searchsorted(time_s[s:e], window_s, side="right") for s, e in zip(starts, stops)])
    return pd.DataFrame({"cell_id": np.asarray(labels.astype(str))[codes[starts]], "cycle": cycle[starts],
                         "start": starts, "stop": stops, "window_stop": window_stops})


def _per_cycle_block(measurements: pd.DataFrame, name: str, feature_set: FeatureSet, blocks: pd.DataFrame) -> pd.DataFrame:
    """O(n): summarize each cycle once (window + full), then causal history ops in combine()."""
    index = pd.MultiIndex.from_frame(blocks[["cell_id", "cycle"]])
    observable = (blocks["window_stop"] > blocks["start"]).to_numpy()
    now = pd.DataFrame([feature_set.summarize(measurements.iloc[s:w]) if s < w else {}
                        for s, w in zip(blocks["start"], blocks["window_stop"])], index=index)
    if feature_set.combine is None:
        out = now
    else:
        full = pd.DataFrame([feature_set.summarize(measurements.iloc[s:e]) for s, e in zip(blocks["start"], blocks["stop"])],
                            index=index)
        past = full.groupby(level="cell_id", sort=False).shift(1)  # row c = cycle c-1: never the cycle itself
        out = feature_set.combine(now, past)
    if not isinstance(out, pd.DataFrame) or not out.index.equals(index):
        raise ValueError(f"feature set {name!r}: combine() must return a DataFrame on the index of `now`")
    clash = RESERVED_COLUMNS & set(out.columns)
    if clash:
        raise ValueError(f"feature set {name!r} uses reserved column names {sorted(clash)}")
    return out[observable].reset_index()


def build_features(measurements: pd.DataFrame, feature_sets: list[str],
                   window_s: float | None = DEFAULT_OBSERVABLE_WINDOW_S) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Returns ([cell_id, cycle, <features>...], {set name: its columns}). Each set is computed once."""
    measurements = measurements.sort_values(["cell_id", "cycle", "time_s"], kind="stable").reset_index(drop=True)
    # categorical cell_id: integer codes keep the per-cutoff loop cheap (no string hashing/copies)
    measurements["cell_id"] = measurements["cell_id"].astype("category")
    sets = {name: get_feature_set(name) for name in dict.fromkeys(feature_sets)}
    blocks = _cycle_blocks(measurements, window_s) if any(fs.summarize for fs in sets.values()) else None

    frame = None
    columns: dict[str, list[str]] = {}
    for name, feature_set in sets.items():
        if feature_set.summarize is not None:
            block = _per_cycle_block(measurements, name, feature_set, blocks)
        else:
            block = _per_cutoff_block(measurements, name, feature_set.compute, window_s)
        block["cell_id"] = block["cell_id"].astype(str)
        block["cycle"] = block["cycle"].astype(int)
        columns[name] = [c for c in block.columns if c not in ("cell_id", "cycle")]
        overlap = set(columns[name]) & set(frame.columns if frame is not None else [])
        if overlap:
            raise ValueError(f"feature set {name!r} redefines columns {sorted(overlap)}")
        frame = block if frame is None else frame.merge(block, on=["cell_id", "cycle"], how="outer")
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


def base_summary(cycle: pd.DataFrame) -> dict[str, float]:
    """Stats of ONE cycle, from its own rows only."""
    t, v = cycle["time_s"].to_numpy(), cycle["voltage_V"].to_numpy()
    current, temp_all = np.abs(cycle["current_A"].to_numpy()), cycle["temperature_C"].to_numpy()
    early = t <= READ_WINDOW_S
    ti, vi = t[early], v[early]
    temp = temp_all[early][ti <= TEMP_WINDOW_S]

    def interp(at: float) -> float:
        return float(np.interp(at, ti, vi)) if ti.size and ti[0] <= at <= ti[-1] else np.nan

    return {
        "Ah": float(np.sum(0.5 * (current[1:] + current[:-1]) * np.diff(t)) / 3600.0),  # trapezoid of |I| dt
        "v_at_s": interp(V_AT_S),
        "v_drop": interp(DROP_WINDOW_S[0]) - interp(DROP_WINDOW_S[1]),
        "temp_mean": temp.mean() if temp.size else np.nan,
        "temp_max": temp.max() if temp.size else np.nan,
        "temp_rise": temp[-1] - temp[0] if temp.size else np.nan,
    }


def base_combine(now: pd.DataFrame, past: pd.DataFrame) -> pd.DataFrame:
    # reference = the cell's own first cycle: in the past of every cutoff, or the cutoff itself
    first = now.groupby(level="cell_id", sort=False).head(1).droplevel("cycle")
    reference = first.reindex(now.index.get_level_values("cell_id")).set_axis(now.index)
    out = pd.DataFrame(index=now.index)  # column order matters for tie-breaking in LightGBM / ElasticNet
    out["cum_Ah_prev"] = past["Ah"].groupby(level="cell_id", sort=False).cumsum().fillna(0.0)  # cycles < c
    out["v_at_s"], out["v_drop"] = now["v_at_s"], now["v_drop"]
    out["v_at_s_delta"] = now["v_at_s"] - reference["v_at_s"]
    out["v_drop_delta"] = now["v_drop"] - reference["v_drop"]
    out[["temp_mean", "temp_max", "temp_rise"]] = now[["temp_mean", "temp_max", "temp_rise"]]
    return out


register_cycle_features("base", combine=base_combine)(base_summary)
