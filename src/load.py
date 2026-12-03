"""Dataset loading through the adapter registry (src/adapters/).

Every adapter returns the same two tables, so the rest of the pipeline never
sees dataset-specific structure:

measurements: one row per sample
    cell_id (str), cycle (int, 1-based, per cell), time_s (float, from cycle start),
    voltage_V, current_A (discharge < 0), temperature_C, + optional columns
targets: one row per (cell_id, cycle)
    cell_id, cycle, SoH (fraction), RUL (cycles left until EOL; NaN if EOL never reached)
    Unlabelled cells (e.g. a hidden test set) may be missing from targets.
"""
import numpy as np
import pandas as pd

from src.adapters import get_adapter

MEASUREMENT_COLUMNS = ["cell_id", "cycle", "time_s", "voltage_V", "current_A", "temperature_C"]
TARGET_COLUMNS = ["cell_id", "cycle", "SoH", "RUL"]


def load(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    measurements, targets = get_adapter(config["dataset"])(config)
    check_schema(measurements, targets)
    return measurements, targets


def check_schema(measurements: pd.DataFrame, targets: pd.DataFrame) -> None:
    missing_m = set(MEASUREMENT_COLUMNS) - set(measurements.columns)
    missing_t = set(TARGET_COLUMNS) - set(targets.columns)
    if missing_m or missing_t:
        raise ValueError(f"schema error: measurements missing {missing_m}, targets missing {missing_t}")
    if targets.duplicated(["cell_id", "cycle"]).any():
        raise ValueError("targets has duplicate (cell_id, cycle) rows")


def drop_post_eol_rul(targets: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """RUL is undefined after end of life: keep the EOL cycle (RUL = 0), blank RUL on later cycles.

    SoH is kept on every cycle. EOL = first cycle with RUL <= 0, so this also works for adapters
    that provide RUL directly. Returns the cleaned targets and the number of RUL rows dropped per cell.
    """
    targets = targets.copy()
    eol_cycle = targets.loc[targets["RUL"] <= 0].groupby("cell_id")["cycle"].min()
    after_eol = targets["cycle"] > targets["cell_id"].map(eol_cycle)  # censored cells: NaN -> False
    dropped = targets.loc[after_eol & targets["RUL"].notna()].groupby("cell_id").size()
    targets.loc[after_eol, "RUL"] = np.nan
    return targets, {cell: int(dropped.get(cell, 0)) for cell in sorted(targets["cell_id"].unique())}


def targets_from_capacity(capacity: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Generic SoH/RUL from a [cell_id, cycle, capacity_Ah] table.

    SoH = capacity / reference, reference = nominal capacity or the cell's first-cycle capacity.
    EOL = first cycle where SoH < eol_soh. RUL = EOL - cycle (clipped at 0), NaN if the cell
    never reaches EOL (right-censored: excluded from RUL training and scoring).
    """
    df = capacity.sort_values(["cell_id", "cycle"]).copy()
    if config.get("soh_reference", "nominal") == "initial":
        reference = df.groupby("cell_id")["capacity_Ah"].transform("first")
    else:
        reference = config["nominal_capacity_Ah"]
    df["SoH"] = df["capacity_Ah"] / reference

    eol_soh = config["eol_soh"]

    def first_eol(group: pd.DataFrame) -> float:
        below = group.loc[group["SoH"] < eol_soh, "cycle"]
        return float(below.iloc[0]) if len(below) else np.nan

    eol_cycle = df.groupby("cell_id")[["cycle", "SoH"]].apply(first_eol).rename("eol_cycle")
    df = df.join(eol_cycle, on="cell_id")
    df["RUL"] = (df["eol_cycle"] - df["cycle"]).clip(lower=0)
    return df[TARGET_COLUMNS + ["capacity_Ah", "eol_cycle"]].reset_index(drop=True)
