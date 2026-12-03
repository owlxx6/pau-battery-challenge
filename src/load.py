"""Dataset adapters.

Every adapter returns the same two tables, so the rest of the pipeline never
sees dataset-specific structure:

measurements: one row per sample
    cell_id (str), cycle (int, 1-based, per cell), time_s (float, from cycle start),
    voltage_V, current_A (discharge < 0), temperature_C, + optional columns
targets: one row per (cell_id, cycle)
    cell_id, cycle, SoH (fraction), RUL (cycles left until EOL; NaN if EOL never reached)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

MEASUREMENT_COLUMNS = ["cell_id", "cycle", "time_s", "voltage_V", "current_A", "temperature_C"]
TARGET_COLUMNS = ["cell_id", "cycle", "SoH", "RUL"]


def load(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    adapters = {"nasa": load_nasa, "daher": load_daher}
    dataset = config["dataset"]
    if dataset not in adapters:
        raise ValueError(f"unknown dataset {dataset!r}, expected one of {list(adapters)}")
    measurements, targets = adapters[dataset](config)
    check_schema(measurements, targets)
    return measurements, targets


def check_schema(measurements: pd.DataFrame, targets: pd.DataFrame) -> None:
    missing_m = set(MEASUREMENT_COLUMNS) - set(measurements.columns)
    missing_t = set(TARGET_COLUMNS) - set(targets.columns)
    if missing_m or missing_t:
        raise ValueError(f"schema error: measurements missing {missing_m}, targets missing {missing_t}")
    if targets.duplicated(["cell_id", "cycle"]).any():
        raise ValueError("targets has duplicate (cell_id, cycle) rows")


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


# ---------------------------------------------------------------- NASA PCoE
def load_nasa(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """NASA PCoE battery aging set (B0005/6/7/18): one .mat per cell.

    Only discharge operations are kept; `cycle` = discharge index (1..N) per cell.
    Capacity comes from the NASA-provided `Capacity` field of each discharge.
    """
    data_dir = Path(config["data_dir"])
    min_samples = config.get("min_samples_per_cycle", 20)
    measurement_parts, capacity_rows = [], []

    for cell_id in config["cells"]:
        mat = loadmat(data_dir / f"{cell_id}.mat", simplify_cells=True)
        operations = mat[cell_id]["cycle"]
        cycle = 0
        for operation in operations:
            if operation["type"] != "discharge":
                continue
            data = operation["data"]
            time_s = np.asarray(data["Time"], dtype=float)
            if time_s.size < min_samples:
                continue
            cycle += 1
            measurement_parts.append(pd.DataFrame({
                "cell_id": cell_id,
                "cycle": cycle,
                "time_s": time_s - time_s[0],
                "voltage_V": np.asarray(data["Voltage_measured"], dtype=float),
                "current_A": np.asarray(data["Current_measured"], dtype=float),
                "temperature_C": np.asarray(data["Temperature_measured"], dtype=float),
                "ambient_C": float(operation["ambient_temperature"]),
            }))
            capacity_rows.append((cell_id, cycle, float(data["Capacity"])))

    measurements = pd.concat(measurement_parts, ignore_index=True)
    capacity = pd.DataFrame(capacity_rows, columns=["cell_id", "cycle", "capacity_Ah"])
    return measurements, targets_from_capacity(capacity, config)


# ---------------------------------------------------------------- Daher (stub)
def load_daher(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Official challenge data, available 18:00. To implement:

    1. read raw files from config["data_dir"]
    2. map columns to MEASUREMENT_COLUMNS (seconds, volts, amps with discharge < 0, Celsius),
       keep any extra signal as an optional column
    3. targets: if SoH/RUL are given, rename to TARGET_COLUMNS; if only capacity is given,
       build [cell_id, cycle, capacity_Ah] and call targets_from_capacity(capacity, config)
    """
    raise NotImplementedError("Daher adapter: schema not known yet (dataset released at 18:00)")
