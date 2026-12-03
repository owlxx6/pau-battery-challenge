"""Official challenge data (IA Pau x Daher). Stub until the schema is known."""
import pandas as pd

from src.adapters import register_adapter


@register_adapter("daher")
def load(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """To implement:

    1. read raw files from config["data_dir"]
    2. map columns to MEASUREMENT_COLUMNS (seconds, volts, amps with discharge < 0, Celsius),
       keep any extra signal as an optional column
    3. targets: if SoH/RUL are given, rename to TARGET_COLUMNS; if only capacity is given,
       build [cell_id, cycle, capacity_Ah] and call src.load.targets_from_capacity(capacity, config)
    Unlabelled (test) cells: return their measurements; they may be absent from targets.
    """
    raise NotImplementedError("Daher adapter: schema not known yet")
