"""Submission file writer. Placeholder format until the organizers publish theirs."""
from pathlib import Path

import pandas as pd

SUBMISSION_COLUMNS = ["cell_id", "cycle", "SoH_pred", "RUL_pred"]


def write_submission(df: pd.DataFrame, path: str | Path) -> Path:
    missing = set(SUBMISSION_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"submission is missing columns {sorted(missing)}")
    if df.duplicated(["cell_id", "cycle"]).any():
        raise ValueError("submission has duplicate (cell_id, cycle) rows")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df[SUBMISSION_COLUMNS].sort_values(["cell_id", "cycle"]).to_csv(path, index=False)
    return path
