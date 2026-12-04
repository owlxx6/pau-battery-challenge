"""The 27 model inputs of the Daher data, in the order of the organizers' schema.json (history_df columns at inference)."""
FEATURES = [
    "EFC", "age_days", "v_mean", "v_std", "i_mean", "i_std", "i_rms", "t_mean", "t_min", "t_max", "t_delta", "soc_mean", "soc_std",
    "soc_delta", "rest_fraction", "charge_Ah", "discharge_Ah", "max_rest_hours", "duration_hours", "delta_EFC",
    "high_soc_hours_cumulative", "hot_hours_cumulative", "cold_hours_cumulative", "high_c_rate_hours_cumulative", "has_cu",
    "soh_last_cu", "EFC_last_cu",
]
TARGET = "soh_pct"
IDENTITY = ["cell_id", "domain_id", "point_index"]
