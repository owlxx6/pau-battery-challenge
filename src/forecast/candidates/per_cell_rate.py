"""Submission per_cell_rate: SoH falls linearly from the last check-up at the cell's OWN recent fade rate.

rate = slope of a straight line through the last `window` check-ups of the cell (>= 2 needed); with fewer, a prior rate
learned on the training cells with a similar stress profile (temperature, SoC, rest; no domain id is given at inference).
The fade is optionally capped at `max_horizon` EFC after the anchor (the real curves flatten: an uncapped line overshoots
at long horizons). The curve is clipped to [0, 100] and never rises. numpy only; weights.json next to this file.
"""
from pathlib import Path

import numpy as np

try:
    from common import CellCache, PriorTable, curve_from_decay, load_json, make_monotone
except ImportError:  # imported from the repo package (training, tests)
    from src.forecast.common import CellCache, PriorTable, curve_from_decay, load_json, make_monotone


class Model:
    def __init__(self, weights: dict) -> None:
        self.window = int(weights["window"])
        self.max_horizon = weights.get("max_horizon")
        self.prior = PriorTable(weights["prior"])
        self.cache = CellCache()


def load_model() -> Model:
    return Model(load_json(Path(__file__).resolve().parent / "weights.json"))


def own_rate(e: np.ndarray, s: np.ndarray, window: int) -> float | None:
    """SoH points lost per EFC on the last `window` check-ups, None when they do not define a slope."""
    e, s = e[-window:], s[-window:]
    if len(e) < 2 or np.ptp(e) < 1e-9:
        return None
    centred = e - e.mean()
    return float(max(-(centred @ (s - s.mean())) / (centred @ centred), 0.0))


def predict(model: Model, history_df, target_efc) -> np.ndarray:
    cache = model.cache.update(history_df)
    e, s = cache.checkups()
    rate = own_rate(e, s, model.window)
    if rate is None:
        rate = model.prior.rate_prior(cache.descriptor())
    anchor_e = cache.anchor()[0]
    cap = np.inf if model.max_horizon is None else anchor_e + float(model.max_horizon)
    curve = curve_from_decay(cache, target_efc, lambda z: rate * np.minimum(z, cap))
    return make_monotone(target_efc, curve)
