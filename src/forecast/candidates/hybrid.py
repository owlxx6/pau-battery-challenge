"""Route a cell once, using only the history at its first forecast origin."""
from pathlib import Path
from typing import Protocol

import numpy as np

try:
    from common import load_json
    import power_law
    import residual_ml
except ImportError:
    from src.forecast.common import load_json
    from src.forecast.candidates import power_law, residual_ml


class Detector(Protocol):
    def is_out_of_domain(self, history_df) -> bool:
        """Classify a cell from its first available history, possibly one row."""
        ...


class AlwaysInDomain:
    """Placeholder until the stress-based detector is ready."""

    def is_out_of_domain(self, history_df) -> bool:
        return False


class Model:
    """The worker deep-copies a fresh model before starting each cell."""

    def __init__(self, weights: dict, detector: Detector | None = None) -> None:
        self.residual = residual_ml.Model(weights)
        # The residual model embeds its fitted power law. Both routes share one cache.
        self.detector = AlwaysInDomain() if detector is None else detector
        self.out_of_domain: bool | None = None


def load_model() -> Model:
    return Model(load_json(Path(__file__).resolve().parent / "weights.json"))


def predict(model: Model, history_df, target_efc) -> np.ndarray:
    if model.out_of_domain is None:
        model.out_of_domain = bool(model.detector.is_out_of_domain(history_df))
    if model.out_of_domain:
        prediction = power_law.predict(model.residual.base, history_df, target_efc)
    else:
        prediction = residual_ml.predict(model.residual, history_df, target_efc)

    # Apply the same cap even when a target precedes the last check-up.
    ceiling = np.clip(model.residual.cache.anchor()[1], 0.0, 100.0)
    return np.clip(prediction, 0.0, ceiling)
