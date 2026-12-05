"""Use residual_ml until enough history is available to route the cell once."""
from pathlib import Path
from typing import Protocol
import warnings

import numpy as np

try:
    from common import load_json
    from ood import OODDetector
    from ood_stress import StressDetector, is_stress_weights
    import power_law
    import residual_ml
except ImportError:
    from src.forecast.common import load_json
    from src.forecast.candidates import power_law, residual_ml
    from src.forecast.ood import OODDetector
    from src.forecast.ood_stress import StressDetector, is_stress_weights


MIN_DETECTOR_ROWS = 33


class Detector(Protocol):
    def is_out_of_domain(self, history_df) -> bool:
        """Classify a cell at the first forecast with at least 33 history rows."""
        ...


class OODAdapter:
    """The detector the weights were fitted for: the stress detector (ood_stress.py) when they say so, else the one of ood.py."""

    def __init__(self, weights: dict) -> None:
        self.detector = StressDetector(weights) if is_stress_weights(weights) else OODDetector(weights)

    def is_out_of_domain(self, history_df) -> bool:
        return self.detector.classify(history_df)["is_ood"]


class Model:
    """The worker deep-copies a fresh model before starting each cell."""

    def __init__(self, weights: dict, detector: Detector | None = None) -> None:
        self.residual = residual_ml.Model(weights)
        # The residual model embeds its fitted power law. Both routes share one cache.
        self.detector = detector
        self.out_of_domain: bool | None = True if detector is None else None
        self.detector_error: str | None = None


def load_model() -> Model:
    weights = load_json(Path(__file__).resolve().parent / "weights.json")
    detector = OODAdapter(weights["ood"]) if "ood" in weights else None
    if detector is None:
        warnings.warn("Hybrid weights have no OOD detector. Using power_law.", RuntimeWarning, stacklevel=2)
    return Model(weights, detector)


def predict(model: Model, history_df, target_efc) -> np.ndarray:
    if model.detector is not None and model.out_of_domain is None and len(history_df) >= MIN_DETECTOR_ROWS:
        try:
            decision = model.detector.is_out_of_domain(history_df.iloc[:MIN_DETECTOR_ROWS].copy())
            if not isinstance(decision, (bool, np.bool_)):
                raise TypeError(f"expected a boolean detector decision, got {decision!r}")
            model.out_of_domain = bool(decision)
        except Exception as error:
            model.out_of_domain = True
            model.detector_error = f"{type(error).__name__}: {error}"
            warnings.warn(f"Hybrid detector failed. Using power_law. {model.detector_error}", RuntimeWarning, stacklevel=2)
    if model.out_of_domain:
        prediction = power_law.predict(model.residual.base, history_df, target_efc)
    else:
        prediction = residual_ml.predict(model.residual, history_df, target_efc)

    # Apply the same cap even when a target precedes the last check-up.
    ceiling = min(max(model.residual.cache.anchor()[1], 0.0), 100.0)
    return np.clip(prediction, 0.0, ceiling)
