"""Reference submission anchor_only: no fade at all, SoH stays at the last check-up. Not a model, a floor to beat."""
import numpy as np

try:
    from common import CellCache
except ImportError:  # imported from the repo package (tests)
    from src.forecast.common import CellCache


class Model:
    def __init__(self) -> None:
        self.cache = CellCache()


def load_model() -> Model:
    return Model()


def predict(model: Model, history_df, target_efc) -> np.ndarray:
    anchor = model.cache.update(history_df).anchor()[1]
    return np.full(len(np.asarray(target_efc)), anchor)
