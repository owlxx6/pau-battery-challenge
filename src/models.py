"""Model registry. Add a model with ONE decorated function, in your own file src/plugins/<name>.py:

    from src.models import register_model

    @register_model("gpr")
    def build(cfg: dict):
        return make_pipeline(StandardScaler(), GaussianProcessRegressor(...))  # any sklearn-compatible estimator

cfg = the experiment's `params` + cfg["target"] ("SoH" or "RUL") + cfg["feature_names"] (column order).
The estimator is built at fit time, inside each training fold, so scalers etc. only see training rows.

Every registered estimator is wrapped in Model, which adds explain(X) -> per-sample contributions:
- estimator has its own explain(X)                       -> used as is ("custom")
- linear (coef_), alone or after imputer/scaler steps   -> coef * transformed x, exact ("linear")
- LightGBM, alone or after such steps                   -> TreeSHAP via pred_contrib, exact ("treeshap")
- anything else                                          -> occlusion vs training medians, approximate
"""
import inspect

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

MODEL_BUILDERS: dict = {}
RESERVED_CFG_KEYS = {"target", "feature_names"}


def register_model(name: str):
    def decorator(build):
        if name in MODEL_BUILDERS:
            raise ValueError(f"model {name!r} is already registered")
        MODEL_BUILDERS[name] = build
        return build
    return decorator


def get_model_builder(name: str):
    if name not in MODEL_BUILDERS:
        from src.plugins import load_plugins
        load_plugins()
    if name not in MODEL_BUILDERS:
        raise ValueError(f"unknown model {name!r}, registered: {sorted(MODEL_BUILDERS)}")
    return MODEL_BUILDERS[name]


class Model:
    """Wraps a registered estimator: fit / predict / explain with a uniform interface."""

    def __init__(self, name: str, target: str, params: dict | None = None):
        self.name, self.target, self.params = name, target, dict(params or {})
        clash = RESERVED_CFG_KEYS & set(self.params)
        if clash:
            raise ValueError(f"params may not use reserved keys {sorted(clash)}")

    def fit(self, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray | None = None) -> "Model":
        self.columns_ = list(X.columns)
        self.medians_ = X.median(numeric_only=True)
        cfg = {**self.params, "target": self.target, "feature_names": self.columns_}
        self.estimator_ = get_model_builder(self.name)(cfg)
        # estimators whose fit() takes `groups` (e.g. the median-life baseline) receive the cell ids
        kwargs = {"groups": groups} if groups is not None and "groups" in inspect.signature(self.estimator_.fit).parameters else {}
        self.estimator_.fit(X[self.columns_], y, **kwargs)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.estimator_.predict(X[self.columns_]), dtype=float)

    def explain(self, X: pd.DataFrame) -> pd.DataFrame:
        """[<feature contributions>..., base, method]; method != "occlusion" => base + sum == prediction."""
        X = X[self.columns_]
        estimator = self.estimator_
        if hasattr(estimator, "explain"):
            return estimator.explain(X).assign(method="custom")
        head, final = (estimator[:-1], estimator[-1]) if isinstance(estimator, Pipeline) else (None, estimator)
        Z = head.transform(X) if head is not None else X.to_numpy(float)
        same_width = np.shape(Z)[1] == len(self.columns_)
        coef = getattr(final, "coef_", None)
        if same_width and coef is not None and np.ndim(coef) == 1:
            out = pd.DataFrame(np.asarray(Z) * coef, index=X.index, columns=self.columns_)
            return out.assign(base=float(final.intercept_), method="linear")
        if same_width and isinstance(final, lgb.LGBMModel):
            values = final.predict(pd.DataFrame(Z, columns=self.columns_, index=X.index), pred_contrib=True)
            out = pd.DataFrame(values[:, :-1], index=X.index, columns=self.columns_)
            return out.assign(base=values[:, -1], method="treeshap")
        return self._occlusion(X).assign(method="occlusion")

    def _occlusion(self, X: pd.DataFrame) -> pd.DataFrame:
        """f(x) - f(x with feature j set to its training median). Cheap, model-agnostic, not additive."""
        prediction = self.predict(X)
        out = pd.DataFrame(index=X.index, columns=self.columns_, dtype=float)
        for column in self.columns_:
            out[column] = prediction - self.predict(X.assign(**{column: self.medians_.get(column, np.nan)}))
        base = self.predict(pd.DataFrame([self.medians_.reindex(self.columns_)]))[0]
        return out.assign(base=base)


def make_model(name: str, target: str, params: dict | None = None) -> Model:
    get_model_builder(name)  # fail fast on unknown names
    return Model(name, target, params)


# ---------------------------------------------------------------- built-in models
class MedianLifeBaseline(BaseEstimator, RegressorMixin):
    """SoH: median training SoH at the same cycle. RUL: median EOL cycle of the training cells minus cycle."""

    def __init__(self, target: str = "SoH"):
        self.target = target

    def fit(self, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray | None = None) -> "MedianLifeBaseline":
        frame = pd.DataFrame({"cycle": X["cycle"].to_numpy(), "y": np.asarray(y)})
        if self.target == "RUL":
            # On pre-EOL rows, RUL + cycle = the cell's EOL cycle. One value per cell (groups = cell ids),
            # so long-lived cells do not outweigh short ones.
            life = frame["y"] + frame["cycle"]
            if groups is not None:
                life = life.groupby(np.asarray(groups)).median()
            self.median_life_ = float(np.median(life))
        else:
            curve = frame.groupby("cycle")["y"].median().sort_index()
            self.curve_cycles_, self.curve_values_ = curve.index.to_numpy(float), curve.to_numpy(float)
        self.base_ = float(np.mean(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        cycle = X["cycle"].to_numpy(float)
        if self.target == "RUL":
            return np.clip(self.median_life_ - cycle, 0, None)
        return np.interp(cycle, self.curve_cycles_, self.curve_values_)  # holds the last value beyond

    def explain(self, X: pd.DataFrame) -> pd.DataFrame:
        contributions = pd.DataFrame(0.0, index=X.index, columns=X.columns)
        contributions["cycle"] = self.predict(X) - self.base_
        return contributions.assign(base=self.base_)


@register_model("median_life")
def build_median_life(cfg: dict):
    return MedianLifeBaseline(target=cfg["target"])


@register_model("ridge")
def build_ridge(cfg: dict):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=cfg.get("alpha", 1.0)))


@register_model("elasticnet")
def build_elasticnet(cfg: dict):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         ElasticNet(alpha=cfg.get("alpha", 0.01), l1_ratio=cfg.get("l1_ratio", 0.5),
                                    max_iter=cfg.get("max_iter", 10_000)))


@register_model("lgbm")
def build_lgbm(cfg: dict):
    params = {k: v for k, v in cfg.items() if k not in RESERVED_CFG_KEYS | {"monotone"}}
    monotone = cfg.get("monotone") or {}  # {feature name: -1 | 0 | 1}
    if monotone:
        params["monotone_constraints"] = [monotone.get(c, 0) for c in cfg["feature_names"]]
    return lgb.LGBMRegressor(**{"verbose": -1, "n_jobs": 1, **params})
