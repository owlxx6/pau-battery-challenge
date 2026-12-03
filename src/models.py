"""Model registry. Every model: fit(X, y) -> self, predict(X) -> ndarray, explain(X) -> DataFrame.

explain(X) returns per-sample additive contributions (one column per feature) plus a `base`
column, so that base + sum(contributions) == prediction:
- linear models: coef_j * standardized x_j (exact decomposition);
- LightGBM: TreeSHAP values from LightGBM's native pred_contrib (exact SHAP, no extra dependency);
- median-life baseline: the whole deviation from the base is attributed to `cycle`.
Imputer and scaler live inside the sklearn Pipeline, so they are fitted on the training fold only.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class MedianLifeBaseline:
    """SoH: median training SoH at the same cycle. RUL: median training life minus cycle."""

    def __init__(self, target: str):
        self.target = target

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "MedianLifeBaseline":
        frame = pd.DataFrame({"cycle": X["cycle"].to_numpy(), "y": np.asarray(y)})
        if self.target == "RUL":
            self.median_life_ = float(np.median(frame["y"] + frame["cycle"]))
        else:
            curve = frame.groupby("cycle")["y"].median().sort_index()
            self.curve_cycles_, self.curve_values_ = curve.index.to_numpy(float), curve.to_numpy(float)
        self.base_ = float(np.mean(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        cycle = X["cycle"].to_numpy(float)
        if self.target == "RUL":
            return np.clip(self.median_life_ - cycle, 0, None)
        # np.interp holds the last value beyond the longest training cell.
        return np.interp(cycle, self.curve_cycles_, self.curve_values_)

    def explain(self, X: pd.DataFrame) -> pd.DataFrame:
        contributions = pd.DataFrame(0.0, index=X.index, columns=X.columns)
        contributions["cycle"] = self.predict(X) - self.base_
        contributions["base"] = self.base_
        return contributions


class LinearModel:
    def __init__(self, estimator):
        self.pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "LinearModel":
        self.columns_ = list(X.columns)
        self.pipeline.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict(X[self.columns_])

    def explain(self, X: pd.DataFrame) -> pd.DataFrame:
        imputer, scaler, estimator = self.pipeline
        z = scaler.transform(imputer.transform(X[self.columns_]))
        contributions = pd.DataFrame(z * estimator.coef_, index=X.index, columns=self.columns_)
        contributions["base"] = float(estimator.intercept_)
        return contributions

    def coefficients(self) -> pd.Series:
        """Standardized coefficients: comparable across features (global explanation)."""
        return pd.Series(self.pipeline[-1].coef_, index=self.columns_)


class LightGBMModel:
    def __init__(self, params: dict, monotone: dict[str, int] | None = None):
        self.params = {"verbose": -1, "n_jobs": 1, **params}
        self.monotone = monotone or {}

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "LightGBMModel":
        self.columns_ = list(X.columns)
        params = dict(self.params)
        if self.monotone:
            params["monotone_constraints"] = [self.monotone.get(c, 0) for c in self.columns_]
        self.model = lgb.LGBMRegressor(**params).fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[self.columns_])

    def explain(self, X: pd.DataFrame) -> pd.DataFrame:
        values = self.model.predict(X[self.columns_], pred_contrib=True)
        contributions = pd.DataFrame(values[:, :-1], index=X.index, columns=self.columns_)
        contributions["base"] = values[:, -1]
        return contributions


def make_model(name: str, target: str, model_params: dict | None = None):
    params = dict((model_params or {}).get(name, {}))
    if name == "median_life":
        return MedianLifeBaseline(target)
    if name == "ridge":
        return LinearModel(Ridge(alpha=params.get("alpha", 1.0)))
    if name == "elasticnet":
        return LinearModel(ElasticNet(alpha=params.get("alpha", 0.01), l1_ratio=params.get("l1_ratio", 0.5),
                                      max_iter=params.get("max_iter", 10_000)))
    if name == "lgbm":
        monotone = params.pop("monotone", {}).get(target)
        return LightGBMModel(params, monotone)
    raise ValueError(f"unknown model {name!r}, expected one of {MODEL_NAMES}")


MODEL_NAMES = ["median_life", "ridge", "elasticnet", "lgbm"]
