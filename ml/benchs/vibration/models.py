from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lifelines import CoxPHFitter, WeibullAFTFitter
from lightgbm import LGBMRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

STAGES = 3
SEED = 7
SURVIVAL_COMPONENTS = 4


class WearScorer(Protocol):
    def fit(self, x: np.ndarray, stage: np.ndarray) -> "WearScorer": ...

    def score(self, x: np.ndarray) -> np.ndarray: ...


@dataclass(slots=True)
class Regressor:
    build: Callable[[], object]
    model: object | None = None

    def fit(self, x: np.ndarray, stage: np.ndarray) -> "Regressor":
        self.model = self.build()
        self.model.fit(x, stage.astype(float))  # type: ignore[attr-defined]
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(x), dtype=float)  # type: ignore[union-attr]


@dataclass(slots=True)
class Survival:
    kind: str
    reduce: Pipeline | None = None
    fitter: CoxPHFitter | WeibullAFTFitter | None = None

    def fit(self, x: np.ndarray, stage: np.ndarray) -> "Survival":
        self.reduce = make_pipeline(
            StandardScaler(), PCA(n_components=SURVIVAL_COMPONENTS, random_state=SEED)
        )
        frame = _frame(self.reduce.fit_transform(x))
        frame["duration"] = STAGES - stage
        frame["event"] = 1
        self.fitter = (
            CoxPHFitter(penalizer=0.1) if self.kind == "cox" else WeibullAFTFitter(penalizer=0.1)
        )
        self.fitter.fit(frame, duration_col="duration", event_col="event")
        return self

    def score(self, x: np.ndarray) -> np.ndarray:
        frame = _frame(self.reduce.transform(x))  # type: ignore[union-attr]
        if isinstance(self.fitter, CoxPHFitter):
            return np.log(np.asarray(self.fitter.predict_partial_hazard(frame), dtype=float))
        median = np.asarray(self.fitter.predict_median(frame), dtype=float)  # type: ignore[union-attr]
        return -np.log(median)


def _frame(components: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(components, columns=[f"pc{i}" for i in range(components.shape[1])])


def _scaled(estimator: object) -> Callable[[], object]:
    return lambda: make_pipeline(StandardScaler(), estimator)


MODELS: dict[str, Callable[[], WearScorer]] = {
    "ridge": lambda: Regressor(_scaled(Ridge(alpha=10.0))),
    "svr_rbf": lambda: Regressor(_scaled(SVR(C=1.0))),
    "knn_7": lambda: Regressor(_scaled(KNeighborsRegressor(n_neighbors=7))),
    "random_forest": lambda: Regressor(
        lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=SEED)
    ),
    "extra_trees": lambda: Regressor(
        lambda: ExtraTreesRegressor(n_estimators=300, min_samples_leaf=3, random_state=SEED)
    ),
    "hist_gradient_boosting": lambda: Regressor(
        lambda: HistGradientBoostingRegressor(
            max_depth=3, learning_rate=0.05, max_iter=200, random_state=SEED
        )
    ),
    "lightgbm": lambda: Regressor(
        lambda: LGBMRegressor(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=7,
            min_child_samples=5,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.5,
            random_state=SEED,
            verbose=-1,
        )
    ),
    "catboost": lambda: Regressor(
        lambda: CatBoostRegressor(
            iterations=300,
            depth=4,
            learning_rate=0.05,
            random_seed=SEED,
            verbose=0,
            allow_writing_files=False,
        )
    ),
    "survival_cox_ph": lambda: Survival("cox"),
    "survival_weibull_aft": lambda: Survival("weibull"),
}
