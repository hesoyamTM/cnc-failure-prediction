from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from benchs.forecast.dataset import HORIZON, Row, labels, matrix

MSK = timezone(timedelta(hours=3))
SPLIT_AT = datetime(2026, 11, 19, tzinfo=MSK)
FOLD_STARTS = tuple(datetime(2026, 10, 18, tzinfo=MSK) + timedelta(days=8 * i) for i in range(4))
FOLD_LENGTH = timedelta(days=8)
THRESHOLD = 0.5


@dataclass(frozen=True, slots=True, kw_only=True)
class Score:
    pr_auc: float
    roc_auc: float
    brier: float
    log_loss: float
    precision: float
    recall: float
    false_alarms: int
    missed: int
    size: int
    positive: int


def score(y: np.ndarray, p: np.ndarray) -> Score:
    predicted = p >= THRESHOLD
    hit = int((predicted & (y == 1)).sum())
    return Score(
        pr_auc=float(average_precision_score(y, p)),
        roc_auc=float(roc_auc_score(y, p)),
        brier=float(brier_score_loss(y, p)),
        log_loss=float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))),
        precision=hit / max(int(predicted.sum()), 1),
        recall=hit / max(int(y.sum()), 1),
        false_alarms=int((predicted & (y == 0)).sum()),
        missed=int((~predicted & (y == 1)).sum()),
        size=len(y),
        positive=int(y.sum()),
    )


def development(rows: list[Row]) -> list[Row]:
    return [r for r in rows if r.taken_at + HORIZON <= SPLIT_AT]


def holdout(rows: list[Row]) -> list[Row]:
    return [r for r in rows if r.taken_at >= SPLIT_AT]


def folds(rows: list[Row]) -> list[tuple[list[Row], list[Row]]]:
    result = []
    for start in FOLD_STARTS:
        train = [r for r in rows if r.taken_at + HORIZON <= start]
        valid = [r for r in rows if start <= r.taken_at < start + FOLD_LENGTH]
        result.append((train, valid))
    return result


def predict(
    estimator: BaseEstimator, names: tuple[str, ...], train: list[Row], target: list[Row]
) -> np.ndarray:
    fitted = clone(estimator).fit(matrix(train, names), labels(train))
    return np.asarray(fitted.predict_proba(matrix(target, names))[:, 1])


def cross_validate(
    estimator: BaseEstimator, names: tuple[str, ...], rows: list[Row]
) -> tuple[list[Score], Score]:
    per_fold: list[Score] = []
    pooled_y: list[np.ndarray] = []
    pooled_p: list[np.ndarray] = []
    for train, valid in folds(rows):
        p = predict(estimator, names, train, valid)
        y = labels(valid)
        per_fold.append(score(y, p))
        pooled_y.append(y)
        pooled_p.append(p)
    return per_fold, score(np.concatenate(pooled_y), np.concatenate(pooled_p))
