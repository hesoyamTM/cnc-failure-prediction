from dataclasses import dataclass
from datetime import timedelta

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import average_precision_score

from benchs.forecast.dataset import HORIZON, Row, labels, matrix

BLOCKS = 8
EMBARGO = timedelta(hours=48)
THRESHOLD = 0.5
EPSILON = 1e-6


@dataclass(frozen=True, slots=True, kw_only=True)
class Fit:
    valid_log_loss: float
    valid_log_loss_se: float
    train_log_loss: float
    pr_auc: float
    brier: float
    errors: int
    uncertain_share: float


def blocks(rows: list[Row]) -> list[tuple[list[Row], list[Row]]]:
    start = min(r.taken_at for r in rows)
    width = (max(r.taken_at for r in rows) - start) / BLOCKS + timedelta(minutes=1)
    result = []
    for index in range(BLOCKS):
        low, high = start + width * index, start + width * (index + 1)
        valid = [r for r in rows if low <= r.taken_at < high]
        train = [
            r for r in rows if r.taken_at + HORIZON + EMBARGO <= low or r.taken_at >= high + EMBARGO
        ]
        result.append((train, valid))
    return result


def losses(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    clipped = np.clip(p, EPSILON, 1 - EPSILON)
    return np.asarray(-(y * np.log(clipped) + (1 - y) * np.log(1 - clipped)))


def purged_cv(estimator: BaseEstimator, names: tuple[str, ...], rows: list[Row]) -> Fit:
    pooled_y, pooled_p, train_losses = [], [], []
    for train, valid in blocks(rows):
        fitted = clone(estimator).fit(matrix(train, names), labels(train))
        seen = fitted.predict_proba(matrix(train, names))[:, 1]
        train_losses.append(float(losses(labels(train), seen).mean()))
        pooled_p.append(fitted.predict_proba(matrix(valid, names))[:, 1])
        pooled_y.append(labels(valid))
    y, p = np.concatenate(pooled_y), np.concatenate(pooled_p)
    per_row = losses(y, p)
    return Fit(
        valid_log_loss=float(per_row.mean()),
        valid_log_loss_se=float(per_row.std() / np.sqrt(len(per_row))),
        train_log_loss=float(np.mean(train_losses)),
        pr_auc=float(average_precision_score(y, p)),
        brier=float(np.mean((p - y) ** 2)),
        errors=int(((p >= THRESHOLD) != (y == 1)).sum()),
        uncertain_share=float(((p > 0.1) & (p < 0.9)).mean()),
    )


def pr_auc_cv(estimator: BaseEstimator, names: tuple[str, ...], rows: list[Row]) -> float:
    return purged_cv(estimator, names, rows).pr_auc
