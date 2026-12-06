from dataclasses import dataclass
from datetime import datetime

from app.domain.forecast import LogisticModel


@dataclass(frozen=True, slots=True, kw_only=True)
class DayAheadFold:
    test_from: str
    test_size: int
    test_positive: int
    pr_auc: float
    roc_auc: float
    threshold: float | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class DayAheadMetrics:
    lead_h: int
    span_h: int
    pr_auc: float
    roc_auc: float
    prevalence: float
    permutation_p95: float
    schedule_pr_auc: float
    schedule_roc_auc: float
    test_size: int
    test_positive: int
    folds: tuple[DayAheadFold, ...]
    precision: float | None = None
    recall: float | None = None
    false_alarm_rate: float | None = None
    failures_total: int | None = None
    failures_warned: int | None = None
    median_lead_h: float | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelMetrics:
    metric_name: str
    metric_value: float
    roc_auc: float
    baseline_value: float
    precision_at_threshold: float
    recall_at_threshold: float
    threshold: float
    train_size: int
    train_positive: int
    test_size: int
    test_positive: int
    train_period: str
    test_period: str
    day_ahead: DayAheadMetrics | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class TrainedModel:
    model: LogisticModel
    metrics: ModelMetrics
    test_points: tuple[tuple[str, datetime, float, int], ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class StoredModel:
    version: str
    trained_at: datetime
    model: LogisticModel
    metrics: ModelMetrics
    test_points: tuple[tuple[str, datetime, float, int], ...]
