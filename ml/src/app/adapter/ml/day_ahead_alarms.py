from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score
from sklearn.preprocessing import StandardScaler

from app.domain.day_ahead import DayAheadSample

VALIDATION_LENGTH = timedelta(days=7)
DEFAULT_THRESHOLD = 0.5
RECALL_WEIGHT = 2.0


@dataclass(frozen=True, slots=True, kw_only=True)
class AlarmSummary:
    precision: float
    recall: float
    false_alarm_rate: float
    failures_total: int
    failures_warned: int
    median_lead_h: float | None


def validated_threshold(
    x: np.ndarray, y: np.ndarray, taken: np.ndarray, horizon_s: float, regularization: float
) -> float:
    validation_from = taken.max() - VALIDATION_LENGTH.total_seconds()
    fit = taken + horizon_s <= validation_from
    validation = taken >= validation_from
    if len(set(y[fit].tolist())) < 2 or len(set(y[validation].tolist())) < 2:
        return DEFAULT_THRESHOLD
    scaler = StandardScaler().fit(x[fit])
    classifier = LogisticRegression(C=regularization, class_weight="balanced", max_iter=5000)
    classifier.fit(scaler.transform(x[fit]), y[fit])
    scores = classifier.predict_proba(scaler.transform(x[validation]))[:, 1]
    candidates = np.unique(scores)
    quality = [
        fbeta_score(y[validation], scores >= c, beta=RECALL_WEIGHT, zero_division=0)
        for c in candidates
    ]
    best = max(quality)
    return float(max(c for c, q in zip(candidates, quality, strict=True) if q == best))


def summarize_alarms(samples: Sequence[DayAheadSample], alarms: Sequence[bool]) -> AlarmSummary:
    labels = np.array([s.label for s in samples], dtype=bool)
    raised = np.array(alarms, dtype=bool)
    first_alarm: dict[tuple[str, datetime], datetime | None] = {}
    for sample, alarm in zip(samples, raised, strict=True):
        if sample.failure_at is None:
            continue
        key = (sample.machine_id, sample.failure_at)
        earliest = first_alarm.setdefault(key, None)
        if alarm and (earliest is None or sample.taken_at < earliest):
            first_alarm[key] = sample.taken_at
    leads = [
        (failure_at - at).total_seconds() / 3600
        for (_, failure_at), at in first_alarm.items()
        if at is not None
    ]
    hits = int((raised & labels).sum())
    return AlarmSummary(
        precision=hits / int(raised.sum()) if raised.any() else 0.0,
        recall=hits / int(labels.sum()) if labels.any() else 0.0,
        false_alarm_rate=float((raised & ~labels).sum() / max(int((~labels).sum()), 1)),
        failures_total=len(first_alarm),
        failures_warned=len(leads),
        median_lead_h=float(np.median(leads)) if leads else None,
    )
