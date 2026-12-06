import asyncio
from collections.abc import Sequence
from datetime import datetime, timedelta

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from app.adapter.ml.day_ahead_alarms import summarize_alarms, validated_threshold
from app.domain.day_ahead import LEAD, SPAN, DayAheadSample
from app.domain.errors import ForecastNotTrained
from app.domain.forecast import LogisticModel, Sample
from app.domain.vibration_level import LEVEL_FEATURES
from app.usecase.dto import DayAheadFold, DayAheadMetrics, ModelMetrics, TrainedModel

THRESHOLD = 0.5
INVERSE_REGULARIZATION = 10.0
VIBRATION_FEATURE = LEVEL_FEATURES.index("level_last_log")


DAY_AHEAD_C = 1.0
FOLD_LENGTH = timedelta(days=7)
PERMUTATIONS = 1000


class SklearnForecastTrainer:
    async def fit(self, train: Sequence[Sample], test: Sequence[Sample]) -> TrainedModel:
        return await asyncio.to_thread(_fit, list(train), list(test))

    async def walk_forward(
        self, samples: Sequence[DayAheadSample], test_starts: Sequence[datetime]
    ) -> DayAheadMetrics:
        return await asyncio.to_thread(_walk_forward, list(samples), list(test_starts))


def _walk_forward(samples: list[DayAheadSample], starts: list[datetime]) -> DayAheadMetrics:
    x = np.array([s.features for s in samples], dtype=float)
    y = np.array([s.label for s in samples])
    since = np.array([s.hours_since_failure for s in samples])
    taken = np.array([s.taken_at.timestamp() for s in samples])
    horizon = (LEAD + SPAN).total_seconds()
    folds: list[DayAheadFold] = []
    predicted: list[np.ndarray] = []
    tested: list[np.ndarray] = []
    alarms: list[np.ndarray] = []
    for start in starts:
        begin = start.timestamp()
        train = taken + horizon <= begin
        test = (taken >= begin) & (taken < begin + FOLD_LENGTH.total_seconds())
        if len(set(y[train].tolist())) < 2 or len(set(y[test].tolist())) < 2:
            continue
        scaler = StandardScaler().fit(x[train])
        classifier = LogisticRegression(C=DAY_AHEAD_C, class_weight="balanced", max_iter=5000)
        classifier.fit(scaler.transform(x[train]), y[train])
        probabilities = classifier.predict_proba(scaler.transform(x[test]))[:, 1]
        threshold = validated_threshold(x[train], y[train], taken[train], horizon, DAY_AHEAD_C)
        folds.append(
            DayAheadFold(
                test_from=start.isoformat(),
                test_size=int(test.sum()),
                test_positive=int(y[test].sum()),
                pr_auc=round(float(average_precision_score(y[test], probabilities)), 4),
                roc_auc=round(float(roc_auc_score(y[test], probabilities)), 4),
                threshold=round(threshold, 4),
            )
        )
        predicted.append(probabilities)
        alarms.append(probabilities >= threshold)
        tested.append(np.flatnonzero(test))
    if not folds:
        raise ForecastNotTrained("No day-ahead fold has both failure and normal windows")
    scores = np.concatenate(predicted)
    index = np.concatenate(tested)
    labels = y[index]
    summary = summarize_alarms([samples[i] for i in index], np.concatenate(alarms).tolist())
    pr_auc = float(average_precision_score(labels, scores))
    generator = np.random.default_rng(0)
    null = [
        average_precision_score(generator.permutation(labels), scores) for _ in range(PERMUTATIONS)
    ]
    return DayAheadMetrics(
        lead_h=int(LEAD.total_seconds() // 3600),
        span_h=int(SPAN.total_seconds() // 3600),
        pr_auc=round(pr_auc, 4),
        roc_auc=round(float(roc_auc_score(labels, scores)), 4),
        prevalence=round(float(labels.mean()), 4),
        permutation_p95=round(float(np.percentile(null, 95)), 4),
        schedule_pr_auc=round(float(average_precision_score(labels, since[index])), 4),
        schedule_roc_auc=round(float(roc_auc_score(labels, since[index])), 4),
        test_size=len(labels),
        test_positive=int(labels.sum()),
        folds=tuple(folds),
        precision=round(summary.precision, 4),
        recall=round(summary.recall, 4),
        false_alarm_rate=round(summary.false_alarm_rate, 4),
        failures_total=summary.failures_total,
        failures_warned=summary.failures_warned,
        median_lead_h=summary.median_lead_h,
    )


def _fit(train: list[Sample], test: list[Sample]) -> TrainedModel:
    train_y = np.array([s.label or 0 for s in train])
    test_y = np.array([s.label or 0 for s in test])
    if len(set(train_y.tolist())) < 2 or len(set(test_y.tolist())) < 2:
        raise ForecastNotTrained("Train and test periods need both failure and normal windows")
    train_x = np.array([s.features for s in train], dtype=float)
    test_x = np.array([s.features for s in test], dtype=float)
    scaler = StandardScaler().fit(train_x)
    classifier = LogisticRegression(
        C=INVERSE_REGULARIZATION, class_weight="balanced", max_iter=20000
    )
    classifier.fit(scaler.transform(train_x), train_y)
    probabilities = classifier.predict_proba(scaler.transform(test_x))[:, 1]
    predicted = probabilities >= THRESHOLD
    true_positive = int((predicted & (test_y == 1)).sum())
    model = LogisticModel(
        feature_names=LEVEL_FEATURES,
        means=tuple(float(v) for v in scaler.mean_),
        scales=tuple(float(v) for v in scaler.scale_),
        weights=tuple(float(v) for v in classifier.coef_[0]),
        bias=float(classifier.intercept_[0]),
    )
    metrics = ModelMetrics(
        metric_name="pr_auc",
        metric_value=round(float(average_precision_score(test_y, probabilities)), 4),
        roc_auc=round(float(roc_auc_score(test_y, probabilities)), 4),
        baseline_value=round(
            float(average_precision_score(test_y, test_x[:, VIBRATION_FEATURE])), 4
        ),
        precision_at_threshold=round(true_positive / max(int(predicted.sum()), 1), 4),
        recall_at_threshold=round(true_positive / max(int(test_y.sum()), 1), 4),
        threshold=THRESHOLD,
        train_size=len(train),
        train_positive=int(train_y.sum()),
        test_size=len(test),
        test_positive=int(test_y.sum()),
        train_period=_period(train),
        test_period=_period(test),
    )
    points = tuple(
        (s.machine_id, s.taken_at, round(float(p), 4), int(s.label or 0))
        for s, p in zip(test, probabilities, strict=True)
    )
    return TrainedModel(model=model, metrics=metrics, test_points=points)


def _period(samples: list[Sample]) -> str:
    start = min(s.taken_at for s in samples)
    end = max(s.taken_at for s in samples)
    return f"{start.isoformat()}/{end.isoformat()}"
