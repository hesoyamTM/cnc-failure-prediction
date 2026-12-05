"""Сравнение моделей и оценка ранних предупреждений."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, fbeta_score, precision_score, recall_score, confusion_matrix
from ml import HOURS, make_x, test_model

VAL_TIME = pd.Timestamp('2026-11-07 00:00:00', tz='Europe/Moscow')
THRESHOLD = 0.5
THRESHOLDS = [0.01] + [round(t / 100, 2) for t in range(5, 96, 5)]
MODEL_NAMES = ['Logistic Regression', 'Random Forest', 'CatBoost', 'XGBoost']


def train_algorithm(table, name):
    x, medians = make_x(table)
    y = table['failure_next_24h']
    if y.nunique() != 2:
        raise ValueError('Для обучения нужны оба класса')

    if name == 'Logistic Regression':
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight='balanced', random_state=42)
        )
    elif name == 'Random Forest':
        model = RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=5,
            class_weight='balanced_subsample', random_state=42, n_jobs=-1
        )
    elif name == 'CatBoost':
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(
            iterations=200, depth=5, learning_rate=0.05,
            auto_class_weights='Balanced', random_seed=42,
            verbose=False, thread_count=2, allow_writing_files=False
        )
    elif name == 'XGBoost':
        from xgboost import XGBClassifier
        neg = int((y == 0).sum())
        pos = int((y == 1).sum())
        model = XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9,
            scale_pos_weight=neg / pos, eval_metric='logloss',
            random_state=42, n_jobs=2, tree_method='hist'
        )
    else:
        raise ValueError('Неизвестная модель: ' + name)

    model.fit(x, y)
    return {'model': model, 'medians': medians, 'columns': list(x.columns),
            'model_name': name}


def warning_lead_times(predictions, events, threshold=THRESHOLD):
    """Первое предупреждение в 24 часа до каждого отказа, полный интервал наблюдения."""
    if predictions.empty:
        return pd.DataFrame(columns=['event_id', 'machine_id', 'failure_at',
                                     'first_warning_at', 'lead_hours', 'detected'])
    start = predictions['timestamp'].min()
    end = predictions['timestamp'].max() + HOURS
    first_reading = predictions.groupby('machine_id')['timestamp'].min()
    failures = events[
        (events['event_type'] == 'FAILURE') &
        (events['started_at'] >= start + HOURS) &
        (events['started_at'] <= end)
    ].sort_values(['started_at', 'machine_id'])
    # У конкретного станка должна быть история за все 24 часа до отказа.
    failures = failures[failures.apply(
        lambda e: e['machine_id'] in first_reading.index and
                  first_reading[e['machine_id']] <= e['started_at'] - HOURS, axis=1
    )]

    rows = []
    for event in failures.itertuples():
        before = predictions[
            (predictions['machine_id'] == event.machine_id) &
            (predictions['timestamp'] >= event.started_at - HOURS) &
            (predictions['timestamp'] < event.started_at) &
            (predictions['risk'] >= threshold)
        ]
        first = before['timestamp'].min() if len(before) else pd.NaT
        lead = (event.started_at - first).total_seconds() / 3600 if len(before) else np.nan
        rows.append({'event_id': event.event_id, 'machine_id': event.machine_id,
                     'failure_at': event.started_at, 'first_warning_at': first,
                     'lead_hours': lead, 'detected': bool(len(before))})
    return pd.DataFrame(rows, columns=['event_id', 'machine_id', 'failure_at',
                                      'first_warning_at', 'lead_hours', 'detected'])


def evaluate_model(bundle, period, events):
    metrics, predictions = test_model(bundle, period)
    threshold = bundle.get('threshold', THRESHOLD)
    y = period['failure_next_24h']
    predictions['prediction'] = (predictions['risk'] >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predictions['prediction'], labels=[0, 1]).ravel()
    metrics.update({
        'threshold': threshold,
        'precision': round(float(precision_score(y, predictions['prediction'], zero_division=0)), 4),
        'recall': round(float(recall_score(y, predictions['prediction'], zero_division=0)), 4),
        'f1': round(float(f1_score(y, predictions['prediction'], zero_division=0)), 4),
        'f2': round(float(fbeta_score(y, predictions['prediction'], beta=2, zero_division=0)), 4),
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)
    })
    report = warning_lead_times(predictions, events, threshold)
    metrics['detected_events'] = int(report['detected'].sum()) if len(report) else 0
    metrics['total_events'] = int(len(report))
    metrics['mean_lead_hours'] = round(float(report['lead_hours'].mean()), 2) if report['detected'].any() else None
    return metrics, predictions, report


def compare_models(train, test, events, include_scan=False):
    # Для каждой модели выбираем порог на валидации. Тест при выборе не используем.
    train_part = train[train['timestamp'] + HOURS <= VAL_TIME].copy()
    val_part = train[train['timestamp'] >= VAL_TIME].copy()
    if train_part['failure_next_24h'].nunique() != 2 or val_part['failure_next_24h'].nunique() != 2:
        raise ValueError('Нужны оба класса в обучающем и валидационном периодах')

    validation_rows = []
    scan_rows = []
    thresholds = {}
    for name in MODEL_NAMES:
        bundle = train_algorithm(train_part, name)
        _, predictions = test_model(bundle, val_part)
        y = val_part['failure_next_24h']
        for threshold in THRESHOLDS:
            predicted = (predictions['risk'] >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
            scan_rows.append({
                'model': name, 'threshold': threshold,
                'f2': float(fbeta_score(y, predicted, beta=2, zero_division=0)),
                'recall': float(recall_score(y, predicted, zero_division=0)),
                'precision': float(precision_score(y, predicted, zero_division=0)),
                'fp': int(fp), 'fn': int(fn), 'tp': int(tp)
            })

        candidates = pd.DataFrame([r for r in scan_rows if r['model'] == name])
        # При равном F2 выбираем выше Recall, меньше ложных тревог и больший порог.
        best = candidates.sort_values(['f2', 'recall', 'fp', 'threshold'],
                                      ascending=[False, False, True, False], kind='stable').iloc[0]
        thresholds[name] = float(best['threshold'])
        bundle['threshold'] = thresholds[name]
        metrics, _, _ = evaluate_model(bundle, val_part, events)
        validation_rows.append({'model': name, 'period': 'validation', **metrics})

    validation = pd.DataFrame(validation_rows)
    # Если модели равны по качеству, сохраняем порядок: простую модель предпочитаем сложной.
    ranking = validation.sort_values(['f2', 'recall', 'fp', 'average_precision'],
                                     ascending=[False, False, True, False], kind='stable')
    best_name = ranking.iloc[0]['model']

    test_rows = []
    predictions_by_model = {}
    reports = []
    bundles = {}
    for name in MODEL_NAMES:
        bundle = train_algorithm(train, name)
        bundle['threshold'] = thresholds[name]
        metrics, predictions, report = evaluate_model(bundle, test, events)
        test_rows.append({'model': name, 'period': 'test', **metrics})
        predictions_by_model[name] = predictions
        bundles[name] = bundle
        report['model'] = name
        reports.append(report)

    comparison = pd.concat([validation, pd.DataFrame(test_rows)], ignore_index=True)
    leads = pd.concat(reports, ignore_index=True)
    if include_scan:
        return comparison, best_name, bundles[best_name], predictions_by_model[best_name], leads, pd.DataFrame(scan_rows)
    return comparison, best_name, bundles[best_name], predictions_by_model[best_name], leads
