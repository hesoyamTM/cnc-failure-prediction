"""Проверки переобучения и возможной утечки данных."""

import numpy as np
import pandas as pd
from sklearn.base import clone

from comparison import VAL_TIME, train_algorithm
from ml import HOURS, FORECAST_TIME, NUMBER_COLS, TEXT_COLS, make_features, make_x, test_model

FOLD_DATES = ['2026-10-15', '2026-10-22', '2026-10-29', '2026-11-07']


def compare_train_validation(train):
    """Качество на обучении и на более позднем периоде для одних и тех же моделей."""
    train_part = train[train['timestamp'] + HOURS <= VAL_TIME].copy()
    validation = train[train['timestamp'] >= VAL_TIME].copy()
    rows = []
    for name in ['Logistic Regression', 'Random Forest', 'CatBoost', 'XGBoost']:
        bundle = train_algorithm(train_part, name)
        for period, df in [('train', train_part), ('validation', validation)]:
            scores, _ = test_model(bundle, df)
            rows.append({'model': name, 'period': period,
                         'rows': len(df), 'positives': int(df['failure_next_24h'].sum()),
                         'average_precision': scores['average_precision'],
                         'precision': scores['precision'],
                         'recall': scores['recall'],
                         'fp': scores['fp'], 'fn': scores['fn']})
    return pd.DataFrame(rows)


def time_validation(train, selected_model):
    """Несколько проверок модели: обучаемся на прошлом, оцениваем на будущих 6 днях."""
    rows = []
    for date in FOLD_DATES:
        start = pd.Timestamp(date, tz='Europe/Moscow')
        part_train = train[train['timestamp'] + HOURS <= start].copy()
        part_val = train[(train['timestamp'] >= start) &
                         (train['timestamp'] < start + pd.Timedelta(days=6))].copy()
        if part_train['failure_next_24h'].nunique() != 2 or part_val['failure_next_24h'].nunique() != 2:
            continue
        bundle = train_algorithm(part_train, selected_model)
        scores, _ = test_model(bundle, part_val)
        rows.append({'validation_from': date, 'train_rows': len(part_train),
                     'validation_rows': len(part_val),
                     'positive_rows': int(part_val['failure_next_24h'].sum()),
                     'average_precision': scores['average_precision'],
                     'recall': scores['recall'], 'precision': scores['precision'],
                     'fp': scores['fp'], 'fn': scores['fn']})
    return pd.DataFrame(rows)


def check_leakage(train, test, readings):
    """Проверяем временные границы и отсутствие будущих измерений в признаках."""
    features = NUMBER_COLS + TEXT_COLS
    future_columns = ['failure_next_24h', 'active_failure', 'started_at', 'ended_at']
    checks = {
        'В X нет целевой переменной и дат отказа': not any(c in features for c in future_columns),
        'Train заканчивается минимум за 24 часа до Test':
            bool((train['timestamp'].max() + HOURS <= test['timestamp'].min())),
        'Для тестовых строк известны следующие 24 часа':
            bool((test['timestamp'].max() + HOURS <= FORECAST_TIME)),
        'В признаках не используется время будущего отказа':
            not any('failure' in col or 'event' in col for col in features),
    }

    full = make_features(readings)
    observed_cols = [col for col in NUMBER_COLS if col not in readings.columns]
    for date in ['2026-10-15', '2026-11-07', '2026-11-19']:
        cutoff = pd.Timestamp(date, tz='Europe/Moscow')
        part = make_features(readings[readings['timestamp'] <= cutoff])
        # Признаки на прошлой дате не должны меняться, если добавить будущие измерения.
        previous = full[full['timestamp'] <= cutoff].sort_values(['machine_id', 'timestamp'])
        part = part.sort_values(['machine_id', 'timestamp'])
        same = np.allclose(part[observed_cols].to_numpy(dtype=float),
                           previous[observed_cols].to_numpy(dtype=float), equal_nan=True)
        checks[f'Признаки не меняются от будущих измерений ({date})'] = bool(same)
    return pd.DataFrame([{'check': name, 'passed': bool(ok)} for name, ok in checks.items()])


def check_state_feature(train, selected_model):
    """Сравниваем качество с признаком состояния станка и без него."""
    part_train = train[train['timestamp'] + HOURS <= VAL_TIME].copy()
    part_val = train[train['timestamp'] >= VAL_TIME].copy()

    full = train_algorithm(part_train, selected_model)
    full_scores, _ = test_model(full, part_val)
    cols = [col for col in full['columns'] if not col.startswith('state_')]
    x, _ = make_x(part_train, full['medians'], cols)
    simple = clone(full['model'])
    simple.fit(x, part_train['failure_next_24h'])
    without_state = {'model': simple, 'medians': full['medians'], 'columns': cols}
    simple_scores, _ = test_model(without_state, part_val)

    return pd.DataFrame([
        {'features': 'Со state', 'average_precision': full_scores['average_precision'],
         'recall': full_scores['recall'], 'fp': full_scores['fp']},
        {'features': 'Без state', 'average_precision': simple_scores['average_precision'],
         'recall': simple_scores['recall'], 'fp': simple_scores['fp']}
    ])


def run_diagnostics(train, test, readings, selected_model):
    return (compare_train_validation(train),
            time_validation(train, selected_model),
            check_leakage(train, test, readings),
            check_state_feature(train, selected_model))
