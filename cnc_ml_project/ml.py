import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score, confusion_matrix, roc_auc_score

HOURS = pd.Timedelta(hours=24)
SPLIT_TIME = pd.Timestamp('2026-11-19 00:00:00', tz='Europe/Moscow')
FORECAST_TIME = pd.Timestamp('2026-11-28 09:00:00', tz='Europe/Moscow')

NUMBER_COLS = [
    'operating_hours_h', 'spindle_load_pct', 'spindle_temp_c',
    'vibration_rms_mm_s', 'warning_count',
    'spindle_load_pct_mean_24h', 'spindle_temp_c_mean_24h',
    'vibration_rms_mm_s_mean_24h', 'warning_count_mean_24h',
    'spindle_temp_c_max_24h', 'vibration_rms_mm_s_max_24h',
    'warning_count_max_24h', 'operating_hours_diff',
    'hours_counter_reset', 'vibration_delta', 'temperature_delta'
]
TEXT_COLS = ['machine_id', 'state']

def make_features(readings):
    df = readings.sort_values(['machine_id', 'timestamp']).copy()
    for col in ['spindle_load_pct', 'spindle_temp_c', 'vibration_rms_mm_s', 'warning_count']:
        df[col + '_mean_24h'] = df.groupby('machine_id')[col].transform(
            lambda x: x.rolling(8, min_periods=1).mean()
        )
    for col in ['spindle_temp_c', 'vibration_rms_mm_s', 'warning_count']:
        df[col + '_max_24h'] = df.groupby('machine_id')[col].transform(
            lambda x: x.rolling(8, min_periods=1).max()
        )
    df['operating_hours_diff'] = df.groupby('machine_id')['operating_hours_h'].diff()
    df['hours_counter_reset'] = (df['operating_hours_diff'] < 0).astype(int)
    df.loc[df['operating_hours_diff'] < 0, 'operating_hours_diff'] = np.nan
    df['vibration_delta'] = df.groupby('machine_id')['vibration_rms_mm_s'].diff()
    df['temperature_delta'] = df.groupby('machine_id')['spindle_temp_c'].diff()
    return df

def add_labels(features, events):
    df = features.copy()
    df['failure_next_24h'] = 0
    df['active_failure'] = df['state'].eq('FAILURE').fillna(False)
    for event in events[events['event_type'] == 'FAILURE'].itertuples():
        same = df['machine_id'] == event.machine_id
        future = same & (df['timestamp'] < event.started_at) & (df['timestamp'] + HOURS >= event.started_at)
        during = same & (df['timestamp'] >= event.started_at) & (df['timestamp'] < event.ended_at)
        df.loc[future, 'failure_next_24h'] = 1
        df.loc[during, 'active_failure'] = True
    return df

def split_data(df, as_of=FORECAST_TIME):
    known = df[(~df['active_failure']) & (df['timestamp'] + HOURS <= as_of)].copy()
    train = known[known['timestamp'] + HOURS <= SPLIT_TIME].copy()
    test = known[known['timestamp'] >= SPLIT_TIME].copy()
    if train['failure_next_24h'].nunique() != 2 or test['failure_next_24h'].nunique() != 2:
        raise ValueError('Для обучения и теста нужны примеры обоих классов')
    return known, train, test

def make_x(table, medians=None, columns=None):
    numbers = table[NUMBER_COLS].copy()
    if medians is None:
        medians = numbers.median()
    numbers = numbers.fillna(medians)
    text = pd.get_dummies(table[TEXT_COLS], dtype=int)
    x = pd.concat([numbers, text], axis=1)
    if columns is not None:
        x = x.reindex(columns=columns, fill_value=0)
    return x, medians

def train_model(train):
    x_train, medians = make_x(train)
    y_train = train['failure_next_24h']
    model = RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_leaf=5,
        class_weight='balanced_subsample', random_state=42, n_jobs=-1
    )
    model.fit(x_train, y_train)
    bundle = {'model': model, 'medians': medians, 'columns': list(x_train.columns)}
    return bundle

def test_model(bundle, test):
    x_test, _ = make_x(test, bundle['medians'], bundle['columns'])
    y = test['failure_next_24h']
    probs = bundle['model'].predict_proba(x_test)[:, 1]
    pred = (probs >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    metrics = {
        'train_note': 'Модель проверена на более позднем периоде',
        'test_rows': int(len(test)),
        'test_positive': int(y.sum()),
        'average_precision': round(float(average_precision_score(y, probs)), 4),
        'precision': round(float(precision_score(y, pred, zero_division=0)), 4),
        'recall': round(float(recall_score(y, pred, zero_division=0)), 4),
        'roc_auc': round(float(roc_auc_score(y, probs)), 4),
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)
    }
    predictions = test[['machine_id', 'timestamp', 'failure_next_24h']].copy()
    predictions['risk'] = probs
    predictions['prediction'] = pred
    return metrics, predictions

def predict_machines(bundle, readings, events, equipment, as_of=FORECAST_TIME):
    readings = readings[readings['timestamp'] <= as_of].copy()
    events = events[events['started_at'] <= as_of].copy()
    if readings.empty:
        raise ValueError('К этому времени нет показаний')
    features = make_features(readings)
    latest = features.sort_values('timestamp').groupby('machine_id').tail(1).copy()
    latest['prediction_status'] = 'ok'
    latest.loc[as_of - latest['timestamp'] > pd.Timedelta(hours=6), 'prediction_status'] = 'stale_reading'
    latest.loc[latest['state'] == 'FAILURE', 'prediction_status'] = 'active_failure'
    for event in events[events['event_type'] == 'FAILURE'].itertuples():
        if event.started_at <= as_of < event.ended_at:
            latest.loc[latest['machine_id'] == event.machine_id, 'prediction_status'] = 'active_failure'
    latest['failure_risk'] = np.nan
    good = latest['prediction_status'] == 'ok'
    if good.any():
        x, _ = make_x(latest.loc[good], bundle['medians'], bundle['columns'])
        latest.loc[good, 'failure_risk'] = bundle['model'].predict_proba(x)[:, 1]

    result = equipment.merge(
        latest[['machine_id', 'timestamp', 'failure_risk', 'prediction_status']],
        on='machine_id', how='left'
    )
    result['prediction_status'] = result['prediction_status'].fillna('not_monitored')
    result['prediction_at'] = str(as_of)
    result['horizon_hours'] = 24
    result = result.rename(columns={'timestamp': 'source_timestamp'})
    result['failure_risk'] = result['failure_risk'].round(4)
    return result
