import pandas as pd
import numpy as np

def load_data(folder):
    a05 = pd.read_csv(folder / 'a05_equipment.csv', encoding='utf-8-sig')
    a08 = pd.read_csv(folder / 'a08_readings.csv', encoding='utf-8-sig')
    a09 = pd.read_csv(folder / 'a09_events.csv', encoding='utf-8-sig')
    return a05, a08, a09

def clean_data(a05, a08, a09):
    a05 = a05.drop_duplicates().copy()
    a08 = a08.drop_duplicates().copy()
    a09 = a09.drop_duplicates().copy()

    for table in [a05, a08, a09]:
        table['machine_id'] = table['machine_id'].astype('string').str.strip().str.upper()
    a08['state'] = a08['state'].astype('string').str.strip().str.upper()
    a09['event_type'] = a09['event_type'].astype('string').str.strip().str.upper()
    a09['event_id'] = a09['event_id'].astype('string').str.strip().str.upper()
    a05['operation_ids'] = a05['operation_ids'].astype('string').str.strip().str.upper()
    a05['model'] = a05['model'].astype('string').str.strip()

    a08['timestamp'] = pd.to_datetime(a08['timestamp'], utc=True, errors='coerce').dt.tz_convert('Europe/Moscow')
    for col in ['started_at', 'ended_at']:
        a09[col] = pd.to_datetime(a09[col], utc=True, errors='coerce').dt.tz_convert('Europe/Moscow')

    reading_cols = ['operating_hours_h', 'spindle_load_pct', 'spindle_temp_c',
                    'vibration_rms_mm_s', 'warning_count']
    for col in reading_cols:
        a08[col] = pd.to_numeric(a08[col], errors='coerce')

    equipment_cols = ['capacity_x_mm', 'capacity_y_mm', 'capacity_z_mm',
                      'tool_slots', 'max_spindle_rpm', 'max_feed_mm_min',
                      'positioning_limit_mm']
    for col in equipment_cols:
        a05[col] = pd.to_numeric(a05[col], errors='coerce')

    a05['available'] = a05['available'].astype('string').str.strip().str.lower()
    a05['available'] = a05['available'].map({'yes': True, 'no': False,
                                            'true': True, 'false': False})

    if a08[['machine_id', 'timestamp']].isna().any().any():
        raise ValueError('A08: не хватает ID станка или времени')
    if a09[['event_id', 'machine_id', 'started_at', 'ended_at']].isna().any().any():
        raise ValueError('A09: не хватает ID события или времени')
    if a05[['machine_id', 'model', 'available']].isna().any().any():
        raise ValueError('A05: не хватает ID, модели или доступности')
    if a05['machine_id'].duplicated().any():
        raise ValueError('A05: повторяются ID оборудования')
    if a08.duplicated(['machine_id', 'timestamp']).any():
        raise ValueError('A08: два разных измерения одного станка в одно время')
    if a09['event_id'].duplicated().any():
        raise ValueError('A09: повторяются ID событий')
    if (a09['ended_at'] <= a09['started_at']).any():
        raise ValueError('A09: есть события с неправильными датами')
    if not a09['event_type'].isin(['FAILURE', 'PLANNED_MAINT', 'OTHER_STOP']).all():
        raise ValueError('A09: неизвестный тип события')
    if not set(a08['machine_id']).issubset(set(a05['machine_id'])):
        raise ValueError('В A05 нет некоторых станков из A08')
    if not set(a09['machine_id']).issubset(set(a05['machine_id'])):
        raise ValueError('В A05 нет оборудования из журнала A09')
    if a05['operation_ids'].isna().any() or a05['operation_ids'].eq('').any():
        raise ValueError('A05: не указаны операции')

    a08.loc[a08['operating_hours_h'] < 0, 'operating_hours_h'] = np.nan
    a08.loc[~a08['spindle_load_pct'].between(0, 100), 'spindle_load_pct'] = np.nan
    a08.loc[a08['vibration_rms_mm_s'] < 0, 'vibration_rms_mm_s'] = np.nan
    bad_warnings = (a08['warning_count'] < 0) | (a08['warning_count'] % 1 != 0)
    a08.loc[bad_warnings, 'warning_count'] = np.nan

    for col in ['capacity_x_mm', 'capacity_y_mm', 'capacity_z_mm']:
        if a05[col].isna().any() or (a05[col] <= 0).any():
            raise ValueError(f'A05: проверь размеры {col}')
    if (a05['tool_slots'] < 0).any() or a05['tool_slots'].isna().any():
        raise ValueError('A05: неверное количество инструментов')
    if ((a05['tool_slots'] % 1) != 0).any():
        raise ValueError('A05: количество инструментов должно быть целым')
    for col in ['max_spindle_rpm', 'max_feed_mm_min', 'positioning_limit_mm']:
        if (a05[col].dropna() <= 0).any():
            raise ValueError(f'A05: неверные значения {col}')

    monitored = a05['machine_id'].isin(a08['machine_id'])
    for col in ['max_spindle_rpm', 'max_feed_mm_min', 'positioning_limit_mm']:
        if a05.loc[monitored, col].isna().any():
            raise ValueError(f'A05: у станка с датчиками отсутствует {col}')

    failures = a09[a09['event_type'] == 'FAILURE'].sort_values(['machine_id', 'started_at'])
    for machine, group in failures.groupby('machine_id'):
        if (group['started_at'] < group['ended_at'].shift()).fillna(False).any():
            raise ValueError(f'A09: пересекаются поломки станка {machine}')

    a05 = a05.sort_values('machine_id').reset_index(drop=True)
    a08 = a08.sort_values(['machine_id', 'timestamp']).reset_index(drop=True)
    a09 = a09.sort_values(['machine_id', 'started_at']).reset_index(drop=True)
    return a05, a08, a09
