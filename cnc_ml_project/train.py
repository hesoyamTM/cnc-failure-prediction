from pathlib import Path
import json
import joblib
import pandas as pd
from prepare_data import load_data, clean_data
from ml import (FORECAST_TIME, make_features, add_labels, split_data,
                train_model, test_model, predict_machines)

ROOT = Path(__file__).resolve().parent

def main():
    a05, a08, a09 = load_data(ROOT / 'data' / 'raw')
    a05, a08, a09 = clean_data(a05, a08, a09)
    print('После очистки:', 'A05:', len(a05), 'A08:', len(a08), 'A09:', len(a09))

    processed = ROOT / 'data' / 'processed'
    processed.mkdir(parents=True, exist_ok=True)
    a05.to_csv(processed / 'a05_cleaned.csv', index=False)
    a08.to_csv(processed / 'a08_cleaned.csv', index=False)
    a09.to_csv(processed / 'a09_cleaned.csv', index=False)

    history = a08[a08['timestamp'] <= FORECAST_TIME].copy()
    events = a09[a09['started_at'] <= FORECAST_TIME].copy()
    data = add_labels(make_features(history), events)
    known, train, test = split_data(data)
    print('Обучение:', len(train), 'Тест:', len(test))

    model = train_model(train)
    metrics, test_predictions = test_model(model, test)
    print('Метрики:', metrics)

    final_model = train_model(known)
    forecast = predict_machines(final_model, a08, a09, a05)

    (ROOT / 'models').mkdir(exist_ok=True)
    (ROOT / 'results').mkdir(exist_ok=True)
    joblib.dump(final_model, ROOT / 'models' / 'failure_model.joblib')
    with open(ROOT / 'results' / 'metrics.json', 'w', encoding='utf-8') as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)
    forecast.to_csv(ROOT / 'results' / 'forecast.csv', index=False, encoding='utf-8-sig')
    forecast.to_json(ROOT / 'results' / 'forecast.json', orient='records',
                     force_ascii=False, indent=2, date_format='iso')
    test_predictions.to_csv(ROOT / 'results' / 'test_predictions.csv', index=False)
    print('\nПрогноз:\n', forecast[['machine_id', 'failure_risk', 'prediction_status']].to_string(index=False))
    print('\nРезультаты в папке results/')

if __name__ == '__main__':
    main()
