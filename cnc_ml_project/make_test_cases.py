from pathlib import Path
import json
import joblib
import pandas as pd
from prepare_data import load_data, clean_data
from ml import predict_machines

ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT / 'examples'

# Исторические моменты из учебного синтетического набора данных.
TEST_CASES = {
    'high_risk': '2026-11-25 12:00:00+03:00',
    'low_risk': '2026-11-28 09:00:00+03:00',
    'active_failure': '2026-11-20 18:00:00+03:00',
}

# Модель обучена только на периоде до теста: исторические примеры без подглядывания.
model = joblib.load(ROOT / 'models' / 'evaluation_model.joblib')
a05, a08, a09 = load_data(ROOT / 'data' / 'raw')
a05, a08, a09 = clean_data(a05, a08, a09)
EXAMPLES.mkdir(exist_ok=True)

for name, date in TEST_CASES.items():
    prediction = predict_machines(model, a08, a09, a05, pd.Timestamp(date))
    prediction.to_json(EXAMPLES / f'{name}.json', orient='records',
                       force_ascii=False, indent=2, date_format='iso')
    print('\n', name, date)
    print(prediction[['machine_id', 'failure_risk', 'prediction_status']].to_string(index=False))

with open(EXAMPLES / 'model_info.json', 'w', encoding='utf-8') as file:
    json.dump({'model': model.get('model_name', type(model['model']).__name__),
               'risk_threshold': float(model.get('threshold', 0.5)),
               'note': 'Исторический тест: модель не обучалась на данных тестового периода. Риск не является калиброванной вероятностью.'},
              file, ensure_ascii=False, indent=2)
