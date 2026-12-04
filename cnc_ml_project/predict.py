from pathlib import Path
import sys
import joblib
import pandas as pd
from prepare_data import load_data, clean_data
from ml import FORECAST_TIME, predict_machines

ROOT = Path(__file__).resolve().parent

when = pd.Timestamp(sys.argv[1]) if len(sys.argv) > 1 else FORECAST_TIME
if when.tzinfo is None:
    raise ValueError('Нужно время с часовым поясом, например +03:00')

bundle = joblib.load(ROOT / 'models' / 'failure_model.joblib')
a05, a08, a09 = load_data(ROOT / 'data' / 'raw')
a05, a08, a09 = clean_data(a05, a08, a09)
forecast = predict_machines(bundle, a08, a09, a05, when)
print(forecast[['machine_id', 'failure_risk', 'prediction_status']].to_string(index=False))

(ROOT / 'results').mkdir(exist_ok=True)
forecast.to_json(ROOT / 'results' / 'forecast.json', orient='records',
                 force_ascii=False, indent=2, date_format='iso')
forecast.to_csv(ROOT / 'results' / 'forecast.csv', index=False, encoding='utf-8-sig')
