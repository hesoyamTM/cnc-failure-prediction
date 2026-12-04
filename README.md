# CNC Machine Failure Prediction

ML-модуль для прогнозирования риска отказа оборудования с ЧПУ в ближайшие 24 часа. Разработан для мультиагентной системы планирования производства.

## Данные

- `a05_equipment.csv` — характеристики оборудования;
- `a08_readings.csv` — показания датчиков;
- `a09_events.csv` — журнал отказов и остановок.

## Модель

Предобработка данных, построение временных признаков и разметка `failure_next_24h`. Используется `RandomForestClassifier` с разделением выборки по времени.

**Результаты на синтетических данных:**
- Average Precision — 0.9991
- Recall — 0.9688

## Запуск

```bash
cd cnc_ml_project
python -m pip install -r requirements.txt
python train.py
python predict.py
```

Основной ноутбук: `notebooks/analysis.ipynb`.

Результаты сохраняются в CSV и JSON. Перед промышленным применением необходима проверка на реальных данных.
