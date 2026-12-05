import json
from pathlib import Path

HERE = Path(__file__).resolve().parent / 'examples'
with open(HERE / 'model_info.json', encoding='utf-8') as file:
    info = json.load(file)
threshold = info['risk_threshold']

for name in ['high_risk', 'low_risk', 'active_failure']:
    with open(HERE / f'{name}.json', encoding='utf-8') as file:
        machines = json.load(file)

    alerts = [m['machine_id'] for m in machines if
              m['prediction_status'] == 'ok' and
              m['failure_risk'] is not None and
              m['failure_risk'] >= threshold]
    unavailable = [m['machine_id'] for m in machines if m['prediction_status'] == 'active_failure']
    unknown = [m['machine_id'] for m in machines if m['prediction_status'] in ['stale_reading', 'not_monitored']]
    print(name, '| повышенный риск:', alerts,
          '| уже сломаны:', unavailable, '| нет прогноза:', unknown)

    if name == 'high_risk':
        assert 'M01' in alerts and 'M02' not in alerts
    if name == 'low_risk':
        assert not alerts
    if name == 'active_failure':
        assert 'M01' in unavailable

print('Проверка трёх примеров пройдена')
