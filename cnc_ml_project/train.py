from pathlib import Path
import json
import joblib
import pandas as pd
from prepare_data import load_data, clean_data
from ml import (FORECAST_TIME, make_features, add_labels, split_data,
                train_model, test_model, predict_machines)
from comparison import compare_models, train_algorithm, evaluate_model
from diagnostics import run_diagnostics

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

    comparison, best_by_validation, _, _, lead_times, scan = compare_models(
        train, test, events, include_scan=True
    )
    # Алгоритм выбирается только по валидационному периоду. Тест не участвует
    # ни в выборе модели, ни в подборе порога.
    selected = best_by_validation
    row = comparison[(comparison['model'] == selected) &
                     (comparison['period'] == 'validation')].iloc[0]
    selected_bundle = train_algorithm(train, selected)
    selected_bundle['threshold'] = float(row['threshold'])
    selected_metrics, selected_predictions, selected_leads = evaluate_model(selected_bundle, test, events)
    overfit, time_checks, leakage, state_checks = run_diagnostics(train, test, a08, selected)
    print('Сравнение моделей:')
    print(comparison[['model', 'period', 'threshold', 'average_precision', 'recall',
                      'precision', 'f2', 'fp', 'detected_events', 'mean_lead_hours']].to_string(index=False))
    print('Лучшая по валидации:', best_by_validation)
    print('Рабочая модель для команды:', selected, '| порог:', selected_bundle['threshold'])
    print('Предупреждения перед отказами:')
    print(selected_leads.to_string(index=False))
    print('Проверки утечек пройдены:', bool(leakage['passed'].all()))

    final_model = train_algorithm(known, selected)
    final_model['threshold'] = selected_bundle['threshold']
    final_model['trained_through'] = str(known['timestamp'].max())
    final_model['training_rows'] = int(len(known))
    selected_bundle['trained_through'] = str(train['timestamp'].max())
    selected_bundle['training_rows'] = int(len(train))
    forecast = predict_machines(final_model, a08, a09, a05)

    (ROOT / 'models').mkdir(exist_ok=True)
    (ROOT / 'results').mkdir(exist_ok=True)
    joblib.dump(final_model, ROOT / 'models' / 'failure_model.joblib')
    # Эта версия обучена только до начала теста: её используем в исторических примерах.
    joblib.dump(selected_bundle, ROOT / 'models' / 'evaluation_model.joblib')
    with open(ROOT / 'results' / 'metrics.json', 'w', encoding='utf-8') as file:
        json.dump({'data_scope': 'synthetic A08/A09 only',
                   'real_data_note': 'Реальные DAT проверяют тракт вибрации, но не точность прогноза на 24 часа.',
                   'selected_model': selected,
                   'best_by_validation': best_by_validation,
                   'model_choice': 'Алгоритм и порог выбраны только по валидации; при равенстве метрик выбрана более простая модель.',
                   **selected_metrics}, file, ensure_ascii=False, indent=2)
    with open(ROOT / 'results' / 'model_info.json', 'w', encoding='utf-8') as file:
        json.dump({'model': selected,
                   'training_data_type': 'synthetic',
                   'real_validation_status': 'Проверен тракт вибрации; внешняя проверка 24-часовых исходов ожидается.',
                   'risk_threshold': float(final_model['threshold']),
                   'horizon_hours': 24,
                   'note': 'Порог настроен на валидации. Значения риска не калиброваны.'},
                  file, ensure_ascii=False, indent=2)

    prevalence = float(test['failure_next_24h'].mean())
    with open(ROOT / 'results' / 'model_audit.json', 'w', encoding='utf-8') as file:
        json.dump({
            'selection_uses_test': False,
            'threshold_uses_test': False,
            'temporal_split': True,
            'feature_leakage_checks_passed': bool(leakage['passed'].all()),
            'test_rows': int(len(test)),
            'test_failure_rows': int(test['failure_next_24h'].sum()),
            'eligible_failure_events': int(selected_metrics['total_events']),
            'detected_failure_events': int(selected_metrics['detected_events']),
            'no_skill_average_precision': round(prevalence, 4),
            'model_average_precision': selected_metrics['average_precision'],
            'limitations': [
                'A08/A09 are synthetic',
                'Only three monitored machines and four eligible test failures',
                'Rows within one 24-hour pre-failure window are correlated',
                'Risk scores are not calibrated probabilities',
                'Real DAT files contain no 24-hour failure outcomes'
            ]
        }, file, ensure_ascii=False, indent=2)
    forecast.to_csv(ROOT / 'results' / 'forecast.csv', index=False, encoding='utf-8-sig')
    forecast.to_json(ROOT / 'results' / 'forecast.json', orient='records',
                     force_ascii=False, indent=2, date_format='iso')
    comparison.to_csv(ROOT / 'results' / 'model_comparison.csv', index=False, encoding='utf-8-sig')
    scan.to_csv(ROOT / 'results' / 'threshold_validation.csv', index=False, encoding='utf-8-sig')
    lead_times.to_csv(ROOT / 'results' / 'warning_lead_times.csv', index=False, encoding='utf-8-sig')
    overfit.to_csv(ROOT / 'results' / 'overfitting_check.csv', index=False, encoding='utf-8-sig')
    time_checks.to_csv(ROOT / 'results' / 'time_validation.csv', index=False, encoding='utf-8-sig')
    leakage.to_csv(ROOT / 'results' / 'leakage_check.csv', index=False, encoding='utf-8-sig')
    state_checks.to_csv(ROOT / 'results' / 'state_check.csv', index=False, encoding='utf-8-sig')
    selected_predictions.to_csv(ROOT / 'results' / 'test_predictions.csv', index=False)
    fitted = final_model['model']
    if hasattr(fitted, 'named_steps') and 'logisticregression' in fitted.named_steps:
        values = fitted.named_steps['logisticregression'].coef_[0]
        importance = pd.DataFrame({'feature': final_model['columns'],
                                   'coefficient_standardized': values})
        importance['importance_abs'] = importance['coefficient_standardized'].abs()
        importance = importance.sort_values('importance_abs', ascending=False)
        importance.to_csv(ROOT / 'results' / 'feature_importance.csv', index=False,
                          encoding='utf-8-sig')
    print('\nПрогноз:\n', forecast[['machine_id', 'failure_risk', 'prediction_status']].to_string(index=False))
    print('\nРезультаты в папке results/')

if __name__ == '__main__':
    main()
