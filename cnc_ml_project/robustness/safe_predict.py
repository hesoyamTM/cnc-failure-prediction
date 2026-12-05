"""Необязательная обёртка для промышленного пилота: не выдаёт риск при плохой телеметрии.
Исходные ml.py, predict.py и сохранённые модели не изменяются.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import joblib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ml import predict_machines, FORECAST_TIME
from prepare_data import clean_data, load_data
FIELDS=['operating_hours_h','spindle_load_pct','spindle_temp_c','vibration_rms_mm_s','warning_count']
STATES={'RUN','IDLE','PLANNED_MAINT','OTHER_STOP'}


def safe_predict(bundle, readings, events, equipment, as_of):
    # Не допускаем молчаливого приравнивания неизвестного ID к обученным станкам.
    # Для нового станка требуется отдельная валидация, не автоматический запрет эксплуатации.
    readings=readings[readings.timestamp<=as_of].copy()
    if readings.empty:
        result=equipment.copy(); result['source_timestamp']=pd.NaT
        result['failure_risk']=np.nan; result['prediction_status']='not_monitored'
        active=events[(events.event_type=='FAILURE')&(events.started_at<=as_of)&(events.ended_at>as_of)]
        result.loc[result.machine_id.isin(active.machine_id),'prediction_status']='active_failure'
        result['prediction_at']=str(as_of); result['horizon_hours']=24
    else:
        result=predict_machines(bundle,readings,events,equipment,as_of)
    result['quality_reason']=''
    for i,row in result.iterrows():
        if row.prediction_status!='ok': continue
        h=readings[readings.machine_id.eq(row.machine_id)].sort_values('timestamp').tail(8)
        reasons=[]
        if 'machine_id_'+str(row.machine_id) not in bundle['columns']: reasons.append('unknown_machine')
        if len(h)!=8 or not h.timestamp.diff().dropna().eq(pd.Timedelta(hours=3)).all(): reasons.append('incomplete_24h_grid')
        if not np.isfinite(h[FIELDS].to_numpy(dtype=float)).all(): reasons.append('missing_sensor_values')
        if not h.state.isin(STATES).all(): reasons.append('unknown_or_abnormal_state_in_history')
        if reasons:
            result.loc[i,'failure_risk']=np.nan
            result.loc[i,'prediction_status']='insufficient_data'
            result.loc[i,'quality_reason']=';'.join(reasons)
    return result


def self_test():
    b=joblib.load(ROOT/'models'/'failure_model.joblib')
    a,h,e=clean_data(*load_data(ROOT/'data'/'raw')); h=h[h.timestamp<=FORECAST_TIME].copy()
    m='M01'; rows=[]
    def check(name,d,expected,ev=e,eq=a,machine=m):
        r=safe_predict(b,d,ev,eq,FORECAST_TIME).set_index('machine_id').loc[machine]
        ok=(r.prediction_status==expected and (pd.notna(r.failure_risk) if expected=='ok' else pd.isna(r.failure_risk)))
        rows.append(dict(case=name,status=r.prediction_status,risk=r.failure_risk,quality_reason=r.quality_reason,expected=expected,passed=bool(ok)))
    check('Нормальная история',h,'ok')
    d=h.copy(); d.loc[d.machine_id.eq(m)&d.timestamp.ge(FORECAST_TIME-pd.Timedelta(hours=24)),FIELDS[1:]]=np.nan
    check('Нет значений четырёх датчиков',d,'insufficient_data')
    d=h[~(h.machine_id.eq(m)&h.timestamp.eq(FORECAST_TIME-pd.Timedelta(hours=3)))]; check('Потеря одной строки',d,'insufficient_data')
    d=h[~(h.machine_id.eq(m)&h.timestamp.gt(FORECAST_TIME-pd.Timedelta(hours=9)))]; check('Устаревшие измерения',d,'stale_reading')
    check('Нет данных станка',h[h.machine_id.ne(m)],'not_monitored')
    d=h.copy();d.loc[d.machine_id.eq(m)&d.timestamp.eq(FORECAST_TIME),'state']='FAILURE';check('Активный отказ',d,'active_failure')
    check('Все станки без телеметрии',h.iloc[:0],'not_monitored')
    d=h.copy();d.loc[d.machine_id.eq(m),'machine_id']='NEW';eq=a.copy();eq.loc[eq.machine_id.eq(m),'machine_id']='NEW';check('Новый ID',d,'insufficient_data',eq=eq,machine='NEW')
    d=h.copy();d.loc[d.machine_id.eq(m)&d.timestamp.eq(FORECAST_TIME),'state']='UNKNOWN';check('Неизвестный режим',d,'insufficient_data')
    result=pd.DataFrame(rows); result.to_csv(Path(__file__).resolve().parent/'results'/'safe_predict_checks.csv',index=False)
    print(result.to_string(index=False)); assert result.passed.all()

if __name__=='__main__':
    if '--test' in sys.argv: self_test()
    else:
        b=joblib.load(ROOT/'models'/'failure_model.joblib'); a,h,e=clean_data(*load_data(ROOT/'data'/'raw'))
        when=pd.Timestamp(sys.argv[1]) if len(sys.argv)>1 else FORECAST_TIME
        if when.tzinfo is None: raise ValueError('Укажите часовой пояс')
        res=safe_predict(b,h,e,a,when)
        out=Path(__file__).resolve().parent/'results';out.mkdir(exist_ok=True)
        res.to_json(out/'safe_forecast.json',orient='records',force_ascii=False,indent=2,date_format='iso')
        print(res[['machine_id','prediction_status','failure_risk','quality_reason']].to_string(index=False))
