"""Стресс-тест сохранённой текущей модели без переобучения и настройки порога."""
from pathlib import Path
import sys, hashlib, json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, confusion_matrix, fbeta_score
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml import FORECAST_TIME, SPLIT_TIME, HOURS, make_features, make_x, add_labels, split_data, predict_machines
from prepare_data import clean_data, load_data
OUT = Path(__file__).resolve().parent / 'results'
SENSORS = ['spindle_load_pct', 'spindle_temp_c', 'vibration_rms_mm_s', 'warning_count']
KEY = ['machine_id','timestamp']
REPEATS = 30
SEED = 42


def run():
    OUT.mkdir(exist_ok=True)
    files = [ROOT/'models'/name for name in ['evaluation_model.joblib','failure_model.joblib']]
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in files]
    evaluation, production = [joblib.load(p) for p in files]
    threshold = evaluation['threshold']
    evaluation_name = evaluation.get('model_name', evaluation['model'].__class__.__name__)
    production_name = production.get('model_name', production['model'].__class__.__name__)
    assert evaluation_name == production_name
    assert threshold == production['threshold']
    a05,a08,a09 = clean_data(*load_data(ROOT/'data'/'raw'))
    history = a08[a08.timestamp <= FORECAST_TIME].copy()
    events = a09[a09.started_at <= FORECAST_TIME].copy()
    known, train, test = split_data(add_labels(make_features(history),events))
    test = test[KEY+['failure_next_24h']].reset_index(drop=True)
    y = test.failure_next_24h.to_numpy()
    # Метки фиксируются по исходному журналу, а признаки пересчитываются из искажённой истории.
    # Начинаем воздействие за сутки до теста, чтобы история не оставалась искусственно чистой.
    eligible = history.timestamp >= SPLIT_TIME - HOURS
    failure_events = events[(events.event_type=='FAILURE') & (events.started_at>=test.timestamp.min()+HOURS) & (events.started_at<=test.timestamp.max()+HOURS)]
    event_masks = [(test.machine_id.eq(e.machine_id) & test.timestamp.ge(e.started_at-HOURS) & test.timestamp.lt(e.started_at)).to_numpy() for e in failure_events.itertuples()]
    assert all(m.any() for m in event_masks)
    rows=[]
    def evaluate(df, family, level, trial, label):
        feats=make_features(df)
        merged=test.merge(feats,on=KEY,how='left',validate='one_to_one',indicator=True)
        seen=merged['_merge'].eq('both').to_numpy()
        p=np.full(len(test),np.nan)
        if seen.any():
            x,_=make_x(merged.loc[seen],evaluation['medians'],evaluation['columns'])
            p[seen]=evaluation['model'].predict_proba(x)[:,1]
        # Нет новой строки -> нет нового предупреждения, не выдаём это за отрицательный прогноз модели.
        alarm=np.nan_to_num(p,nan=-1)>=threshold
        tn,fp,fn,tp=confusion_matrix(y,alarm,labels=[0,1]).ravel()
        detected=sum(bool(alarm[m].any()) for m in event_masks)
        rows.append(dict(family=family,level=level,trial=trial,scenario=label,coverage=seen.mean(),
            average_precision=average_precision_score(y[seen],p[seen]) if len(set(y[seen]))==2 else np.nan,
            roc_auc=roc_auc_score(y[seen],p[seen]) if len(set(y[seen]))==2 else np.nan,
            recall=recall_score(y,alarm,zero_division=0),precision=precision_score(y,alarm,zero_division=0),
            f2=fbeta_score(y,alarm,beta=2,zero_division=0),fp=fp,fn=fn,tp=tp,tn=tn,
            events_detected=detected,events_total=len(event_masks)))
        return p
    baseline=evaluate(history,'baseline',0,0,'Исходные данные')
    original=pd.read_csv(ROOT/'results'/'test_predictions.csv')
    original['timestamp']=pd.to_datetime(original.timestamp,utc=True).dt.tz_convert('Europe/Moscow')
    reference=test.merge(original[KEY+['risk']],on=KEY,validate='one_to_one')
    assert len(reference)==len(test) and np.allclose(baseline,reference.risk.to_numpy(),atol=1e-8), 'Не совпадает исходный тест'
    for trial in range(REPEATS):
        # Одинаковая реализация шума/маски для всех уровней внутри повторения.
        rng=np.random.default_rng(SEED+trial)
        noise=rng.normal(size=(int(eligible.sum()),3))
        mask=rng.random(size=(int(eligible.sum()),len(SENSORS)))
        for level in [.05,.10,.15,.20,.30]:
            d=history.copy(); cols=SENSORS[:3]
            # Относительный шум для нагрузки и вибрации; для температуры абсолютный шум в °C:
            # 5% уровня означает sigma=2°C, 10%=4°C и т.д. Не умножаем шкалу Цельсия.
            vals=d.loc[eligible,cols].to_numpy(dtype=float)
            vals[:,0]*=1+level*noise[:,0]; vals[:,1]+=40*level*noise[:,1]; vals[:,2]*=1+level*noise[:,2]
            vals[:,0]=np.clip(vals[:,0],0,100); vals[:,2]=np.maximum(vals[:,2],0)
            d.loc[eligible,cols]=vals
            evaluate(d,'noise',level,trial,f'Шум {level:.0%}')
            d=history.copy(); vals=d.loc[eligible,SENSORS].to_numpy(dtype=float); vals[mask<level]=np.nan
            d[SENSORS]=d[SENSORS].astype(float); d.loc[eligible,SENSORS]=vals
            evaluate(d,'missing',level,trial,f'Пропуски {level:.0%}')
        # Случайные потери целых сообщений: фактические пропуски в ряду, исходное rolling(8) не исправляется.
        keep_rand=rng.random(len(history))
        for level in [.10,.20,.30]:
            d=history.loc[~(eligible & (keep_rand<level))].copy()
            evaluate(d,'packet_loss',level,trial,f'Потери строк {level:.0%}')
    # Постоянные сдвиги датчиков, отдельно и совместно. События остаются теми же: это стресс, не новая физическая модель.
    for level in [-.30,-.20,-.10,.10,.20,.30]:
        for family,cols in [('vibration_shift',[SENSORS[2]]),('load_shift',[SENSORS[0]]),('temp_shift',[SENSORS[1]]),('joint_shift',SENSORS[:3])]:
            d=history.copy()
            for col in cols:
                val=d.loc[eligible,col].astype(float)
                if col==SENSORS[1]: val=val+40*level
                else: val=val*(1+level)
                if col==SENSORS[0]: val=val.clip(0,100)
                if col==SENSORS[2]: val=val.clip(lower=0)
                d.loc[eligible,col]=val
            evaluate(d,family,level,0,f'Сдвиг {level:+.0%}')
    for col in SENSORS:
        d=history.copy(); d.loc[eligible,col]=np.nan
        evaluate(d,'sensor_outage',1,0,col)
    d=history.copy(); d.loc[eligible,SENSORS]=np.nan
    evaluate(d,'sensor_outage',1,0,'Все четыре датчика')
    # Неизвестный ID проверяет отсутствие one-hot идентификатора; метки и физические данные те же.
    d=history.copy(); feats=make_features(d); merged=test.merge(feats,on=KEY,validate='one_to_one'); merged['machine_id']='UNSEEN'
    x,_=make_x(merged,evaluation['medians'],evaluation['columns']); p=evaluation['model'].predict_proba(x)[:,1]
    pd.DataFrame({'baseline_score':baseline,'unknown_id_score':p,'label':y}).to_csv(OUT/'unknown_machine.csv',index=False)
    detail=pd.DataFrame(rows); detail.to_csv(OUT/'stress_runs.csv',index=False)
    metrics=['coverage','average_precision','roc_auc','recall','precision','f2','fp','fn','events_detected']
    groups=detail.groupby(['family','level','scenario'],sort=False)
    summary=groups[metrics].agg(['mean','min','max']).reset_index(); summary.columns=['_'.join(filter(None,c)) for c in summary.columns]
    summary.insert(3,'runs',groups.size().to_numpy()); summary.to_csv(OUT/'stress_summary.csv',index=False)
    # Проверки производственного интерфейса — вторая сохранённая модель, без оценивания качества на обучающих строках.
    operational=[]
    def check(name, d, ev, machine, expected):
        res=predict_machines(production,d,ev,a05,FORECAST_TIME).set_index('machine_id').loc[machine]
        status=res.prediction_status; risk=res.failure_risk
        ok=status==expected and (pd.notna(risk) if expected=='ok' else pd.isna(risk))
        operational.append(dict(case=name,machine_id=machine,status=status,risk=risk,expected=expected,passed=bool(ok)))
    m='M01'; check('Нормальная телеметрия',history,events,m,'ok')
    check('Нет телеметрии станка',history[history.machine_id!=m],events,m,'not_monitored')
    check('Последняя точка 9 часов назад',history[~(history.machine_id.eq(m)&history.timestamp.gt(FORECAST_TIME-pd.Timedelta(hours=9)))],events,m,'stale_reading')
    d=history.copy(); d.loc[d.machine_id.eq(m)&d.timestamp.eq(FORECAST_TIME),'state']='FAILURE'; check('Активный отказ в state',d,events,m,'active_failure')
    ev=events.copy(); extra=ev.iloc[[0]].copy(); extra['event_id']='STRESS_TEST'; extra['machine_id']=m; extra['event_type']='FAILURE'; extra['started_at']=FORECAST_TIME-pd.Timedelta(hours=1); extra['ended_at']=FORECAST_TIME+pd.Timedelta(hours=2)
    check('Активный отказ в журнале',history,pd.concat([ev,extra]),m,'active_failure')
    check('Оборудование без датчиков',history,events,'Q01','not_monitored')
    d=history.copy(); d.loc[d.machine_id.eq(m)&d.timestamp.ge(FORECAST_TIME-HOURS),SENSORS]=np.nan
    # Текущий код не имеет проверки свежести каждого отдельного датчика: фиксируем поведение как риск, не как успех.
    res=predict_machines(production,d,events,a05,FORECAST_TIME).set_index('machine_id').loc[m]
    operational.append(dict(case='24 часа без четырёх датчиков (строки остаются)',machine_id=m,status=res.prediction_status,risk=res.failure_risk,expected='отказ от прогноза / ручная проверка',passed=False))
    pd.DataFrame(operational).to_csv(OUT/'operational_checks.csv',index=False)
    assert hashes==[hashlib.sha256(p.read_bytes()).hexdigest() for p in files]
    metadata=dict(model=evaluation_name,test_rows=len(test),positive_rows=int(y.sum()),events=len(event_masks),test_start=str(test.timestamp.min()),test_end=str(test.timestamp.max()),threshold=threshold,repeats=REPEATS,seed=SEED,model_sha256=dict(zip([p.name for p in files],hashes)),total_stress_runs=len(detail)-1,data_type='SYNTHETIC',baseline_matches_saved=True)
    (OUT/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    # Графики средних и диапазона min–max (не доверительные интервалы).
    baseline_row=detail[detail.family.eq('baseline')].iloc[0]
    for family,title in [('noise','Шум измерений'),('missing','Пропуски показаний'),('packet_loss','Потери целых сообщений')]:
        sub=summary[summary.family.eq(family)].sort_values('level'); fig,ax=plt.subplots(figsize=(8,4.5))
        for metric,lab in [('recall','Recall'),('precision','Precision'),('average_precision','AP')]:
            base=float(baseline_row[metric]); xx=np.r_[0,sub.level.to_numpy()*100]; yy=np.r_[base,sub[metric+'_mean']]; lo=np.r_[base,sub[metric+'_min']]; hi=np.r_[base,sub[metric+'_max']]
            line,=ax.plot(xx,yy,'o-',label=lab); ax.fill_between(xx,lo,hi,alpha=.12,color=line.get_color())
        ax.set(xlabel='Уровень воздействия, %',ylabel='Метрика',ylim=(0,1.04),title=title+' — 30 повторов'); ax.grid(alpha=.2); ax.legend(); fig.tight_layout(); fig.savefig(OUT/(family+'.png'),dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5))
    for family,lab in [('vibration_shift','Вибрация'),('load_shift','Нагрузка'),('temp_shift','Температура'),('joint_shift','Все три')]:
        sub=summary[summary.family.eq(family)].sort_values('level'); xx=np.r_[sub.level.to_numpy()*100,0]; yy=np.r_[sub.recall_mean,float(baseline_row.recall)]; order=np.argsort(xx); ax.plot(xx[order],yy[order],'o-',label=lab)
    ax.set(xlabel='Сдвиг, % (температура: 40°C × доля)',ylabel='Recall',ylim=(0,1.04),title='Систематические сдвиги датчиков'); ax.grid(alpha=.2); ax.legend(); fig.tight_layout(); fig.savefig(OUT/'shift.png',dpi=150); plt.close(fig)
    print(json.dumps(metadata,ensure_ascii=False,indent=2)); print(summary[['family','level','scenario','recall_mean','precision_mean','average_precision_mean','events_detected_mean','coverage_mean']].to_string(index=False)); print(pd.DataFrame(operational).to_string(index=False))
    return summary

if __name__=='__main__': run()
