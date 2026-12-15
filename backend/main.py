"""ResQ academic API: saved classifiers and on-demand MILP, no live EMS data."""
from pathlib import Path
from functools import lru_cache
import json, importlib.util
import pandas as pd
import numpy as np
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Literal
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1]; O=ROOT/'outputs'; M=ROOT/'models'
app=FastAPI(title='ResQ AI / YRM',version='9.0',description='Retrospective academic decision-support API. Not a real dispatch service.')
# Complete academic archive requires restricted deployment access.
import os as _os, base64 as _base64, secrets as _secrets
from starlette.responses import JSONResponse as _JSONResponse
@app.middleware('http')
async def protected_deployment(request, call_next):
    flag = _os.getenv('RESQ_PROTECTED_DEPLOYMENT')
    protected = flag == '1' or (flag != '0' and bool(_os.getenv('WEBSITE_SITE_NAME') or _os.getenv('WEBSITE_INSTANCE_ID')))
    if not protected or request.url.path == '/api/health':
        return await call_next(request)
    password = _os.getenv('RESQ_DEMO_PASSWORD', '')
    if len(password) < 12:
        return _JSONResponse({'detail':'Protected demo not configured. Set RESQ_DEMO_PASSWORD (at least 12 characters).'}, status_code=503)
    user = _os.getenv('RESQ_DEMO_USER', 'resq')
    try:
        scheme, token = request.headers.get('authorization', '').split(' ', 1)
        supplied = _base64.b64decode(token, validate=True)
        authorized = scheme.lower() == 'basic' and _secrets.compare_digest(supplied, (user + ':' + password).encode())
    except (ValueError, UnicodeError):
        authorized = False
    if not authorized:
        return _JSONResponse({'detail':'Sign in to the private ResQ AI demonstration.'}, status_code=401, headers={'WWW-Authenticate':'Basic realm="ResQ AI private demo"'})
    request.state.resq_demo_authenticated = True
    response = await call_next(request)
    response.headers['Cache-Control'] = 'private, no-store'
    return response

@lru_cache
def read_json(name): return json.loads((O/name).read_text())
@lru_cache
def load(name): return joblib.load(M/name)
MODELS={'Dummy':'initial_dummy.joblib','Logistic Regression':'initial_logistic_regression.joblib','SGD':'initial_sgd.joblib','XGBoost':'initial_xgboost.joblib','LightGBM':'initial_lightgbm.joblib'}
class Incident(BaseModel):
    time:datetime
    severity:int=Field(ge=1,le=8)
    borough:Literal['BRONX','BROOKLYN','MANHATTAN','QUEENS','STATEN ISLAND']
    call_type:str=Field(min_length=1,max_length=80)
    model:Literal['Dummy','Logistic Regression','SGD','XGBoost','LightGBM']='LightGBM'
class Fleet(BaseModel):
    fleet:int=Field(ge=45,le=480)
    capacity:int=Field(ge=5,le=20)
    surge:float=Field(ge=0,le=80)
@app.get('/api/health')
def health(): return {'status':'ready','mode':'historical research','version':'9.0'}
@app.get('/api/models')
def models():return {'classification':read_json('ml_results.json'),'forecast':read_json('forecast_results.json')}
@app.get('/api/ml/accuracy')
def ml_accuracy():
    m=read_json('ml_results.json')
    return {'selected':m['selected'],'selection':m['selection'],'threshold':0.5,'split_counts':m['split_counts'],'models':{n:{s:{'accuracy':v[s]['accuracy'],'confusion_matrix':v[s]['confusion_matrix']} for s in ('valid','test')} for n,v in m['models'].items()}}
@app.get('/api/audit')
def audit():return read_json('audit.json')
@app.post('/api/predict')
def predict(i:Incident):
    prep=load('initial_preprocessor.joblib'); types=prep.named_transformers_['cat'].categories_[1]
    if i.call_type not in types: raise HTTPException(422,'Unknown initial call type')
    x=pd.DataFrame([dict(hour=i.time.hour,dow=i.time.weekday(),month=i.time.month,severity=i.severity,borough=i.borough,INITIAL_CALL_TYPE=i.call_type)])
    p=float(load(MODELS[i.model]).predict_proba(prep.transform(x))[0,1]);return {'model':i.model,'score':p,'threshold':.5,'delayed':p>=.5,'scope':'Uncalibrated research score, not medical guidance'}
@lru_cache
def solver():
    spec=importlib.util.spec_from_file_location('resq_optimize',ROOT/'scripts/03_optimize.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
@app.post('/api/optimize')
def optimize(f:Fleet):
    r=pd.read_csv(O/'risk_groups.csv');d=r['mean'].to_numpy()*(1+f.surge/100);w=r.weight.to_numpy();s=r['shift'].to_numpy();m=solver();out=[]
    for method in ['Equal','Proportional','Greedy','Standard MILP','MILP']:
        try: x=m.solve(d,w,s,method,A=f.fleet,c=f.capacity)
        except (RuntimeError,ValueError) as e: raise HTTPException(503,str(e))
        out.append(dict(method=method,**m.evaluate(x,d,w,c=f.capacity),allocation=[dict(borough=b,shift=sh,units=int(u),demand=float(q)) for b,sh,u,q in zip(r.borough,s,x,d)]))
    return {'methods':out,'constraints':{'daily_max':f.fleet,'shift_max':160,'cell_min':3,'cell_max':60},'scope':'Assumed ambulance-shift capacity; not real fleet dispatch'}
@app.get('/api/forecast/{date}')
def forecast(date:str,model:Literal['Baseline','KNN','MLP','LSTM','GRU']='GRU'):
    d=pd.read_csv(O/'day_ahead_forecasts.csv');rows=d[(d.date==date)&(d.model==model)]
    if rows.empty: raise HTTPException(404,'No saved historical forecast for this date')
    return {'kind':'saved historical day-ahead forecast','rows':rows.to_dict('records')}
@app.get('/api/network')
def network():return json.loads((ROOT/'frontend/network/inspection.json').read_text())


# V7: actual inference -> capacity risk -> constrained single-shift planning.
from . import r_engine, extended_analytics
from fastapi.responses import FileResponse
import os, shutil, subprocess
from datetime import timedelta
class Scenario(BaseModel):
    incident:Incident
    fleet:int=Field(default=120,ge=15,le=160)
    capacity:int=Field(default=10,ge=5,le=20)
    surge:float=Field(default=0,ge=0,le=80)
    engine:Literal['portable','R','extended']='portable'

def rscript_path():
    candidate=os.environ.get('RESQ_RSCRIPT') or shutil.which('Rscript')
    if candidate and Path(candidate).is_file():return candidate
    if os.name=='nt':
        candidates=sorted(Path(os.environ.get('ProgramFiles','C:/Program Files')).glob('R/R-*/bin/Rscript.exe'),reverse=True)
        if candidates:return str(candidates[0])
    return None

def original_r(t):
    p=rscript_path()
    if not p:raise HTTPException(503,'Rscript not found. Set RESQ_RSCRIPT or use portable original-weight inference.')
    try:
        result=subprocess.run([p,'bridge_forecast.R',str(t.date()),r_engine.SHIFTS[t.hour//8]],cwd=ROOT/'originals/menna_R',capture_output=True,text=True,timeout=150,check=True)
        return json.loads(result.stdout.strip().splitlines()[-1])
    except (subprocess.SubprocessError,ValueError) as e:raise HTTPException(503,'Original R execution failed: '+str(e)[:250])

@app.post('/api/scenario')
def scenario(s:Scenario):
    i=s.incident
    if i.time.tzinfo is not None:raise HTTPException(422,'Use historical NYC local clock without a timezone offset')
    t=pd.Timestamp(i.time.replace(hour=(i.time.hour//8)*8,minute=0,second=0,microsecond=0))
    try: rows=extended_analytics.forecast(t) if s.engine=='extended' else r_engine.forecast(t)
    except ValueError as e:raise HTTPException(422,str(e))
    if s.engine=='R':
        actual=original_r(t); mapping={r['borough']:r['forecast_calls'] for r in actual}
        if set(mapping)!=set(r_engine.AREAS) or any(abs(mapping[r['borough']]-r['forecast_calls'])>.01 for r in rows):raise HTTPException(503,'R inference parity check failed')
        for row in rows:row['forecast_calls']=mapping[row['borough']]
    result=predict(i)
    # Explain exact LightGBM raw-margin contributions (not percentages).
    if i.model=='LightGBM':
        prep=load('initial_preprocessor.joblib'); x=pd.DataFrame([dict(hour=i.time.hour,dow=i.time.weekday(),month=i.time.month,severity=i.severity,borough=i.borough,INITIAL_CALL_TYPE=i.call_type)])
        raw=load(MODELS[i.model]).predict(prep.transform(x),pred_contrib=True)
        v=np.asarray(raw.toarray() if hasattr(raw,'toarray') else raw).ravel(); names=prep.get_feature_names_out(); order=np.argsort(np.abs(v[:-1]))[::-1][:6]
        result['contributions']=[{'feature':str(names[j]),'raw_margin':float(v[j])} for j in order]; result['base_margin']=float(v[-1]);result['total_margin']=float(v.sum())
    r=(extended_analytics.frame('risk_groups.csv') if s.engine=='extended' else pd.read_csv(O/'risk_groups.csv')).set_index(['borough','shift']); demand=np.array([q['forecast_calls']*(1+s.surge/100) for q in rows]); w=np.array([r.loc[(q['borough'],q['shift']),'weight'] for q in rows]); sh=np.array([q['shift'] for q in rows]); m=solver(); methods=[]
    for method in ['Equal','Proportional','Greedy','Standard MILP','MILP','Balanced MILP']:
        if method=='Balanced MILP': a,floor=m.solve_balanced(demand,w,sh,A=s.fleet,c=s.capacity)
        else: a=m.solve(demand,w,sh,method,A=s.fleet,c=s.capacity); floor=None
        metrics=m.evaluate(a,demand,w,c=s.capacity)
        metrics['optimal_equity_floor']=None if floor is None else 100*floor
        metrics['minimum_borough_coverage']=float(100*np.min(np.divide(np.minimum(demand,s.capacity*a),demand,out=np.ones_like(demand),where=demand>0)))
        methods.append(dict(method=method,**metrics,allocation=[dict(borough=q['borough'],shift=q['shift'],units=int(u),demand=float(d),shortage=float(max(0,d-s.capacity*u)),historical_weight=float(wt),coverage=float(100*min(d,s.capacity*u)/d if d else 100),allocated_capacity=int(s.capacity*u)) for q,u,d,wt in zip(rows,a,demand,w)]))
    return dict(shift_start=t.isoformat(),history_cutoff=(t-pd.Timedelta(hours=8)).isoformat(),engine=('Extended '+extended_analytics.read('forecast_results.json')['selected']+' / stored one-shift forecast' if s.engine=='extended' else 'Original R / Keras' if s.engine=='R' else 'Original R-trained Keras weights / NumPy inference'),incident=result,forecast=rows,methods=methods,scope='Historical rolling next-shift replay; no target actuals used as model inputs. Incident score separate from historical OR weights. Risk uses unmodified forecast and assumed reference capacity; surge applies to OR demand only.'+(' Extended replay uses forecasts from models selected and risk dispersion estimated on 2025 validation; 2025 examples are retrospective demonstrations.' if s.engine=='extended' else ''),recommended_method='Balanced MILP',allocation_policy='Maximize minimum borough coverage first, then minimize weighted shortage at that floor. Original five methods retained for comparison.',constraints=dict(budget=s.fleet,capacity=s.capacity,cell_min=3,cell_max=60,shift_max=160))

@app.get('/api/r/forecast/{date}')
def r_forecast(date:str,shift:Literal['Night','Morning','Evening']='Night',model:Literal['MLP','LSTM']='LSTM'):
    try:
        t=pd.Timestamp(date)+pd.Timedelta(hours=8*r_engine.SHIFTS.index(shift)); rows=r_engine.forecast(t,model)
    except ValueError as e:raise HTTPException(422,str(e))
    return {'model':model,'shift_start':t.isoformat(),'rows':rows,'engine':'Original R-trained Keras weights / NumPy inference'}

@app.get('/api/r/results')
def r_results():
    p=r_engine.R/'outputs/tables'; metrics=pd.read_csv(p/'07_metrics_overall.csv'); return {'metrics':metrics.to_dict('records'),'selected':metrics[metrics.split=='valid'].sort_values('MAE').iloc[0].model,'split':pd.read_csv(p/'03_split_summary.csv').to_dict('records'),'next_shift':pd.read_csv(r_engine.R/'outputs/team/next_shift_forecast.csv').to_dict('records'),'calibration':pd.read_csv(p/'08_risk_calibration.csv').to_dict('records')}

@app.get('/api/diagnostics')
def diagnostics():
    checks={}
    def check(name,fn):
        try:checks[name]={'status':'pass','detail':str(fn())}
        except Exception as e:checks[name]={'status':'fail','detail':str(e)[:180]}
    check('LightGBM',lambda:predict(Incident(time=datetime(2025,12,31,8),severity=3,borough='BRONX',call_type=str(load('initial_preprocessor.joblib').named_transformers_['cat'].categories_[1][0])))['score'])
    check('Original LSTM weights',lambda:len(r_engine.forecast('2026-01-01')))
    check('Original MLP weights',lambda:len(r_engine.forecast('2026-01-01','MLP')))
    check('Balanced MILP solver',lambda:solver().solve_balanced([100]*5,[1]*5,['Night']*5,A=50)[0].tolist())
    check('MILP solver',lambda:solver().solve([100]*5,[1]*5,['Night']*5,'MILP',A=50).tolist())
    return {'checks':checks,'Rscript':rscript_path() or 'Not detected; portable inference available','network':'Team Packet Tracer tests documented; not a live network check'}

@app.get('/api/options')
def options():return {'call_types':[str(x) for x in load('initial_preprocessor.joblib').named_transformers_['cat'].categories_[1]]}

app.mount('/research/r',StaticFiles(directory=r_engine.R/'outputs'),name='r_outputs')
app.mount('/research/docs',StaticFiles(directory=ROOT/'deliverables'),name='deliverables')
from backend.workload_api import router as workload_router
app.include_router(workload_router)
from backend.training_studio import router as training_router
app.include_router(training_router)
from backend.decision_center import router as decision_router
app.include_router(decision_router)
app.include_router(extended_analytics.router)
app.mount('/',StaticFiles(directory=ROOT/'frontend',html=True),name='frontend')
