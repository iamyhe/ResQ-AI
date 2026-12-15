"""Local-only, isolated EMS retraining research. No replacement of the production models."""
import csv, io, json, ipaddress, os, threading
import numpy as np
import pandas as pd
from fastapi import APIRouter, Request, HTTPException
from starlette.concurrency import run_in_threadpool
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix
from lightgbm import LGBMClassifier

router=APIRouter(prefix='/api/training-studio')
MAX_BYTES=25*1024*1024
MAX_ROWS=100_000
LOCK=threading.Lock()

def local_only(request):
    if os.getenv('RESQ_ENABLE_CLOUD_TRAINING') == '1' and getattr(request.state, 'resq_demo_authenticated', False):
        expected = os.getenv('RESQ_PUBLIC_ORIGIN', '').rstrip('/')
        if not expected.startswith('https://') or request.headers.get('origin') != expected:
            raise HTTPException(403,'Protected cloud training requires the configured HTTPS origin.')
        return
    try: local=ipaddress.ip_address(request.client.host).is_loopback
    except (ValueError,AttributeError): local=False
    # Reverse proxies can use loopback; require the actual Host header too.
    host=request.url.hostname
    if not local or host not in ('localhost','127.0.0.1','::1') or request.headers.get('x-forwarded-for') or request.headers.get('forwarded') or request.headers.get('x-forwarded-host'):
        raise HTTPException(403,'Training Studio is restricted to direct local use. Do not expose it via a public proxy.')
    origin=request.headers.get('origin')
    if origin and origin!=str(request.base_url).rstrip('/'):
        raise HTTPException(403,'Cross-origin requests are disabled.')

def metrics(y,p,t):
    h=p>=t
    return dict(accuracy=float(accuracy_score(y,h)),precision=float(precision_score(y,h,zero_division=0)),recall=float(recall_score(y,h,zero_division=0)),f1=float(f1_score(y,h,zero_division=0)),roc_auc=float(roc_auc_score(y,p)),pr_auc=float(average_precision_score(y,p)),confusion_matrix=confusion_matrix(y,h,labels=[0,1]).tolist(),threshold=float(t),n=len(y))

def tune(y,p):
    return max(np.arange(.15,.851,.01),key=lambda t:(accuracy_score(y,p>=t),-abs(t-.5)))

def train_csv(raw,config):
    if not isinstance(config,dict): raise ValueError('Mapping must be an object.')
    keys=['incident_id','timestamp','response','region','severity','call_type','valid_flag']
    mapping={k:config.get(k,'') for k in keys}
    if any(not isinstance(v,str) for v in mapping.values()): raise ValueError('Column mappings must be names.')
    if not all(mapping[k] for k in keys[:3]): raise ValueError('Map incident ID, incident time and response duration.')
    chosen=[v for v in mapping.values() if v]
    if len(set(chosen))!=len(chosen): raise ValueError('Each role must map to a distinct column.')
    if config.get('confirmed') is not True: raise ValueError('Confirm that predictors are available at initial call, labels are historical, and IDs identify unique incidents.')
    country=str(config.get('country','')).strip(); zone=str(config.get('timezone','')).strip()
    if not country or not zone or len(country)>80 or len(zone)>80: raise ValueError('Provide country/city and source timezone.')
    from zoneinfo import ZoneInfo
    try: ZoneInfo(zone)
    except Exception: raise ValueError('Use an IANA timezone such as America/New_York or Africa/Cairo (install tzdata if unavailable).')
    threshold=float(config.get('delay_seconds',600)); max_seconds=float(config.get('max_seconds',14400)); unit=config.get('unit','seconds')
    if unit not in ('seconds','minutes') or not 0<threshold<max_seconds<=86400: raise ValueError('Invalid duration unit or delay/cap seconds.')
    fmt=config.get('date_format','iso')
    formats={'iso':None,'us':'%m/%d/%Y %I:%M:%S %p','dmy':'%d/%m/%Y %H:%M:%S'}
    if fmt not in formats: raise ValueError('Invalid timestamp format.')
    # CSV only, no spreadsheet formulas executed, no pickle/model upload, no files written.
    txt=raw.decode('utf-8-sig'); header=next(csv.reader(io.StringIO(txt)))
    if len(header)>200 or len(set(header))!=len(header): raise ValueError('CSV must have unique column names (max 200).')
    if not set(chosen).issubset(header): raise ValueError('One or more mapped columns were not found.')
    df=pd.read_csv(io.StringIO(txt),usecols=chosen,dtype=str,nrows=MAX_ROWS+1)
    if len(df)>MAX_ROWS: raise ValueError(f'Local studio limit is {MAX_ROWS:,} rows; use a documented representative research extract, not an arbitrary truncated file.')
    n=len(df); ids=df[mapping['incident_id']].str.strip()
    if ids.isna().any() or ids.eq('').any() or ids.duplicated().any(): raise ValueError('Incident IDs must be present and unique. Resolve duplicates at source.')
    ts=pd.to_datetime(df[mapping['timestamp']],format=formats[fmt] or 'ISO8601',errors='coerce')
    if not pd.api.types.is_datetime64_any_dtype(ts.dtype) or isinstance(ts.dtype,pd.DatetimeTZDtype): raise ValueError('Use consistent timezone-naive local timestamps; set the IANA source timezone separately.')
    # Ambiguous/nonexistent DST times are excluded rather than guessed.
    ts=ts.dt.tz_localize(zone,ambiguous='NaT',nonexistent='NaT'); utc=ts.dt.tz_convert('UTC')
    rt=pd.to_numeric(df[mapping['response']].str.replace(',','',regex=False),errors='coerce')*(60 if unit=='minutes' else 1)
    good=ts.notna()&rt.gt(0)&rt.le(max_seconds)
    if mapping['valid_flag']:
        valid=str(config.get('valid_value','Y')).strip().casefold(); good &= df[mapping['valid_flag']].str.strip().str.casefold().eq(valid)
    df=df.loc[good]; ts=ts[good]; utc=utc[good]; y=(rt[good]>threshold).astype(int)
    if len(df)<1000: raise ValueError('At least 1,000 eligible incidents are required.')
    x=pd.DataFrame({'hour':ts.dt.hour,'weekday':ts.dt.dayofweek,'month':ts.dt.month,'minute':ts.dt.minute},index=df.index)
    nums=list(x.columns); cats=[]
    if mapping['severity']:
        x['severity']=pd.to_numeric(df[mapping['severity']],errors='coerce'); nums.append('severity')
    for k in ['region','call_type']:
        if mapping[k]: x[k]=df[mapping[k]].fillna('UNKNOWN').str.strip().str.slice(0,120); cats.append(k)
    order=np.argsort(utc.astype('int64').to_numpy(),kind='stable'); x=x.iloc[order]; y=y.iloc[order].to_numpy(); times=utc.iloc[order].reset_index(drop=True)
    if (times.iloc[-1]-times.iloc[0]).days<7: raise ValueError('At least seven days of eligible historical data are required.')
    b1=times.iloc[int(.70*len(times))]; b2=times.iloc[int(.85*len(times))]; gap=pd.Timedelta(seconds=max_seconds)
    masks=[(times<b1-gap).to_numpy(),((times>=b1)&(times<b2-gap)).to_numpy(),(times>=b2).to_numpy()]
    if any(m.sum()<100 or len(np.unique(y[m]))<2 for m in masks): raise ValueError('Each temporal split must have at least 100 incidents and both classes after the label embargo.')
    tr,va,te=masks; results={}; models={}
    def prep():
        parts=[('num',Pipeline([('fill',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler())]),nums)]
        if cats: parts.append(('cat',OneHotEncoder(handle_unknown='infrequent_if_exist',min_frequency=10,max_categories=128),cats))
        return ColumnTransformer(parts)
    for name,est in [('Majority baseline',DummyClassifier(strategy='most_frequent')),('Logistic Regression',LogisticRegression(max_iter=300,random_state=42)),('LightGBM',LGBMClassifier(n_estimators=100,num_leaves=31,learning_rate=.08,min_child_samples=50,n_jobs=2,verbosity=-1,random_state=42))]:
        pipe=Pipeline([('prepare',prep()),('model',est)]); pipe.fit(x.iloc[tr],y[tr]); p=pipe.predict_proba(x.iloc[va])[:,1]; t=.5 if name=='Majority baseline' else tune(y[va],p); results[name]={'validation':metrics(y[va],p,t)}; models[name]=(pipe,t)
    selected=max(('Logistic Regression','LightGBM'),key=lambda n:(results[n]['validation']['accuracy'],results[n]['validation']['recall']))
    # Selection frozen: only selected model and majority baseline get holdout metrics.
    for name in ['Majority baseline',selected]:
        model,t=models[name]; results[name]['test']=metrics(y[te],model.predict_proba(x.iloc[te])[:,1],t)
    splits={k:dict(n=int(m.sum()),first=times[m].iloc[0].isoformat(),last=times[m].iloc[-1].isoformat(),delayed_rate=float(y[m].mean())) for k,m in zip(['train','validation','test'],masks)}
    return dict(scope='Local isolated historical research. No active model or original files changed. No raw rows or trained model persisted. Repeat runs on the same holdout are exploratory.',country=country,timezone=zone,delay_seconds=threshold,max_response_seconds=max_seconds,raw_rows=n,eligible_rows=len(y),excluded_rows=n-len(y),embargo_excluded=int(len(y)-sum(m.sum() for m in masks)),splits=splits,features=list(x.columns),selected=selected,models=results,assumptions='Source labels and predictor availability are user-attested, not independently verified. Embargo uses response cap, not proven publication latency. Geographic and severity definitions may differ between countries.')

@router.post('/train')
async def train(request: Request):
    local_only(request)
    try: config=json.loads(request.headers.get('x-resq-mapping','{}'))
    except ValueError: raise HTTPException(422,'Invalid mapping JSON.')
    if not LOCK.acquire(blocking=False): raise HTTPException(429,'Another local training request is running.')
    try:
        data=bytearray()
        async for chunk in request.stream():
            data.extend(chunk)
            if len(data)>MAX_BYTES: raise HTTPException(413,'CSV limit is 25 MiB.')
        return await run_in_threadpool(train_csv,bytes(data),config)
    except (ValueError,TypeError,KeyError,UnicodeError,StopIteration) as e: raise HTTPException(422,str(e)[:300])
    finally: LOCK.release()
