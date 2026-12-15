"""Historical case replay: contextual classifiers plus the existing shift planning engine.
No outcome used for inference. Incident risk is independent of OR weights.
"""
from functools import lru_cache
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
from .workload_api import artifacts
R=Path(__file__).resolve().parents[1]/'research_workload'
router=APIRouter(prefix='/api/decision-center',tags=['Competition Decision Center'])
@lru_cache
def traffic_artifacts():
    return joblib.load(R/'traffic53.joblib'),json.loads((R/'traffic_replay.json').read_text()),json.loads((R/'traffic_results.json').read_text())
def public_case(c):
    return {k:v for k,v in c.items() if k not in ('features','actual')}
@router.get('/summary')
def summary():
    w,b,cases,_=artifacts();t,ctx,metrics=traffic_artifacts()
    return {'cases':[dict(public_case(c),traffic_available=ctx[str(c['id'])][0] is not None) for c in cases],'results':metrics,'reliability':json.loads((R/'reliability.json').read_text()),'scope':'Historical Q4 2025 replay; retrospective Jan–Sep 2026 evaluation, previously inspected. No live dispatch.'}
class DecisionRequest(BaseModel):
    case_id:int
    model:Literal['workload45','traffic53']='workload45'
    fleet:int=Field(default=120,ge=15,le=160)
    capacity:int=Field(default=10,ge=5,le=20)
    surge:float=Field(default=0,ge=0,le=80)
    engine:Literal['portable','extended']='portable'
@router.post('/run')
def run(req:DecisionRequest):
    from .main import Scenario, Incident, scenario
    w,b,cases,_=artifacts();t,ctx,_=traffic_artifacts();c=next((c for c in cases if c['id']==req.case_id),None)
    if c is None:raise HTTPException(404,'Unknown historical case')
    chosen=req.model;fallback=None;traffic=ctx[str(c['id'])]
    if chosen=='traffic53' and traffic[0] is None:
        chosen='workload45';fallback='Borough lagged speed is unavailable; using the workload-only model.'
    pack=t if chosen=='traffic53' else w
    vals=c['features']+traffic if chosen=='traffic53' else c['features']
    arr=np.array(vals,dtype=np.float32).reshape(1,-1);m=pack['model']
    assert len(vals)==m.n_features_in_==len(pack['features'])
    frame=pd.DataFrame(arr,columns=m.feature_name_)
    score=float(m.predict_proba(frame)[0,1]);raw=np.asarray(m.booster_.predict(arr,pred_contrib=True)).ravel();order=np.argsort(abs(raw[:-1]))[::-1][:6]
    explanations=[{'feature':pack['features'][int(j)],'value':float(arr[0,j]) if np.isfinite(arr[0,j]) else None,'raw_margin':float(raw[j])} for j in order]
    # Reuse existing forecast/OR pipeline on same incident's historical shift.
    # Its original score is retained as a separately labelled reference only.
    plan=scenario(Scenario(incident=Incident(time=c['time'],borough=c['borough'],severity=c['severity'],call_type=c['call_type']),fleet=req.fleet,capacity=req.capacity,surge=req.surge,engine=req.engine))
    return {'case':public_case(c),'requested_model':req.model,'model':chosen,'fallback':fallback,'score':score,'threshold':float(pack['threshold']),'flag':bool(score>=pack['threshold']),'contributions':explanations,'base_margin':float(raw[-1]),'total_margin':float(raw.sum()),'workload':dict(zip(w['features'][-10:],c['features'][-10:])),'traffic':dict(zip(t['features'][-8:],traffic)),'plan':plan,'scope':'Historical case replay. Scores are uncalibrated; incident risk is not an allocation weight. No live fleet, medical prioritization or dispatch.'}
