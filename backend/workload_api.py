"""Optional historical replay. Never connected to actual dispatch or existing scenario."""
from functools import lru_cache
from pathlib import Path
import json, joblib, numpy as np
from fastapi import APIRouter, HTTPException
R=Path(__file__).resolve().parents[1]/'research_workload'
router=APIRouter(prefix='/api/workload',tags=['Historical Workload Research'])
@lru_cache
def artifacts():
 return (joblib.load(R/'workload.joblib'),joblib.load(R/'baseline35.joblib'),json.loads((R/'replay.json').read_text()),json.loads((R/'results.json').read_text()))
@router.get('/summary')
def summary():
 _,_,cases,metrics=artifacts();return {'metrics':metrics,'cases':[{k:v for k,v in c.items() if k not in ('features','actual')} for c in cases],'scope':'Historical Q4 2025 validation replay; no live telemetry; not a 2026 test.'}
@router.get('/replay/{case_id}')
def replay(case_id:int):
 m,b,cases,_=artifacts();c=next((c for c in cases if c['id']==case_id),None)
 if c is None:raise HTTPException(404,'Unknown replay case')
 x=np.asarray(c['features'],dtype=np.float32).reshape(1,-1);p=float(m['model'].predict_proba(x)[0,1]);p0=float(b['model'].predict_proba(x[:,:35])[0,1]);return {'case':{k:v for k,v in c.items() if k not in ('features','actual')},'score':p,'baseline_score':p0,'threshold':m['threshold'],'workload':dict(zip(m['features'][-10:],c['features'][-10:])),'scope':'As-of historical reconstruction, 60-second lag; counts are incidents, not ambulance availability.'}
@router.get('/replay/{case_id}/outcome')
def outcome(case_id:int):
 _,_,cases,_=artifacts();c=next((c for c in cases if c['id']==case_id),None)
 if c is None:raise HTTPException(404,'Unknown replay case')
 return {'delayed':bool(c['actual']),'definition':'Recorded response time > 600 seconds'}
