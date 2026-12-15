"""Retrospective extended analytics; saved rolling forecasts, not live dispatch."""
from pathlib import Path
from functools import lru_cache
import json
import pandas as pd
from scipy.stats import poisson,nbinom
from fastapi import APIRouter
P=Path(__file__).resolve().parents[1]/'extended_analytics'
router=APIRouter(prefix='/api/extended',tags=['Extended EMS analytics'])
AREAS=['BRONX','BROOKLYN','MANHATTAN','QUEENS','STATEN ISLAND'];SHIFTS=['Night','Morning','Evening']
@lru_cache
def read(n):return json.loads((P/n).read_text())
@lru_cache
def frame(n):return pd.read_csv(P/n)
@router.get('/summary')
def summary():
 d=frame('shift_series.csv');monthly=d.assign(month=d.date.str[:7]).groupby('month').calls.sum();boroughs=d.groupby('borough').calls.sum();return dict(monthly=monthly.to_dict(),boroughs=boroughs.to_dict(),audit=read('audit.json'),forecast=read('forecast_results.json'),risk=frame('risk_groups.csv').to_dict('records'),or_summary=frame('or_summary.csv').to_dict('records'),scope='2022–2024 train; 2025 validation; Jan–Sep 2026 retrospective. Same fixed 120 ambulance-shifts and 10 calls per unit per shift for OR comparison. No measured fleet or response-time guarantees.')
def forecast(t):
 if not pd.Timestamp('2025-01-01')<=t<pd.Timestamp('2026-10-01'):raise ValueError('Extended forecast replay supports Jan 2025 through Sep 2026')
 s=SHIFTS[t.hour//8]; name=read('forecast_results.json')['selected'];f=frame('forecast_predictions.csv');m=f[(f.date==str(t.date()))&(f['shift']==s)].set_index('borough').reindex(AREAS);g=frame('risk_groups.csv').set_index(['borough','shift']);fits=read('risk_fit.json');rows=[]
 if m[name].isna().any():raise ValueError('Missing stored forecast')
 for b in AREAS:
  val=float(m.loc[b,name]);cap=int(g.loc[(b,s),'capacity']);size=fits[b];v=max(.01,val)
  prob=float(nbinom.sf(cap,min(size,1e7),min(size,1e7)/(min(size,1e7)+v))) if size is not None else float(poisson.sf(cap,v))
  rows.append(dict(borough=b,shift=s,forecast_calls=val,reference_capacity=cap,p_over_capacity=prob))
 return rows
