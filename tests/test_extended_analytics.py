import sys, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
from fastapi.testclient import TestClient
from backend.main import app
c=TestClient(app);r=c.get('/api/extended/summary');assert r.status_code==200,r.text;a=r.json();assert sum(v['raw'] for v in a['audit']['years'])==7648642;assert sum(v['demand_eligible'] for v in a['audit']['years'])==7648615;assert sum(v['response_eligible'] for v in a['audit']['years'])==7134791;assert a['forecast']['selected']==min([m for m in a['forecast']['metrics'] if m['split']=='valid'],key=lambda m:m['MAE'])['model'];assert all(v['shifts']==819 for v in a['or_summary']);assert all(v['demand']==1204551 for v in a['or_summary']);assert sum(a['monthly'].values())==7648615
cases=c.get('/api/decision-center/summary').json()['cases'];n=0
for case in cases:
 for model in ('workload45','traffic53'):
  r=c.post('/api/decision-center/run',json={'case_id':case['id'],'model':model,'engine':'extended','fleet':120,'capacity':10,'surge':0});assert r.status_code==200,r.text;v=r.json();p=v['plan'];assert p['engine'].startswith('Extended');assert len(p['forecast'])==5;assert all(0<=f['p_over_capacity']<=1 for f in p['forecast']);assert 'actual' not in v['case'];assert 0<=v['score']<=1
  for m in p['methods']:
   assert m['used']==sum(q['units'] for q in m['allocation'])<=120;assert all(3<=q['units']<=60 for q in m['allocation']);assert abs(m['shortage']-sum(q['shortage'] for q in m['allocation']))<1e-6
  n+=1
print('PASS',n,'extended scenario combinations and corpus/forecast/OR checks')
(ROOT/'extended_analytics'/'verification.json').write_text(json.dumps({'passed_extended_scenarios':n,'all_counts_and_constraints':'passed','forecast_selection':'validation MAE','test_shifts':819},indent=2))
