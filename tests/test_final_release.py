"""Final release regression checks: every replay, fallback, and constraints."""
import os,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
from backend.main import app
from fastapi.testclient import TestClient
from scipy.special import expit
c=TestClient(app)
s=c.get('/api/decision-center/summary').json();assert len(s['cases'])==24
rows=[]
for case in s['cases']:
    for model in ('workload45','traffic53'):
        r=c.post('/api/decision-center/run',json={'case_id':case['id'],'model':model,'fleet':100,'capacity':10,'surge':15});assert r.status_code==200,(case,r.text)
        d=r.json();assert 'actual' not in d['case'] and 'features' not in d['case'];assert 0<=d['score']<=1;assert abs(expit(d['total_margin'])-d['score'])<1e-8
        assert d['model']==('workload45' if model=='traffic53' and not case['traffic_available'] else model)
        assert len(d['plan']['forecast'])==5
        for m in d['plan']['methods']:
            assert sum(a['units'] for a in m['allocation'])<=100;assert all(3<=a['units']<=60 for a in m['allocation']);assert abs(sum(a['shortage'] for a in m['allocation'])-m['shortage'])<1e-6
        rows.append({'case':case['id'],'requested':model,'used':d['model'],'score':d['score'],'coverage':d['plan']['methods'][-1]['coverage']})
for p,status in [({'case_id':999},404),({'case_id':1,'fleet':14},422),({'case_id':1,'model':'fake'},422)]:assert c.post('/api/decision-center/run',json=p).status_code==status
for url in ['/','/training_studio.html','/workload.html','/final_release.js','/final_release.css','/traffic_research_results.json','/api/ml/accuracy','/api/network']:
    assert c.get(url).status_code==200,url
assert c.post('/api/training-studio/train',content=b'bad').status_code==403
print('PASS',len(rows),'decision cases/model combinations; static paths, rejected invalid inputs, remote training restriction')
(ROOT/'outputs/final_release_verification.json').write_text(json.dumps({'decision_cases':rows,'invalid_requests':'passed','static_paths':'passed','remote_training':'blocked'},indent=2))
