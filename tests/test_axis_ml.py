import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
import os
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
from backend.main import load,MODELS,read_json,app
from fastapi.testclient import TestClient
import pandas as pd,numpy as np
from sklearn.metrics import accuracy_score,confusion_matrix,roc_auc_score
p=Path.cwd(); a=read_json('audit.json'); d=pd.read_csv('outputs/ml_sample.csv.gz');d['dow']=pd.to_datetime(d.date).dt.dayofweek;d['month']=pd.to_datetime(d.date).dt.month;d['severity']=pd.to_numeric(d.INITIAL_SEVERITY_LEVEL_CODE,errors='coerce');d['severity']=d.severity.where(d.severity.between(1,8));d['split']=np.select([d.date<=a['train_end'],d.date<=a['valid_end']],['train','valid'],default='test');m=read_json('ml_results.json');prep=load('initial_preprocessor.joblib');out={}
for split in ['valid','test']:
 x=d[d.split==split];Xt=prep.transform(x[m['features']]);assert len(x)==m['split_counts'][split];out[split]={}
 for name,f in MODELS.items():
  score=load(f).predict_proba(Xt)[:,1];pred=score>=.5;acc=accuracy_score(x.delayed,pred);cm=confusion_matrix(x.delayed,pred,labels=[0,1]).tolist();auc=roc_auc_score(x.delayed,score);saved=m['models'][name][split];assert acc==saved['accuracy'],(name,split,acc,saved['accuracy']);assert cm==saved['confusion_matrix'];assert abs(auc-saved['roc_auc'])<1e-8;out[split][name]={'accuracy':acc,'roc_auc':auc,'confusion_matrix':cm}
client=TestClient(app);r=client.get('/api/ml/accuracy');assert r.status_code==200;assert len(r.json()['models'])==5;assert r.json()['selected']=='LightGBM'
static=json.loads((p/'frontend/data.js').read_text().strip().removeprefix('const RESQ=').removesuffix(';'));assert all(static['ml']['models'][n][s]['accuracy']==out[s][n]['accuracy'] for n in MODELS for s in ['valid','test']);print(json.dumps(out,indent=2));(p/'outputs/axis_ml_verification.json').write_text(json.dumps(out,indent=2))
