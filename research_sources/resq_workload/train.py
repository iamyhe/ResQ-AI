import os
os.environ['OMP_NUM_THREADS']='4';os.environ['OPENBLAS_NUM_THREADS']='1'
import pandas as pd,numpy as np,zipfile,joblib,json,gc,sys
from pathlib import Path
from lightgbm import LGBMClassifier,early_stopping,log_evaluation
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,average_precision_score,confusion_matrix
R=Path(__file__).resolve().parent; D=R.parent; OLD=D/'resq_full_ml'; START=pd.Timestamp('2022-01-01'); B=['BRONX','BROOKLYN','MANHATTAN','QUEENS','STATEN ISLAND']; names=['INCIDENT_DATETIME','FIRST_ASSIGNMENT_DATETIME','FIRST_ON_SCENE_DATETIME','INCIDENT_CLOSE_DATETIME']; extra=[f'{g}_{n}_lag60s' for g in ('borough','city') for n in ('calls15m','calls30m','pending1h','open2h','assigned_not_arrived1h')]
def active(s,e,q,cap):
 e=np.where(e>=s,np.minimum(e,s+cap),s+cap)
 return np.searchsorted(np.sort(s),q)-np.searchsorted(np.sort(e),q)
def calculate(raw,q,geo):
 s,a,o,c,g=raw.T;q=q-60;out=[]
 for local in [True,False]:
  v=np.zeros((len(q),5),np.float32)
  for k in (range(5) if local else [-1]):
   m=g==k if local else np.ones(len(g),bool);ix=geo==k if local else np.ones(len(q),bool);ss,aa,oo,cc=s[m],a[m],o[m],c[m];qq=q[ix];ok=aa>=ss
   stop=np.minimum(np.where(ok,aa,2**62),np.where(cc>=ss,cc,2**62));stop=np.where(stop==2**62,-1,stop)
   arr=np.sort(ss);a2=aa[ok];end=np.minimum(np.where(oo[ok]>=a2,oo[ok],2**62),np.where(cc[ok]>=a2,cc[ok],2**62));end=np.where(end==2**62,-1,end)
   v[ix]=np.column_stack([np.searchsorted(arr,qq)-np.searchsorted(arr,qq-900),np.searchsorted(arr,qq)-np.searchsorted(arr,qq-1800),active(ss,stop,qq,3600),active(ss,cc,qq,7200),active(a2,end,qq,3600)])
  out.append(v)
 return np.column_stack(out)
def read(yr):
 z=zipfile.ZipFile(D/'ResQ_AI_Extended_Dataset.zip');n=next(n for n in z.namelist() if n.endswith(f'EMS_{2026 if yr==2023 else yr}.csv'));rows=[];ids=[]
 def sec(v):return ((pd.to_datetime(v,format='%m/%d/%Y %I:%M:%S %p',errors='coerce',cache=False)-START).dt.total_seconds().fillna(-1)).to_numpy(np.int64)
 with z,z.open(n) as f:
  for d in pd.read_csv(f,usecols=['INCIDENT_ID','BOROUGH']+names,dtype=str,chunksize=200000):
   s=sec(d[names[0]]);g=d.BOROUGH.str.strip().str.upper().replace({'RICHMOND / STATEN ISLAND':'STATEN ISLAND'}).map(dict(zip(B,range(5)))).fillna(-1).to_numpy(np.int64);i=pd.to_numeric(d.INCIDENT_ID,errors='coerce').fillna(-1).to_numpy(np.int64);m=(s>=0)&(g>=0)&(i>=0)
   rows.append(np.column_stack([s[m],*[sec(d[c])[m] for c in names[1:]],g[m]]));ids.append(i[m])
 return np.concatenate(rows),np.concatenate(ids)
def metric(y,p,t):
 h=p>=t;return dict(accuracy=accuracy_score(y,h),recall=recall_score(y,h),precision=precision_score(y,h),f1=f1_score(y,h),roc_auc=roc_auc_score(y,p),pr_auc=average_precision_score(y,p),confusion_matrix=confusion_matrix(y,h).tolist(),threshold=float(t),n=len(y))
def tune(y,p):
 ts=np.arange(.25,.751,.005);o=np.argsort(p);v=p[o];pre=np.r_[0,np.cumsum(y[o],dtype=np.int64)];ix=np.searchsorted(v,ts);a=(ix-pre[ix]+pre[-1]-pre[ix])/len(y);return ts[np.argmax(a)]
def prep(yr):
 s=np.array([0,100,100,200]);e=np.array([150,180,300,400]);q=np.array([100,120,170]);assert np.array_equal(active(s,e,q,3600),[1,3,2]);e[2]=1000;assert np.array_equal(active(s,e,q,3600),[1,3,2]);print('as-of checks passed',flush=True)
 raw,ids=read(yr);print('raw',yr,len(ids),flush=True)
 if yr>=2024:
  selected=np.load(OLD/f'i{yr}.npy');o=np.argsort(ids);loc=o[np.searchsorted(ids[o],selected)];assert np.all(ids[loc]==selected);prev=np.load(R/f'tail{yr-1}.npy');a=calculate(np.concatenate([prev,raw]),raw[loc,0],raw[loc,4]);assert a.min()>=0;np.save(R/f'w{yr}.npy',a);np.save(R/f't{yr}.npy',raw[loc,0]);print('workload',yr,a.shape,a.mean(axis=0),flush=True)
 end=int((pd.Timestamp(f'{yr+1}-01-01')-START).total_seconds());np.save(R/f'tail{yr}.npy',raw[raw[:,0]>=end-172800]);
def train():
 x24=np.column_stack([np.load(OLD/'x2024.npy'),np.load(R/'w2024.npy')]);x25=np.column_stack([np.load(OLD/'x2025.npy'),np.load(R/'w2025.npy')]);y24=np.load(OLD/'y2024.npy');y25=np.load(OLD/'y2025.npy');h25=np.load(OLD/'h2025.npy');cut=int((pd.Timestamp('2025-10-01')-START).total_seconds()/3600);mask=h25<cut;x=np.concatenate([x24,x25[mask]]);y=np.r_[y24,y25[mask]];v=x25[~mask];vy=y25[~mask];ts=np.load(R/'t2025.npy')[~mask];del x24,x25,y24,y25,h25,mask;gc.collect()
 pack=joblib.load(OLD/'recent.joblib');p0=pack['model'].predict_proba(v[:,:35])[:,1];results={'baseline35':metric(vy,p0,pack['threshold'])};print('BASE',results,flush=True)
 m=LGBMClassifier(n_estimators=65,learning_rate=.15,n_jobs=4,random_state=42,verbosity=-1,num_leaves=63,min_child_samples=100,max_bin=63,force_col_wise=True);m.fit(x[::4],y[::4],categorical_feature=list(range(4,10)),eval_set=[(v,vy)],eval_metric='binary_logloss',callbacks=[early_stopping(15,verbose=False),log_evaluation(20)]);p=m.predict_proba(v)[:,1];t=tune(vy,p);results['workload45']=metric(vy,p,t);results['training_n']=len(y[::4]);print('NEW',results,flush=True);joblib.dump({'model':m,'features':pack['features']+extra,'maps':pack['maps'],'threshold':float(t)},R/'workload.joblib',compress=3);(R/'results.json').write_text(json.dumps(results,indent=2));np.savez_compressed(R/'examples.npz',x=v[::1000],y=vy[::1000],p=p[::1000],p0=p0[::1000],ts=ts[::1000]);print('DONE',flush=True)
if __name__=='__main__':
 if sys.argv[1]=='train':train()
 else:prep(int(sys.argv[1]))
