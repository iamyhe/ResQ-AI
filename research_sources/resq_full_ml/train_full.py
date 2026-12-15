import os
os.environ['OMP_NUM_THREADS']='4';os.environ['OPENBLAS_NUM_THREADS']='1'
import pandas as pd,numpy as np,zipfile,json,sys,time,joblib,gc
from pathlib import Path
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,average_precision_score,confusion_matrix
ROOT=Path(__file__).resolve().parent; DATA=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT.parent
CATS=['BOROUGH','INITIAL_CALL_TYPE','INCIDENT_DISPATCH_AREA','ZIPCODE','POLICEPRECINCT','COMMUNITYDISTRICT']; COLS=['INCIDENT_ID','INCIDENT_DATETIME','INITIAL_SEVERITY_LEVEL_CODE','VALID_INCIDENT_RSPNS_TIME_INDC','INCIDENT_RESPONSE_SECONDS_QY']+CATS
BOR=['BRONX','BROOKLYN','MANHATTAN','QUEENS','STATEN ISLAND']; MAPS={'BOROUGH':{x:i for i,x in enumerate(BOR)}}
NAMES=['hour','dow','month','severity']+CATS+['minute','weekend','day_of_year','borough_prev_hour','borough_prev_6h','borough_prev_24h','borough_prev_168h','city_prev_hour','city_prev_24h']; CAT_IDX=list(range(4,10)); AUDIT={}; EXPECTED={2022:1583531,2023:1617839,2024:1630447,2025:1612273,2026:1204552}
START=pd.Timestamp('2022-01-01'); history=np.zeros((5,5*366*24),dtype=np.int32)
CUT=pd.Timestamp('2025-10-01'); GROUPS={4:8,5:512,6:256,7:2048}; DAYS=1900
counts={i:np.zeros((n,DAYS),np.int32) for i,n in GROUPS.items()}; positives={i:np.zeros_like(a) for i,a in counts.items()}
SPECS=[(i,k) for i in GROUPS for k in [7,28]]
NAMES += [f'{NAMES[i]}_delay_rate_lag2d_{k}d' for i,k in SPECS]+[f'{NAMES[i]}_labeled_count_lag2d_{k}d' for i,k in SPECS]
def encode(s,c,fit):
 s=s.fillna('').str.strip().str.upper(); m=MAPS.setdefault(c,{})
 if c!='BOROUGH':
  for x in s[fit].unique():
   if x and x not in m:m[x]=len(m)
 return s.map(m).fillna(-1).to_numpy(np.int32)
def read(year,fit=False):
 z=zipfile.ZipFile(DATA/('EMS_2026.zip' if year==2026 else 'ResQ_AI_Extended_Dataset.zip')); n=next(n for n in z.namelist() if n.endswith(f'EMS_{2026 if year==2023 else year}.csv')); arr=[];ys=[];ids=[];hours=[];bs=[];raw=0;validgeo=0;bad=0;allids=[]
 with z,z.open(n) as f:
  for d in pd.read_csv(f,usecols=COLS,dtype=str,chunksize=200000):
   raw+=len(d); dt=pd.to_datetime(d.INCIDENT_DATETIME,format='%m/%d/%Y %I:%M:%S %p',errors='coerce',cache=False); b=d.BOROUGH.str.strip().str.upper().replace({'RICHMOND / STATEN ISLAND':'STATEN ISLAND'}); bc=encode(b,'BOROUGH',np.zeros(len(b),bool)); iid=pd.to_numeric(d.INCIDENT_ID,errors='coerce'); good=dt.dt.year.eq(year)&iid.notna()&(bc>=0); bad+=int((~dt.dt.year.eq(year)).sum()); allids.append(iid.dropna().to_numpy(np.int64));validgeo+=int(good.sum());h=((dt-START).dt.total_seconds()/3600).fillna(-1).to_numpy(np.int32);np.add.at(history,(bc[good],h[good]),1)
   rt=pd.to_numeric(d.INCIDENT_RESPONSE_SECONDS_QY.str.replace(',','',regex=False),errors='coerce');sel=good&d.VALID_INCIDENT_RSPNS_TIME_INDC.str.strip().eq('Y')&rt.gt(0)&rt.le(14400);d=d.loc[sel];t=dt[sel];sev=pd.to_numeric(d.INITIAL_SEVERITY_LEVEL_CODE,errors='coerce');sev=sev.where(sev.between(1,8));cols=[t.dt.hour,t.dt.dayofweek,t.dt.month,sev,bc[sel]]+[encode(d[c],c,t.lt(CUT).to_numpy() if fit else np.zeros(len(d),bool)) for c in CATS[1:]]+[t.dt.minute,t.dt.dayofweek>=5,t.dt.dayofyear];a=np.column_stack(cols).astype(np.float32); yy=(rt[sel]>600).to_numpy(np.uint8); day=h[sel]//24
   for g in GROUPS:
    c=a[:,g].astype(np.int32);ok=c>=0;assert c.max()<GROUPS[g],(g,c.max());np.add.at(counts[g],(c[ok],day[ok]),1);np.add.at(positives[g],(c[ok],day[ok]),yy[ok]);
   arr.append(a);ys.append(yy);ids.append(iid[sel].to_numpy(np.int64));hours.append(h[sel]);bs.append(bc[sel])
 assert raw==EXPECTED[year] and bad==0,(year,raw,bad);ai=np.concatenate(allids);assert len(np.unique(ai))==len(ai)==raw,(year,'duplicate/missing IDs');x=np.concatenate(arr);y=np.concatenate(ys);i=np.concatenate(ids);h=np.concatenate(hours);b=np.concatenate(bs);prefix=np.pad(np.cumsum(history,axis=1,dtype=np.int64),((0,0),(1,0)));city=prefix.sum(axis=0);contexts=[prefix[b,h]-prefix[b,np.maximum(h-k,0)] for k in [1,6,24,168]]+[city[h]-city[np.maximum(h-k,0)] for k in [1,24]];x=np.column_stack([x,*contexts]).astype(np.float32);day=h//24;end=np.maximum(day-1,0); extra=[]
 for g,k in SPECS:
  c=x[:,g].astype(np.int32);ok=c>=0;c=np.maximum(c,0);begin=np.maximum(end-k,0);a=np.pad(np.cumsum(positives[g],axis=1,dtype=np.int32),((0,0),(1,0)));b=np.pad(np.cumsum(counts[g],axis=1,dtype=np.int32),((0,0),(1,0)));den=b[c,end]-b[c,begin];num=a[c,end]-a[c,begin];extra.append(np.where(ok&(den>0),num/np.maximum(den,1),np.nan).astype(np.float32))
 for g,k in SPECS:
  c=x[:,g].astype(np.int32);ok=c>=0;c=np.maximum(c,0);begin=np.maximum(end-k,0);b=np.pad(np.cumsum(counts[g],axis=1,dtype=np.int32),((0,0),(1,0)));extra.append(np.where(ok,b[c,end]-b[c,begin],np.nan).astype(np.float32))
 x=np.column_stack([x,*extra]);AUDIT[str(year)]={'source':n,'raw':raw,'valid_geo':validgeo,'valid_label':len(y),'positive_rate':float(y.mean()),'id_min':int(ai.min()),'id_max':int(ai.max())};print('AUDIT',year,AUDIT[str(year)],flush=True);return x,y,i,h

def metric(y,p,t):
 h=p>=t;return dict(accuracy=float(accuracy_score(y,h)),precision=float(precision_score(y,h,zero_division=0)),recall=float(recall_score(y,h,zero_division=0)),f1=float(f1_score(y,h,zero_division=0)),roc_auc=float(roc_auc_score(y,p)),pr_auc=float(average_precision_score(y,p)),confusion_matrix=confusion_matrix(y,h,labels=[0,1]).tolist(),threshold=float(t),n=len(y))
def tune(y,p):
 ts=np.arange(.25,.751,.005);order=np.argsort(p);pp=p[order];yy=y[order];pos=np.r_[0,np.cumsum(yy,dtype=np.int64)];ix=np.searchsorted(pp,ts);acc=(ix-pos[ix]+pos[-1]-pos[ix])/len(y);j=max(range(len(ts)),key=lambda j:(acc[j],-abs(ts[j]-.5)));return float(ts[j])
def main():
 for yr in [2022,2023,2024,2025]:
  x,y,i,h=read(yr,True);np.save(ROOT/f'x{yr}.npy',x);np.save(ROOT/f'y{yr}.npy',y);np.save(ROOT/f'i{yr}.npy',i);np.save(ROOT/f'h{yr}.npy',h);del x,y,i,h;gc.collect()
 past=np.concatenate([np.load(ROOT/f'i{yr}.npy') for yr in [2022,2023,2024,2025]]);assert len(np.unique(past))==len(past);del past
 x25=np.load(ROOT/'x2025.npy');y25=np.load(ROOT/'y2025.npy');h25=np.load(ROOT/'h2025.npy');cut=int((CUT-START).total_seconds()/3600);mask=h25<cut;v=x25[~mask];vy=y25[~mask]
 n=sum(AUDIT[str(yr)]['valid_label'] for yr in [2022,2023,2024])+int(mask.sum());x=np.empty((n,len(NAMES)),np.float32);y=np.empty(n,np.uint8);start=0
 for yr in [2022,2023,2024]:
  a=np.load(ROOT/f'x{yr}.npy',mmap_mode='r');b=np.load(ROOT/f'y{yr}.npy');x[start:start+len(b)]=a;y[start:start+len(b)]=b;start+=len(b)
 x[start:]=x25[mask];y[start:]=y25[mask];del x25,y25,h25,mask;gc.collect();print('TRAIN FULL',len(y),'VAL Q4',len(vy),'FEATURES',len(NAMES),flush=True)
 results={};best=None
 for name,begin,leaves,trees in [('full',0,63,100),('recent',AUDIT['2022']['valid_label']+AUDIT['2023']['valid_label'],63,120)]:
  s=time.time();m=LGBMClassifier(n_estimators=trees,learning_rate=.15,n_jobs=4,random_state=42,verbosity=-1,num_leaves=leaves,min_child_samples=100,max_bin=63,force_col_wise=True);m.fit(x[begin:],y[begin:],categorical_feature=CAT_IDX,eval_set=[(v,vy)],eval_metric='binary_logloss',callbacks=[early_stopping(15,verbose=False),log_evaluation(20)]);p=m.predict_proba(v)[:,1];t=tune(vy,p);met=metric(vy,p,t);results[name]={'validation':met,'training_n':len(y)-begin,'best_iteration':m.best_iteration_};joblib.dump({'model':m,'features':NAMES,'maps':MAPS,'threshold':t},ROOT/(name+'.joblib'),compress=3);print('VAL',name,met,'seconds',time.time()-s,flush=True);(ROOT/'progress.json').write_text(json.dumps(results,indent=2));
  if best is None or met['accuracy']>best[0]:best=(met['accuracy'],name)
 selection={'selected':best[1],'results':results,'audit':AUDIT,'features':NAMES,'method':'All eligible training rows through Sep 2025; validation Oct-Dec 2025; 2026 retrospective because already evaluated in earlier experiment. Model and threshold frozen before loading 2026. Historical rates exclude current and previous calendar days; operational availability not verified.'};(ROOT/'selection.json').write_text(json.dumps(selection,indent=2));print('FROZEN',best[1],flush=True);del x,y,v,vy,m;gc.collect()
 te,ty,ti,th=read(2026,False);past=np.concatenate([np.load(ROOT/f'i{yr}.npy') for yr in [2022,2023,2024,2025]]);assert np.intersect1d(past,ti).size==0
 pack=joblib.load(ROOT/(best[1]+'.joblib'));p=pack['model'].predict_proba(te)[:,1];results[best[1]]['test']=metric(ty,p,pack['threshold']);print('TEST',results[best[1]]['test'],flush=True);(ROOT/'results.json').write_text(json.dumps(selection,indent=2));print('DONE',flush=True)
if __name__=='__main__':main()
