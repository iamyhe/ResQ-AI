import os,sys,zipfile,json,gc
os.environ['OMP_NUM_THREADS']='4';os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import pandas as pd,numpy as np,joblib
from lightgbm import LGBMClassifier,early_stopping,log_evaluation
R=Path(__file__).resolve().parent;D=R.parent;sys.path[:0]=[str(D/'resq_full_ml'),str(D/'resq_workload')]
import train_full as f
import train as w
B=w.B;START=w.START;N=5*366*24
FEATURES=['traffic_borough_speed_lag2h','traffic_borough_count_lag2h','traffic_borough_speed_lag3h','traffic_borough_speed_lag24h','traffic_borough_weighted_speed_lag2_to4h','traffic_city_weighted_speed_lag2h','traffic_city_count_lag2h','traffic_borough_bins_available_lag2_to4h']
def load_traffic():
 with zipfile.ZipFile(D/'ResQ_Traffic.zip') as z:
  files=[n for n in z.namelist() if n.endswith('.csv')];t=pd.concat([pd.read_csv(z.open(n)) for n in files],ignore_index=True)
 assert len(files)==34 and not t.isna().any().any() and not t.duplicated(['day','hour','borough']).any()
 assert t.hour.between(0,23).all() and t.mean_speed.gt(0).all() and t.mean_speed.le(100).all() and t.reading_count.gt(0).all()
 h=((pd.to_datetime(t.day)-START).dt.total_seconds()/3600).astype(int)+t.hour;b=t.borough.map(dict(zip(B,range(5))));assert b.notna().all() and h.between(0,N-1).all()
 speed=np.full((5,N),np.nan,np.float32);count=np.zeros((5,N),np.float32);speed[b,h]=t.mean_speed;count[b,h]=t.reading_count
 unsafe=np.zeros(N,bool)
 for yr in range(2024,2027):
  for month,ordinal in [(3,2),(11,1)]:
   s=pd.Timestamp(yr,month,1);date=s+pd.Timedelta(days=(6-s.dayofweek)%7+7*(ordinal-1));k=int((date-START).total_seconds()/3600);unsafe[k:k+48]=True
 speed[:,unsafe]=np.nan;count[:,unsafe]=0
 return speed,count,unsafe,{'files':len(files),'bins':len(t),'readings_after_source_filter':int(t.reading_count.sum()),'calendar_bins':int((pd.Timestamp('2026-10-01')-pd.Timestamp('2023-12-31')).days*24*5)}
def traffic_features(h,b,tr):
 speed,count,unsafe,_=tr;h=h.astype(np.int64);b=b.astype(np.int64);assert np.all((b>=0)&(b<5))
 i2=np.maximum(h-2,0);i3=np.maximum(h-3,0);i4=np.maximum(h-4,0);i24=np.maximum(h-24,0)
 speeds=np.column_stack([speed[b,i] for i in (i2,i3,i4)]);counts=np.column_stack([count[b,i] for i in (i2,i3,i4)]);den=counts.sum(1)
 cc=count.sum(0);cs=np.nansum(speed*count,axis=0)/np.where(cc>0,cc,np.nan)
 a=np.column_stack([speed[b,i2],np.where(count[b,i2]>0,count[b,i2],np.nan),speed[b,i3],speed[b,i24],np.nansum(speeds*counts,axis=1)/np.where(den>0,den,np.nan),cs[i2],np.where(cc[i2]>0,cc[i2],np.nan),(counts>0).sum(1)]).astype(np.float32)
 a[unsafe[h]]=np.nan;return a

def main():
 tr=load_traffic();print('TRAFFIC',tr[3],flush=True)
 h=np.array([20000]);b=np.array([0]);before=traffic_features(h,b,tr);tr2=(tr[0].copy(),tr[1].copy(),tr[2],tr[3]);tr2[0][:,h[0]-1:]=99;tr2[1][:,h[0]-1:]=100000;assert np.allclose(before,traffic_features(h,b,tr2),equal_nan=True)
 old=D/'resq_full_ml';work=D/'resq_workload';pack=joblib.load(work/'workload.joblib');cut=int((pd.Timestamp('2025-10-01')-START).total_seconds()/3600)
 parts=[];ys=[];offset=0
 for yr in [2024,2025]:
  x=np.load(old/f'x{yr}.npy');h=np.load(old/f'h{yr}.npy');y=np.load(old/f'y{yr}.npy');q=np.load(work/f'w{yr}.npy');t=traffic_features(h,x[:,4],tr);print('YEAR',yr,len(y),'traffic coverage',float(np.isfinite(t[:,0]).mean()),flush=True)
  mask=np.ones(len(y),bool) if yr==2024 else h<cut;idx=np.flatnonzero(mask);sel=idx[(np.arange(len(idx))+offset)%4==0];offset+=len(idx);parts.append(np.column_stack([x[sel],q[sel],t[sel]]));ys.append(y[sel]);
  if yr==2025:v=np.column_stack([x[~mask],q[~mask],t[~mask]]);vy=y[~mask]
  del x,h,y,q,t;gc.collect()
 x=np.concatenate(parts);y=np.concatenate(ys);del parts,ys;gc.collect();print('FIT',x.shape,v.shape,flush=True)
 result={'traffic_audit':tr[3],'method':'Same chronological training sample (every fourth eligible row) and settings as frozen workload45, train 2024–Sep 2025, validation Oct–Dec 2025. Lag2 hour aggregate ends >=1 nominal hour before incident. Both source timestamps floating, assumed same NYC local wall clock; DST transition day and next excluded from traffic context; reporting latency not verified. 2026 retrospective, previously evaluated. Workload and geography assumptions inherited. No live dispatch use.','training_n':len(y),'validation_traffic_lag2_coverage':float(np.isfinite(v[:,45]).mean()),'models':{}}
 p=pack['model'].predict_proba(v[:,:45])[:,1];result['models']['workload45']={'validation':w.metric(vy,p,pack['threshold'])};print('BASE',result['models']['workload45'],flush=True)
 m=LGBMClassifier(n_estimators=65,learning_rate=.15,n_jobs=4,random_state=42,verbosity=-1,num_leaves=63,min_child_samples=100,max_bin=63,force_col_wise=True)
 m.fit(x,y,categorical_feature=list(range(4,10)),eval_set=[(v,vy)],eval_metric='binary_logloss',callbacks=[early_stopping(15,verbose=False),log_evaluation(20)])
 p=m.predict_proba(v)[:,1];t=w.tune(vy,p);met=w.metric(vy,p,t);result['models']['traffic53']={'validation':met,'best_iteration':m.best_iteration_};print('NEW',met,flush=True)
 joblib.dump({'model':m,'features':pack['features']+FEATURES,'maps':pack['maps'],'threshold':float(t)},R/'traffic53.joblib',compress=3)
 result['selected_by_validation_accuracy']=max(result['models'],key=lambda k:result['models'][k]['validation']['accuracy']);(R/'results.json').write_text(json.dumps(result,indent=2));print('FROZEN',result['selected_by_validation_accuracy'],flush=True)
if __name__=='__main__':main()
