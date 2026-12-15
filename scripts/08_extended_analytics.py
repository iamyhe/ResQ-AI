"""Extended EMS shift audit, forecasting and OR backtest. Run with folder containing the corrected EMS archives. Original files stay unchanged."""
import os
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
import sys,zipfile,json,importlib.util
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error
from scipy.stats import poisson
import torch
from torch import nn
import joblib
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'extended_analytics';OUT.mkdir(exist_ok=True)
AREAS=['BRONX','BROOKLYN','MANHATTAN','QUEENS','STATEN ISLAND'];SHIFTS=['Night','Morning','Evening'];EXPECTED={2022:1583531,2023:1617839,2024:1630447,2025:1612273,2026:1204552}
COLS=['INCIDENT_ID','INCIDENT_DATETIME','BOROUGH','VALID_INCIDENT_RSPNS_TIME_INDC','INCIDENT_RESPONSE_SECONDS_QY']
def audit(data):
 rows=[];audits=[];allids=[]
 for year,n in EXPECTED.items():
  z=zipfile.ZipFile(data/('EMS_2026.zip' if year==2026 else 'ResQ_AI_Extended_Dataset.zip'));name=next(x for x in z.namelist() if x.endswith(f'EMS_{2026 if year==2023 else year}.csv'));raw=0;ids=[];groups=[]
  with z,z.open(name) as f:
   for d in pd.read_csv(f,usecols=COLS,dtype=str,chunksize=250000):
    raw+=len(d);t=pd.to_datetime(d.INCIDENT_DATETIME,format='%m/%d/%Y %I:%M:%S %p',errors='coerce');assert t.dt.year.eq(year).all();i=pd.to_numeric(d.INCIDENT_ID,errors='raise').to_numpy(np.int64);ids.append(i);b=d.BOROUGH.str.strip().str.upper().replace({'RICHMOND / STATEN ISLAND':'STATEN ISLAND'});ok=b.isin(AREAS);r=pd.to_numeric(d.INCIDENT_RESPONSE_SECONDS_QY.str.replace(',','',regex=False),errors='coerce');v=ok&d.VALID_INCIDENT_RSPNS_TIME_INDC.str.strip().eq('Y')&r.gt(0)&r.le(14400);a=pd.DataFrame({'date':t.dt.normalize(),'borough':b,'shift_no':t.dt.hour//8,'valid':v.astype(int),'delayed':(v&r.gt(600)).astype(int),'response_sum':r.where(v,0)});groups.append(a[ok].groupby(['date','borough','shift_no']).agg(calls=('valid','size'),valid=('valid','sum'),delayed=('delayed','sum'),response_sum=('response_sum','sum')))
  ids=np.concatenate(ids);assert raw==n and len(np.unique(ids))==raw;allids.append(ids);g=pd.concat(groups).groupby(level=[0,1,2]).sum();rows.append(g);audits.append({'year':year,'raw':raw,'demand_eligible':int(g.calls.sum()),'response_eligible':int(g.valid.sum()),'delayed':int(g.delayed.sum())});print('audit',audits[-1],flush=True)
 ids=np.concatenate(allids);assert len(np.unique(ids))==len(ids)
 grid=pd.MultiIndex.from_product([pd.date_range('2022-01-01','2026-09-30'),AREAS,range(3)],names=['date','borough','shift_no']);d=pd.concat(rows).reindex(grid,fill_value=0).reset_index();d['shift']=d.shift_no.map(dict(enumerate(SHIFTS)));d['split']=np.select([d.date<'2025',d.date<'2026'],['train','valid'],default='test');d.to_csv(OUT/'shift_series.csv',index=False);(OUT/'audit.json').write_text(json.dumps({'years':audits,'total_raw':sum(EXPECTED.values()),'source':'Corrected EMS archives; misnamed 2023 file verified by actual dates','eligible_response_rule':'Y flag, >0 and <=14400 seconds; delay >600 seconds'},indent=2));return d
class Net(nn.Module):
 def __init__(self,kind,n):
  super().__init__();self.kind=kind
  if kind=='MLP':self.head=nn.Sequential(nn.Linear(n,48),nn.ReLU(),nn.Linear(48,24),nn.ReLU(),nn.Linear(24,1))
  else:self.rnn=(nn.LSTM if kind=='LSTM' else nn.GRU)(n,32,batch_first=True);self.head=nn.Sequential(nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
 def forward(self,x):return self.head(x if self.kind=='MLP' else self.rnn(x)[0][:,-1]).squeeze(-1)
def forecast(d):
 torch.set_num_threads(2);torch.manual_seed(42);rng=np.random.default_rng(42)
 d=d.sort_values(['borough','date','shift_no']).reset_index(drop=True);tr=d[d.split=='train'];stats=tr.groupby('borough').calls.agg(['mean','std']);mu=d.borough.map(stats['mean']).to_numpy();sd=d.borough.map(stats['std']).clip(lower=1).to_numpy();z=(d.calls.to_numpy()-mu)/sd;cal=np.column_stack([np.eye(3)[d.shift_no],np.eye(7)[d.date.dt.dayofweek],np.sin(2*np.pi*d.date.dt.month/12),np.cos(2*np.pi*d.date.dt.month/12),np.eye(5)[d.borough.map({b:i for i,b in enumerate(AREAS)})]]).astype('float32');ix=np.concatenate([g.index.to_numpy()[21:] for _,g in d.groupby('borough')]);hist=z[ix[:,None]-np.arange(21,0,-1)[None,:]];X=np.column_stack([hist[:,[-1,-2,-3,-6,-21]],hist[:,-3:].mean(1),hist.mean(1),hist.std(1),cal[ix]]).astype('float32');S=np.concatenate([hist[:,:,None],cal[ix[:,None]-np.arange(20,-1,-1)[None,:]]],axis=2).astype('float32');y=z[ix].astype('float32');m=d.loc[ix,['date','borough','shift','shift_no','split','calls']].reset_index(drop=True).rename(columns={'calls':'actual'});train=m.split.eq('train').to_numpy();valid=m.split.eq('valid').to_numpy();unscale=lambda p:np.maximum(0,p*sd[ix]+mu[ix]);base=tr.assign(dow=tr.date.dt.dayofweek).groupby(['borough','dow','shift']).calls.mean();m['Baseline']=[base.loc[(b,t.dayofweek,s)] for b,t,s in zip(m.borough,m.date,m['shift'])];m['Seasonal naive']=d.calls.to_numpy()[ix-21]
 bestk=None
 for k in [7,15,31]:
  mod=KNeighborsRegressor(n_neighbors=k,n_jobs=2).fit(X[train],y[train]);p=unscale(mod.predict(X));a=mean_absolute_error(m.actual[valid],p[valid]);
  if bestk is None or a<bestk[0]:bestk=(a,k,mod,p)
 m['KNN']=bestk[3];joblib.dump(bestk[2],OUT/'forecast_knn.joblib');histories={}
 for kind in ['MLP','LSTM','GRU']:
  V=torch.tensor(X if kind=='MLP' else S);Y=torch.tensor(y);net=Net(kind,V.shape[-1]);opt=torch.optim.Adam(net.parameters(),lr=.003);loss=nn.MSELoss();ti=np.flatnonzero(train);best=float('inf');history=[];patience=0
  for epoch in range(15):
   net.train();rng.shuffle(ti)
   for batch in np.array_split(ti,max(1,len(ti)//512)):
    opt.zero_grad();l=loss(net(V[batch]),Y[batch]);l.backward();opt.step()
   net.eval()
   with torch.no_grad():val=mean_absolute_error(m.actual[valid],np.maximum(0,net(V[valid]).numpy()*sd[ix][valid]+mu[ix][valid]))
   history.append(float(val))
   if val<best:best=val;weights={k:v.detach().clone() for k,v in net.state_dict().items()};patience=0
   else:patience+=1
   if patience>=4:break
  net.load_state_dict(weights);net.eval()
  with torch.no_grad():m[kind]=unscale(net(V).numpy())
  torch.save({'kind':kind,'input_size':V.shape[-1],'state_dict':weights},OUT/f'forecast_{kind.lower()}.pt');histories[kind]=history;print('forecast',kind,best,flush=True)
 names=['Baseline','Seasonal naive','KNN','MLP','LSTM','GRU'];metrics=[]
 for sp in ['train','valid','test']:
  for name in names:
   a=m[m.split==sp];err=a.actual-a[name];metrics.append({'split':sp,'model':name,'MAE':float(abs(err).mean()),'RMSE':float(np.sqrt((err**2).mean())),'WAPE':float(abs(err).sum()/a.actual.sum()*100),'n':len(a)})
 chosen=min((x for x in metrics if x['split']=='valid'),key=lambda x:x['MAE'])['model'];m.to_csv(OUT/'forecast_predictions.csv',index=False);stats.to_csv(OUT/'scaler.csv');(OUT/'forecast_results.json').write_text(json.dumps({'selected':chosen,'selection':'Lowest 2025 validation MAE; rolling one-shift ahead with observed previous completed shifts','metrics':metrics,'best_k':bestk[1],'history':histories,'limitations':['Retrospective; 2026 previously inspected for ML','Assumes preceding shift counts available at shift boundary','Forecasts not dispatch times']},indent=2));print('selected',chosen,flush=True);return m,chosen

def risk_or(d,m,chosen):
 spec=importlib.util.spec_from_file_location('or_original',ROOT/'scripts/03_optimize.py');o=importlib.util.module_from_spec(spec);spec.loader.exec_module(o)
 tr=d[d.split=='train'];g=tr.groupby(['borough','shift']);p=g.agg(mean=('calls','mean'),variance=('calls','var'),valid=('valid','sum'),delayed=('delayed','sum')).reset_index();p['weight']=1+p.delayed/p.valid;p['capacity']=np.ceil(p['mean']*1.15).astype(int);p['empirical_overload']=[float((g.get_group((r.borough,r['shift'])).calls>r.capacity).mean()) for _,r in p.iterrows()];p['poisson_overload']=poisson.sf(p.capacity,p['mean']);p['dispersion']=p.variance/p['mean'];p['empirical_delay']=p.delayed/p.valid;p.to_csv(OUT/'risk_groups.csv',index=False)
 fits={}
 for b,a in m[m.split=='valid'].groupby('borough'):
  pred=a[chosen].to_numpy();extra=np.sum((a.actual.to_numpy()-pred)**2-pred);fits[b]=float(np.sum(pred**2)/extra) if extra>0 else None
 (OUT/'risk_fit.json').write_text(json.dumps(fits,indent=2));p=p.set_index(['borough','shift']);summ=[];methods=['Equal','Proportional','Greedy','Standard MILP','MILP','Balanced MILP']
 for (day,s),a in m[m.split=='test'].groupby(['date','shift']):
  a=a.set_index('borough').reindex(AREAS);dem=a[chosen].to_numpy();actual=a.actual.to_numpy();w=np.array([p.loc[(b,s),'weight'] for b in AREAS]);sh=[s]*5
  for method in methods:
   x=o.solve_balanced(dem,w,sh,A=120,c=10)[0] if method=='Balanced MILP' else o.solve(dem,w,sh,method,A=120,c=10);ev=o.evaluate(x,actual,w,c=10);summ.append(dict(date=str(day.date()),shift=s,method=method,**ev,minimum_coverage=float(100*np.min(np.divide(np.minimum(actual,10*x),actual,out=np.ones(5),where=actual>0)))))
 res=pd.DataFrame(summ);res.to_csv(OUT/'or_shift_backtest.csv',index=False);s=res.groupby('method').agg(shifts=('date','size'),demand=('demand','sum'),shortage=('shortage','sum'),weighted_shortage=('weighted_shortage','sum'),mean_units=('used','mean'),mean_minimum_coverage=('minimum_coverage','mean')).reset_index();s['coverage']=100*(1-s.shortage/s.demand);s.to_csv(OUT/'or_summary.csv',index=False);print('OR',s.to_string(index=False),flush=True)
if __name__=='__main__':
 d=audit(Path(sys.argv[1]));m,c=forecast(d);risk_or(d,m,c)
