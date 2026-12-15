import train_traffic as t
import numpy as np,pandas as pd,joblib,json,gc,zipfile
# Fast fixed-format parser; compare against pandas on a deterministic sample of every chunk.
_original=pd.to_datetime

def fast_datetime(v,*args,**kw):
 if not isinstance(v,pd.Series) or kw.get('format')!='%m/%d/%Y %I:%M:%S %p':return _original(v,*args,**kw)
 raw=v.fillna('').to_numpy(dtype='S22').view(np.uint8).reshape(-1,22).astype(np.int32)
 def two(i):return (raw[:,i]-48)*10+raw[:,i+1]-48
 month=two(0);day=two(3);year=two(6)*100+two(8);hour=two(11);minute=two(14);second=two(17)
 digits=raw[:,[0,1,3,4,6,7,8,9,11,12,14,15,17,18]];good=((digits>=48)&(digits<=57)).all(1)&(year>=2000)&(year<=2030)&(month>=1)&(month<=12)&(day>=1)&(day<=31)&(hour>=1)&(hour<=12)&(minute<60)&(second<60)&((raw[:,20]==65)|(raw[:,20]==80))&(raw[:,21]==77)&(raw[:,2]==47)&(raw[:,5]==47)&(raw[:,10]==32)&(raw[:,13]==58)&(raw[:,16]==58)&(raw[:,19]==32)
 idx=np.flatnonzero(good);out=np.full(len(v),np.datetime64('NaT'),dtype='datetime64[ns]');months=(year[idx]-1970)*12+month[idx]-1;days=months.astype('datetime64[M]').astype('datetime64[D]')+ (day[idx]-1).astype('timedelta64[D]');valid_month=(days.astype('datetime64[M]').astype(np.int64)==months);idx=idx[valid_month];days=days[valid_month];out[idx]=days.astype('datetime64[ns]')+((hour[idx]%12+12*(raw[idx,20]==80))*3600+minute[idx]*60+second[idx]).astype('timedelta64[s]')
 invalid=(~good)&v.notna().to_numpy()&(v.fillna('').to_numpy()!='');out[invalid]=_original(v[invalid],*args,**kw).to_numpy()
 result=pd.Series(out,index=v.index);sample=np.arange(0,len(v),max(1,len(v)//1000));assert result.iloc[sample].equals(_original(v.iloc[sample],*args,**kw));return result
pd.to_datetime=fast_datetime

f,w,R,D=t.f,t.w,t.R,t.D
f.DATA=D;f.ROOT=D/'resq_full_ml';w.D=D;w.OLD=f.ROOT;w.R=D/'resq_workload'
base=joblib.load(w.R/'workload.joblib');pack=joblib.load(R/'traffic53.joblib');f.MAPS=pack['maps'];assert pack['features']==base['features']+t.FEATURES
# Rebuild historic context from preceding year, then the 2026 eligible feature matrix.
a,y,i,h=f.read(2025,False);del a,y,i,h;gc.collect()
x,y,ids,h=f.read(2026,False);assert len(np.unique(ids))==len(ids)
rows=[];allids=[]
with zipfile.ZipFile(D/'EMS_2026.zip') as z,z.open(next(n for n in z.namelist() if n.endswith('EMS_2026.csv'))) as stream:
 for d in pd.read_csv(stream,usecols=['INCIDENT_ID','BOROUGH']+w.names,dtype=str,chunksize=200000):
  def sec(v):return ((pd.to_datetime(v,format='%m/%d/%Y %I:%M:%S %p',errors='coerce',cache=False)-w.START).dt.total_seconds().fillna(-1)).to_numpy(np.int64)
  s=sec(d[w.names[0]]);g=d.BOROUGH.str.strip().str.upper().replace({'RICHMOND / STATEN ISLAND':'STATEN ISLAND'}).map(dict(zip(w.B,range(5)))).fillna(-1).to_numpy(np.int64);i=pd.to_numeric(d.INCIDENT_ID,errors='coerce').fillna(-1).to_numpy(np.int64);m=(s>=0)&(g>=0)&(i>=0)
  rows.append(np.column_stack([s[m],*[sec(d[c])[m] for c in w.names[1:]],g[m]]));allids.append(i[m]);print('workload chunk',len(i),flush=True)
raw=np.concatenate(rows);rid=np.concatenate(allids);del rows,allids;order=np.argsort(rid);loc=order[np.searchsorted(rid[order],ids)];assert np.array_equal(rid[loc],ids)
extra=w.calculate(np.concatenate([np.load(w.R/'tail2025.npy'),raw]),raw[loc,0],raw[loc,4]);assert extra.min()>=0
tr=t.traffic_features(h,x[:,4],t.load_traffic());a=np.column_stack([x,extra]);p0=base['model'].predict_proba(a)[:,1];p=pack['model'].predict_proba(np.column_stack([a,tr]))[:,1]
res=json.loads((R/'results.json').read_text());res['test_2026_traffic_lag2_coverage']=float(np.isfinite(tr[:,0]).mean());res['models']['workload45']['test_2026']=f.metric(y,p0,base['threshold']);res['models']['traffic53']['test_2026']=f.metric(y,p,pack['threshold']);res['test_audit']=f.AUDIT; (R/'results.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2),flush=True)
