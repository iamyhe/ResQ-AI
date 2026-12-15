from pathlib import Path
import json,zipfile,joblib,numpy as np,hashlib
from datetime import datetime,timedelta
R=Path(__file__).parent; D=R.parent
pack=joblib.load(R/'workload.joblib'); a=np.load(R/'examples.npz'); data=[]; maps=pack['maps']; inv={k:{int(v):str(n) for n,v in m.items()} for k,m in maps.items()}
for i in np.linspace(0,len(a['y'])-1,24,dtype=int):
 x=a['x'][i];data.append({'id':len(data)+1,'time':(datetime(2022,1,1)+timedelta(seconds=int(a['ts'][i]))).isoformat(),'borough':inv['BOROUGH'].get(int(x[4]),'Unknown'),'call_type':inv['INITIAL_CALL_TYPE'].get(int(x[5]),'Unknown'),'severity':None if not np.isfinite(x[3]) else int(x[3]),'features':[float(v) if np.isfinite(v) else None for v in x],'actual':int(a['y'][i])})
(R/'replay.json').write_text(json.dumps(data,indent=2,allow_nan=False))
