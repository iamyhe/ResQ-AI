import os, sys, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from fastapi.testclient import TestClient
from backend.main import app
os.environ.pop('RESQ_PROTECTED_DEPLOYMENT',None)
os.environ['WEBSITE_SITE_NAME']='resq-azure-test'
os.environ.pop('RESQ_DEMO_PASSWORD',None)
c=TestClient(app)
assert c.get('/api/health').status_code==200
assert c.get('/').status_code==503
os.environ['RESQ_DEMO_PASSWORD']='test-only-not-a-real-password'
auth=('resq',os.environ['RESQ_DEMO_PASSWORD']);os.environ['RESQ_DEMO_USER']='resq'
assert c.get('/').status_code==401
assert c.get('/research/docs/Network_Validation_Report.pdf').status_code==401
assert c.get('/',auth=auth).status_code==200
assert c.get('/api/extended/summary',auth=auth).status_code==200
assert c.get('/network/ResQ_AI_Network_Final.pkt',auth=auth).status_code==404
os.environ.pop('RESQ_ENABLE_CLOUD_TRAINING',None)
assert c.post('/api/training-studio/train',content=b'bad',auth=auth).status_code==403
os.environ['RESQ_ENABLE_CLOUD_TRAINING']='1';os.environ['RESQ_PUBLIC_ORIGIN']='https://example.test'
assert c.post('/api/training-studio/train',content=b'bad',auth=auth,headers={'Origin':'https://other.test'}).status_code==403
config={'country':'USA / NYC demo','timezone':'America/New_York','delay_seconds':600,'max_seconds':14400,'unit':'seconds','date_format':'us','confirmed':True,'incident_id':'incident_id','timestamp':'incident_datetime','response':'response_seconds','region':'borough','severity':'severity','call_type':'call_type','valid_flag':'valid_incident_rspns_time_indc','valid_value':'Y'}
r=c.post('/api/training-studio/train',content=(ROOT/'demo_data/NYC_2025_Studio_Demo.csv').read_bytes(),auth=auth,headers={'Origin':'https://example.test','x-resq-mapping':json.dumps(config)});assert r.status_code==200,r.text
v=r.json();assert v['raw_rows']==20154 and v['eligible_rows']==18678
print('PASS protected access, no PKT, blocked cross-origin, authenticated training:',v['models'][v['selected']]['test']['accuracy'])
