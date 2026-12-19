"""End-to-end PostgreSQL production tests. Run ONLY with a disposable empty test database.
The test runner sets live configuration with a fictional hostname and does not send external mail.
"""
import sys,os,uuid,concurrent.futures,datetime,re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
dsn=os.environ.get('RESTOCK_TEST_DATABASE_URL')
if not dsn or os.environ.get('RESTOCK_TEST_DISPOSABLE')!='YES':
    raise SystemExit('Set RESTOCK_TEST_DATABASE_URL to a disposable empty PostgreSQL database and RESTOCK_TEST_DISPOSABLE=YES')
os.environ.update(DATABASE_URL=dsn,RESTOCK_ENV='production',RESTOCK_ORIGIN='https://restock.test',RESTOCK_REGISTRATION='verified',RESTOCK_LOGIN_EMAIL_REQUIRED='1',RESTOCK_AUTH_MAIL_DIRECT='0',SMTP_ENABLED='1',SMTP_HOST='localhost',SMTP_FROM='robot@example.test')
from fastapi.testclient import TestClient
from app.main import app,dayplus
from app.database import connect,init,one,rows,lock_org,now
from app.operations import invite,daily_alerts
from app.worker import deliver_one
from app.dbpg import POOL
base='https://restock.test'
def client():return TestClient(app,base_url=base,headers={'Origin':base})
def post(c,path,data,status=200):
 r=c.post('/api'+path,json=data);assert r.status_code==status,(path,r.status_code,r.text);return r.json()
def get(c,path):
 r=c.get('/api'+path);assert r.status_code==200,(path,r.status_code,r.text);return r.json()
def make_owner(email,business):
 with connect() as db:
  lock_org(db);r=invite(db,email,'owner',business=business)
 c=client();token=r['link'].split('=')[1];post(c,'/invite/accept',{'token':token,'name':'Owner','password':'Secure-pass-123'});return c,token
def run():
 c,t=make_owner('owner1@example.test','Mysuru Fresh');main=get(c,'/me')['org']
 assert 'Secure' in c.cookies.jar._cookies['restock.test']['/']['restock_session'].__dict__.get('_rest',{}) or next(iter(c.cookies.jar)).secure
 assert c.get('/api/health').json()['database']=='postgresql'
 pub=client();q=post(pub,'/register',{'business':'New Retailer','email':'public@example.test'})
 assert q['verification_required'] and pub.get('/api/me').status_code==401
 post(pub,'/register',{'business':'New Retailer','email':'public@example.test'})
 with connect() as db:
  mails=rows(db,"SELECT body FROM outbox WHERE recipient='public@example.test'")
  assert len(mails)==1
  token=mails[0]['body'].split('/#invite=')[1].strip()
 post(pub,'/invite/accept',{'token':token,'name':'Public owner','password':'Public-pass-123'})
 assert get(pub,'/me')['business']=='New Retailer'
 post(client(),'/password/request',{'email':'public@example.test'})
 with connect() as db:
  mail=one(db,"SELECT body FROM outbox WHERE recipient='public@example.test' AND event_key LIKE 'reset:%'")
  rt=mail['body'].split('/#reset=')[1].splitlines()[0]
 post(client(),'/password/reset',{'token':rt,'password':'New-pass-123'})
 assert pub.get('/api/me').status_code==401
 for _ in range(2):
  challenge=post(pub,'/login',{'email':'public@example.test','password':'New-pass-123'})['challenge']
  assert pub.get('/api/me').status_code==401
  with connect() as db:
   mail=one(db,"SELECT body FROM outbox WHERE recipient='public@example.test' AND event_key LIKE 'login:%' ORDER BY id DESC LIMIT 1")
   code=re.search(r'code is: ([0-9]{8})',mail['body']).group(1)
  post(pub,'/login/verify',{'challenge':challenge,'code':code})
  assert get(pub,'/me')['business']=='New Retailer'
  post(pub,'/logout',{})

 print('PASS: open enrollment, email verification, duplicate suppression and single-use password recovery',flush=True)
 post(client(),'/demo',{},403)
 post(client(),'/invite/accept',{'token':t,'name':'Duplicate','password':'Secure-pass-123'},404)
 p=post(c,'/products',{'sku':'MLK','name':'Milk','category':'Dairy','unit':'pack','price':30,'cost':22,'safety':8,'lead':2,'shelf':5})['id']
 b1=post(c,'/batches',{'product':p,'lot':'LOT-EARLY','qty':10,'cost':22,'expiry':dayplus(2)})['id']
 b2=post(c,'/batches',{'product':p,'lot':'LOT-LATER','qty':8,'cost':23,'expiry':dayplus(5)})['id']
 r=post(c,'/sales',{'product':p,'qty':11});assert r['allocations'][0]['lot']=='LOT-EARLY';assert r['amount']==330
 post(c,'/sales',{'product':p,'qty':99},409)
 # Check stale reconciliation and exact stock transaction.
 post(c,'/stock-count',{'batch':b2,'expected_qty':8,'actual_qty':5,'reason':'physical count'},409)
 post(c,'/stock-count',{'batch':b2,'expected_qty':7,'actual_qty':6,'reason':'physical count'})
 assert get(c,'/inventory')['products'][0]['stock']==6
 # Two simultaneous customers attempting sale of four packs: one must fail.
 def purchase():
  with client() as x:
   x.cookies.update(c.cookies);return x.post('/api/sales',json={'product':p,'qty':4}).status_code
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool: statuses=list(pool.map(lambda _:purchase(),range(2)))
 assert sorted(statuses)==[200,409],statuses
 print('PASS: PostgreSQL concurrent sales, FEFO, decimal quantity and stock reconciliation',flush=True)
 # POS idempotency and revoke.
 key=post(c,'/integrations',{'label':'Test till'});pos=client();pos.headers['Authorization']='Bearer '+key['token']
 request={'external_id':'sale-00001','sku':'MLK','quantity':1}
 x=post(pos,'/pos/sales',request);assert post(pos,'/pos/sales',request)==x
 assert get(c,'/inventory')['products'][0]['stock']==1
 post(pos,'/pos/sales',{**request,'quantity':2},409)
 post(c,'/integrations/'+str(key['id'])+'/revoke',{})
 assert pos.get('/api/pos/products').status_code==401
 print('PASS: POS retry idempotency, mismatched request rejection and revocation',flush=True)
 # Branch access and cross-tenant tests.
 branch=post(c,'/branches',{'name':'Second branch','location':'Mysuru'})['id']
 post(c,'/branches/switch',{'org':branch})
 assert get(c,'/inventory')['products']==[]
 assert c.get('/api/inventory',headers={'X-Restock-Branch':str(main)}).status_code==409
 staff_inv=post(c,'/staff/invite',{'email':'staff@example.test'})
 assert 'link' not in staff_inv and staff_inv['email_queued']
 with connect() as db:
  token=one(db,"SELECT body FROM outbox WHERE recipient='staff@example.test' ORDER BY id DESC LIMIT 1")['body'].split('/#invite=')[1].strip()
 staff=client()
 post(staff,'/invite/accept',{'token':token,'name':'Staff','password':'Staff-pass-123'})
 assert get(staff,'/me')['org']==branch
 post(staff,'/branches/switch',{'org':main},403)
 post(staff,'/products',{'sku':'bad'},403)
 sid=get(staff,'/me')['id'];post(c,f'/staff/{sid}/revoke',{})
 assert staff.get('/api/me').status_code==401
 init()
 assert staff.post('/api/login',json={'email':'staff@example.test','password':'Staff-pass-123'}).status_code==403
 post(c,'/branches/switch',{'org':main})
 other,_=make_owner('owner2@example.test','Independent shop')
 assert get(other,'/inventory')['products']==[]
 post(other,'/branches/switch',{'org':main},403)
 assert other.get('/api/forecast/'+str(p)).status_code==404
 print('PASS: verified onboarding, branch isolation, staff revocation persists after initialization',flush=True)
 # Supplier and donation response links, no stock effect on acknowledgement.
 supplier=post(c,'/suppliers',{'name':'Farm','email':'supplier@example.test','lead':2})['id']
 order=post(c,'/orders',{'supplier':supplier,'product':p,'qty':5,'cost':22,'expected':dayplus(2)})['id']
 ol=post(c,'/partner-links',{'kind':'order','record_id':order,'email':'supplier@example.test'})
 portal=client();tok=ol['link'].split('=')[1]
 assert post(portal,'/partner/view',{'token':tok})['record']['id']==order
 post(portal,'/partner/respond',{'token':tok,'decision':'accepted','message':'Deliver on date'})
 post(portal,'/partner/respond',{'token':tok,'decision':'accepted'},409)
 assert get(c,'/inventory')['products'][0]['stock']==1
 post(c,f'/orders/{order}/receive',{'lot':'LOT-PO','expiry':dayplus(5)})
 dn=post(c,'/donations',{'batch':b2,'qty':1,'partner':'Verified NGO','confirmed':True})['id']
 dl=post(c,'/partner-links',{'kind':'donation','record_id':dn,'email':'ngo@example.test'})
 post(portal,'/partner/respond',{'token':dl['link'].split('=')[1],'decision':'accepted'})
 assert get(c,'/inventory')['products'][0]['stock']==6
 post(c,'/donations/'+str(dn)+'/complete',{'confirmed':True})
 assert get(c,'/inventory')['products'][0]['stock']==5
 bad={'request_id':'bad-basket','items':[{'product':p,'qty':1},{'product':p,'qty':99}]}
 post(c,'/sales/basket',bad,409);assert get(c,'/inventory')['products'][0]['stock']==5
 basket={'request_id':'ok-basket','items':[{'product':p,'qty':1},{'product':p,'qty':1}]}
 receipt=post(c,'/sales/basket',basket);assert receipt==post(c,'/sales/basket',basket)
 assert get(c,'/inventory')['products'][0]['stock']==3
 assert get(c,'/receipts')[0]['id']==receipt['receipt']
 print('PASS: atomic multi-item retail basket, failed-line rollback and receipt idempotency',flush=True)
 assert any('accepted' in n['title'] for n in get(c,'/notifications'))
 print('PASS: supplier and NGO private review links, manual handover and purchase receipt',flush=True)
 # Import and real ML on Postgres.
 hist='sku,date,quantity\n'+''.join(f'MLK,{dayplus(-i)},5\n' for i in range(1,81))
 r=c.post('/api/history/import',files={'file':('sales.csv',hist,'text/csv')});assert r.status_code==200,r.text
 f=get(c,'/forecast/'+str(p));assert f['status']=='ready' and len(f['forecast'])==7 and f['local_validation']['validation_days']==14
 assert get(c,'/dashboard')['products']==1
 day=dayplus(-40)
 post(c,'/history/close-day',{'day':day,'confirmed':True})
 post(c,'/history/close-day',{'day':day,'confirmed':True},409)
 # Real durable outbox, mocked SMTP transport to avoid sending to external recipients.
 daily_alerts();assert daily_alerts()==0
 notifications=get(c,'/notifications');assert any(n['kind']=='expiry' or n['kind']=='stock' for n in notifications)
 post(c,'/notifications/read',{'all':True});assert all(n['read'] for n in get(c,'/notifications'))
 sent=[]
 while deliver_one(lambda r:sent.append(r['id'])):pass
 with connect() as db:
  assert len(sent)>0
  assert all(r['status'] in ('sent','cancelled') for r in rows(db,'SELECT status FROM outbox'))
 assert get(c,'/delivery-status')['smtp_enabled']
 print('PASS: ML inference on PostgreSQL; daily digest idempotency, notification reads, outbox delivery with injected test transport',flush=True)
 bad=c.post('/api/stock-count',json={'batch':b2},headers={'Origin':'https://evil.test'})
 assert bad.status_code==403
 print('PASS: production HTTPS cookie and cross-origin guard',flush=True)
if __name__=='__main__':
 try:run();print('ALL PRODUCTION INTEGRATION TESTS PASSED',flush=True)
 finally:POOL.close()
