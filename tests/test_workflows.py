import os, tempfile, unittest
from pathlib import Path
tmp=tempfile.TemporaryDirectory()
os.environ['RESTOCK_DB']=str(Path(tmp.name)/'test.db')
from fastapi.testclient import TestClient
from app.main import app,dayplus
class Workflows(unittest.TestCase):
 def setUp(self):
    self.s=TestClient(app);self.other=TestClient(app)
    import uuid
    self.email=uuid.uuid4().hex+'@test.example'
    assert self.s.post('/api/register',json={'name':'Owner','business':'Test Store','email':self.email,'password':'Passphrase-123'}).status_code==200
 def post(self,path,data,expected=200):
    r=self.s.post('/api'+path,json=data);self.assertEqual(r.status_code,expected,r.text);return r.json()
 def product(self):
    return self.post('/products',{'sku':'T-1','name':'Milk','category':'Dairy','unit':'pack','cost':22,'price':30,'lead':2,'safety':5,'shelf':5})['id']
 def batch(self,p,lot,expiry,qty=10):
    return self.post('/batches',{'product':p,'lot':lot,'qty':qty,'cost':22,'expiry':expiry})['id']
 def test_private_staff_invitation(self):
    from unittest.mock import patch
    self.s.headers["Origin"]="https://restock.test"
    with patch("app.main.PRODUCTION",True),patch("app.main.ORIGIN","https://restock.test"),patch("app.operations.SMTP_ENABLED",True):
        result=self.post("/staff/invite",{"email":"private@example.test"})
        self.assertNotIn("link",result);self.assertTrue(result["email_queued"])
    with patch("app.main.PRODUCTION",True),patch("app.main.ORIGIN","https://restock.test"),patch("app.operations.SMTP_ENABLED",False):
        self.post("/staff/invite",{"email":"unavailable@example.test"},503)
 def test_transaction_and_isolation(self):
    p=self.product();late=self.batch(p,'LATE',dayplus(5));early=self.batch(p,'EARLY',dayplus(2))
    r=self.post('/sales',{'product':p,'qty':12});self.assertEqual(r['allocations'][0]['lot'],'EARLY');self.assertEqual(r['amount'],360)
    self.post('/sales',{'product':p,'qty':100},409)
    self.assertEqual(self.s.get('/api/inventory').json()['products'][0]['stock'],8)
    self.post('/waste',{'batch':late,'qty':1,'reason':'Damaged'},200)
    self.post('/waste',{'batch':late,'qty':100,'reason':'Damaged'},409)
    self.assertEqual(self.other.get('/api/inventory').status_code,401)
    self.other.post('/api/register',json={'name':'Other','business':'Other','email':'other'+self.email,'password':'Other-pass-123'})
    self.assertEqual(self.other.get('/api/inventory').json()['products'],[])
    self.assertEqual(self.other.post('/api/sales',json={'product':p,'qty':1}).status_code,404)
    self.assertEqual(self.s.get('/api/dashboard').json()['revenue'],360)
 def test_purchase_discount_donation(self):
    p=self.product();b=self.batch(p,'START',dayplus(3));supplier=self.post('/suppliers',{'name':'Supplier','lead':2})['id']
    order=self.post('/orders',{'supplier':supplier,'product':p,'qty':5,'cost':22,'expected':dayplus(2)})['id']
    self.post('/orders/'+str(order)+'/receive',{'lot':'ORDER','expiry':dayplus(6)})
    self.post('/orders/'+str(order)+'/receive',{'lot':'DUP','expiry':dayplus(6)},409)
    self.post('/discount',{'batch':b,'price':23,'confirmed':True})
    self.post('/discount',{'batch':b,'price':20,'confirmed':True},400)
    r=self.post('/sales',{'product':p,'qty':2});self.assertEqual(r['amount'],46)
    dn=self.post('/donations',{'batch':b,'qty':3,'partner':'Test verified collection','confirmed':True})['id']
    self.post('/donations/'+str(dn)+'/complete',{'confirmed':True});self.post('/donations/'+str(dn)+'/complete',{'confirmed':True},409)
    self.assertEqual(self.s.get('/api/inventory').json()['products'][0]['stock'],10)
 def test_history_model_permissions(self):
    p=self.product();self.batch(p,'B',dayplus(3));self.assertEqual(self.s.get('/api/forecast/'+str(p)).json()['status'],'insufficient')
    csv='sku,date,quantity\n'+''.join(f'T-1,{dayplus(-i)},5\n' for i in range(1,32))
    r=self.s.post('/api/history/import',files={'file':('sales.csv',csv,'text/csv')});self.assertEqual(r.status_code,200,r.text)
    f=self.s.get('/api/forecast/'+str(p)).json();self.assertEqual(f['status'],'ready');self.assertEqual(len(f['forecast']),7)
    self.assertEqual(self.s.get('/api/model-metrics').status_code,200)
    self.assertEqual(self.s.get('/api/export/history').status_code,200)
    self.post('/staff',{'name':'Staff','email':'staff'+self.email,'password':'Staff-pass-123'})
    self.other.post('/api/login',json={'email':'staff'+self.email,'password':'Staff-pass-123'})
    self.assertEqual(self.other.post('/api/products',json={'sku':'Y'}).status_code,403)
    self.assertEqual(self.other.get('/api/inventory').status_code,200)
    self.assertEqual(self.other.get('/api/audit').status_code,403)
 def test_long_lead_restock(self):
    p=self.post('/products',{'sku':'LONG','name':'Long-lead flour','category':'Pantry','cost':10,'price':20,'lead':60,'safety':0,'shelf':365})['id']
    csv='sku,date,quantity\n'+''.join(f'LONG,{dayplus(-i)},5\n' for i in range(1,8))
    self.assertEqual(self.s.post('/api/history/import',files={'file':('sales.csv',csv,'text/csv')}).status_code,200)
    # 61 days (today plus 60-day lead) at five units/day. Previously capped at 30 days.
    rec=next(x for x in self.s.get('/api/intelligence').json()['restock'] if x['product']==p)
    self.assertEqual(rec['qty'],305)
    self.assertIn('305.0',rec['reason'])
 def test_employee_password_and_permissions(self):
    p=self.product();self.batch(p,'B',dayplus(3))
    email='employee'+self.email
    self.post('/staff',{'name':'Employee','email':email,'password':'Staff-pass-123'})
    self.assertEqual(self.other.post('/api/login',json={'email':email,'password':'Staff-pass-123'}).status_code,200)
    for path,data in [('/products',{}),('/suppliers',{}),('/orders',{}),('/discount',{}),('/branches',{}),('/integrations',{})]:
        self.assertEqual(self.other.post('/api'+path,json=data).status_code,403,path)
    newpass='New-staff-pass-123'
    self.assertEqual(self.other.post('/api/password/change',json={'current_password':'Staff-pass-123','new_password':newpass}).status_code,200)
    self.assertEqual(self.other.get('/api/me').json()['role'],'employee')
    self.assertEqual(self.other.post('/api/logout',json={}).status_code,200)
    self.assertEqual(self.other.post('/api/login',json={'email':email,'password':'Staff-pass-123'}).status_code,401)
    self.assertEqual(self.other.post('/api/login',json={'email':email,'password':newpass}).status_code,200)
 def test_vision_ocr_and_csrf(self):
    self.assertEqual(self.s.post('/api/demo',headers={'origin':'https://evil.example'}).status_code,403)
    from pathlib import Path
    img=next(Path('data/vision_samples').glob('apple_*.jpg'))
    with img.open('rb') as stream:r=self.s.post('/api/vision?fruit=apple',files={'file':('sample.jpg',stream,'image/jpeg')})
    self.assertEqual(r.status_code,200,r.text);self.assertIn(r.json()['result'],['fresh-looking','visibly spoiled','uncertain'])
    self.assertEqual(r.json()['decision_policy'],'produce-4');self.assertIn(len(r.json()['model_scores']),(0,1,3))
    original=r.json()['result']
    for code in ('cnn','rf','mlp'):
        with img.open('rb') as stream:r=self.s.post('/api/vision?fruit=apple&model='+code,files={'file':('sample.jpg',stream,'image/jpeg')})
        self.assertEqual(r.status_code,200,r.text);self.assertEqual(r.json()['result'],original)
    with img.open('rb') as stream:r=self.s.post('/api/vision?fruit=unsupported',files={'file':('sample.jpg',stream,'image/jpeg')})
    self.assertEqual(r.status_code,400)
    # A failing required model must not silently return a positive result or record a scan.
    from unittest.mock import patch
    count=len(self.s.get('/api/vision').json()['scans'])
    with patch('app.produce_vision.wide_identity',side_effect=RuntimeError('test model failure')):
        with img.open('rb') as stream:r=self.s.post('/api/vision?fruit=apple',files={'file':('sample.jpg',stream,'image/jpeg')})
        self.assertEqual(r.status_code,503);self.assertIn('No fresh-looking',r.json()['detail'])
    self.assertEqual(len(self.s.get('/api/vision').json()['scans']),count)
    self.assertEqual(self.s.get('/api/model-health').json()['execution_probe'],dict(mlp=True,rf=True,cnn=True,forecast=True,transfer=True))

    from PIL import Image,ImageDraw,ImageFont
    import io,shutil
    if shutil.which('tesseract'):
        im=Image.new('RGB',(800,200),'white');d=ImageDraw.Draw(im);d.text((20,30),'EXP 2027-01-20',fill='black',font=ImageFont.truetype('DejaVuSans.ttf',56))
        buf=io.BytesIO();im.save(buf,format='PNG');r=self.s.post('/api/ocr',files={'file':('label.png',buf.getvalue(),'image/png')})
        self.assertEqual(r.status_code,200,r.text);self.assertIn('2027-01-20',r.json()['date_candidates'])
if __name__=='__main__':unittest.main(verbosity=2)
