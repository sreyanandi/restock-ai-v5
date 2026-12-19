from unittest import TestCase
from unittest.mock import patch
import json,io
from verify_public import verify
class PublicCheck(TestCase):
    def run_check(self,db='postgresql',inventory_status=401,version='5.2.4'):
        def fake(url,timeout):
            data={'/api/health':dict(database=db,status='ok',ocr=True,forecast_model=True,vision_model=True),
                  '/api/model-health':dict(status='ok',version=version,policy='produce-5',execution_probe=dict(forecast=True,rf=True,mlp=True,cnn=True,transfer=True)),
                  '/api/public-config':dict(production=True,demo_enabled=False,registration='verified',verification_available=True,login_verification_required=True,auth_mail_direct=True,mail_transport='brevo'),
                  '/':'/static/app.js','/static/app.js':'code'}
            path=url.split('.com')[1]
            r=io.BytesIO(json.dumps(data.get(path)).encode())
            r.status=inventory_status if path=='/api/inventory' else 200 if path in data else 401
            return r
        with patch('verify_public.urllib.request.build_opener') as opener,patch('builtins.print'):
            opener.return_value.open.side_effect=fake
            verify('https://restock-test.onrender.com')
    def test_public_config(self):self.run_check()
    def test_reject_sqlite(self):self.assertRaises(ValueError,self.run_check,'sqlite')
    def test_reject_exposed_inventory(self):self.assertRaises(ValueError,self.run_check,'postgresql',200)

    def test_reject_old_version(self):self.assertRaises(ValueError,self.run_check,'postgresql',401,'3.0.0')
