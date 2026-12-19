"""Exercise real HTTP application flows + SQLite + the Brevo adapter (mock HTTP only)."""
import os,re,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import httpx
from fastapi.testclient import TestClient
from app import config,database,main,operations,worker

class DirectMail(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.mail=[]
        self.fail=None
        patchers=[
            patch.dict(os.environ,{'SMTP_FROM':'ReStock AI <sender@example.test>','BREVO_API_KEY':' fake-api-key '}),
            patch.object(database,'DB',Path(tmp.name)/'delivery.db'),
            patch.object(main,'REGISTRATION','verified'),patch.object(main,'LOGIN_EMAIL_REQUIRED',True),
            patch.object(main,'AUTH_MAIL_DIRECT',True),patch.object(main,'SMTP_ENABLED',True),patch.object(main,'INLINE_WORKER',False),
            patch.object(main,'MAIL_TRANSPORT','brevo'),patch.object(config,'SMTP_ENABLED',True),
            patch.object(config,'MAIL_TRANSPORT','brevo'),patch.object(worker,'SMTP_ENABLED',True),
            patch.object(worker,'MAIL_TRANSPORT','brevo'),patch.object(operations,'SMTP_ENABLED',True),
            patch('httpx.post',side_effect=self.provider)
        ]
        for p in patchers:p.start();self.addCleanup(p.stop)
        database.init()
        self.c=TestClient(main.app)
        self.email='returning@example.test';self.password='Strong-12345'
    def provider(self,url,**kwargs):
        self.assertEqual(url,'https://api.brevo.com/v3/smtp/email')
        self.assertEqual(kwargs['headers']['api-key'],'fake-api-key')
        self.assertEqual(kwargs['json']['sender']['email'],'sender@example.test')
        self.assertIs(kwargs['follow_redirects'],False)
        req=httpx.Request('POST',url)
        if self.fail:
            code,payload=self.fail
            return httpx.Response(code,json=payload,request=req)
        self.mail.append(kwargs['json'])
        return httpx.Response(201,json={'messageId':'<fake-message-'+str(len(self.mail))+'@example.test>'},request=req)
    def register(self):
        q=self.c.post('/api/register',json={'email':self.email,'business':'Test Fresh Market'})
        self.assertEqual(q.status_code,200,q.text);self.assertIn('reference',q.json())
        return q.json()
    def activate(self):
        self.register()
        self.assertEqual(self.mail[-1]['subject'],'Verify your ReStock AI email')
        token=self.mail[-1]['textContent'].split('/#invite=')[1]
        q=self.c.post('/api/invite/accept',json={'token':token,'name':'Owner','password':self.password})
        self.assertEqual(q.status_code,200,q.text)
        self.c.post('/api/logout')
    def login(self):
        q=self.c.post('/api/login',json={'email':self.email,'password':self.password})
        self.assertEqual(q.status_code,200,q.text);return q.json()
    def code(self):
        return re.search(r'code is: ([0-9]{8})',self.mail[-1]['textContent']).group(1)
    def verify(self,challenge,code,status=200):
        q=self.c.post('/api/login/verify',json={'challenge':challenge,'code':code})
        self.assertEqual(q.status_code,status,q.text)
    def make_due(self,prefix):
        with database.connect() as c:
            c.execute('UPDATE outbox SET next_attempt=? WHERE event_key LIKE ?',(operations.expiry(-1),prefix+':%'))
    def test_registration_and_repeated_login_do_not_depend_on_inline_worker(self):
        # Unrelated backlog must not delay this request.
        with database.connect() as c:operations.enqueue(c,None,'backlog@example.test','Backlog','sample','digest:old')
        self.activate()
        for _ in range(3):
            r=self.login();self.assertEqual(r['delivery']['status'],'accepted')
            self.assertEqual(self.c.get('/api/me').status_code,401)
            self.verify(r['challenge'],self.code())
            self.assertEqual(self.c.get('/api/me').json()['business'],'Test Fresh Market')
            self.c.post('/api/logout')
        self.assertEqual(len(self.mail),4)
        self.assertTrue(all(m['to']==[{'email':self.email}] for m in self.mail))
        with database.connect() as c:
            self.assertEqual(database.one(c,"SELECT COUNT(*) n FROM outbox WHERE status='sent' AND body='[sent]'")['n'],4)
    def test_provider_ip_rejection_visible_and_retry_sends_same_challenge(self):
        self.activate()
        self.fail=(403,{'code':'permission_denied','message':'Unrecognized IP address PRIVATE-SECRET'})
        with self.assertLogs(worker.log,level='WARNING') as logs:r=self.login()
        self.assertEqual(r['delivery']['status'],'failed')
        self.assertIn('IP authorization',r['delivery']['message'])
        self.assertNotIn('PRIVATE-SECRET',str(r));self.assertNotIn('PRIVATE-SECRET',' '.join(logs.output))
        self.assertEqual(self.c.get('/api/me').status_code,401)
        self.fail=None;self.make_due('login')
        q=self.c.post('/api/login/delivery',json={'challenge':r['challenge']})
        self.assertEqual(q.status_code,200,q.text);self.assertEqual(q.json()['status'],'accepted')
        self.verify(r['challenge'],self.code())
        self.assertEqual(len(self.mail),2)
    def test_transient_and_missing_ack_remain_pending(self):
        self.activate();self.fail=(503,{'code':'unavailable','message':'private error'})
        r=self.login();self.assertEqual(r['delivery']['status'],'pending')
        self.fail=None;self.make_due('login')
        q=self.c.post('/api/login/delivery',json={'challenge':r['challenge']})
        self.assertEqual(q.json()['status'],'accepted')
        self.verify(r['challenge'],self.code())
    def test_registration_error_is_generic_and_retry_actually_calls_provider(self):
        self.fail=(401,{'code':'unauthorized','message':'bad API key'})
        r=self.register();self.assertTrue(r['verification_required'])
        self.assertEqual(len(self.mail),0)
        self.fail=None;self.make_due('invite')
        self.register()
        self.assertEqual(len(self.mail),1)
        with database.connect() as c:
            self.assertEqual(database.one(c,'SELECT COUNT(*) n FROM invitations')['n'],1)
    def test_password_recovery_and_repeat_request(self):
        self.activate()
        def recover():
            r=self.c.post('/api/password/request',json={'email':self.email})
            self.assertEqual(r.status_code,200,r.text);self.assertIn('reference',r.json())
        self.fail=(400,{'code':'invalid_parameter','message':'Invalid sender'})
        recover()
        self.assertEqual(len(self.mail),1)
        self.make_due('reset');self.fail=None;recover()
        self.assertEqual(len(self.mail),2)
        self.assertEqual(self.mail[-1]['subject'],'Reset your ReStock AI password')
        token=self.mail[-1]['textContent'].split('/#reset=')[1].splitlines()[0]
        q=self.c.post('/api/password/reset',json={'token':token,'password':'New-Pass-12345'})
        self.assertEqual(q.status_code,200,q.text)
        with database.connect() as c:
            self.assertEqual(database.one(c,'SELECT COUNT(*) n FROM password_resets')['n'],1)
    def test_unconfigured_sender_fails_closed(self):
        with patch.dict(os.environ,{'BREVO_API_KEY':''}):
            q=self.c.post('/api/register',json={'email':self.email,'business':'Store'})
            self.assertEqual(q.status_code,503)
            self.assertFalse(self.c.get('/api/public-config').json()['verification_available'])
    def test_retry_requires_valid_current_challenge(self):
        q=self.c.post('/api/login/delivery',json={'challenge':'unknown'})
        self.assertEqual(q.status_code,401)
        self.assertEqual(len(self.mail),0)
    def test_email_provider_accepted_is_not_claimed_as_inbox_delivery(self):
        self.activate()
        r=self.login()
        self.assertIn('provider accepted',r['delivery']['message'])
        self.assertNotIn('delivered successfully',r['delivery']['message'])
        q=self.c.post('/api/login/delivery',json={'challenge':r['challenge']})
        self.assertEqual(q.json()['status'],'accepted')
        self.assertEqual(len(self.mail),2) # never resend an already acknowledged code
    def test_https_secure_cookie_requires_completed_verification(self):
        self.activate()
        with patch.object(main,'PRODUCTION',True),patch.object(main,'SECURE',True),patch.object(main,'ORIGIN','https://restock.test'):
            c=TestClient(main.app,base_url='https://restock.test',headers={'Origin':'https://restock.test'})
            r=c.post('/api/login',json={'email':self.email,'password':self.password})
            self.assertEqual(r.status_code,200,r.text)
            self.assertEqual(c.get('/api/me').status_code,401)
            q=c.post('/api/login/verify',json={'challenge':r.json()['challenge'],'code':self.code()})
            self.assertEqual(q.status_code,200,q.text)
            self.assertIn('Secure',q.headers['set-cookie'])
            self.assertEqual(c.get('/api/me').status_code,200)
    def test_legacy_long_lease_is_shortened_without_losing_mail(self):
        # Seed an unfinished old request without a direct provider call.
        with patch.object(main,'AUTH_MAIL_DIRECT',False):self.register()
        with database.connect() as c:
            c.execute("UPDATE outbox SET status='sending',next_attempt=?",(operations.expiry(1),))
        worker.shorten_legacy_auth_leases()
        with database.connect() as c:
            r=database.one(c,'SELECT * FROM outbox')
            self.assertLess(r['next_attempt'],operations.expiry(.06))
            self.assertEqual(r['status'],'sending')
            self.assertIn('/#invite=',r['body'])
    def test_render_blocked_smtp_port_diagnosis(self):
        with patch.object(config,'MAIL_TRANSPORT','smtp'),patch.object(config,'ON_RENDER',True),patch.dict(os.environ,{'SMTP_HOST':'smtp.example.test','SMTP_PORT':'587'}):
            self.assertEqual(config.mail_config_problem(),'render_smtp_port_blocked')

if __name__=='__main__':unittest.main()
