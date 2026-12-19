"""Repeat-login verification checks using real local persistence and mocked mail delivery."""
import re,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from app import database,main,operations,worker

class LoginEmailVerification(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for obj,key,value in [
            (database,'DB',Path(tmp.name)/'login.db'),(main,'REGISTRATION','open'),
            (main,'LOGIN_EMAIL_REQUIRED',True),(main,'SMTP_ENABLED',True),
            (main,'INLINE_WORKER',False),(operations,'SMTP_ENABLED',True),(worker,'SMTP_ENABLED',True)
        ]:
            p=patch.object(obj,key,value);p.start();self.addCleanup(p.stop)
        database.init()
        self.c=TestClient(main.app)
        self.credentials={'email':'returning@example.test','password':'Test-password-123'}
        r=self.c.post('/api/register',json={**self.credentials,'business':'Fresh Market','name':'Owner'})
        self.assertEqual(r.status_code,200,r.text)
        self.original=self.c.get('/api/me').json()
        self.c.post('/api/logout')
    def start_login(self,client=None):
        c=client or self.c
        r=c.post('/api/login',json=self.credentials)
        self.assertEqual(r.status_code,200,r.text)
        self.assertTrue(r.json()['login_verification_required'])
        self.assertEqual(c.get('/api/me').status_code,401)
        self.assertNotIn('code',r.json())
        return r.json()['challenge']
    def mail(self):
        sent=[]
        self.assertTrue(worker.deliver_one(lambda m:sent.append(m)))
        self.assertEqual(len(sent),1)
        self.assertEqual(sent[0]['recipient'],self.credentials['email'])
        self.assertTrue(sent[0]['event_key'].startswith('login:'))
        return re.search(r'code is: ([0-9]{8})',sent[0]['body']).group(1)
    def verify(self,challenge,code,status=200,client=None):
        c=client or self.c
        r=c.post('/api/login/verify',json={'challenge':challenge,'code':code})
        self.assertEqual(r.status_code,status,r.text)
        return r
    def test_same_email_can_sign_in_repeatedly_and_preserves_original_store(self):
        for _ in range(3):
            challenge=self.start_login()
            code=self.mail()
            self.verify(challenge,code)
            self.assertEqual(self.c.get('/api/me').json()['org'],self.original['org'])
            self.c.post('/api/logout')
            self.verify(challenge,code,401)
        with database.connect() as c:
            self.assertEqual(database.one(c,'SELECT COUNT(*) n FROM users')['n'],1)
            self.assertEqual(database.one(c,'SELECT COUNT(*) n FROM orgs')['n'],1)
            self.assertEqual(database.one(c,"SELECT COUNT(*) n FROM outbox WHERE status='sent' AND body='[sent]'")['n'],3)
    def test_bad_password_does_not_send_mail_and_unverified_session_cannot_access_inventory(self):
        r=self.c.post('/api/login',json={**self.credentials,'password':'wrong'})
        self.assertEqual(r.status_code,401)
        with database.connect() as c:self.assertEqual(database.one(c,'SELECT COUNT(*) n FROM outbox')['n'],0)
        challenge=self.start_login()
        code=self.mail()
        self.assertEqual(self.c.get('/api/inventory').status_code,401)
        self.verify('incorrect-challenge',code,401)
        self.verify(challenge,'00000000' if code!='00000000' else '00000001',401)
        self.assertEqual(self.c.get('/api/me').status_code,401)
        self.verify(challenge,code)
    def test_wrong_codes_are_limited_and_failures_persist(self):
        challenge=self.start_login()
        code=self.mail()
        wrong='00000000' if code!='00000000' else '00000001'
        for _ in range(5):self.verify(challenge,wrong,401)
        self.verify(challenge,code,401)
        with database.connect() as c:
            r=database.one(c,'SELECT failures,used FROM login_verifications')
            self.assertEqual(r['failures'],5);self.assertIsNotNone(r['used'])
    def test_retry_after_cooldown_revokes_old_code_and_skips_stale_email(self):
        old=self.start_login()
        self.assertEqual(self.c.post('/api/login',json=self.credentials).status_code,429)
        with database.connect() as c:
            mail=database.one(c,'SELECT body FROM outbox')
            old_code=re.search(r'code is: ([0-9]{8})',mail['body']).group(1)
            c.execute('UPDATE login_verifications SET created=?',(operations.expiry(-1),))
        newest=self.start_login()
        self.verify(old,old_code,401)
        code=self.mail()
        with database.connect() as c:
            self.assertEqual(database.one(c,"SELECT COUNT(*) n FROM outbox WHERE status='cancelled' AND body='[cancelled]'")['n'],1)
        self.verify(newest,code)
    def test_expired_or_password_changed_code_is_rejected(self):
        challenge=self.start_login();code=self.mail()
        with database.connect() as c:c.execute('UPDATE login_verifications SET expires=?',(operations.expiry(-1),))
        self.verify(challenge,code,401)
        challenge=self.start_login();code=self.mail()
        with database.connect() as c:c.execute('UPDATE users SET password=?',(database.hashpass('a-new-password'),))
        self.verify(challenge,code,401)
    def test_disabled_mail_fails_closed(self):
        with patch.object(main,'SMTP_ENABLED',False):
            r=self.c.post('/api/login',json=self.credentials)
            self.assertEqual(r.status_code,503)
        self.assertEqual(self.c.get('/api/me').status_code,401)
    def test_local_password_login_when_email_verification_is_disabled(self):
        with patch.object(main,'LOGIN_EMAIL_REQUIRED',False):
            r=self.c.post('/api/login',json=self.credentials)
            self.assertEqual(r.status_code,200)
            self.assertEqual(self.c.get('/api/me').json()['org'],self.original['org'])

if __name__=='__main__':unittest.main()
