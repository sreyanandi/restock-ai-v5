"""Verification outbox regression checks. No real provider or recipient is contacted."""
import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import httpx
from fastapi.testclient import TestClient
from app import database,main,operations,worker

class RegistrationMailRepair(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.patchers=[patch.object(database,'DB',Path(self.tmp.name)/'mail.db'),
                       patch.object(main,'REGISTRATION','verified'),
                       patch.object(main,'SMTP_ENABLED',True),
                       patch.object(main,'INLINE_WORKER',False),
                       patch.object(operations,'SMTP_ENABLED',True),
                       patch.object(worker,'SMTP_ENABLED',True)]
        for p in self.patchers:p.start();self.addCleanup(p.stop)
        database.init()
        self.c=TestClient(main.app)
        self.data={'email':'new-owner@example.test','business':'Test store'}
    def request(self):
        q=self.c.post('/api/register',json=self.data)
        self.assertEqual(q.status_code,200,q.text)
        self.assertTrue(q.json()['verification_required'])
        self.assertNotIn('link',q.json())
        return q.json()
    def mails(self):
        with database.connect() as c:return database.rows(c,'SELECT * FROM outbox ORDER BY id')
    def due(self,id):
        with database.connect() as c:c.execute('UPDATE outbox SET next_attempt=? WHERE id=?',(operations.expiry(-1),id))
    def test_token_kept_on_retry_and_no_account_created_before_verification(self):
        self.request();self.request()
        self.assertEqual(len(self.mails()),1)
        r=self.mails()[0]
        self.assertEqual(r['status'],'pending')
        self.assertEqual(self.c.get('/api/me').status_code,401)
        with database.connect() as c:
            self.assertEqual(database.one(c,'SELECT COUNT(*) n FROM users')['n'],0)
        req=httpx.Request('POST','https://api.brevo.com/v3/smtp/email')
        error=httpx.HTTPStatusError('PRIVATE-SECRET',request=req,response=httpx.Response(403,request=req))
        def reject(row):raise error
        with self.assertLogs(worker.log,level='WARNING') as logs:
            worker.deliver_one(reject)
        self.assertIn('403',self.mails()[0]['last_error'])
        self.assertNotIn('PRIVATE-SECRET',' '.join(logs.output))
        self.assertEqual(self.mails()[0]['status'],'failed')
        self.request()
        self.assertEqual(self.mails()[0]['status'],'failed') # respect cooldown
        self.due(r['id']);self.request()
        self.assertEqual(len(self.mails()),1)
        self.assertEqual(self.mails()[0]['body'],r['body'])
        self.assertEqual(self.mails()[0]['status'],'pending')
        sent=[];self.assertTrue(worker.deliver_one(lambda row:sent.append(row)))
        self.assertEqual(len(sent),1)
        self.assertEqual(self.mails()[0]['body'],'[sent]')
        token=r['body'].split('/#invite=')[1].strip()
        q=self.c.post('/api/invite/accept',json={'token':token,'name':'Owner','password':'Test-password-123'})
        self.assertEqual(q.status_code,200,q.text)
        self.assertEqual(self.c.get('/api/me').status_code,200)
    def test_resend_after_sent_cooldown_issues_new_link(self):
        self.request()
        old=self.mails()[0]['body'].split('/#invite=')[1].strip()
        self.assertTrue(worker.deliver_one(lambda row:None))
        self.request()
        self.assertEqual(len(self.mails()),1)
        with database.connect() as c:
            c.execute('UPDATE outbox SET sent=?',(operations.expiry(-.1),))
        self.request()
        self.assertEqual(len(self.mails()),2)
        new=self.mails()[-1]['body'].split('/#invite=')[1].strip()
        self.assertNotEqual(old,new)
        self.assertEqual(self.c.post('/api/invite/accept',json={'token':old,'name':'Owner','password':'Test-password-123'}).status_code,404)
        self.assertEqual(self.c.post('/api/invite/accept',json={'token':new,'name':'Owner','password':'Test-password-123'}).status_code,200)
        self.assertEqual(self.c.get('/api/me').status_code,200)
    def test_existing_account_does_not_send_another_verification(self):
        self.request()
        token=self.mails()[0]['body'].split('/#invite=')[1].strip()
        q=self.c.post('/api/invite/accept',json={'token':token,'name':'Owner','password':'Test-password-123'})
        self.assertEqual(q.status_code,200)
        self.c.cookies.clear()
        self.request()
        self.assertEqual(len(self.mails()),1)
    def test_priority_and_retryable_error(self):
        with database.connect() as c:operations.enqueue(c,None,'digest@example.test','Digest','sample','digest:1')
        self.request()
        rows=self.mails()
        sent=[];worker.deliver_one(lambda r:sent.append(r))
        self.assertTrue(sent[0]['event_key'].startswith('invite:'))
        def reject(row):raise httpx.ReadTimeout('PRIVATE')
        with self.assertLogs(worker.log,level='WARNING') as logs:worker.deliver_one(reject)
        self.assertEqual(self.mails()[0]['status'],'pending')
        self.assertNotIn('PRIVATE',' '.join(logs.output))
    def test_inline_cycle_continues_after_inventory_alert_failure(self):
        with patch.object(worker,'_last_daily',0),patch.object(worker,'drain_mail') as drain,patch.object(worker,'daily_alerts',side_effect=RuntimeError('test alert failure')):
            with self.assertLogs(worker.log,level='ERROR'):worker.inline_cycle()
            self.assertEqual(drain.call_count,2)

    def test_daily_failure_does_not_block_first_mail_delivery(self):
        self.request()
        sent=[]
        actual=worker.deliver_one
        with patch.object(worker,'deliver_one',side_effect=lambda:actual(lambda r:sent.append(r))),patch.object(worker,'daily_alerts',side_effect=RuntimeError('alert failure')):
            with self.assertRaises(RuntimeError):worker.run_once()
        self.assertEqual(len(sent),1)
        self.assertEqual(self.mails()[0]['status'],'sent')

if __name__=='__main__':unittest.main()
