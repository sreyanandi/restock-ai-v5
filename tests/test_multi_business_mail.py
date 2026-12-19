import test_email_delivery_end_to_end as suite
from app import database,operations

import unittest
class MultiBusiness(unittest.TestCase):
    setUp=suite.DirectMail.setUp
    provider=suite.DirectMail.provider
    activate=suite.DirectMail.activate
    register=suite.DirectMail.register
    def request_store(self,name):
        r=self.c.post('/api/register',json={'email':self.email.upper(),'business':name})
        self.assertEqual(r.status_code,200,r.text)
        self.assertNotIn('link',r.json())
    def accept_store(self,index,password=None,status=200):
        token=self.mail[index]['textContent'].split('/#invite=')[1].strip()
        r=self.c.post('/api/invite/accept',json={'token':token,'name':'Owner','password':password or self.password})
        self.assertEqual(r.status_code,status,r.text)
    def test_same_address_different_business(self):
        self.activate()
        self.request_store('Second Market')
        self.assertEqual(len(self.mail),2)
        self.assertIn('Second Market',self.mail[1]['textContent'])
        self.accept_store(1,'Wrong-password!',401)
        self.assertEqual(self.c.get('/api/me').status_code,401)
        self.accept_store(1)
        self.assertEqual(self.c.get('/api/me').json()['business'],'Second Market')
        self.accept_store(1,status=404)
        self.request_store(' second  MARKET ')
        self.assertEqual(len(self.mail),2)
        with database.connect() as c:
            self.assertEqual(database.one(c,'SELECT COUNT(*) n FROM users')['n'],1)
        branches=self.c.get('/api/branches').json()
        self.assertEqual(len(branches),2)
        self.assertEqual(len({b['root_org'] for b in branches}),2)
        r=self.c.post('/api/products',json=dict(sku='TEST',name='Milk',category='Dairy',cost=1,price=2))
        self.assertEqual(r.status_code,200,r.text)
        original=next(b for b in branches if b['name']=='Test Fresh Market')
        self.assertEqual(self.c.post('/api/branches/switch',json={'org':original['id']}).status_code,200)
        self.assertEqual(self.c.get('/api/inventory').json()['products'],[])
    def test_independent_unfinished_links_and_resend(self):
        self.request_store('First')
        self.request_store('Second')
        self.request_store(' FIRST ')
        self.assertEqual(len(self.mail),2)
        with database.connect() as c:c.execute('UPDATE outbox SET sent=?',(operations.expiry(-1),))
        self.request_store('First')
        self.accept_store(0,status=404)
        self.accept_store(1)
        self.assertEqual(self.c.get('/api/me').json()['business'],'Second')
        self.accept_store(2)
        self.assertEqual(self.c.get('/api/me').json()['business'],'First')
    def test_per_address_limit(self):
        for i in range(6):self.request_store('Store '+str(i))
        self.assertEqual(len(self.mail),5)
