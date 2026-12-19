"""Durable operational services; all org identifiers come from authorized context."""
import hashlib,secrets,json,datetime,os,re
from .database import connect,rows,one,now,today,dayplus,lock_org
from .config import SMTP_ENABLED,ORIGIN

def hash_token(token):return hashlib.sha256(token.encode()).hexdigest()
def expiry(hours):return (datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(hours=hours)).isoformat()
def email_valid(s):return bool(isinstance(s,str) and len(s)<=160 and re.fullmatch(r'[^\s@]+@[^\s@]+\.[^\s@]+',s))
def enqueue(c,org,to,subject,body,event_key):
    if not SMTP_ENABLED or not email_valid(to):return False
    c.execute("INSERT INTO outbox(org,recipient,subject,body,event_key,status,attempts,next_attempt,created) VALUES(?,?,?,?,?,'pending',0,?,?) ON CONFLICT(event_key) DO NOTHING",(org,to,subject,body,event_key,now(),now()))
    return True
def notify(c,org,kind,title,body,key):
    c.execute('INSERT INTO notifications(org,kind,title,body,event_key,created) VALUES(?,?,?,?,?,?) ON CONFLICT(org,event_key) DO NOTHING',(org,kind,title,body,key,now()))
def invite(c,email,role,org=None,business=None,base=None):
    # Raw capability is returned once, stored only as a digest (except queued mail).
    token=secrets.token_urlsafe(32);th=hash_token(token)
    i=c.execute('INSERT INTO invitations(token_hash,email,org,business,role,expires,created) VALUES(?,?,?,?,?,?,?)',(th,email,org,business,role,expiry(72),now())).lastrowid
    link=(ORIGIN or base or 'http://127.0.0.1:8000')+'/#invite='+token
    public_registration=role=='owner' and org is None
    subject='Verify your ReStock AI email' if public_registration else 'Your ReStock AI invitation'
    intro=('A request was made to create the store “'+' '.join((business or '').split())+'” in ReStock AI. Only continue if you requested it. If you already have an account, enter your current password on the ReStock AI website to add this store.') if public_registration else 'You have been invited to ReStock AI.'
    queued=enqueue(c,org,email,subject,intro+' Open this one-time link within 72 hours: '+link,'invite:'+str(i))
    return {'id':i,'link':link,'expires_hours':72,'email_queued':queued}

def partner(c,org,kind,record,recipient,base=None,ttl=72):
    token=secrets.token_urlsafe(32);link=(ORIGIN or base or 'http://127.0.0.1:8000')+'/#partner='+token
    # Reissuing a link revokes earlier unexpired links, ensuring one current capability.
    c.execute("UPDATE partner_links SET status='revoked' WHERE org=? AND kind=? AND record_id=? AND status IN ('pending','accepted','declined')",(org,kind,record))
    i=c.execute('INSERT INTO partner_links(token_hash,org,kind,record_id,recipient,expires,created) VALUES(?,?,?,?,?,?,?)',(hash_token(token),org,kind,record,recipient,expiry(ttl),now())).lastrowid
    queued=enqueue(c,org,recipient,'ReStock AI · '+('purchase order' if kind=='order' else 'surplus collection'), 'Review the requested transaction through this private link. The link expires in '+str(ttl)+' hours: '+link,'partner:'+str(i))
    return {'id':i,'link':link,'expires_hours':ttl,'email_queued':queued}

def rate_limit(scope,limit=12):
    # UTC minute bucket, persisted across processes and restarts.
    bucket=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M')
    with connect() as c:
        if c.execute('INSERT INTO rate_limits(scope,bucket,hits) VALUES(?,?,1) ON CONFLICT(scope,bucket) DO UPDATE SET hits=rate_limits.hits+1 RETURNING hits',(scope,bucket)).fetchone()['hits']>limit:return False
        return True

def build_alerts(c,org):
    day=today();alerts=[]
    for r in rows(c,"SELECT b.id,b.lot,b.expiry,b.qty,p.name,p.unit FROM batches b JOIN products p ON p.id=b.product WHERE b.org=? AND b.qty>0 AND b.expiry IS NOT NULL AND b.expiry<=? ORDER BY b.expiry",(org,dayplus(3))):
        alerts.append(('expiry',('Expired' if r['expiry']<=day else 'Expiry approaching')+': '+r['name'],f"Batch {r['lot']}: {r['qty']:g} {r['unit']}, expiry {r['expiry']}. Review eligibility.",f"expiry:{r['id']}:{day}"))
    for r in rows(c,"SELECT p.id,p.name,p.safety,p.unit,COALESCE(SUM(CASE WHEN b.expiry IS NULL OR b.expiry>? THEN b.qty ELSE 0 END),0) usable FROM products p LEFT JOIN batches b ON b.org=p.org AND b.product=p.id WHERE p.org=? GROUP BY p.id HAVING COALESCE(SUM(CASE WHEN b.expiry IS NULL OR b.expiry>? THEN b.qty ELSE 0 END),0)<=p.safety",(day,org,day)):
        alerts.append(('stock','Low stock: '+r['name'],f"{r['usable']:g} {r['unit']} available; safety threshold {r['safety']:g}. Review replenishment.",f"low:{r['id']}:{day}"))
    for r in rows(c,"SELECT o.id,o.expected,p.name FROM orders o JOIN products p ON p.id=o.product WHERE o.org=? AND o.status='ordered' AND o.expected<?",(org,day)):
        alerts.append(('order','Purchase order overdue',f"{r['name']} · order #{r['id']} expected {r['expected']}",f"overdue:{r['id']}:{day}"))
    return alerts

def daily_alerts():
    """Idempotent per-branch per-day job. Separate transactions limit contention."""
    with connect() as c:orgs=rows(c,'SELECT id,name FROM orgs WHERE demo=0')
    n=0
    for o in orgs:
        org=o['id']
        with connect() as c:
            lock_org(c,org)
            if one(c,'SELECT 1 FROM job_runs WHERE org=? AND job=? AND day=?',(org,'daily_alerts',today())):continue
            alerts=build_alerts(c,org)
            for kind,title,body,key in alerts:notify(c,org,kind,title,body,key)
            if alerts:
                for member in rows(c,"SELECT u.email FROM users u JOIN memberships m ON m.user_id=u.id WHERE m.org=? AND m.role='owner'",(org,)):
                    body='Daily stock review for '+o['name']+'\n\n'+'\n'.join(x[1]+' — '+x[2] for x in alerts[:50])+'\n\nOpen your workspace to review all alerts: '+ORIGIN
                    enqueue(c,org,member['email'],'ReStock AI daily inventory review',body,'digest:'+str(org)+':'+today()+':'+member['email'])
            c.execute('INSERT INTO job_runs(org,job,day,created) VALUES(?,?,?,?)',(org,'daily_alerts',today(),now()));n+=len(alerts)
    with connect() as c:
        old=(datetime.datetime.now(datetime.timezone.utc)-datetime.timedelta(days=2)).strftime('%Y-%m-%dT%H:%M')
        c.execute('DELETE FROM rate_limits WHERE bucket<?',(old,))
        c.execute('DELETE FROM sessions WHERE expires<?',(now(),))
        c.execute("DELETE FROM outbox WHERE status='sent' AND sent<?",(expiry(-24*7),))
        c.execute("DELETE FROM outbox WHERE status='cancelled' AND created<?",(expiry(-24*7),))
        c.execute('DELETE FROM login_verifications WHERE expires<?',(expiry(-24),))
    return n
