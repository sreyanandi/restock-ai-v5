"""Durable transactional mail outbox and operational alerts.
Provider acknowledgement is not a guarantee of inbox delivery.
A process crash after provider acceptance and before DB acknowledgement may duplicate mail.
"""
import os,time,smtplib,ssl,logging,datetime,threading,re
from email.message import EmailMessage
from .database import connect,one,now,lock_org,init
from .operations import daily_alerts,expiry
from .config import SMTP_ENABLED,MAIL_TRANSPORT,mail_config_problem,mail_sender
log=logging.getLogger('uvicorn.error.restock.mail')
AUTH_PREFIXES=('invite:','reset:','login:')

def smtp_send(r):
    msg=EmailMessage();msg['Subject']=r['subject'];msg['From']=mail_sender();msg['To']=r['recipient'];msg.set_content(r['body'])
    host=os.environ['SMTP_HOST'].strip();port=int(os.getenv('SMTP_PORT','587'));mode=os.getenv('SMTP_SECURITY','starttls')
    ctx=ssl.create_default_context()
    if mode=='ssl':client=smtplib.SMTP_SSL(host,port,timeout=12,context=ctx)
    elif mode=='starttls':
        client=smtplib.SMTP(host,port,timeout=12);client.ehlo();client.starttls(context=ctx);client.ehlo()
    else:raise RuntimeError('SMTP_SECURITY must be starttls or ssl')
    with client:
        if os.getenv('SMTP_USER'):client.login(os.environ['SMTP_USER'],os.environ['SMTP_PASSWORD'])
        client.send_message(msg)

def brevo_send(r):
    import httpx
    payload={'sender':{'name':'ReStock AI','email':mail_sender()},'to':[{'email':r['recipient']}], 'subject':r['subject'],'textContent':r['body']}
    response=httpx.post('https://api.brevo.com/v3/smtp/email',headers={'api-key':os.environ['BREVO_API_KEY'].strip(),'accept':'application/json'},json=payload,timeout=12,follow_redirects=False)
    response.raise_for_status()
    mid=response.json().get('messageId')
    if not isinstance(mid,str) or not mid:raise RuntimeError('Provider did not acknowledge message')
    return mid

def classify_error(exc):
    """Whitelisted categories only. Provider response bodies can contain secrets or PII."""
    response=getattr(exc,'response',None)
    code=getattr(response,'status_code',None)
    if isinstance(exc,smtplib.SMTPResponseException):code=exc.smtp_code
    code=code if isinstance(code,int) and 100<=code<=599 else None
    msg=''
    if response is not None:
        try:
            raw=response.json()
            if isinstance(raw,dict):msg=(str(raw.get('message',''))+' '+str(raw.get('code',''))).lower()
        except Exception:pass
    if ('ip address' in msg or 'unauthorized ip' in msg) and code in (401,403):
        label='Brevo API IP authorization required'
    elif 'sender' in msg and code in (400,403,422):label='Provider rejected sender configuration'
    elif code in (401,403,530,535):label='Provider authentication or authorization rejected'
    elif code==429 or 'credit' in msg or 'quota' in msg:label='Provider quota or rate limit'
    elif code in (400,404,405,422,550,551,553):label='Provider rejected email request'
    elif code is not None:label='Provider request failed'
    elif isinstance(exc,TimeoutError) or 'timeout' in type(exc).__name__.lower():label='Mail transport timeout'
    else:label='Mail transport error ('+type(exc).__name__+')'
    error=label+(' HTTP/SMTP '+str(code) if code is not None else '')
    permanent=code in (400,401,403,404,405,422,530,535,550,551,553)
    return error,permanent

def _cancel_stale(c):
    stamp=now()
    # Never deliver an old or consumed capability after a later resend/reset.
    for prefix,table,condition in (
        ('login','login_verifications v JOIN users u ON u.id=v.user_id',"outbox.event_key='login:' || v.challenge_hash AND v.used IS NULL AND v.expires>? AND v.password_hash=u.password"),
        ('invite','invitations v',"outbox.event_key='invite:' || CAST(v.id AS TEXT) AND v.used IS NULL AND v.expires>?"),
        ('reset','password_resets v',"outbox.event_key='reset:' || CAST(v.id AS TEXT) AND v.used IS NULL AND v.expires>?"),
        ('partner','partner_links v',"outbox.event_key='partner:' || CAST(v.id AS TEXT) AND v.status='pending' AND v.expires>?"),
    ):
        # All SQL fragments are fixed above. Untrusted values are always bound.
        c.execute("UPDATE outbox SET status='cancelled',body='[cancelled]' WHERE status IN ('pending','sending','failed') AND event_key LIKE ? AND NOT EXISTS (SELECT 1 FROM "+table+" WHERE "+condition+")",(prefix+':%',stamp))

def shorten_legacy_auth_leases():
    """Recover old 5.2.2 long leases/backoffs safely during a production upgrade."""
    with connect() as c:
        lock_org(c,0)
        for statuses,minutes in ((('sending',),2),(('pending','failed'),5)):
            cutoff=expiry(minutes/60)
            status_sql=','.join('?' for _ in statuses)
            c.execute("UPDATE outbox SET next_attempt=? WHERE next_attempt>? AND status IN ("+status_sql+") AND (event_key LIKE 'invite:%' OR event_key LIKE 'reset:%' OR event_key LIKE 'login:%')",(cutoff,cutoff,*statuses))

def deliver_one(send=None,force=False,event_key=None):
    """Atomically claim one due item, then perform I/O outside the transaction.
    An optional exact key lets a web request deliver its own message immediately.
    """
    config_check=send is None and not force
    if not SMTP_ENABLED and not force:return False
    if send is None:send=brevo_send if MAIL_TRANSPORT=='brevo' else smtp_send
    with connect() as c:
        lock_org(c,0)
        _cancel_stale(c)
        sql="SELECT * FROM outbox WHERE status IN ('pending','sending') AND next_attempt<=?"
        params=[now()]
        if event_key is not None:
            sql+=" AND event_key=?";params.append(event_key)
        sql+=" ORDER BY CASE WHEN event_key LIKE 'invite:%' OR event_key LIKE 'reset:%' OR event_key LIKE 'login:%' THEN 0 ELSE 1 END,id LIMIT 1"
        r=one(c,sql,params)
        if not r:return False
        c.execute("UPDATE outbox SET status='sending',attempts=attempts+1,next_attempt=? WHERE id=?",(expiry(2/60),r['id']))
    attempts=r['attempts']+1
    try:
        # Config problems are recorded in the queue instead of reported as success.
        problem=mail_config_problem() if config_check else None
        if problem:
            error='Mail configuration: '+problem
            with connect() as c:
                c.execute("UPDATE outbox SET status='failed',next_attempt=?,last_error=? WHERE id=? AND status='sending' AND attempts=?",(expiry(1/60),error,r['id'],attempts))
            log.warning('Delivery failed for outbox record %s (%s): %s',r['id'],MAIL_TRANSPORT,error)
            return True
        mid=send(r)
        with connect() as c:
            c.execute("UPDATE outbox SET status='sent',sent=?,last_error=NULL,body='[sent]' WHERE id=? AND status='sending' AND attempts=?",(now(),r['id'],attempts))
        # Log only provider-generated ID characters; never log recipient or body.
        provider_ref=mid if isinstance(mid,str) and re.fullmatch(r'[A-Za-z0-9@._<>+\-=:/]{1,200}',mid) else '-'
        log.info('Mail provider accepted outbox record %s (%s); provider message ID=%s',r['id'],MAIL_TRANSPORT,provider_ref)
    except Exception as exc:
        error,permanent=classify_error(exc)
        failed=permanent or attempts>=5
        # Shorter retry intervals for time-limited authorization mail.
        delay=1/60 if failed and r['event_key'].startswith('login:') else 5/60 if failed else min(5,2**(attempts-1))/60 if r['event_key'].startswith(AUTH_PREFIXES) else min(24,2**(attempts-1)/6)
        with connect() as c:
            c.execute("UPDATE outbox SET status=?,next_attempt=?,last_error=? WHERE id=? AND status='sending' AND attempts=?",('failed' if failed else 'pending',expiry(delay),error,r['id'],attempts))
        log.warning('Delivery failed for outbox record %s (%s): %s; status=%s',r['id'],MAIL_TRANSPORT,error,'failed' if failed else 'retry pending')
    return True

def deliver_event(event_key,retry_failed=False):
    """Try one exact event immediately. Safe to call from a request/background task."""
    if retry_failed:
        with connect() as c:
            lock_org(c,0)
            c.execute("UPDATE outbox SET status='pending',attempts=0,next_attempt=?,last_error=NULL WHERE event_key=? AND status='failed' AND next_attempt<=?",(now(),event_key,now()))
    try:deliver_one(event_key=event_key)
    except Exception as exc:
        # Last-resort failure of queue/DB infrastructure; do not log parameters.
        log.error('Targeted mail delivery could not complete (%s)',type(exc).__name__)
    return delivery_state(event_key)

def delivery_state(event_key):
    """Caller must already be authorized to access this exact verification event."""
    with connect() as c:
        row=one(c,'SELECT id,status,last_error,next_attempt FROM outbox WHERE event_key=?',(event_key,))
    if not row:return {'status':'unavailable','message':'The email request is unavailable. Try signing in again.'}
    state=row['status']
    if state=='sent':
        message='Email provider accepted the message. Check inbox and spam.'
        state='accepted'
    elif state=='failed':
        message='The email provider could not send the code. '+(row['last_error'] or 'Contact the administrator.')+'. Retry after the delivery cooldown.'
    elif state=='cancelled':
        message='This verification request has expired or been replaced. Sign in again.'
    else:
        state='pending';message='Email delivery is pending. Use Check / retry delivery if the email does not arrive.'
    return {'status':state,'message':message,'reference':str(row['id'])}

def drain_mail(limit):
    for _ in range(limit):
        if not deliver_one():break

def run_once():
    drain_mail(50)
    n=daily_alerts()
    drain_mail(50)
    log.info('Operational alerts generated: %s',n)

# Event-driven worker. While recent genuine user activity exists, allow
# time-limited retry cycles; it never pings the public service or defeats sleep.
_wake=threading.Event()
_start_lock=threading.Lock()
_thread=None
_last_daily=0.0
_active_until=0.0

def inline_cycle():
    global _last_daily
    try:drain_mail(20)
    except Exception:log.exception('Inline mail delivery cycle failed')
    try:
        if time.monotonic()-_last_daily>900 or not _last_daily:
            daily_alerts();_last_daily=time.monotonic()
    except Exception:log.exception('Inline inventory alert cycle failed')
    try:drain_mail(20)
    except Exception:log.exception('Inline mail delivery cycle failed')

def _inline_loop():
    while True:
        active=time.monotonic()<_active_until
        woke=_wake.wait(timeout=60 if active else None);_wake.clear()
        if woke or active:inline_cycle()
        time.sleep(1)

def kick_inline():
    global _thread,_active_until
    with _start_lock:
        _active_until=time.monotonic()+300
        if _thread is None or not _thread.is_alive():
            _thread=threading.Thread(target=_inline_loop,name='restock-inline',daemon=True);_thread.start()
        _wake.set()

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');args=p.parse_args()
    logging.basicConfig(level=logging.INFO);init()
    while True:
        try:run_once()
        except Exception:
            log.exception('Worker cycle failed')
            if args.once:raise
        if args.once:break
        time.sleep(60)
