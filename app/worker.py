"""Durable outbox and once-per-day alerts. Run in a separate service.
SMTP is at-least-once: a process crash after delivery before acknowledgement can duplicate mail.
"""
import os,time,smtplib,ssl,logging,datetime,threading
from email.message import EmailMessage
from .database import connect,one,now,lock_org,init
from .operations import daily_alerts,expiry
from .config import SMTP_ENABLED,MAIL_TRANSPORT
log=logging.getLogger('uvicorn.error.restock.mail')
def smtp_send(r):
    msg=EmailMessage();msg['Subject']=r['subject'];msg['From']=os.environ['SMTP_FROM'];msg['To']=r['recipient'];msg.set_content(r['body'])
    host=os.environ['SMTP_HOST'];port=int(os.getenv('SMTP_PORT','587'));mode=os.getenv('SMTP_SECURITY','starttls')
    ctx=ssl.create_default_context()
    if mode=='ssl':client=smtplib.SMTP_SSL(host,port,timeout=20,context=ctx)
    elif mode=='starttls':
        client=smtplib.SMTP(host,port,timeout=20);client.ehlo();client.starttls(context=ctx);client.ehlo()
    else:raise RuntimeError('SMTP_SECURITY must be starttls or ssl')
    with client:
        if os.getenv('SMTP_USER'):client.login(os.environ['SMTP_USER'],os.environ['SMTP_PASSWORD'])
        client.send_message(msg)
def brevo_send(r):
    # TLS HTTPS transport works on hosts that block SMTP ports. Never log tokens or bodies.
    import httpx
    payload={'sender':{'name':'ReStock AI','email':os.environ['SMTP_FROM']},'to':[{'email':r['recipient']}], 'subject':r['subject'],'textContent':r['body']}
    response=httpx.post('https://api.brevo.com/v3/smtp/email',headers={'api-key':os.environ['BREVO_API_KEY'],'accept':'application/json'},json=payload,timeout=15,follow_redirects=False)
    response.raise_for_status()
    if not response.json().get('messageId'):raise RuntimeError('Provider did not acknowledge message')

def deliver_one(send=None,force=False):
    if send is None:send=brevo_send if MAIL_TRANSPORT=='brevo' else smtp_send
    if not SMTP_ENABLED and not force:return False
    with connect() as c:
        lock_org(c,0)
        # Expired, superseded or already-used login codes must never be retried.
        c.execute("""UPDATE outbox SET status='cancelled',body='[cancelled]'
            WHERE status IN ('pending','sending','failed') AND event_key LIKE 'login:%'
            AND NOT EXISTS (SELECT 1 FROM login_verifications v
              JOIN users u ON u.id=v.user_id WHERE outbox.event_key='login:' || v.challenge_hash
              AND v.used IS NULL AND v.expires>? AND v.password_hash=u.password)""",(now(),))
        r=one(c,"SELECT * FROM outbox WHERE status IN ('pending','sending') AND next_attempt<=? ORDER BY CASE WHEN event_key LIKE 'invite:%' OR event_key LIKE 'reset:%' OR event_key LIKE 'login:%' THEN 0 ELSE 1 END,id LIMIT 1",(now(),))
        if not r:return False
        c.execute("UPDATE outbox SET status='sending',attempts=attempts+1,next_attempt=? WHERE id=?",(expiry(1),r['id']))
    try:
        send(r)
        with connect() as c:
            # Remove sensitive invitation capability from sent message.
            c.execute("UPDATE outbox SET status='sent',sent=?,last_error=NULL,body='[sent]' WHERE id=?",(now(),r['id']))
        log.info('Mail provider accepted outbox record %s',r['id'])
    except Exception as e:
        # Redacted diagnostics: never include provider response body, URL,
        # email address, capability, request headers or API key.
        code=getattr(getattr(e,'response',None),'status_code',None)
        if isinstance(e,smtplib.SMTPResponseException):code=e.smtp_code
        code=code if isinstance(code,int) and 100<=code<=599 else None
        error=type(e).__name__+(' HTTP/SMTP '+str(code) if code is not None else '')
        attempts=r['attempts']+1
        permanent=code in (400,401,403,404,405,422,530,535,550,551,553)
        failed=permanent or attempts>=5
        # A terminal failure may be retried by the user after five minutes.
        delay=5/60 if failed else (min(5,2**(attempts-1))/60 if r['event_key'].startswith('login:') else min(24,2**(attempts-1)/6))
        with connect() as c:
            c.execute('UPDATE outbox SET status=?,next_attempt=?,last_error=? WHERE id=?',('failed' if failed else 'pending',expiry(delay),error,r['id']))
        log.warning('Delivery failed for outbox record %s: %s; status=%s',r['id'],error,'failed' if failed else 'retry pending')
    return True

def drain_mail(limit):
    for _ in range(limit):
        if not deliver_one():break

def run_once():
    # Registration and recovery mail must not depend on the inventory job.
    drain_mail(50)
    n=daily_alerts()
    drain_mail(50)
    log.info('Operational alerts generated: %s',n)
# Event-driven single in-process worker for one free web instance. No idle database
# polling or artificial traffic to defeat provider sleep. The DB retains pending work.
_wake=threading.Event()
_start_lock=threading.Lock()
_thread=None
_last_daily=0.0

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
        _wake.wait();_wake.clear()
        inline_cycle()
        # Coalesce bursts, but do not hold a database connection while waiting.
        time.sleep(2)

def kick_inline():
    global _thread
    with _start_lock:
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
