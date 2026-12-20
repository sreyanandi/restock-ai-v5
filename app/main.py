import os,hashlib,secrets,datetime,math,json,csv,io,subprocess,tempfile,shutil,re,time,threading
from collections import defaultdict,deque
from pathlib import Path
from fastapi import FastAPI,Request,HTTPException,Depends,UploadFile,File,Body,BackgroundTasks
from fastapi.responses import FileResponse,JSONResponse,StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image,ImageOps
import numpy as np,joblib
from .database import *
from .ml import features,image_features,metadata
from .local_forecast import local_candidate
from .config import PRODUCTION,REGISTRATION,SECURE,DEMO_DISABLED,ORIGIN,SMTP_ENABLED,INLINE_WORKER,LOGIN_EMAIL_REQUIRED,AUTH_MAIL_DIRECT,MAIL_TRANSPORT,mail_config_problem
from .operations import hash_token,rate_limit,invite,partner,notify,enqueue,email_valid
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware
from urllib.parse import urlsplit
app=FastAPI(title='ReStock AI',version='5.2.4',docs_url=None if PRODUCTION else '/docs',redoc_url=None if PRODUCTION else '/redoc',openapi_url=None if PRODUCTION else '/openapi.json')
if PRODUCTION:app.add_middleware(TrustedHostMiddleware,allowed_hosts=[urlsplit(ORIGIN).hostname,'localhost','127.0.0.1'])
init()
COOKIE='restock_session'
@app.on_event('startup')
def log_mail_configuration():
    from .worker import log,shorten_legacy_auth_leases
    issue=mail_config_problem()
    log.info('Email setup: transport=%s enabled=%s direct_auth=%s inline_worker=%s configuration=%s',
             MAIL_TRANSPORT,SMTP_ENABLED,AUTH_MAIL_DIRECT,INLINE_WORKER,issue or 'configured (provider delivery not yet checked)')
    if PRODUCTION:
        try:shorten_legacy_auth_leases()
        except Exception as exc:log.error('Could not shorten legacy email leases (%s)',type(exc).__name__)
def mail_ready():
    return SMTP_ENABLED and (not AUTH_MAIL_DIRECT or mail_config_problem() is None)
def mail_unavailable():
    issue=mail_config_problem() if AUTH_MAIL_DIRECT else 'email_disabled'
    fail('Email is unavailable due to the mail configuration ('+(issue or 'email_disabled')+'). Contact the administrator.',503)
def schedule_email(background_tasks,key,reference=None):
    # After the DB commit, attempt this exact message; not dependent on idle workers.
    if AUTH_MAIL_DIRECT:
        from .worker import deliver_event,log
        if reference:log.info('Authentication email request %s scheduled',reference)
        background_tasks.add_task(deliver_event,key)
def retry_existing_mail(c,pending,key):
    # Caller holds registration/account lock. Preserve valid capability and respect backoff.
    if pending['status']=='failed':
        if pending['next_attempt']<=now():
            c.execute("UPDATE outbox SET status='pending',attempts=0,next_attempt=?,last_error=NULL WHERE event_key=? AND status='failed'",(now(),key))
        return True
    return pending['status'] in ('pending','sending')

@app.middleware('http')
async def security(request,call_next):
    if request.method=='POST' and request.url.path in ('/api/login','/api/login/verify','/api/login/delivery','/api/register','/api/demo','/api/invite/accept','/api/partner/respond','/api/partner/view','/api/password/request','/api/password/reset'):
        if request.url.path=='/api/demo' and DEMO_DISABLED:return JSONResponse({'detail':'Demo workspace creation disabled'},403)
        key=(request.client.host if request.client else 'unknown')+':'+request.url.path
        if not await run_in_threadpool(rate_limit,key,(3 if request.url.path in ('/api/register','/api/password/request') else 12) if PRODUCTION else 100):return JSONResponse({'detail':'Too many requests; try again in one minute'},429)
    if request.headers.get('content-length'):
        try:
            if int(request.headers['content-length'])>10_000_000:return JSONResponse({'detail':'Request exceeds upload limit'},413)
        except ValueError:return JSONResponse({'detail':'Invalid content length'},400)
    if request.method not in ('GET','HEAD','OPTIONS'):
        origin=request.headers.get('origin')
        if origin and origin.rstrip('/') not in ({ORIGIN} if PRODUCTION else {str(request.base_url).rstrip('/'),ORIGIN}):
            return JSONResponse({'detail':'Origin not allowed'},403)
        if request.headers.get('sec-fetch-site')=='cross-site':return JSONResponse({'detail':'Cross-site request blocked'},403)
        if PRODUCTION and request.cookies.get(COOKIE) and not origin:return JSONResponse({'detail':'Origin is required for authenticated browser changes'},403)
    response=await call_next(request)
    if INLINE_WORKER and 200<=response.status_code<300 and request.url.path.startswith("/api/") and (request.method=="POST" or request.url.path in ("/api/me","/api/dashboard","/api/notifications")):
        from .worker import kick_inline
        kick_inline()
    response.headers['X-Content-Type-Options']='nosniff';response.headers['X-Frame-Options']='DENY';response.headers['Referrer-Policy']='same-origin'
    if request.url.path.startswith('/api/'):response.headers['Cache-Control']='no-store'
    response.headers['Permissions-Policy']='camera=(self), microphone=(), geolocation=()'
    if PRODUCTION:
        response.headers['Strict-Transport-Security']='max-age=31536000'
        response.headers['Content-Security-Policy']="default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'".rstrip(chr(0))
    return response
def fail(msg,status=400):raise HTTPException(status,msg)
def user(req:Request):
    t=req.cookies.get(COOKIE)
    if not t:fail('Sign in first',401)
    with connect() as c:
        u=one(c,'SELECT u.id,m.org,u.name,u.email,m.role,o.name business,o.demo,b.root_org,b.location FROM sessions s JOIN users u ON s.user_id=u.id LEFT JOIN session_context sc ON sc.token=s.token JOIN memberships m ON m.user_id=u.id AND m.org=COALESCE(sc.org,u.org) JOIN orgs o ON o.id=m.org JOIN branches b ON b.org=m.org WHERE s.token=? AND s.expires>?',(hash_token(t),now()))
    if not u:fail('Session expired or branch access revoked',401)
    expected=req.headers.get('x-restock-branch')
    if expected and expected!=str(u['org']):fail('Active branch changed in another tab. Refresh this page.',409)
    return u
def owner(u):
    if u['role']!='owner':fail('Owner permission required',403)
def val(d,k,limit=120,default=None):
    s=d.get(k,default)
    if not isinstance(s,str) or not s.strip() or len(s)>limit:fail(f'Invalid {k}')
    return s.strip()
def num(d,k,lo=0,hi=1000000,default=None):
    try:
        v=float(d.get(k,default))
        if not math.isfinite(v) or v<lo or v>hi:raise ValueError()
        return round(v,3)
    except (ValueError,TypeError):fail(f'Invalid {k}; expected {lo}–{hi}')
def intid(d,k):
    v=num(d,k,1,1e10)
    if v!=int(v):fail(f'Invalid {k}')
    return int(v)
def dateval(x,optional=False):
    if optional and not x:return None
    try:return datetime.date.fromisoformat(str(x)).isoformat()
    except:fail('Use a valid ISO date (YYYY-MM-DD)')
def get_owned(c,table,i,u):
    r=one(c,f'SELECT * FROM {table} WHERE id=? AND org=?',(i,u['org']))
    if not r:fail('Record not found',404)
    return r
def response_login(c,uid,org=None):
    t=session(c,uid)
    if org:c.execute('INSERT INTO session_context(token,org) VALUES(?,?)',(hash_token(t),org))
    r=JSONResponse({'ok':True});r.set_cookie(COOKIE,t,httponly=True,secure=SECURE,samesite='lax',max_age=259200,path='/');return r
def store_key(name):
    return ' '.join((name or '').split()).casefold()

def owns_store(c,email,name):
    owned=rows(c,"SELECT o.name FROM users u JOIN memberships m ON m.user_id=u.id JOIN orgs o ON o.id=m.org JOIN branches b ON b.org=o.id WHERE u.email=? AND m.role='owner' AND b.root_org=o.id",(email,))
    return any(store_key(row['name'])==store_key(name) for row in owned)

@app.post('/api/register')
def register(background_tasks:BackgroundTasks,d:dict=Body(...)):
    if REGISTRATION=='verified':
        if not mail_ready():mail_unavailable()
        email=val(d,'email',160).lower();business=val(d,'business')
        if not email_valid(email):fail('Invalid email')
        # Do not disclose whether an email is already registered. Limit repeat sends.
        reference=secrets.token_hex(6)
        generic={'verification_required':True,'reference':reference,'message':'Check your inbox for a link to verify this new business. If you already own a store with this name, sign in and use Switch branch. Duplicate stores do not receive another link.'}
        with connect() as c:
            lock_org(c,0)
            business=' '.join(business.split())
            if owns_store(c,email,business):return generic
            recent=(datetime.datetime.now(datetime.timezone.utc)-datetime.timedelta(minutes=5)).isoformat()
            active=rows(c,"SELECT i.id,i.business,i.created,o.status,o.next_attempt,o.sent FROM invitations i LEFT JOIN outbox o ON o.event_key='invite:' || CAST(i.id AS TEXT) WHERE i.email=? AND i.role='owner' AND i.org IS NULL AND i.used IS NULL AND i.expires>? ORDER BY i.id DESC",(email,now()))
            matching=[i for i in active if store_key(i['business'])==store_key(business)]
            if matching:
                pending=matching[0]
                key='invite:'+str(pending['id'])
                if retry_existing_mail(c,pending,key):
                    schedule_email(background_tasks,key,reference)
                    return generic
                if (pending['sent'] or pending['created'])>recent:return generic
            # Limit mail to one recipient even if callers keep changing the name.
            window=(datetime.datetime.now(datetime.timezone.utc)-datetime.timedelta(minutes=15)).isoformat()
            if one(c,"SELECT COUNT(*) n FROM invitations WHERE email=? AND role='owner' AND org IS NULL AND created>?",(email,window))['n']>=5:return generic
            for previous in matching:
                c.execute('UPDATE invitations SET used=? WHERE id=? AND used IS NULL',(now(),previous['id']))
            issued=invite(c,email,'owner',business=business)
            schedule_email(background_tasks,'invite:'+str(issued['id']),reference)
        return generic
    if REGISTRATION!='open':fail('Business registration is by invitation. Contact your ReStock administrator.',403)
    email=val(d,'email',160).lower();name=val(d,'name');business=val(d,'business');pwd=val(d,'password',128)
    if not re.fullmatch(r'[^\s@]+@[^\s@]+\.[^\s@]+',email):fail('Invalid email')
    if len(pwd)<10:fail('Use at least 10 password characters')
    with connect() as c:
        c.execute('BEGIN IMMEDIATE')
        if one(c,'SELECT id FROM users WHERE email=?',(email,)):fail('Account already exists',409)
        org=create_org(c,business)
        uid=c.execute('INSERT INTO users(org,email,name,password) VALUES(?,?,?,?)',(org,email,name,hashpass(pwd))).lastrowid
        add_member(c,uid,org,'owner');return response_login(c,uid,org)
@app.post('/api/login')
def login(req:Request,d:dict=Body(...)):
    email=val(d,'email',160).lower();pwd=val(d,'password',128)
    with connect() as c:
        if LOGIN_EMAIL_REQUIRED:lock_org(c,0)
        u=one(c,'SELECT * FROM users WHERE email=?',(email,))
        if not u or not checkpass(pwd,u['password']):fail('Incorrect email or password',401)
        m=one(c,'SELECT org FROM memberships WHERE user_id=? ORDER BY CASE WHEN org=? THEN 0 ELSE 1 END,org LIMIT 1',(u['id'],u['org']))
        if not m:fail('No active branch membership',403)
        if not LOGIN_EMAIL_REQUIRED:return response_login(c,u['id'],m['org'])
        if not mail_ready():mail_unavailable()
        # Only correct credentials can request a code. A completed sign-in is
        # not subject to the one-minute resend cooldown.
        stamp=now()
        minute=(datetime.datetime.now(datetime.timezone.utc)-datetime.timedelta(minutes=1)).isoformat()
        window=(datetime.datetime.now(datetime.timezone.utc)-datetime.timedelta(minutes=15)).isoformat()
        if one(c,'SELECT challenge_hash FROM login_verifications WHERE user_id=? AND used IS NULL AND expires>? AND created>?',(u['id'],stamp,minute)):
            fail('A sign-in code was just requested. Check your inbox or try again after one minute.',429)
        if one(c,'SELECT COUNT(*) AS n FROM login_verifications WHERE user_id=? AND created>?',(u['id'],window))['n']>=10:
            fail('Too many verification emails requested. Please try again in 15 minutes.',429)
        challenge=secrets.token_urlsafe(32);digest=hash_token(challenge)
        code=f'{secrets.randbelow(100_000_000):08d}'
        expires=(datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(minutes=15)).isoformat()
        c.execute('UPDATE login_verifications SET used=? WHERE user_id=? AND used IS NULL',(stamp,u['id']))
        c.execute('INSERT INTO login_verifications(challenge_hash,user_id,password_hash,code_hash,expires,created) VALUES(?,?,?,?,?,?)',(digest,u['id'],u['password'],hash_token(challenge+':'+code),expires,stamp))
        if not enqueue(c,None,u['email'],'Your ReStock AI sign-in code',
            'Your ReStock AI verification code is: '+code+'\n\nEnter this code on the sign-in page within 15 minutes. It can only be used once. Do not share this code. If you did not request it, ignore this email.','login:'+digest):
            fail('Email sign-in verification is temporarily unavailable.',503)
        # An old browser session must not be mistaken for the new sign-in.
        if req.cookies.get(COOKIE):
            c.execute('DELETE FROM sessions WHERE token=?',(hash_token(req.cookies[COOKIE]),))
    # Deliver after commit: no database lock held during network I/O.
    from .worker import deliver_event,delivery_state
    delivery=deliver_event('login:'+digest) if AUTH_MAIL_DIRECT else delivery_state('login:'+digest)
    r=JSONResponse({'login_verification_required':True,'challenge':challenge,'expires_minutes':15,'delivery':delivery,
                    'message':delivery['message']})
    r.delete_cookie(COOKIE,path='/',secure=SECURE,httponly=True,samesite='lax')
    return r

@app.post('/api/login/delivery')
def login_delivery(d:dict=Body(...)):
    # The high-entropy challenge is returned only after a valid password.
    # Never allow diagnostics or resend by email address alone.
    challenge=val(d,'challenge',128);digest=hash_token(challenge)
    with connect() as c:
        r=one(c,'SELECT v.*,u.password FROM login_verifications v JOIN users u ON u.id=v.user_id WHERE v.challenge_hash=?',(digest,))
        if not r or r['used'] is not None or r['expires']<=now() or r['password_hash']!=r['password'] or r['failures']>=5:
            fail('Verification expired. Sign in again.',401)
        if not one(c,'SELECT 1 AS present FROM memberships WHERE user_id=? LIMIT 1',(r['user_id'],)):
            fail('No active branch membership',403)
    from .worker import deliver_event,delivery_state
    # No new token generated; already acknowledged messages cannot be resent here.
    if AUTH_MAIL_DIRECT:return deliver_event('login:'+digest,retry_failed=True)
    return delivery_state('login:'+digest)

@app.post('/api/login/verify')
def login_verify(d:dict=Body(...)):
    challenge=val(d,'challenge',128);code=val(d,'code',8)
    if not re.fullmatch(r'[0-9]{8}',code):fail('Enter the eight-digit verification code')
    error=None
    with connect() as c:
        lock_org(c,0)
        r=one(c,'SELECT v.*,u.password,u.org FROM login_verifications v JOIN users u ON u.id=v.user_id WHERE v.challenge_hash=?',(hash_token(challenge),))
        if not r or r['used'] is not None or r['expires']<=now() or r['failures']>=5 or r['password_hash']!=r['password']:
            fail('Verification expired or no longer valid. Sign in again to request a new code.',401)
        if not secrets.compare_digest(r['code_hash'],hash_token(challenge+':'+code)):
            attempts=r['failures']+1
            c.execute('UPDATE login_verifications SET failures=?,used=? WHERE challenge_hash=?',(attempts,now() if attempts>=5 else None,r['challenge_hash']))
            error='Incorrect verification code.' if attempts<5 else 'Too many incorrect codes. Sign in again to request a new code.'
        else:
            m=one(c,'SELECT org FROM memberships WHERE user_id=? ORDER BY CASE WHEN org=? THEN 0 ELSE 1 END,org LIMIT 1',(r['user_id'],r['org']))
            if not m:fail('No active branch membership',403)
            c.execute('UPDATE login_verifications SET used=? WHERE challenge_hash=?',(now(),r['challenge_hash']))
            return response_login(c,r['user_id'],m['org'])
    # Persist failed attempts before raising the HTTP error.
    fail(error,401)

@app.post('/api/demo')
def demo():
    with connect() as c:
        c.execute('BEGIN IMMEDIATE')
        org=create_org(c,'Green Basket · demo',1)
        uid=c.execute('INSERT INTO users(org,email,name,password) VALUES(?,?,?,?)',(org,secrets.token_hex(12)+'@demo.invalid','Demo owner',hashpass(secrets.token_urlsafe(20)))).lastrowid
        add_member(c,uid,org,'owner');seed(c,org);return response_login(c,uid,org)
@app.post('/api/logout')
def logout(req:Request):
    t=req.cookies.get(COOKIE)
    if t:
        with connect() as c:c.execute('DELETE FROM sessions WHERE token=?',(hashlib.sha256(t.encode()).hexdigest(),))
    r=JSONResponse({'ok':True});r.delete_cookie(COOKIE);return r
@app.get('/api/me')
def me(u=Depends(user)):return u
@app.get('/api/live')
def live():return {'status':'ok'}
@app.get('/api/health')
def health():
    try:
        with connect() as c:one(c,'SELECT 1 AS ready')
    except Exception:return JSONResponse({'status':'unavailable'},503)
    return {'status':'ok','database':'postgresql' if IS_PG else 'sqlite','forecast_model':(ROOT/'models'/'forecast.joblib').exists(),'vision_model':all((ROOT/'models'/name).is_file() for name in ('vision.joblib','vision_rf.joblib','vision_cnn.npz','vision_transfer.onnx','vision_transfer_heads.npz','vision_transfer_meta.json','vision_condition_spatial.npz','vision_identity_spatial.npz','vision_spatial_policy.json','vision_identity_mlp.npz','vision_identity_policy.json','vision_wide_heads.npz','vision_wide_meta.json','vision_produce_heads.npz','vision_produce_meta.json','vision_detector.onnx')),'ocr':bool(shutil.which('tesseract'))}
@app.get('/api/public-config')
def public_config():return {'production':PRODUCTION,'demo_enabled':not DEMO_DISABLED,'registration':REGISTRATION,'verification_available':mail_ready(),'login_verification_required':LOGIN_EMAIL_REQUIRED,'mail_transport':MAIL_TRANSPORT,'auth_mail_direct':AUTH_MAIL_DIRECT}
def productlist(c,u):
    return rows(c,"""SELECT p.*,COALESCE(SUM(b.qty),0) stock,COALESCE(SUM(CASE WHEN b.expiry IS NULL OR b.expiry>? THEN b.qty ELSE 0 END),0) usable FROM products p LEFT JOIN batches b ON b.product=p.id AND b.org=p.org WHERE p.org=? GROUP BY p.id ORDER BY p.name""",(today(),u['org']))
def batchlist(c,u):
    return rows(c,"""SELECT b.*,p.name,p.sku,p.unit,p.price,p.shelf,d.price markdown FROM batches b JOIN products p ON b.product=p.id LEFT JOIN discounts d ON d.batch=b.id AND d.org=b.org WHERE b.org=? ORDER BY b.expiry IS NULL,b.expiry,b.id""",(u['org'],))
@app.get('/api/inventory')
def inventory(u=Depends(user)):
    with connect() as c:return {'products':productlist(c,u),'batches':batchlist(c,u)}
@app.post('/api/products')
def addproduct(d:dict,u=Depends(user)):
    owner(u)
    with connect() as c:
        lock_org(c,u['org'])
        try:
            pid=c.execute('INSERT INTO products(org,sku,name,category,unit,cost,price,lead,safety,shelf,created) VALUES(?,?,?,?,?,?,?,?,?,?,?)',(u['org'],val(d,'sku',64),val(d,'name'),val(d,'category'),val(d,'unit',20,'unit'),num(d,'cost'),num(d,'price'),int(num(d,'lead',1,60,2)),num(d,'safety',0,100000,5),int(num(d,'shelf',1,3650,7)),today())).lastrowid
        except IntegrityError:fail('SKU already exists',409)
        audit(c,u,'Product created',pid);return {'id':pid}
@app.patch('/api/products/{pid}')
def editproduct(pid:int,d:dict,u=Depends(user)):
    owner(u)
    with connect() as c:
        lock_org(c,u['org'])
        p=get_owned(c,'products',pid,u);p.update(d)
        c.execute('UPDATE products SET name=?,category=?,cost=?,price=?,lead=?,safety=?,shelf=? WHERE id=? AND org=?',(val(p,'name'),val(p,'category'),num(p,'cost'),num(p,'price'),int(num(p,'lead',1,60)),num(p,'safety'),int(num(p,'shelf',1,3650)),pid,u['org']));audit(c,u,'Product updated',pid)
    return {'ok':True}
def receive_batch(c,u,d):
    p=get_owned(c,'products',intid(d,'product'),u);exp=dateval(d.get('expiry'),True);q=num(d,'qty',0.001);cost=num(d,'cost',default=p['cost'])
    if exp and exp<=today():fail('Cannot receive expired batch')
    try:return c.execute('INSERT INTO batches(org,product,lot,qty,received,cost,expiry,created) VALUES(?,?,?,?,?,?,?,?)',(u['org'],p['id'],val(d,'lot',64),q,q,cost,exp,now())).lastrowid
    except IntegrityError:fail('Batch number already exists for this SKU',409)
@app.post('/api/batches')
def addbatch(d:dict,u=Depends(user)):
    with connect() as c:
        lock_org(c,u['org'])
        i=receive_batch(c,u,d);audit(c,u,'Stock received',i);return {'id':i}
def perform_sale(c,u,d):
    p=get_owned(c,'products',intid(d,'product'),u);q=num(d,'qty',.001)
    batches=rows(c,'SELECT b.*,d.price markdown FROM batches b LEFT JOIN discounts d ON d.batch=b.id AND d.org=b.org WHERE b.org=? AND b.product=? AND b.qty>0 AND (b.expiry IS NULL OR b.expiry>?) ORDER BY b.expiry IS NULL,b.expiry,b.id',(u['org'],p['id'],today()))
    if sum(b['qty'] for b in batches)+1e-7<q:fail('Not enough non-expired stock',409)
    remaining=q;amount=0;alloc=[]
    for b in batches:
        n=min(remaining,b['qty']);price=min(p['price'],b['markdown']) if b['markdown'] is not None else p['price']
        if n<=0:continue
        c.execute('UPDATE batches SET qty=ROUND(qty-?,3) WHERE id=?',(n,b['id']));c.execute('INSERT INTO sales(org,product,batch,qty,price,cost,day,created) VALUES(?,?,?,?,?,?,?,?)',(u['org'],p['id'],b['id'],n,price,b['cost'],today(),now()));amount+=n*price;alloc.append({'lot':b['lot'],'qty':n,'price':price});remaining-=n
        if remaining<.00001:break
    audit(c,u,'Sale recorded',f"{p['name']} × {q}");return {'amount':round(amount,2),'allocations':alloc}
@app.post('/api/sales')
def sale(d:dict,u=Depends(user)):
    with connect() as c:
        lock_org(c,u['org']);return perform_sale(c,u,d)
@app.post('/api/sales/basket')
def sale_basket(d:dict,u=Depends(user)):
    request_id=val(d,'request_id',128);items=d.get('items')
    if not isinstance(items,list) or not 1<=len(items)<=50:fail('Provide 1–50 basket line items')
    if any(not isinstance(x,dict) for x in items):fail('Invalid basket')
    items=[{'product':intid(x,'product'),'qty':num(x,'qty',.001)} for x in items]
    digest=hash_token(json.dumps(items,sort_keys=True));event='basket:'+request_id
    with connect() as c:
        lock_org(c,u['org'])
        old=one(c,'SELECT request_hash,response FROM idempotency WHERE org=? AND event_key=?',(u['org'],event))
        if old:
            if old['request_hash']!=digest:fail('Basket ID reused for different items',409)
            return json.loads(old['response'])
        lines=[]
        for item in items:
            p=get_owned(c,'products',item['product'],u);r=perform_sale(c,u,item)
            lines.append({'name':p['name'],'sku':p['sku'],'unit':p['unit'],'qty':item['qty'],**r})
        total=round(sum(x['amount'] for x in lines),2)
        rid=c.execute('INSERT INTO receipts(org,user_id,total,lines,day,created) VALUES(?,?,?,?,?,?)',(u['org'],u['id'],total,json.dumps(lines),today(),now())).lastrowid
        response={'receipt':rid,'total':total,'items':lines,'day':today()}
        c.execute('INSERT INTO idempotency(org,event_key,request_hash,response,created) VALUES(?,?,?,?,?)',(u['org'],event,digest,json.dumps(response),now()))
        audit(c,u,'Basket receipt created',f'#{rid}');return response
@app.get('/api/receipts')
def receipts(u=Depends(user)):
    with connect() as c:
        data=rows(c,'SELECT id,total,lines,day,created FROM receipts WHERE org=? ORDER BY id DESC LIMIT 100',(u['org'],))
        for d in data:d['lines']=json.loads(d['lines'])
        return data
@app.get('/api/sales')
def sales(u=Depends(user)):
    with connect() as c:return rows(c,'SELECT s.*,p.name,p.unit,b.lot FROM sales s JOIN products p ON p.id=s.product JOIN batches b ON b.id=s.batch WHERE s.org=? ORDER BY s.id DESC LIMIT 500',(u['org'],))
@app.post('/api/history/import')
async def importhistory(file:UploadFile=File(...),u=Depends(user)):
    owner(u);raw=await file.read(5_000_001)
    if len(raw)>5_000_000:fail('CSV limit 5 MB')
    return await run_in_threadpool(import_history_batch,raw,u)

def import_history_batch(raw,u):
    # Validate the whole file before taking a database lock.
    try:reader=csv.DictReader(io.StringIO(raw.decode('utf-8-sig')),strict=True)
    except UnicodeDecodeError:fail('Use UTF-8 CSV')
    entries=[];seen=set();cutoff=today()
    try:
        if not reader.fieldnames or not {'sku','date','quantity'}.issubset(reader.fieldnames):
            fail('Expected sku,date,quantity columns')
        if len(reader.fieldnames)!=len(set(reader.fieldnames)):
            fail('Duplicate CSV column names')
        for r in reader:
            if len(entries)>=50000:fail('Maximum 50,000 rows per import')
            if None in r or not isinstance(r.get('sku'),str) or not r['sku'].strip():
                fail(f'Invalid SKU or CSV columns on line {reader.line_num}')
            sku=r['sku'];day=dateval(r['date']);q=num(r,'quantity',0)
            if day>=cutoff:fail('Historical dates must precede today')
            key=(sku,day)
            if key in seen:fail('Duplicate SKU/date; aggregate daily sales first')
            seen.add(key);entries.append((sku,day,q))
    except csv.Error:fail('Malformed CSV data')
    # All rows in one transaction; keep branch permissions and atomic upsert semantics.
    org=u['org'];skus=sorted({entry[0] for entry in entries});ids={}
    with connect() as c:
        lock_org(c,org)
        for start in range(0,len(skus),200):
            chunk=skus[start:start+200]
            placeholders=','.join('?' for _ in chunk)
            for p in rows(c,'SELECT id,sku FROM products WHERE org=? AND sku IN ('+placeholders+')',(org,*chunk)):
                ids[p['sku']]=p['id']
        for sku in skus:
            if sku not in ids:fail('Unknown SKU: '+sku)
        for start in range(0,len(entries),200):
            chunk=entries[start:start+200]
            sql='INSERT INTO history(org,product,day,qty) VALUES '+','.join('(?,?,?,?)' for _ in chunk)
            sql+=' ON CONFLICT(org,product,day) DO UPDATE SET qty=excluded.qty'
            params=tuple(v for sku,day,q in chunk for v in (org,ids[sku],day,q))
            c.execute(sql,params)
        audit(c,u,'Historical sales imported',len(entries))
    return {'imported':len(entries)}
FORECAST=None
def predict(c,u,p,horizon=7):
    global FORECAST
    hist=rows(c,"""SELECT day,SUM(qty) qty FROM (SELECT day,qty FROM history WHERE org=? AND product=? UNION ALL SELECT day,SUM(qty) FROM sales s WHERE org=? AND product=? AND day<? AND NOT EXISTS (SELECT 1 FROM history h WHERE h.org=s.org AND h.product=s.product AND h.day=s.day) GROUP BY day) GROUP BY day ORDER BY day""",(u['org'],p['id'],u['org'],p['id'],today()))
    # Missing observations are unknown, not assumed zero; use latest contiguous observations.
    contiguous=[]
    for row in hist:
        if contiguous and (datetime.date.fromisoformat(row['day'])-datetime.date.fromisoformat(contiguous[-1]['day'])).days!=1:contiguous=[]
        contiguous.append(row)
    a=[x['qty'] for x in contiguous];fresh=bool(contiguous and contiguous[-1]['day']==dayplus(-1))
    if not fresh or len(a)<7:return {'product':p['id'],'name':p['name'],'status':'insufficient','history':hist[-60:],'forecast':[],'method':'Need ≥7 consecutive recorded daily totals ending yesterday (include explicit zero days).','stock':p.get('usable',0)}
    if FORECAST is None and (ROOT/'models'/'forecast.joblib').exists():FORECAST=joblib.load(ROOT/'models'/'forecast.joblib')
    chosen=metadata().get('forecast',{});use_ml=len(a)>=28 and FORECAST is not None and not chosen.get('baseline_beats_selected',False)
    method=FORECAST['name']+' · transfer model' if use_ml else '7-day moving average'
    local=local_candidate(tuple(a[-180:]),contiguous[-1]['day']) if len(a)>=70 and not u.get('demo') else None
    fitted,validation=local if local else (None,None)
    if local:
        method=validation['selected'];use_ml=False
    predictions=[];series=a[:]; total=0
    for i in range(horizon):
        dt=datetime.date.fromisoformat(dayplus(i))
        if fitted is not None:
            x,s=features(series,dt);v=max(0,min(float(fitted.predict([x])[0])*s,max(series[-28:])*3+1))
        elif use_ml:
            x,s=features(series,dt);v=float(FORECAST['model'].predict([x])[0])*s
            v=max(0,min(v, max(series[-28:])*3+1))
        else:v=float(np.mean(series[-7:]))
        v=round(v,2);series.append(v);total+=v;predictions.append({'day':dt.isoformat(),'qty':v})
    return {'product':p['id'],'name':p['name'],'status':'ready','history':hist[-60:],'forecast':predictions,'method':method,'stock':p.get('usable',0),'total':round(total,2),'days':len(a),'local_validation':validation}
def plan(c,u):
    products=productlist(c,u);batches=batchlist(c,u);result=[];risk=[]
    for p in products:
        # Cover the entire supported supplier lead time (up to 60 days).
        # Capping at 30 silently underestimates longer lead-time demand.
        f=predict(c,u,p,max(7,p['lead']+7))
        if f['status']!='ready':
            if p['usable']<=p['safety']:result.append({'product':p['id'],'name':p['name'],'qty':0,'cost':0,'reason':'Low stock; forecast unavailable — review manually','status':'manual','stock':p['usable']})
            continue
        incoming=one(c,"SELECT COALESCE(SUM(qty),0) q FROM orders WHERE org=? AND product=? AND status='ordered' AND expected<=?",(u['org'],p['id'],dayplus(p['lead'])))['q']
        due=[b for b in batches if b['product']==p['id'] and b['qty']>0 and (not b['expiry'] or b['expiry']>dayplus(p['lead']))]
        usable=sum(b['qty'] for b in due);demand=sum(x['qty'] for x in f['forecast'][:p['lead']+1])
        cap=sum(x['qty'] for x in f['forecast'][:min(p['shelf'],len(f['forecast']))])
        q=round(max(0,min(demand+p['safety']-usable-incoming,max(0,cap-usable-incoming))),2)
        if q>0:result.append({'product':p['id'],'name':p['name'],'qty':q,'cost':round(q*p['cost'],2),'reason':f"Forecast {demand:.1f} during lead time; {usable:.1f} surviving stock, {incoming:.1f} inbound; shelf-life cap applied",'status':'recommended','stock':p['usable']})
        ahead=0
        for b in [b for b in batches if b['product']==p['id'] and b['qty']>0 and b['expiry']]:
            days=(datetime.date.fromisoformat(b['expiry'])-datetime.date.fromisoformat(today())).days
            if days<=0:expected=0
            else:
                projected=sum(x['qty'] for x in f['forecast'][:days]);expected=max(0,projected-ahead)
            at=max(0,b['qty']-expected);ahead+=b['qty'] if days>0 else 0
            if at>.01 and days<=len(f['forecast']):
                discount=0 if days<=0 else 25 if days<=2 else 15 if days<=5 else 10
                price=round(max(b['cost'],p['price']*(1-discount/100)),2)
                risk.append({'batch':b['id'],'product':p['id'],'name':p['name'],'lot':b['lot'],'days':days,'qty':b['qty'],'at_risk':round(at,2),'risk':round(at/b['qty']*100),'price':min(price,p['price']),'discount':round(max(0,100*(1-price/max(p['price'],.01)))),'action':'Remove expired stock' if days<=0 else 'Inspect and review markdown/donation','expiry':b['expiry']})
    return sorted(result,key=lambda x:x['cost'],reverse=True),sorted(risk,key=lambda x:(x['days'],-x['risk']))
@app.get('/api/forecast/{pid}')
def forecast(pid:int,u=Depends(user)):
    with connect() as c:
        p=next((p for p in productlist(c,u) if p['id']==pid),None)
        if not p:fail('Product not found',404)
        return predict(c,u,p)
@app.get('/api/intelligence')
def intelligence(u=Depends(user)):
    with connect() as c:
        rec,risk=plan(c,u);return {'restock':rec,'risk':risk}
@app.post('/api/waste')
def waste(d:dict,u=Depends(user)):
    with connect() as c:
        lock_org(c,u['org']);b=get_owned(c,'batches',intid(d,'batch'),u);q=num(d,'qty',.001)
        if q>b['qty']:fail('Quantity exceeds batch stock',409)
        c.execute('UPDATE batches SET qty=ROUND(qty-?,3) WHERE id=?',(q,b['id']));c.execute('INSERT INTO waste(org,batch,qty,cost,reason,created) VALUES(?,?,?,?,?,?)',(u['org'],b['id'],q,b['cost'],val(d,'reason',200),now()));audit(c,u,'Waste recorded',f"{b['lot']} × {q}")
    return {'ok':True}
@app.get('/api/waste')
def wastes(u=Depends(user)):
    with connect() as c:return rows(c,'SELECT w.*,p.name,p.unit,b.lot FROM waste w JOIN batches b ON b.id=w.batch JOIN products p ON p.id=b.product WHERE w.org=? ORDER BY w.id DESC',(u['org'],))
@app.post('/api/discount')
def discount(d:dict,u=Depends(user)):
    owner(u)
    if d.get('confirmed') is not True:fail('Confirm physical inspection and markdown approval')
    with connect() as c:
        lock_org(c,u['org'])
        b=get_owned(c,'batches',intid(d,'batch'),u);p=get_owned(c,'products',b['product'],u)
        if b['expiry'] and b['expiry']<=today():fail('Expired products cannot be discounted')
        if b['qty']<=0:fail('No stock remains')
        price=num(d,'price',0.01,p['price'])
        if price<b['cost']:fail('Price below batch purchase cost; review manually')
        c.execute('INSERT INTO discounts(org,batch,price,created) VALUES(?,?,?,?) ON CONFLICT(org,batch) DO UPDATE SET price=excluded.price,created=excluded.created',(u['org'],b['id'],price,now()));audit(c,u,'Markdown approved',f"{b['lot']} @ {price}")
    return {'ok':True}
@app.get('/api/suppliers')
def suppliers(u=Depends(user)):
    with connect() as c:return {'suppliers':rows(c,'SELECT * FROM suppliers WHERE org=? ORDER BY name',(u['org'],)),'orders':rows(c,'SELECT o.*,s.name supplier_name,p.name product_name FROM orders o JOIN suppliers s ON s.id=o.supplier JOIN products p ON p.id=o.product WHERE o.org=? ORDER BY o.id DESC',(u['org'],))}
@app.post('/api/suppliers')
def addsupplier(d:dict,u=Depends(user)):
    owner(u)
    with connect() as c:
        lock_org(c,u['org'])
        i=c.execute('INSERT INTO suppliers(org,name,email,phone,lead,notes) VALUES(?,?,?,?,?,?)',(u['org'],val(d,'name'),str(d.get('email',''))[:160],str(d.get('phone',''))[:40],int(num(d,'lead',1,60)),str(d.get('notes',''))[:500])).lastrowid;audit(c,u,'Supplier added',i);return {'id':i}
@app.post('/api/orders')
def order(d:dict,u=Depends(user)):
    owner(u)
    with connect() as c:
        lock_org(c,u['org'])
        p=get_owned(c,'products',intid(d,'product'),u);s=get_owned(c,'suppliers',intid(d,'supplier'),u);expected=dateval(d.get('expected'))
        if expected<today():fail('Expected delivery cannot be in the past')
        i=c.execute('INSERT INTO orders(org,supplier,product,qty,cost,expected,status,created) VALUES(?,?,?,?,?,?,?,?)',(u['org'],s['id'],p['id'],num(d,'qty',.001),num(d,'cost',default=p['cost']),expected,'ordered',now())).lastrowid;audit(c,u,'Purchase order created',i);return {'id':i}
@app.post('/api/orders/{oid}/receive')
def receive(oid:int,d:dict,u=Depends(user)):
    with connect() as c:
        lock_org(c,u['org']);o=get_owned(c,'orders',oid,u)
        if o['status']!='ordered':fail('Order already finalized',409)
        b=receive_batch(c,u,{'product':o['product'],'qty':o['qty'],'cost':o['cost'],'lot':d.get('lot'),'expiry':d.get('expiry')});c.execute("UPDATE orders SET status='received',received=? WHERE id=?",(today(),oid));audit(c,u,'Order received',oid);return {'batch':b}
@app.post('/api/orders/{oid}/cancel')
def cancelorder(oid:int,u=Depends(user)):
    owner(u)
    with connect() as c:
        lock_org(c,u['org'])
        o=get_owned(c,'orders',oid,u)
        if o['status']!='ordered':fail('Order already finalized')
        c.execute("UPDATE orders SET status='cancelled' WHERE id=?",(oid,));audit(c,u,'Order cancelled',oid)
    return {'ok':True}
@app.get('/api/donations')
def donations(u=Depends(user)):
    with connect() as c:return rows(c,'SELECT d.*,p.name,p.unit,b.lot,b.expiry FROM donations d JOIN batches b ON b.id=d.batch JOIN products p ON p.id=b.product WHERE d.org=? ORDER BY d.id DESC',(u['org'],))
@app.post('/api/donations')
def donation(d:dict,u=Depends(user)):
    if d.get('confirmed') is not True:fail('Confirm manual eligibility / safe handling before listing')
    with connect() as c:
        lock_org(c,u['org'])
        b=get_owned(c,'batches',intid(d,'batch'),u);q=num(d,'qty',.001)
        if b['expiry'] and b['expiry']<=today():fail('Expired product cannot be donated')
        if q>b['qty']:fail('Quantity exceeds available stock')
        i=c.execute('INSERT INTO donations(org,batch,qty,partner,contact,status,created) VALUES(?,?,?,?,?,?,?)',(u['org'],b['id'],q,val(d,'partner'),str(d.get('contact',''))[:160],'planned',now())).lastrowid;audit(c,u,'Donation planned',i);return {'id':i}
@app.post('/api/donations/{did}/complete')
def completedonation(did:int,d:dict,u=Depends(user)):
    if d.get('confirmed') is not True:fail('Confirm manual safety and handover')
    with connect() as c:
        lock_org(c,u['org']);dn=get_owned(c,'donations',did,u);b=get_owned(c,'batches',dn['batch'],u)
        if dn['status']!='planned' or dn['qty']>b['qty'] or (b['expiry'] and b['expiry']<=today()):fail('Donation no longer eligible',409)
        c.execute('UPDATE batches SET qty=ROUND(qty-?,3) WHERE id=?',(dn['qty'],b['id']));c.execute("UPDATE donations SET status='completed' WHERE id=?",(did,));audit(c,u,'Donation completed',did)
    return {'ok':True}
@app.get('/api/dashboard')
def dashboard(u=Depends(user)):
    with connect() as c:
        p=productlist(c,u);b=batchlist(c,u);rec,risk=plan(c,u)
        sale=one(c,'SELECT COALESCE(SUM(qty*price),0) revenue,COALESCE(SUM(qty*(price-cost)),0) gross FROM sales WHERE org=? AND day=?',(u['org'],today()))
        w=one(c,'SELECT COALESCE(SUM(qty*cost),0) value FROM waste WHERE org=?',(u['org'],))
        hist_product=one(c,'SELECT p.id,p.name,p.unit FROM products p JOIN history h ON h.product=p.id AND h.org=p.org WHERE p.org=? GROUP BY p.id ORDER BY COUNT(h.id) DESC,p.id LIMIT 1',(u['org'],))
        hist=rows(c,'SELECT day,qty FROM history WHERE org=? AND product=? ORDER BY day DESC LIMIT 14',(u['org'],hist_product['id'])) if hist_product else []
        sales_daily=rows(c,'SELECT day,SUM(qty*price) revenue,SUM(qty*(price-cost)) gross FROM sales WHERE org=? GROUP BY day ORDER BY day DESC LIMIT 30',(u['org'],))
        return {'products':len(p),'stock_value':round(sum(x['qty']*x['cost'] for x in b),2),'revenue':round(sale['revenue'],2),'gross':round(sale['gross'],2),'expiry':sum(1 for x in b if x['qty']>0 and x['expiry'] and x['expiry']<=dayplus(7)),'low':sum(1 for x in p if x['usable']<=x['safety']),'waste_cost':round(w['value'],2),'restock':rec,'risk':risk,'history':list(reversed(hist)),'history_product':hist_product,'sales_daily':list(reversed(sales_daily)),'recent':rows(c,'SELECT action,detail,created FROM audit WHERE org=? ORDER BY id DESC LIMIT 9',(u['org'],))}
@app.get('/api/model-metrics')
def metrics(u=Depends(user)):return metadata()
async def readimage(file):
    raw=await file.read(8_000_001)
    if len(raw)>8_000_000:fail('Image size limit 8 MB')
    try:
        img=Image.open(io.BytesIO(raw));img.verify();img=Image.open(io.BytesIO(raw))
        if img.width*img.height>25_000_000:fail('Image dimensions too large')
        return ImageOps.exif_transpose(img).convert('RGB')
    except HTTPException:raise
    except:fail('Unsupported or corrupt image')
@app.post('/api/vision')
async def vision(file:UploadFile=File(...),fruit:str='auto',model:str='auto',u=Depends(user)):
    from .vision import run_inspection,InvalidScan
    img=await readimage(file)
    try:
        result=await run_in_threadpool(run_inspection,img,fruit,model)
    except InvalidScan as exc:
        fail(str(exc))
    except TimeoutError as exc:
        fail(str(exc),429)
    except Exception:
        import logging
        logging.getLogger(__name__).exception('Visual model inference failed')
        fail('Inspection unavailable: one or more required models failed. No fresh-looking decision was issued.',503)
    # Preserve the existing production DB schema. NULL means the system abstained;
    # earlier records were generated under the previous single-model policy.
    with connect() as c:
        c.execute('INSERT INTO scans(org,fruit,result,confidence,created) VALUES(?,?,?,?,?)',
                  (u['org'],result.get('identified_produce',fruit) if fruit=='auto' else fruit,result['result'],result['confidence'],now()))
        audit(c,u,'Produce inspected',f"{fruit}: {result['result']} ({result['decision_policy']})")
    return result

# Kept separate from the lightweight liveness/readiness endpoints so database
# readiness never falsely claims that the trained assets have executed.
from functools import lru_cache
@lru_cache(maxsize=1)
def cached_model_smoke():
    from .vision import model_smoke
    return model_smoke()
MODEL_PROBE_LOCK=threading.Lock()
@app.get('/api/model-health')
def inference_health():
    from .produce_vision import POLICY_VERSION
    with MODEL_PROBE_LOCK:
        models=cached_model_smoke()
    ok=all(models.get(k) is True for k in ('mlp','rf','cnn','forecast','transfer'))
    return JSONResponse({'status':'ok' if ok else 'unavailable',
                         'version':app.version,'policy':POLICY_VERSION,
                         'execution_probe':models,
                         'note':'Execution probe only; not a measure of field accuracy.'},
                        status_code=200 if ok else 503)
@app.get('/api/vision')
def visionstatus(u=Depends(user)):
    with connect() as c:return {'metrics':metadata().get('vision',{}),'scans':rows(c,'SELECT * FROM scans WHERE org=? ORDER BY id DESC LIMIT 50',(u['org'],))}
@app.post('/api/ocr')
async def ocr(file:UploadFile=File(...),u=Depends(user)):
    img=await readimage(file)
    if not shutil.which('tesseract'):fail('Install Tesseract OCR and add it to PATH',503)
    with tempfile.TemporaryDirectory() as td:
        img.thumbnail((2000,2000));path=Path(td)/'label.png';img.save(path)
        try:p=subprocess.run(['tesseract',str(path),'stdout','--psm','6'],capture_output=True,text=True,timeout=20)
        except subprocess.TimeoutExpired:fail('OCR timed out; use a clearer crop')
    if p.returncode:fail('OCR failed; try another image')
    return {'text':p.stdout.strip()[:3000],'date_candidates':re.findall(r'\b(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})\b',p.stdout),'warning':'Confirm the exact date, batch and product before receiving stock.'}
@app.post('/api/copilot')
def copilot(d:dict,u=Depends(user)):
    q=val(d,'question',500).lower()
    with connect() as c:
        rec,risk=plan(c,u);p=productlist(c,u);b=batchlist(c,u)
        if any(k in q for k in ('restock','purchase','order','buy','stockout')):
            reply='Restock review: '+('; '.join(f"{x['name']}: {x['qty']} units ({x['reason']})" for x in rec[:5]) or 'No automatic recommendations. Add complete sales history or check stock thresholds.')
        elif any(k in q for k in ('expiry','expire','waste','discount','donat')):
            soon=[x for x in b if x['qty']>0 and x['expiry'] and x['expiry']<=dayplus(7)]
            reply='Expiry review: '+('; '.join(f"{x['name']} / {x['lot']} — {x['qty']} {x['unit']}, expires {x['expiry']}" for x in soon[:8]) or 'No batches due within seven days.')+'. Inspect manually before sale or donation.'
        elif any(k in q for k in ('profit','sales','revenue','money')):
            s=one(c,'SELECT COALESCE(SUM(qty*price),0) revenue,COALESCE(SUM(qty*(price-cost)),0) gross FROM sales WHERE org=? AND day=?',(u['org'],today()))
            reply=f"Today's recorded revenue is ₹{s['revenue']:.2f}; gross profit before overheads is ₹{s['gross']:.2f}. Imported quantity-only history has no revenue data."
        elif any(k in q for k in ('inventory','stock','product')):
            reply='Current inventory: '+('; '.join(f"{x['name']}: {x['usable']:.2f} {x['unit']} usable" for x in p[:10]) or 'No products yet.')
        else:reply='I can answer questions about restocking, current stock, expiry, waste and recorded revenue. Try “What should I restock?”'
        return {'answer':reply,'engine':'Grounded intent routing + live database; no external LLM','source':'Current organization records'}
@app.get('/api/audit')
def auditlog(u=Depends(user)):
    owner(u)
    with connect() as c:return rows(c,'SELECT action,detail,created FROM audit WHERE org=? ORDER BY id DESC LIMIT 300',(u['org'],))
@app.get('/api/staff')
def staff(u=Depends(user)):
    owner(u)
    with connect() as c:return rows(c,'SELECT u.id,u.name,u.email,m.role FROM users u JOIN memberships m ON m.user_id=u.id WHERE m.org=?',(u['org'],))
@app.post('/api/staff')
def addstaff(d:dict,u=Depends(user)):
    if PRODUCTION:fail('Use secure staff invitations in production',403)
    owner(u);email=val(d,'email',160).lower();pw=val(d,'password',128)
    if len(pw)<10 or not re.fullmatch(r'[^\s@]+@[^\s@]+\.[^\s@]+',email):fail('Valid email and 10+ character password required')
    with connect() as c:
        lock_org(c,u['org'])
        try:i=c.execute("INSERT INTO users(org,email,name,password,role) VALUES(?,?,?,?,'employee')",(u['org'],email,val(d,'name'),hashpass(pw))).lastrowid
        except IntegrityError:fail('Email already registered',409)
        add_member(c,i,u['org'],'employee');audit(c,u,'Employee added',i)
    return {'id':i}
@app.get('/api/export/{kind}')
def export(kind:str,branch:int|None=None,u=Depends(user)):
    if branch is not None and branch!=u['org']:fail('Branch changed; refresh page',409)
    with connect() as c:
        if kind=='inventory':data=batchlist(c,u)
        elif kind=='sales':data=rows(c,'SELECT s.*,p.name FROM sales s JOIN products p ON p.id=s.product WHERE s.org=? ORDER BY day',(u['org'],))
        elif kind=='history':data=rows(c,'SELECT p.sku,h.day date,h.qty quantity FROM history h JOIN products p ON p.id=h.product WHERE h.org=? ORDER BY h.day',(u['org'],))
        elif kind=='waste':data=rows(c,'SELECT w.*,p.name FROM waste w JOIN batches b ON b.id=w.batch JOIN products p ON p.id=b.product WHERE w.org=?',(u['org'],))
        else:fail('Unknown export',404)
    stream=io.StringIO()
    if data:
        wr=csv.DictWriter(stream,fieldnames=list(data[0]));wr.writeheader()
        for row in data:wr.writerow({k:("'"+v if isinstance(v,str) and v[:1] in ('=','+','-','@','\t','\r') else v) for k,v in row.items()})
    return StreamingResponse(iter([stream.getvalue()]),media_type='text/csv',headers={'Content-Disposition':f'attachment; filename="restock-{kind}.csv"'})
@app.get('/api/branches')
def branch_list(u=Depends(user)):
    with connect() as c:return rows(c,'SELECT o.id,o.name,m.role,b.location,b.root_org FROM memberships m JOIN orgs o ON o.id=m.org JOIN branches b ON b.org=o.id WHERE m.user_id=? ORDER BY o.name',(u['id'],))
@app.post('/api/branches')
def branch_create(d:dict,u=Depends(user)):
    owner(u)
    if u['demo']:fail('Branches require a real business account',403)
    with connect() as c:
        lock_org(c,u['root_org'])
        org=create_org(c,val(d,'name'),0,u['root_org'],val(d,'location',160))
        add_member(c,u['id'],org,'owner');audit(c,u,'Branch created',f'Branch #{org}')
        return {'id':org}
@app.post('/api/branches/switch')
def branch_switch(d:dict,req:Request,u=Depends(user)):
    org=intid(d,'org')
    with connect() as c:
        lock_org(c,org)
        if not one(c,'SELECT role FROM memberships WHERE user_id=? AND org=?',(u['id'],org)):fail('Branch not accessible',403)
        c.execute('INSERT INTO session_context(token,org) VALUES(?,?) ON CONFLICT(token) DO UPDATE SET org=excluded.org',(hash_token(req.cookies[COOKIE]),org))
    return {'ok':True}
@app.post('/api/staff/invite')
def staff_invite(d:dict,req:Request,background_tasks:BackgroundTasks,u=Depends(user)):
    owner(u)
    if u['demo']:fail('Email invitations require a real account',403)
    email=val(d,'email',160).lower()
    if not email_valid(email):fail('Invalid email')
    with connect() as c:
        lock_org(c,u['org']);existing=one(c,'SELECT m.role FROM memberships m JOIN users x ON x.id=m.user_id WHERE m.org=? AND x.email=?',(u['org'],email))
        if existing:fail('This person already has branch access',409)
        c.execute("UPDATE invitations SET used=? WHERE org=? AND email=? AND used IS NULL",(now(),u['org'],email))
        r=invite(c,email,'employee',u['org'],base=str(req.base_url).rstrip('/'));audit(c,u,'Employee invited',email)
        if PRODUCTION:
            if not r['email_queued']:fail('Employee invitations require email delivery.',503)
            r.pop('link',None)
        if r['email_queued']:schedule_email(background_tasks,'invite:'+str(r['id']))
        return r
@app.post('/api/invite/accept')
def invite_accept(d:dict):
    token=val(d,'token',128);pwd=val(d,'password',128);name=val(d,'name',120)
    if len(pwd)<10:fail('Use at least 10 password characters')
    with connect() as c:
        lock_org(c,0)
        inv=one(c,'SELECT * FROM invitations WHERE token_hash=? AND used IS NULL AND expires>?',(hash_token(token),now()))
        if not inv:fail('Invalid, expired or used invitation',404)
        existing=one(c,'SELECT * FROM users WHERE email=?',(inv['email'],))
        if existing and not checkpass(pwd,existing['password']):fail('This email already has an account. Enter its current password.',401)
        if inv['org'] is None and inv['role']=='owner' and owns_store(c,inv['email'],inv['business']):
            fail('This store already exists. Sign in and use Switch branch.',409)
        org=inv['org'] or create_org(c,inv['business'])
        uid=existing['id'] if existing else c.execute('INSERT INTO users(org,email,name,password,role) VALUES(?,?,?,?,?)',(org,inv['email'],name,hashpass(pwd),inv['role'])).lastrowid
        add_member(c,uid,org,inv['role']);c.execute('UPDATE invitations SET used=? WHERE id=?',(now(),inv['id']))
        audit(c,{'org':org,'id':uid},'Invitation accepted',inv['role'])
        return response_login(c,uid,org)
@app.post('/api/staff/{uid}/revoke')
def staff_revoke(uid:int,u=Depends(user)):
    owner(u)
    if uid==u['id']:fail('Cannot revoke your own access')
    with connect() as c:
        lock_org(c,u['org'])
        m=one(c,'SELECT role FROM memberships WHERE user_id=? AND org=?',(uid,u['org']))
        if not m or m['role']!='employee':fail('Only employee access can be revoked',404)
        c.execute('DELETE FROM memberships WHERE user_id=? AND org=?',(uid,u['org']))
        # Revoke all sessions for affected account (including other branches, user can sign in again).
        c.execute('DELETE FROM sessions WHERE user_id=?',(uid,));audit(c,u,'Employee access revoked',uid)
    return {'ok':True}
@app.post('/api/password/request')
def request_password(d:dict,background_tasks:BackgroundTasks):
    if not mail_ready():mail_unavailable()
    email=val(d,'email',160).lower()
    if not email_valid(email):fail('Invalid email')
    reference=secrets.token_hex(6)
    generic={'message':'If an active account matches this email, the recovery request will be queued. Check inbox and spam, and use the latest link.','reference':reference}
    with connect() as c:
        lock_org(c,0)
        acc=one(c,"SELECT u.id,u.org FROM users u JOIN orgs o ON o.id=u.org WHERE u.email=? AND o.demo=0",(email,))
        if not acc:return generic
        cutoff=(datetime.datetime.now(datetime.timezone.utc)-datetime.timedelta(minutes=5)).isoformat()
        pending=one(c,"SELECT p.id,p.created,o.status,o.next_attempt,o.sent FROM password_resets p LEFT JOIN outbox o ON o.event_key='reset:' || CAST(p.id AS TEXT) WHERE p.user_id=? AND p.used IS NULL AND p.expires>? ORDER BY p.id DESC LIMIT 1",(acc['id'],now()))
        if pending:
            key='reset:'+str(pending['id'])
            if retry_existing_mail(c,pending,key):
                schedule_email(background_tasks,key,reference)
                return generic
            if (pending['sent'] or pending['created'])>cutoff:return generic
        token=secrets.token_urlsafe(32);expires=(datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(minutes=30)).isoformat()
        c.execute('UPDATE password_resets SET used=? WHERE user_id=? AND used IS NULL',(now(),acc['id']))
        rid=c.execute('INSERT INTO password_resets(token_hash,user_id,expires,created) VALUES(?,?,?,?)',(hash_token(token),acc['id'],expires,now())).lastrowid
        enqueue(c,acc['org'],email,'Reset your ReStock AI password','Open this one-time link within 30 minutes: '+(ORIGIN or 'http://127.0.0.1:8000')+'/#reset='+token+'\nIgnore if you did not request recovery.','reset:'+str(rid))
        schedule_email(background_tasks,'reset:'+str(rid),reference)
    return generic
@app.post('/api/password/reset')
def password_reset(d:dict):
    token=val(d,'token',128);pwd=val(d,'password',128)
    if len(pwd)<10:fail('Use at least 10 password characters')
    with connect() as c:
        lock_org(c,0)
        r=one(c,'SELECT p.*,u.org FROM password_resets p JOIN users u ON u.id=p.user_id WHERE p.token_hash=? AND p.used IS NULL AND p.expires>?',(hash_token(token),now()))
        if not r:fail('Invalid or expired recovery link',404)
        c.execute('UPDATE users SET password=? WHERE id=?',(hashpass(pwd),r['user_id']))
        c.execute('UPDATE password_resets SET used=? WHERE user_id=? AND used IS NULL',(now(),r['user_id']))
        c.execute('DELETE FROM sessions WHERE user_id=?',(r['user_id'],))
        audit(c,{'org':r['org'],'id':r['user_id']},'Password recovered','All sessions revoked')
    result=JSONResponse({'ok':True});result.delete_cookie(COOKIE);return result
@app.post('/api/password/change')
def password_change(d:dict,u=Depends(user)):
    old=val(d,'current_password',128);new=val(d,'new_password',128)
    if len(new)<10:fail('Use at least 10 password characters')
    with connect() as c:
        lock_org(c,0)
        acc=one(c,'SELECT password FROM users WHERE id=?',(u['id'],))
        if not acc or not checkpass(old,acc['password']):fail('Incorrect current password',403)
        c.execute('UPDATE users SET password=? WHERE id=?',(hashpass(new),u['id']))
        c.execute('DELETE FROM sessions WHERE user_id=?',(u['id'],));audit(c,u,'Password changed','All prior sessions revoked')
        return response_login(c,u['id'],u['org'])
@app.get('/api/notifications')
def notifications(u=Depends(user)):
    with connect() as c:return rows(c,'SELECT n.*,CASE WHEN r.user_id IS NULL THEN 0 ELSE 1 END AS read FROM notifications n LEFT JOIN notification_reads r ON r.notification=n.id AND r.user_id=? WHERE n.org=? ORDER BY n.id DESC LIMIT 150',(u['id'],u['org']))
@app.post('/api/notifications/read')
def notification_read(d:dict,u=Depends(user)):
    with connect() as c:
        lock_org(c,u['org'])
        if d.get('all') is True:c.execute('INSERT INTO notification_reads(notification,user_id) SELECT id,? FROM notifications WHERE org=? ON CONFLICT(notification,user_id) DO NOTHING',(u['id'],u['org']))
        else:
            nid=intid(d,'id');get_owned(c,'notifications',nid,u);c.execute('INSERT INTO notification_reads(notification,user_id) VALUES(?,?) ON CONFLICT(notification,user_id) DO NOTHING',(nid,u['id']))
    return {'ok':True}
@app.get('/api/delivery-status')
def delivery_status(u=Depends(user)):
    owner(u)
    with connect() as c:return {'smtp_enabled':SMTP_ENABLED,'messages':rows(c,'SELECT id,recipient,subject,status,attempts,last_error,created,sent FROM outbox WHERE org=? ORDER BY id DESC LIMIT 80',(u['org'],))}
@app.post('/api/partner-links')
def create_partner_link(d:dict,req:Request,background_tasks:BackgroundTasks,u=Depends(user)):
    owner(u)
    kind=val(d,'kind',12);rid=intid(d,'record_id');email=str(d.get('email','')).strip().lower()
    if kind not in ('order','donation'):fail('Invalid partner type')
    if email and not email_valid(email):fail('Invalid partner email')
    with connect() as c:
        lock_org(c,u['org']);r=get_owned(c, 'orders' if kind=='order' else 'donations',rid,u)
        if r['status']!=('ordered' if kind=='order' else 'planned'):fail('Record is already finalized',409)
        if kind=='donation':
            b=get_owned(c,'batches',r['batch'],u)
            if r['qty']>b['qty'] or (b['expiry'] and b['expiry']<=today()):fail('Donation no longer eligible',409)
        if u['demo'] and email:fail('Demo workspaces cannot send partner email',403)
        result=partner(c,u['org'],kind,rid,email,base=str(req.base_url).rstrip('/'))
        audit(c,u,'Partner review link created',f'{kind} #{rid}')
        if result['email_queued']:schedule_email(background_tasks,'partner:'+str(result['id']))
        return result
@app.get('/api/partner-links')
def list_partner_links(u=Depends(user)):
    owner(u)
    with connect() as c:return rows(c,'SELECT id,kind,record_id,recipient,status,response,responded,expires,created FROM partner_links WHERE org=? ORDER BY id DESC LIMIT 150',(u['org'],))
def partner_record(c,d):
    token=val(d,'token',128);link=one(c,"SELECT * FROM partner_links WHERE token_hash=? AND expires>? AND status!='revoked'",(hash_token(token),now()))
    if not link:fail('Partner link expired or invalid',404)
    if link['kind']=='order':
        rec=one(c,'SELECT o.id,o.qty,o.cost,o.expected,o.status,p.name product_name,p.unit,s.name partner_name,b.name business FROM orders o JOIN products p ON p.id=o.product JOIN suppliers s ON s.id=o.supplier JOIN orgs b ON b.id=o.org WHERE o.id=? AND o.org=?',(link['record_id'],link['org']))
        eligible=rec and rec['status']=='ordered'
    else:
        rec=one(c,'SELECT d.id,d.qty,d.status,d.partner partner_name,p.name product_name,p.unit,b.expiry,b.qty available_qty,o.name business FROM donations d JOIN batches b ON b.id=d.batch JOIN products p ON p.id=b.product JOIN orgs o ON o.id=d.org WHERE d.id=? AND d.org=?',(link['record_id'],link['org']))
        eligible=rec and rec['status']=='planned' and rec['qty']<=rec['available_qty'] and (not rec['expiry'] or rec['expiry']>today())
        if rec:rec.pop('available_qty',None)
    if not rec:fail('Record no longer available',404)
    return link,rec,bool(eligible)
@app.post('/api/partner/view')
def partner_view(d:dict):
    with connect() as c:
        link,rec,eligible=partner_record(c,d)
        return {'kind':link['kind'],'status':link['status'],'response':link['response'],'expires':link['expires'],'record':rec,'can_respond':eligible and link['status']=='pending'}
@app.post('/api/partner/respond')
def partner_respond(d:dict):
    decision=val(d,'decision',12)
    if decision not in ('accepted','declined'):fail('Select accept or decline')
    with connect() as c:
        link,_,_=partner_record(c,d);lock_org(c,link['org'])
        link,rec,eligible=partner_record(c,d)
        if not eligible or link['status']!='pending':fail('This request is no longer actionable',409)
        message=str(d.get('message',''))[:300]
        c.execute('UPDATE partner_links SET status=?,response=?,responded=? WHERE id=?',(decision,message,now(),link['id']))
        notify(c,link['org'],'partner',rec['partner_name']+' '+decision,link['kind'].capitalize()+' #'+str(rec['id'])+' · '+message,'partner-response:'+str(link['id']))
        c.execute('INSERT INTO audit(org,user_id,action,detail,created) VALUES(?,NULL,?,?,?)',(link['org'],'Partner '+decision,link['kind']+' #'+str(rec['id']),now()))
    return {'ok':True}
@app.post('/api/partner-links/{lid}/revoke')
def revoke_partner(lid:int,u=Depends(user)):
    owner(u)
    with connect() as c:
        lock_org(c,u['org']);get_owned(c,'partner_links',lid,u);c.execute("UPDATE partner_links SET status='revoked' WHERE id=?",(lid,));audit(c,u,'Partner link revoked',lid)
    return {'ok':True}
@app.post('/api/stock-count')
def stock_count(d:dict,u=Depends(user)):
    owner(u)
    with connect() as c:
        lock_org(c,u['org']);b=get_owned(c,'batches',intid(d,'batch'),u)
        expected=num(d,'expected_qty');actual=num(d,'actual_qty')
        if abs(b['qty']-expected)>.0001:fail('Batch changed since you opened the count. Refresh and recount.',409)
        reason=val(d,'reason',200)
        c.execute('UPDATE batches SET qty=? WHERE id=?',(actual,b['id']))
        c.execute('INSERT INTO stock_adjustments(org,batch,old_qty,new_qty,reason,created) VALUES(?,?,?,?,?,?)',(u['org'],b['id'],expected,actual,reason,now()))
        audit(c,u,'Stock count adjusted',f"{b['lot']}: {expected:g} → {actual:g} ({reason})")
    return {'ok':True}
@app.post('/api/history/close-day')
def close_day(d:dict,u=Depends(user)):
    owner(u);day=dateval(d.get('day'))
    if day>=today():fail('Only completed days can be closed')
    if d.get('confirmed') is not True:fail('Confirm the full day of sales has been recorded')
    with connect() as c:
        lock_org(c,u['org'])
        if one(c,'SELECT day FROM daily_closures WHERE org=? AND day=?',(u['org'],day)):fail('Day already closed',409)
        # Existing imported totals are preserved; explicit zero days only for known SKUs.
        products=rows(c,'SELECT id FROM products WHERE org=? AND created<=?',(u['org'],day))
        n=0
        for p in products:
            q=one(c,'SELECT COALESCE(SUM(qty),0) q FROM sales WHERE org=? AND product=? AND day=?',(u['org'],p['id'],day))['q']
            c.execute('INSERT INTO history(org,product,day,qty) VALUES(?,?,?,?) ON CONFLICT(org,product,day) DO NOTHING',(u['org'],p['id'],day,q));n+=1
        c.execute('INSERT INTO daily_closures(org,day,user_id,created) VALUES(?,?,?,?)',(u['org'],day,u['id'],now()));audit(c,u,'Sales day closed',f'{day} · {n} SKUs')
        return {'products':n,'date':day}
@app.get('/api/integrations')
def integrations(u=Depends(user)):
    owner(u)
    with connect() as c:return rows(c,'SELECT id,label,created,revoked FROM integration_keys WHERE org=? ORDER BY id DESC',(u['org'],))
@app.post('/api/integrations')
def integration_create(d:dict,u=Depends(user)):
    owner(u)
    if u['demo']:fail('Integration keys require a real account',403)
    token='rs_live_'+secrets.token_urlsafe(32)
    with connect() as c:
        lock_org(c,u['org']);i=c.execute('INSERT INTO integration_keys(org,token_hash,label,created,creator) VALUES(?,?,?,?,?)',(u['org'],hash_token(token),val(d,'label'),now(),u['id'])).lastrowid;audit(c,u,'POS integration key created',i)
    return {'id':i,'token':token}
@app.post('/api/integrations/{iid}/revoke')
def integration_revoke(iid:int,u=Depends(user)):
    owner(u)
    with connect() as c:
        lock_org(c,u['org']);get_owned(c,'integration_keys',iid,u);c.execute('UPDATE integration_keys SET revoked=? WHERE id=?',(now(),iid));audit(c,u,'POS integration key revoked',iid)
    return {'ok':True}
def pos_key(req:Request):
    auth=req.headers.get('authorization','')
    if not auth.startswith('Bearer rs_live_') or len(auth)>200:fail('POS Bearer token required',401)
    key=hash_token(auth[7:])
    with connect() as c:r=one(c,"SELECT k.*,u.name FROM integration_keys k JOIN users u ON u.id=k.creator JOIN memberships m ON m.user_id=k.creator AND m.org=k.org AND m.role='owner' WHERE k.token_hash=? AND k.revoked IS NULL",(key,))
    if not r:fail('Invalid or revoked integration key',401)
    if not rate_limit('pos:'+str(r['id']),120):fail('POS rate limit',429)
    return r
@app.get('/api/pos/products')
def pos_products(req:Request):
    key=pos_key(req)
    with connect() as c:return [{'sku':p['sku'],'name':p['name'],'unit':p['unit'],'price':p['price'],'usable':p['usable']} for p in productlist(c,key)]
@app.post('/api/pos/sales')
def pos_sale(d:dict,req:Request):
    key=pos_key(req);org=key['org'];u={'org':org,'id':key['creator']}
    ext=val(d,'external_id',128);sku=val(d,'sku',64);quantity=num(d,'quantity',.001)
    digest=hash_token(json.dumps({'sku':sku,'quantity':quantity},sort_keys=True));event='pos:'+ext
    with connect() as c:
        lock_org(c,org)
        if not one(c,'SELECT id FROM integration_keys WHERE id=? AND revoked IS NULL',(key['id'],)):fail('Integration key revoked',401)
        old=one(c,'SELECT request_hash,response FROM idempotency WHERE org=? AND event_key=?',(org,event))
        if old:
            if old['request_hash']!=digest:fail('External ID already used for a different request',409)
            return json.loads(old['response'])
        p=one(c,'SELECT id FROM products WHERE org=? AND sku=?',(org,sku))
        if not p:fail('SKU not found in this branch',404)
        r=perform_sale(c,u,{'product':p['id'],'qty':quantity});r['external_id']=ext
        c.execute('INSERT INTO idempotency(org,event_key,request_hash,response,created) VALUES(?,?,?,?,?)',(org,event,digest,json.dumps(r),now()))
        return r

@app.get('/')
def home():return FileResponse(ROOT/'static'/'index.html')
app.mount('/static',StaticFiles(directory=ROOT/'static'),name='static')
