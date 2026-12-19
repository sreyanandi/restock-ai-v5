import os,sqlite3,hashlib,secrets,datetime
from contextlib import contextmanager
from .config import DATABASE_URL
IS_PG=bool(DATABASE_URL)
if IS_PG:
    from .dbpg import connect_pg,pg_schema
    import psycopg
    IntegrityError=(sqlite3.IntegrityError,psycopg.IntegrityError)
else:IntegrityError=sqlite3.IntegrityError
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DB=Path(os.getenv('RESTOCK_DB',str(ROOT/'runtime'/'restock.db')))
SCHEMA="""
CREATE TABLE IF NOT EXISTS orgs(id INTEGER PRIMARY KEY,name TEXT NOT NULL,demo INTEGER NOT NULL DEFAULT 0,created TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY,org INTEGER NOT NULL REFERENCES orgs(id),email TEXT UNIQUE NOT NULL,name TEXT NOT NULL,password TEXT NOT NULL,role TEXT NOT NULL DEFAULT 'owner');
CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY,user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,expires TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS products(id INTEGER PRIMARY KEY,org INTEGER REFERENCES orgs(id),sku TEXT NOT NULL,name TEXT NOT NULL,category TEXT NOT NULL,unit TEXT NOT NULL DEFAULT 'unit',cost REAL NOT NULL,price REAL NOT NULL,lead INTEGER NOT NULL DEFAULT 2,safety REAL NOT NULL DEFAULT 5,shelf INTEGER NOT NULL DEFAULT 7,created TEXT NOT NULL,UNIQUE(org,sku));
CREATE TABLE IF NOT EXISTS batches(id INTEGER PRIMARY KEY,org INTEGER REFERENCES orgs(id),product INTEGER REFERENCES products(id),lot TEXT NOT NULL,qty REAL NOT NULL CHECK(qty>=0),received REAL NOT NULL,cost REAL NOT NULL,expiry TEXT,created TEXT NOT NULL,UNIQUE(org,product,lot));
CREATE TABLE IF NOT EXISTS sales(id INTEGER PRIMARY KEY,org INTEGER REFERENCES orgs(id),product INTEGER REFERENCES products(id),batch INTEGER REFERENCES batches(id),qty REAL NOT NULL,price REAL NOT NULL,cost REAL NOT NULL,day TEXT NOT NULL,created TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY,org INTEGER REFERENCES orgs(id),product INTEGER REFERENCES products(id),day TEXT NOT NULL,qty REAL NOT NULL,UNIQUE(org,product,day));
CREATE TABLE IF NOT EXISTS waste(id INTEGER PRIMARY KEY,org INTEGER REFERENCES orgs(id),batch INTEGER REFERENCES batches(id),qty REAL NOT NULL,cost REAL NOT NULL,reason TEXT NOT NULL,created TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS suppliers(id INTEGER PRIMARY KEY,org INTEGER REFERENCES orgs(id),name TEXT NOT NULL,email TEXT,phone TEXT,lead INTEGER NOT NULL,notes TEXT);
CREATE TABLE IF NOT EXISTS orders(id INTEGER PRIMARY KEY,org INTEGER REFERENCES orgs(id),supplier INTEGER REFERENCES suppliers(id),product INTEGER REFERENCES products(id),qty REAL NOT NULL,cost REAL NOT NULL,expected TEXT,status TEXT NOT NULL,created TEXT NOT NULL,received TEXT);
CREATE TABLE IF NOT EXISTS donations(id INTEGER PRIMARY KEY,org INTEGER REFERENCES orgs(id),batch INTEGER REFERENCES batches(id),qty REAL NOT NULL,partner TEXT NOT NULL,contact TEXT,status TEXT NOT NULL,created TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS scans(id INTEGER PRIMARY KEY,org INTEGER REFERENCES orgs(id),fruit TEXT NOT NULL,result TEXT NOT NULL,confidence REAL,created TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY,org INTEGER REFERENCES orgs(id),user_id INTEGER,action TEXT NOT NULL,detail TEXT NOT NULL,created TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS discounts(id INTEGER PRIMARY KEY,org INTEGER REFERENCES orgs(id),batch INTEGER REFERENCES batches(id),price REAL NOT NULL,created TEXT NOT NULL,UNIQUE(org,batch));
CREATE TABLE IF NOT EXISTS schema_versions(version INTEGER PRIMARY KEY,applied TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS memberships(user_id INTEGER NOT NULL REFERENCES users(id),org INTEGER NOT NULL REFERENCES orgs(id),role TEXT NOT NULL,PRIMARY KEY(user_id,org));
CREATE TABLE IF NOT EXISTS session_context(token TEXT PRIMARY KEY REFERENCES sessions(token) ON DELETE CASCADE,org INTEGER NOT NULL REFERENCES orgs(id));
CREATE TABLE IF NOT EXISTS branches(org INTEGER PRIMARY KEY REFERENCES orgs(id),root_org INTEGER NOT NULL REFERENCES orgs(id),location TEXT NOT NULL DEFAULT '');
CREATE TABLE IF NOT EXISTS invitations(id INTEGER PRIMARY KEY,token_hash TEXT NOT NULL UNIQUE,email TEXT NOT NULL,org INTEGER REFERENCES orgs(id),business TEXT,role TEXT NOT NULL,expires TEXT NOT NULL,used TEXT,created TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS password_resets(id INTEGER PRIMARY KEY,token_hash TEXT NOT NULL UNIQUE,user_id INTEGER NOT NULL REFERENCES users(id),expires TEXT NOT NULL,used TEXT,created TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS login_verifications(challenge_hash TEXT PRIMARY KEY,user_id INTEGER NOT NULL REFERENCES users(id),password_hash TEXT NOT NULL,code_hash TEXT NOT NULL,expires TEXT NOT NULL,created TEXT NOT NULL,used TEXT,failures INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS login_verifications_user ON login_verifications(user_id,created);
CREATE TABLE IF NOT EXISTS partner_links(id INTEGER PRIMARY KEY,token_hash TEXT NOT NULL UNIQUE,org INTEGER NOT NULL REFERENCES orgs(id),kind TEXT NOT NULL,record_id INTEGER NOT NULL,recipient TEXT,expires TEXT NOT NULL,status TEXT NOT NULL DEFAULT 'pending',response TEXT,responded TEXT,created TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS notifications(id INTEGER PRIMARY KEY,org INTEGER NOT NULL REFERENCES orgs(id),kind TEXT NOT NULL,title TEXT NOT NULL,body TEXT NOT NULL,event_key TEXT NOT NULL,created TEXT NOT NULL,UNIQUE(org,event_key));
CREATE TABLE IF NOT EXISTS notification_reads(notification INTEGER NOT NULL REFERENCES notifications(id),user_id INTEGER NOT NULL REFERENCES users(id),PRIMARY KEY(notification,user_id));
CREATE TABLE IF NOT EXISTS outbox(id INTEGER PRIMARY KEY,org INTEGER REFERENCES orgs(id),recipient TEXT NOT NULL,subject TEXT NOT NULL,body TEXT NOT NULL,event_key TEXT NOT NULL UNIQUE,status TEXT NOT NULL DEFAULT 'pending',attempts INTEGER NOT NULL DEFAULT 0,next_attempt TEXT NOT NULL,last_error TEXT,created TEXT NOT NULL,sent TEXT);
CREATE TABLE IF NOT EXISTS job_runs(org INTEGER NOT NULL REFERENCES orgs(id),job TEXT NOT NULL,day TEXT NOT NULL,created TEXT NOT NULL,PRIMARY KEY(org,job,day));
CREATE TABLE IF NOT EXISTS rate_limits(scope TEXT NOT NULL,bucket TEXT NOT NULL,hits INTEGER NOT NULL,PRIMARY KEY(scope,bucket));
CREATE TABLE IF NOT EXISTS integration_keys(id INTEGER PRIMARY KEY,org INTEGER NOT NULL REFERENCES orgs(id),token_hash TEXT NOT NULL UNIQUE,label TEXT NOT NULL,created TEXT NOT NULL,revoked TEXT,creator INTEGER NOT NULL REFERENCES users(id));
CREATE TABLE IF NOT EXISTS idempotency(org INTEGER NOT NULL REFERENCES orgs(id),event_key TEXT NOT NULL,request_hash TEXT NOT NULL,response TEXT NOT NULL,created TEXT NOT NULL,PRIMARY KEY(org,event_key));
CREATE TABLE IF NOT EXISTS daily_closures(org INTEGER NOT NULL REFERENCES orgs(id),day TEXT NOT NULL,user_id INTEGER NOT NULL REFERENCES users(id),created TEXT NOT NULL,PRIMARY KEY(org,day));
CREATE TABLE IF NOT EXISTS receipts(id INTEGER PRIMARY KEY,org INTEGER NOT NULL REFERENCES orgs(id),user_id INTEGER NOT NULL REFERENCES users(id),total REAL NOT NULL,lines TEXT NOT NULL,day TEXT NOT NULL,created TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS stock_adjustments(id INTEGER PRIMARY KEY,org INTEGER NOT NULL REFERENCES orgs(id),batch INTEGER NOT NULL REFERENCES batches(id),old_qty REAL NOT NULL,new_qty REAL NOT NULL,reason TEXT NOT NULL,created TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS outbox_due ON outbox(status,next_attempt);
CREATE INDEX IF NOT EXISTS notification_org ON notifications(org,id);
CREATE INDEX IF NOT EXISTS batch_org ON batches(org,product);
CREATE INDEX IF NOT EXISTS sales_org ON sales(org,product,day);
CREATE INDEX IF NOT EXISTS hist_org ON history(org,product,day);
"""
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def today():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5,minutes=30))).date().isoformat()
def dayplus(n):return (datetime.date.fromisoformat(today())+datetime.timedelta(days=n)).isoformat()
@contextmanager
def connect():
    if IS_PG:
        with connect_pg() as c:yield c
        return
    DB.parent.mkdir(parents=True,exist_ok=True)
    c=sqlite3.connect(DB,timeout=15); c.row_factory=sqlite3.Row;c.execute('PRAGMA foreign_keys=ON');c.execute('PRAGMA busy_timeout=15000')
    try:
        with c:yield c
    finally:c.close()
def lock_org(c,org=0):
    if IS_PG:c.execute('SELECT pg_advisory_xact_lock(918234, ?)',(int(org),))
    else:c.execute('BEGIN IMMEDIATE')
def init():
    with connect() as c:
        if IS_PG:
            lock_org(c)
            # PostgreSQL uses native transaction semantics and fixed precision decimals.
            c.executescript(pg_schema(SCHEMA))
        else:
            c.execute('PRAGMA journal_mode=WAL');c.executescript(SCHEMA)
        # Idempotent migration/backfill of users from v1.
        if not one(c,'SELECT version FROM schema_versions WHERE version=2'):
            c.execute('INSERT INTO memberships(user_id,org,role) SELECT id,org,role FROM users WHERE 1=1 ON CONFLICT(user_id,org) DO NOTHING')
            c.execute("INSERT INTO branches(org,root_org,location) SELECT id,id,'' FROM orgs WHERE 1=1 ON CONFLICT(org) DO NOTHING")
            c.execute('INSERT INTO schema_versions(version,applied) VALUES(2,?)',(now(),))
def create_org(c,name,demo=0,root_org=None,location=''):
    org=c.execute('INSERT INTO orgs(name,demo,created) VALUES(?,?,?)',(name,demo,now())).lastrowid
    c.execute('INSERT INTO branches(org,root_org,location) VALUES(?,?,?)',(org,root_org or org,location))
    return org
def add_member(c,uid,org,role):
    c.execute('INSERT INTO memberships(user_id,org,role) VALUES(?,?,?) ON CONFLICT(user_id,org) DO NOTHING',(uid,org,role))
def rows(c,sql,p=()):return [dict(r) for r in c.execute(sql,p)]
def one(c,sql,p=()):
    r=c.execute(sql,p).fetchone();return dict(r) if r else None
def hashpass(p):
    salt=secrets.token_hex(16);h=hashlib.scrypt(p.encode(),salt=bytes.fromhex(salt),n=2**14,r=8,p=1).hex();return salt+':'+h
def checkpass(p,encoded):
    try:
        salt,h=encoded.split(':');return secrets.compare_digest(h,hashlib.scrypt(p.encode(),salt=bytes.fromhex(salt),n=2**14,r=8,p=1).hex())
    except Exception:return False
def session(c,uid):
    t=secrets.token_urlsafe(32);c.execute('DELETE FROM sessions WHERE expires<?',(now(),));c.execute('INSERT INTO sessions VALUES(?,?,?)',(hashlib.sha256(t.encode()).hexdigest(),uid,(datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(days=3)).isoformat()));return t
def audit(c,u,act,detail):
    c.execute('INSERT INTO audit(org,user_id,action,detail,created) VALUES(?,?,?,?,?)',(u['org'],u['id'],act,str(detail)[:500],now()))
def seed(c,org):
    import random
    r=random.Random(23)
    items=[('MILK-500','Toned milk','Dairy','pack',24,30,2,12,4,45,2),('BAN-01','Bananas','Produce','kg',28,48,1,5,5,24,3),('BRD-01','Whole wheat bread','Bakery','pack',27,40,1,8,4,35,1),('TOM-01','Tomatoes','Produce','kg',22,40,1,5,5,8,4),('APL-01','Apples','Produce','kg',110,160,2,4,14,32,8),('CURD-01','Fresh curd','Dairy','pack',26,38,1,6,6,40,3),('RICE-01','Rice','Pantry','kg',45,65,4,10,180,85,125),('POT-01','Potatoes','Produce','kg',18,30,2,8,20,55,12),('OAT-01','Rolled oats','Pantry','pack',85,125,4,4,180,18,100),('ORG-01','Oranges','Produce','kg',44,68,2,6,10,32,5)]
    for i,(sku,n,cat,unit,cost,price,lead,safety,shelf,qty,expiry) in enumerate(items):
        p=c.execute('INSERT INTO products(org,sku,name,category,unit,cost,price,lead,safety,shelf,created) VALUES(?,?,?,?,?,?,?,?,?,?,?)',(org,sku,n,cat,unit,cost,price,lead,safety,shelf,dayplus(-70))).lastrowid
        c.execute('INSERT INTO batches(org,product,lot,qty,received,cost,expiry,created) VALUES(?,?,?,?,?,?,?,?)',(org,p,'DEMO-'+str(i+1).zfill(3),qty,qty,cost,dayplus(expiry),now()))
        for d in range(-65,0):
            weekday=datetime.date.fromisoformat(dayplus(d)).weekday()
            q=max(0,round((5+i%4)* (1.35 if weekday>=5 else 1)+r.gauss(0,2),1))
            c.execute('INSERT INTO history(org,product,day,qty) VALUES(?,?,?,?)',(org,p,dayplus(d),q))
    c.execute('INSERT INTO suppliers(org,name,email,phone,lead,notes) VALUES(?,?,?,?,?,?)',(org,'Demo Fresh Farms','', '',2,'Fictional demonstration supplier'))
