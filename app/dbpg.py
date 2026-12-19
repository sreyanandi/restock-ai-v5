"""PostgreSQL implementation of application's narrow DB interface.
All statements are authored by ReStock; inputs always bound as parameters.
No untrusted SQL reaches the adapter.
"""
import re,decimal,os
from contextlib import contextmanager
import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from .config import DATABASE_URL
IDS={'orgs','users','products','batches','sales','history','waste','suppliers','orders','donations','scans','audit','discounts','invitations','partner_links','outbox','notifications','integration_keys','stock_adjustments','receipts','password_resets'}
def plain(row):
    if row is None:return None
    return {k:float(v) if isinstance(v,decimal.Decimal) else v for k,v in row.items()}
class Cursor:
    def __init__(self,c,lastrowid=None):
        self.c=c;self.lastrowid=lastrowid
    def fetchone(self):return plain(self.c.fetchone())
    def fetchall(self):return [plain(r) for r in self.c.fetchall()]
    def __iter__(self):return iter(self.fetchall())
    @property
    def rowcount(self):return self.c.rowcount
class PgConnection:
    def __init__(self,c):self.c=c
    def execute(self,sql,p=()):
        if sql.strip().upper()=='BEGIN IMMEDIATE':
            return Cursor(self.c.execute('SELECT pg_advisory_xact_lock(918234, 0)'))
        # PostgreSQL requires an alias for derived tables on older server releases.
        sql=sql.replace('GROUP BY day) GROUP BY day ORDER BY day','GROUP BY day) AS series GROUP BY day ORDER BY day')
        sql=sql.replace('%','%%').replace('?','%s')
        match=re.match(r'\s*INSERT\s+INTO\s+(\w+)',sql,re.I)
        get_id=bool(match and match.group(1).lower() in IDS and not re.search(r'\bRETURNING\b',sql,re.I))
        if get_id:sql=sql.rstrip().rstrip(';')+' RETURNING id'
        cur=self.c.execute(sql,tuple(decimal.Decimal(str(v)) if isinstance(v,float) else v for v in p))
        return Cursor(cur,(cur.fetchone() or {}).get('id') if get_id else None)
    def executescript(self,sql):
        for statement in sql.split(';'):
            if statement.strip():self.c.execute(statement)
POOL=ConnectionPool(conninfo=DATABASE_URL,check=ConnectionPool.check_connection, min_size=0,max_size=max(1,min(12,int(os.getenv('RESTOCK_DB_POOL','4')))),max_idle=60,timeout=15,open=False,kwargs={'row_factory':dict_row,'connect_timeout':10,'options':'-c statement_timeout=30000 -c lock_timeout=10000'})
@contextmanager
def connect_pg():
    if POOL.closed:POOL.open(wait=True,timeout=20)
    with POOL.connection() as c:
        with c.transaction():yield PgConnection(c)
def pg_schema(schema):
    # Preserve exact decimal stock and monetary amounts in PostgreSQL.
    return re.sub(r'\bREAL\b','NUMERIC(18,3)',schema.replace('id INTEGER PRIMARY KEY','id BIGSERIAL PRIMARY KEY'))
