"""Copy v1 retail rows to an EMPTY PostgreSQL database; never overwrite target data.
Password hashes remain valid; prior sessions are deliberately not migrated.
"""
import argparse,sys,sqlite3,datetime
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.database import IS_PG,connect,init,lock_org,one,now
from app.dbpg import POOL
TABLES=['orgs','users','products','batches','sales','history','waste','suppliers','orders','donations','scans','audit','discounts']
def run(path):
    if not IS_PG:raise SystemExit('DATABASE_URL required')
    if not path.is_file():raise SystemExit('Source database does not exist')
    init()
    source=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True);source.row_factory=sqlite3.Row
    if source.execute('PRAGMA integrity_check').fetchone()[0]!='ok':raise SystemExit('Source integrity check failed')
    with source,connect() as target:
        lock_org(target)
        if any(one(target,f'SELECT COUNT(*) AS count FROM {table}')['count'] for table in TABLES):
            raise SystemExit('Target is not empty; aborting without changes')
        for table in TABLES:
            records=source.execute('SELECT * FROM '+table).fetchall()
            for r in records:
                # Column names are from the known V1 schema, never provided by users.
                keys=list(r.keys());expected={x[1] for x in source.execute('PRAGMA table_info('+table+')')}
                if not all(k in expected and k.isidentifier() for k in keys):raise RuntimeError('Unexpected schema')
                target.execute(f"INSERT INTO {table}("+','.join(keys)+') VALUES('+','.join('?' for _ in keys)+')',tuple(r[k] for k in keys))
            count=one(target,f'SELECT COUNT(*) AS count FROM {table}')['count']
            if count!=len(records):raise RuntimeError('Row count mismatch for '+table)
            # Set the serial sequence to largest existing ID.
            target.execute(f"SELECT setval(pg_get_serial_sequence('{table}','id'),COALESCE(MAX(id),1),COUNT(*)>0) FROM {table}")
            print(table,count)
        target.execute('INSERT INTO memberships(user_id,org,role) SELECT id,org,role FROM users')
        target.execute("INSERT INTO branches(org,root_org,location) SELECT id,id,'' FROM orgs")
    source.close()
    print('Migration complete. Log in with existing accounts. Sessions were not migrated.')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('source',type=Path);args=parser.parse_args()
    try:run(args.source)
    finally:POOL.close()
