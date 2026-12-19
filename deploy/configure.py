"""Generate environment files once; never overwrite live database credentials."""
import argparse,secrets,re,os
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--domain',required=True);p.add_argument('--managed',action='store_true');p.add_argument('--without-cnn',action='store_true');p.add_argument('--invite-only',action='store_true');args=p.parse_args()
domain=args.domain.strip().lower()
if not re.fullmatch(r'[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?\.[a-z]{2,}',domain) or '..' in domain:raise SystemExit('Use a real domain name, e.g. app.yourdomain.in, not a URL.')
root=Path(__file__).resolve().parents[1];infra=root/'.env.infrastructure';app=root/'.env.production'
if infra.exists() or app.exists():raise SystemExit('Environment file already exists. Edit manually; do not regenerate database credentials.')
pg_admin=secrets.token_hex(32);pg_app=secrets.token_hex(32)
if args.managed:
    from getpass import getpass
    dsn=getpass('Managed PostgreSQL DIRECT connection URL (TLS required): ').strip()
    if not dsn.startswith(('postgresql://','postgres://')) or ('sslmode=require' not in dsn and 'sslmode=verify-full' not in dsn):raise SystemExit('Use provider connection URL with sslmode=require or verify-full.')
else:dsn=f'postgresql://restock:{pg_app}@postgres:5432/restock'
entries={'RESTOCK_DOMAIN':domain,'INSTALL_CNN':'0'}
if not args.managed:entries.update(POSTGRES_ADMIN_PASSWORD=pg_admin,POSTGRES_APP_PASSWORD=pg_app)
env={'RESTOCK_ENV':'production','RESTOCK_ORIGIN':'https://'+domain,'RESTOCK_REGISTRATION':'invite' if args.invite_only else 'verified','DATABASE_URL':dsn,'SMTP_ENABLED':'0','SMTP_HOST':'','SMTP_PORT':'587','SMTP_USER':'','SMTP_PASSWORD':'','SMTP_FROM':'','SMTP_SECURITY':'starttls'}
def save(path,d):
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'w') as f:
        for k,v in d.items():
            if any(x in v for x in ("\n","\r","'")):raise ValueError('Invalid env value; percent-encode URL characters')
            f.write(k+"='"+v+"'\n")
save(infra,entries);save(app,env)
print('Created private .env.infrastructure and .env.production. Configure SMTP separately if needed.')
