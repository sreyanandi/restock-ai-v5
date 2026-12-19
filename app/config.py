"""Environment-only configuration. Do not commit credentials."""
import os,re
from email.utils import parseaddr
from urllib.parse import urlsplit,parse_qs

PRODUCTION=os.getenv('RESTOCK_ENV','development').lower()=='production'
DATABASE_URL=os.getenv('DATABASE_URL','').strip()
ORIGIN=(os.getenv('RESTOCK_ORIGIN') or os.getenv('RENDER_EXTERNAL_URL') or '').rstrip('/')
ON_RENDER=os.getenv('RENDER','').lower()=='true' or bool(os.getenv('RENDER_EXTERNAL_URL'))
REQUESTED_MAIL_TRANSPORT=os.getenv('MAIL_TRANSPORT','brevo' if ON_RENDER or os.getenv('BREVO_API_KEY','').strip() else 'smtp').strip().lower()
# Render free instances block standard SMTP ports. Prefer the already
# configured Brevo HTTPS API rather than trying a blocked SMTP connection.
MAIL_TRANSPORT='brevo' if ON_RENDER and REQUESTED_MAIL_TRANSPORT=='smtp' and os.getenv('BREVO_API_KEY','').strip() else REQUESTED_MAIL_TRANSPORT
AUTH_MAIL_DIRECT=os.getenv('RESTOCK_AUTH_MAIL_DIRECT','1' if PRODUCTION else '0')=='1'
def mail_sender():
    try:return parseaddr(os.getenv('SMTP_FROM','').strip())[1]
    except (TypeError,ValueError):return ''
def mail_config_problem():
    if not SMTP_ENABLED:return 'email_disabled'
    if not re.fullmatch(r'[^\s@<>]+@[^\s@<>]+\.[^\s@<>]+',mail_sender()):return 'sender_missing_or_invalid'
    if MAIL_TRANSPORT=='brevo':
        if not os.getenv('BREVO_API_KEY','').strip():return 'brevo_key_missing'
    elif MAIL_TRANSPORT=='smtp':
        if not os.getenv('SMTP_HOST','').strip():return 'smtp_host_missing'
        try:port=int(os.getenv('SMTP_PORT','587'))
        except ValueError:return 'smtp_port_invalid'
        if not 1<=port<=65535:return 'smtp_port_invalid'
        if ON_RENDER and port in (25,465,587):return 'render_smtp_port_blocked'
        if os.getenv('SMTP_USER') and not os.getenv('SMTP_PASSWORD'):return 'smtp_password_missing'
    else:return 'mail_transport_invalid'
    return None
SMTP_ENABLED=os.getenv('SMTP_ENABLED','0')=='1'  # legacy flag means transactional mail enabled
# A single Render web service needs an inline worker unless explicitly disabled.
INLINE_WORKER=os.getenv('RESTOCK_INLINE_WORKER','1' if os.getenv('RENDER')=='true' else '0')=='1'
REGISTRATION=os.getenv('RESTOCK_REGISTRATION','invite' if PRODUCTION else 'open')
# Email confirmation on every new production password sign-in. Local offline demos remain unchanged.
LOGIN_EMAIL_REQUIRED=os.getenv('RESTOCK_LOGIN_EMAIL_REQUIRED','1' if PRODUCTION else '0')=='1'
SECURE=PRODUCTION or os.getenv('RESTOCK_SECURE_COOKIE','0')=='1'
DEMO_DISABLED=PRODUCTION or os.getenv('RESTOCK_DISABLE_DEMO','0')=='1'
def validate():
    if MAIL_TRANSPORT not in ('smtp','brevo'):raise RuntimeError('MAIL_TRANSPORT must be smtp or brevo')
    if REGISTRATION not in ('invite','open','verified'):raise RuntimeError('RESTOCK_REGISTRATION must be invite, verified or open')
    if PRODUCTION:
        if not DATABASE_URL.startswith(('postgresql://','postgres://')):raise RuntimeError('Production requires PostgreSQL DATABASE_URL')
        if os.getenv('RENDER')=='true' and parse_qs(urlsplit(DATABASE_URL).query,keep_blank_values=True).get('sslmode') not in (['require'],['verify-full']):raise RuntimeError('Render requires a TLS-enabled PostgreSQL URL')
        u=urlsplit(ORIGIN)
        if u.scheme!='https' or not u.hostname or u.path or u.query or u.fragment or u.username:raise RuntimeError('Production requires an HTTPS RESTOCK_ORIGIN without a path')
        if REGISTRATION=='open':raise RuntimeError('Production registration must be email-verified or invite-only')
validate()
