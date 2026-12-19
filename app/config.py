"""Environment-only configuration. Do not commit credentials."""
import os
from urllib.parse import urlsplit,parse_qs

PRODUCTION=os.getenv('RESTOCK_ENV','development').lower()=='production'
DATABASE_URL=os.getenv('DATABASE_URL','').strip()
ORIGIN=(os.getenv('RESTOCK_ORIGIN') or os.getenv('RENDER_EXTERNAL_URL') or '').rstrip('/')
MAIL_TRANSPORT=os.getenv('MAIL_TRANSPORT','smtp').lower()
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
        if SMTP_ENABLED:
            if not os.getenv('SMTP_FROM'):raise RuntimeError('SMTP_FROM required when email enabled')
            if MAIL_TRANSPORT=='smtp' and not os.getenv('SMTP_HOST'):raise RuntimeError('SMTP_HOST required for SMTP')
            if MAIL_TRANSPORT=='brevo' and not os.getenv('BREVO_API_KEY'):raise RuntimeError('BREVO_API_KEY required for Brevo')
validate()
