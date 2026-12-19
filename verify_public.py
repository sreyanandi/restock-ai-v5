"""Read-only deployed application checks. No credentials or retailer records required."""
import json, re, sys, time, urllib.request, urllib.error

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args):return None

def verify(url):
    base=url.rstrip('/')
    if not re.fullmatch(r'https://[a-zA-Z0-9-]+\.onrender\.com',base):
        raise ValueError('Enter the HTTPS onrender.com service URL without a path')
    opener=urllib.request.build_opener(NoRedirect())
    def fetch(path,status=200):
        try:r=opener.open(base+path,timeout=95)
        except urllib.error.HTTPError as e:r=e
        with r:
            if r.status!=status:raise ValueError(f'{path} returned HTTP {r.status}, expected {status}')
            return r.read(2000000)
    h=json.loads(fetch('/api/health'))
    if h.get('status')!='ok' or h.get('database')!='postgresql' or not all(h.get(k) is True for k in ('forecast_model','vision_model','ocr')):
        raise ValueError('Check database, OCR and model assets')
    inference=json.loads(fetch('/api/model-health'))
    if (inference.get('status')!='ok' or inference.get('version')!='5.2.4' or inference.get('policy')!='produce-5'
        or not all(inference.get('execution_probe',{}).get(k) is True for k in ('forecast','rf','mlp','cnn','transfer'))):
        raise ValueError('Deployed model inference verification failed; update to the current release and inspect logs')
    cfg=json.loads(fetch('/api/public-config'))
    if not (cfg.get('production') is True and cfg.get('demo_enabled') is False and cfg.get('registration')=='verified' and cfg.get('verification_available') is True and cfg.get('login_verification_required') is True and cfg.get('auth_mail_direct') is True and cfg.get('mail_transport')=='brevo'):
        raise ValueError('Production or registration configuration failed')
    if b'/static/app.js' not in fetch('/') or not fetch('/static/app.js'):raise ValueError('Frontend missing')
    for route in ('/api/me','/api/inventory','/api/dashboard'):fetch(route,401)
    print('PASS HTTPS, PostgreSQL health, actual trained model execution, OCR, frontend, signup settings and anonymous access checks')
    print('Verify actual email delivery, inventory persistence and branch permissions separately.')
if __name__=='__main__':
    url=sys.argv[1] if len(sys.argv)>1 else input('Public Render URL > ').strip()
    for attempt in range(3):
        try:verify(url);break
        except (OSError,ValueError) as e:
            if attempt==2:raise SystemExit(str(e))
            print('Retrying after possible cold start');time.sleep(8)
