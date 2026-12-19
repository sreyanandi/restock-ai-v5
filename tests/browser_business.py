"""Optional real-browser functional acceptance, against an isolated local database.
Run from project root: python tests/browser_business.py
Set RESTOCK_CHROMIUM to an installed Chromium binary if needed.
"""
from pathlib import Path
import datetime,os,subprocess,sys,tempfile,time
from playwright.sync_api import sync_playwright,expect

def run(browser,base):
    ctx=browser.new_context(viewport={'width':1450,'height':1000},accept_downloads=True)
    page=ctx.new_page();errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto(base);page.get_by_role('button',name='Create a store',exact=True).first.click()
    def form_field(name):return page.locator('#f-'+name)
    def fill(fields):
        for key,value in fields.items():
            f=form_field(key)
            if f.evaluate('e=>e.tagName')=='SELECT':f.select_option(str(value))
            elif f.get_attribute('type')=='checkbox':f.set_checked(value)
            else:f.fill(str(value))
    def submit(selector,path,status=200):
        with page.expect_response(lambda r:r.url.endswith('/api'+path) and r.request.method in ('POST','PATCH')) as result:
            page.locator(selector+' button[type=submit]').click()
        r=result.value;assert r.status==status,(path,r.status,r.text())
        return {} if path=='/branches/switch' else r.json() # branch switch reloads the page
    def go(name):
        page.locator(".nav-button").filter(has_text=name).click()
        expect(page.locator('#main .page-head')).to_be_visible()
        assert 'Could not load' not in page.locator('#main').inner_text()
    def modal(action,fields,path,match=None):
        loc=page.locator('[data-action="'+action+'"]')
        if match is not None:loc=loc.locator('xpath=ancestor::tr').filter(has_text=match).locator('[data-action="'+action+'"]')
        loc.first.click();expect(page.locator('#modal-form')).to_be_visible()
        fill(fields);r=submit('#modal-form',path)
        if not page.locator('#secret-value').count():expect(page.locator('#modal-form')).not_to_be_visible()
        return r
    def api(path):r=page.request.get(base+'/api'+path);assert r.ok,(path,r.status,r.text());return r.json()
    def data():return api('/inventory')
    today=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=5,minutes=30))).date()
    date=lambda n:(today+datetime.timedelta(days=n)).isoformat()
    fill({'business':'Browser Test Retailer','name':'Test Owner','email':'owner@browser.example','password':'Secure-test-123'})
    submit('#auth-form','/register');page.get_by_text('Stock smarter.').wait_for()
    main=api('/me')['org']
    print('PASS: real-account registration',flush=True)
    go('Inventory')
    p=modal('product',{'sku':'MILK-BR','name':'Browser Milk','category':'Dairy','unit':'pack','cost':10,'price':25,'lead':2,'safety':2,'shelf':7},'/products')['id']
    b=modal('receive',{'product':p,'lot':'NEAR','qty':50,'cost':10,'expiry':date(2)},'/batches')['id']
    modal('receive',{'product':p,'lot':'LATER','qty':10,'cost':12,'expiry':date(6)},'/batches')
    modal('edit',{'name':'Browser Milk','price':26},'/products/'+str(p))
    modal('stock-count',{'actual_qty':49,'reason':'Physical count'},'/stock-count',match='NEAR')
    assert data()['products'][0]['stock']==59
    print('PASS: product create/edit, batch receipt, physical count',flush=True)
    go('Sales & Billing')
    modal('sale',{'product':p,'qty':2},'/sales')
    page.locator('[data-action=basket]').click();page.locator('#basket-lines select').first.select_option(str(p))
    page.locator('#basket-lines input[name=qty]').first.fill('3')
    r=submit('#basket-form','/sales/basket');assert r['total']==78
    page.get_by_role('button',name='Done',exact=True).click()
    assert data()['products'][0]['stock']==54
    assert api('/dashboard')['revenue']==130
    print('PASS: single sale, FEFO basket, actual totals and receipt',flush=True)
    page.locator('[data-action=import]').first.click()
    history='sku,date,quantity\n'+''.join(f'MILK-BR,{date(-i)},3\n' for i in range(1,81))
    page.locator('#import-form input[type=file]').set_input_files({'name':'history.csv','mimeType':'text/csv','buffer':history.encode()})
    assert submit('#import-form','/history/import')['imported']==80
    go('Demand Forecast');expect(page.get_by_text('Daily forecast',exact=True)).to_be_visible()
    assert len(api('/forecast/'+str(p))['forecast'])==7
    go('Restock Planner');expect(page.get_by_text('Recommended purchases',exact=True)).to_be_visible()
    go('Smart Discounts');expect(page.get_by_text('Markdown candidates',exact=True)).to_be_visible()
    modal('discount',{'confirmed':True,'price':20},'/discount',match='NEAR')
    assert next(x for x in data()['batches'] if x['id']==b)['markdown']==20
    go('Expiry & Waste');modal('waste',{'batch':b,'qty':1,'reason':'Damaged'},'/waste')
    assert api('/waste')[0]['qty']==1
    print('PASS: CSV import, 7-day forecast, restock view, markdown and waste',flush=True)
    go('Supplier Hub');supplier=modal('supplier',{'name':'Browser Farm','email':'farm@browser.example','lead':2},'/suppliers')['id']
    order=modal('order',{'supplier':supplier,'product':p,'qty':5,'cost':10,'expected':date(2)},'/orders')['id']
    page.locator('[data-action=partner-order]').first.click();expect(page.locator('#modal-form')).to_be_visible()
    submit('#modal-form','/partner-links');expect(page.locator('#secret-value')).to_be_visible()
    link=page.locator('#secret-value').input_value();page.get_by_role('button',name='Done',exact=True).click()
    partner=browser.new_context().new_page();partner.goto(link);expect(partner.locator('#partner-form')).to_be_visible()
    partner.locator('#f-decision').select_option('accepted');partner.locator('#f-message').fill('Confirmed')
    with partner.expect_response(lambda r:r.url.endswith('/api/partner/respond')) as result:partner.locator('#partner-form button[type=submit]').click()
    assert result.value.ok;partner.context.close()
    modal('order-receive',{'lot':'DELIVERY','expiry':date(5)},f'/orders/{order}/receive')
    assert data()['products'][0]['stock']==58
    go('Food Donations');dn=modal('donation',{'batch':b,'qty':3,'partner':'Test Community Center','contact':'test','confirmed':True},'/donations')['id']
    modal('donation-complete',{'confirmed':True},f'/donations/{dn}/complete')
    assert data()['products'][0]['stock']==55
    print('PASS: supplier, PO, private partner acceptance, receipt, donation handover',flush=True)
    # Actual local OCR engine, through the browser's image upload.
    import shutil,io
    if shutil.which('tesseract'):
        from PIL import Image,ImageDraw,ImageFont
        im=Image.new('RGB',(850,200),'white')
        ImageDraw.Draw(im).text((20,30),'EXP 2027-01-20',fill='black',font=ImageFont.truetype('DejaVuSans.ttf',56))
        stream=io.BytesIO();im.save(stream,format='PNG')
        go('Label Scanner');page.locator('#ocr-file').set_input_files({'name':'label.png','mimeType':'image/png','buffer':stream.getvalue()})
        with page.expect_response(lambda r:r.url.endswith('/api/ocr') and r.request.method=='POST') as result:
            page.get_by_role('button',name='Extract label text').click()
        assert result.value.ok and '2027-01-20' in result.value.json()['date_candidates']
        expect(page.locator('#ocr-result')).to_contain_text('2027-01-20')
        print('PASS: Tesseract OCR browser image upload and date candidates',flush=True)
    go('ReStock Copilot')
    page.get_by_role('button',name='Show current inventory').click()
    expect(page.locator('#chat-log')).to_contain_text('Browser Milk')
    go('Reports')
    with page.expect_download() as download:page.get_by_role('link',name='↓ History CSV').click()
    assert 'restock-history.csv'==download.value.suggested_filename
    go('Notifications');expect(page.get_by_text('Browser Farm accepted')).to_be_visible()
    page.get_by_role('button',name='Mark all read').click()
    expect(page.get_by_text('Read',exact=True).first).to_be_visible()
    go('Model Lab');expect(page.get_by_text('Results by fruit')).to_be_visible()
    print('PASS: grounded copilot, CSV download, notification read, model metrics',flush=True)
    go('Business Operations')
    branch=modal('new-branch',{'name':'Branch Two','location':'Mysuru'},'/branches')['id']
    page.locator('[data-action=switch-branch]').first.click();fill({'org':branch});submit('#modal-form','/branches/switch')
    page.get_by_text('Stock smarter.').wait_for();assert api('/me')['org']==branch and data()['products']==[]
    go('Business Operations');page.locator('[data-action=new-integration]').first.click()
    fill({'label':'Test till'});submit('#modal-form','/integrations');expect(page.locator('#secret-value')).to_be_visible()
    assert page.locator('#secret-value').input_value().startswith('rs_live_')
    page.get_by_role('button',name='Done',exact=True).click()
    go('Team & Activity');modal('staff',{'name':'Browser Staff','email':'staff@browser.example','password':'Staff-test-123'},'/staff')
    expect(page.get_by_text('Browser Staff',exact=True)).to_be_visible()
    print('PASS: new branch, branch switch/isolation, integration key, staff onboarding',flush=True)
    # Verify employee menu permissions and self-service password change in the UI,
    # not only the backend authorization.
    page.locator('[data-action=logout]').click()
    expect(page.get_by_role('button',name='Sign in',exact=True)).to_be_visible()
    page.get_by_role('button',name='Sign in',exact=True).click()
    fill({'email':'staff@browser.example','password':'Staff-test-123'})
    submit('#auth-form','/login');page.get_by_text('Stock smarter.').wait_for()
    assert api('/me')['role']=='employee'
    go('Inventory');expect(page.locator('[data-action=product]')).to_have_count(0)
    expect(page.locator('[data-action=receive]')).to_be_visible()
    go('Sales & Billing');expect(page.locator('[data-action=import]')).to_have_count(0)
    go('Supplier Hub');expect(page.locator('[data-action=supplier]')).to_have_count(0)
    expect(page.locator('[data-action=order]')).to_have_count(0)
    go('Team & Activity')
    modal('password-change',{'current_password':'Staff-test-123','new_password':'New-staff-test-123'},'/password/change')
    assert api('/me')['role']=='employee'
    print('PASS: employee sign-in, role-appropriate controls, self-service password change',flush=True)
    assert not errors,errors
    ctx.close()
    print('ALL BUSINESS BROWSER WORKFLOWS PASSED',flush=True)

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as td:
        env={**os.environ,'RESTOCK_DB':str(Path(td)/'business.db'),'RESTOCK_ENV':'development','RESTOCK_REGISTRATION':'open','DATABASE_URL':'','RESTOCK_INLINE_WORKER':'0','SMTP_ENABLED':'0','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
        base='http://127.0.0.1:8801'
        server=subprocess.Popen([sys.executable,'-m','uvicorn','app.main:app','--host','127.0.0.1','--port','8801'],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        try:
            time.sleep(2)
            with sync_playwright() as pw:
                executable=os.getenv('RESTOCK_CHROMIUM')
                browser=pw.chromium.launch(**({'executable_path':executable} if executable else {}),headless=True,args=['--no-sandbox','--disable-dev-shm-usage'])
                run(browser,base);browser.close()
        finally:server.terminate();server.wait(timeout=15)
