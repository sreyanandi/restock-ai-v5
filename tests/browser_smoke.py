"""Optional: pip install playwright; playwright install chromium; run from project root."""
from playwright.sync_api import sync_playwright
import os,sys,time,subprocess,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
with tempfile.TemporaryDirectory() as td:
 env=os.environ.copy();env['RESTOCK_DB']=str(Path(td)/'smoke.db');env['OPENBLAS_NUM_THREADS']='1';env['OMP_NUM_THREADS']='1'
 server=subprocess.Popen([sys.executable,'-m','uvicorn','app.main:app','--host','127.0.0.1','--port','8799'],env=env,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 try:
  time.sleep(2)
  with sync_playwright() as p:
   executable=os.getenv('RESTOCK_CHROMIUM')
   b=p.chromium.launch(**({'executable_path':executable} if executable else {}),headless=True,args=['--no-sandbox','--disable-dev-shm-usage'])
   page=b.new_page(viewport={'width':1440,'height':1000});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
   page.goto('http://127.0.0.1:8799',timeout=40000);page.get_by_text('Explore live demo').click(timeout=40000);page.get_by_text('Stock smarter.').wait_for(timeout=40000)
   page.screenshot(path=str(Path('docs/dashboard-preview.png')),full_page=True)
   for name in ['Inventory','Sales & Billing','Demand Forecast','Restock Planner','Freshness Scanner','Label Scanner','Expiry & Waste','Smart Discounts','ReStock Copilot','Supplier Hub','Food Donations','Reports','Model Lab','Team & Activity','Business Operations','Notifications']:
    page.locator('.nav-button').filter(has_text=name).click();page.locator('#main .page-head').wait_for(timeout=25000)
    assert 'Could not load' not in page.locator('#main').inner_text(),name
    print(name,'OK',flush=True)
   page.locator('.nav-button').filter(has_text='Freshness Scanner').click()
   from PIL import Image
   from app.produce_vision import inspect
   fixture=None
   for candidate in sorted(Path('data/vision_samples').glob('apple_*.jpg')):
    with Image.open(candidate) as im:
     result=inspect(im,'apple')
    if result['identified_produce']=='apple' and result['heatmap']:fixture=candidate;break
   assert fixture
   page.locator('#vision-file').set_input_files(str(fixture))
   page.get_by_role('button',name='Analyze image').click()
   page.get_by_text('Two-view model scores').wait_for(timeout=25000)
   outcome=page.locator('#vision-result h2').inner_text()
   assert outcome in ('No visible spoilage detected','Visible spoilage suspected','Manual review required'),outcome
   assert 'MobileNetV3-Small' in page.locator('#vision-result').inner_text() and 'Apple-specific head' in page.locator('#vision-result').inner_text()
   assert page.locator('#vision-result .vision-evidence').count()==1
   page.locator('#vision-focus').select_option('cnn')
   page.get_by_role('button',name='Analyze image').click()
   page.get_by_text('Two-view model scores').wait_for(timeout=25000)
   assert page.locator('#vision-result h2').inner_text()==outcome
   print('Freshness Scanner: V5.2 identity and condition head and CAM, unchanged result across focus selection, and result rendering passed',flush=True)
   # Optional private regression crop supplied by operator; no photo bundled.
   private_fixture=os.getenv('RESTOCK_REPORTED_PHOTO')
   if private_fixture:
    page.locator('#vision-focus').select_option('auto')
    page.locator('#vision-file').set_input_files(private_fixture)
    page.get_by_role('button',name='Analyze image').click()
    page.get_by_text('Likely apple — visible spoilage suspected',exact=True).wait_for(timeout=25000)
    assert 'Likely apple (confirm type)' in page.locator('#vision-result').inner_text()
    assert 'Visible-spoilage evidence:' in page.locator('#vision-result').inner_text()
    print('Private reported photo browser upload: likely apple, visible spoilage suspected',flush=True)
   page.locator('.nav-button').filter(has_text='Inventory').click();page.get_by_text('Add product',exact=False).first.click();page.locator('#f-sku').fill('UI-TEST');page.locator('#f-name').fill('UI Test Product');page.locator('#f-category').fill('Pantry');page.locator('#f-cost').fill('20');page.locator('#f-price').fill('30');page.get_by_role('button',name='Save product').click();page.get_by_text('UI Test Product').wait_for(timeout=15000)
   page.locator('.nav-button').filter(has_text='Sales & Billing').click();page.get_by_text('Retail basket',exact=False).first.click();page.locator('#basket-lines select').first.select_option(index=1);page.get_by_role('button',name='Complete basket').click();page.get_by_text('Sales record #',exact=False).wait_for(timeout=15000);page.get_by_role('button',name='Done').click()
   print('Basket checkout UI passed',flush=True)
   page.set_viewport_size({'width':390,'height':844});page.locator('.mobile-menu').click();page.locator('.nav-button').filter(has_text='Overview').click();page.get_by_text('Stock smarter.').wait_for(timeout=25000);page.screenshot(path='docs/mobile-preview.png',full_page=True)
   assert not errors,errors
   print('Desktop/mobile navigation and create-product smoke passed',flush=True);b.close()
 finally:server.terminate();server.wait(timeout=15)
