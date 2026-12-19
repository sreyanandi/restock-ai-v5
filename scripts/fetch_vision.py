"""Download a reproducible small raw-image subset via HF dataset viewer."""
import concurrent.futures as cf, urllib.request, json, os, io, time
from pathlib import Path
from PIL import Image
base=Path('data/vision_samples');base.mkdir(parents=True,exist_ok=True)
def get(url):
    with urllib.request.urlopen(url,timeout=35) as r: return r.read()
def rows(offset):
    url=f'https://datasets-server.huggingface.co/rows?dataset=Project-AgML%2Ffresh_rotten_fruit_classification&config=raw&split=train&offset={offset}&length=12'
    try:return json.loads(get(url))['rows']
    except Exception as e: print('rows',offset,str(e),flush=True); return []
def photo(r):
    a=r['row'];dest=base/f"{a['fruit_type']}_{a['label']}_{r['row_idx']}.jpg"
    if dest.exists():return 1
    try:
      img=Image.open(io.BytesIO(get(a['image']['src']))).convert('RGB');img.thumbnail((160,160));img.save(dest,quality=85);return 1
    except Exception as e: print('image',r['row_idx'],str(e)[:160],flush=True);return 0
if __name__=='__main__':
    with cf.ThreadPoolExecutor(max_workers=10) as ex:
      entries=[x for batch in ex.map(rows,range(0,3200,100)) for x in batch]
      print('entries',len(entries),flush=True)
      print('downloaded',sum(ex.map(photo,entries)),flush=True)
