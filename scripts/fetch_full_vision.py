"""Acquire only the raw (never pre-augmented) CC BY 4.0 AgML photo benchmark.
Resizes for efficient training; keeps stable raw row IDs and labels. Run outside application runtime.
"""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import urllib.request,urllib.parse,urllib.error,io,json,time,argparse
from PIL import Image, ImageOps

DATASET="Project-AgML/fresh_rotten_fruit_classification"
def get(url, tries=3):
    for attempt in range(tries):
        try:
            req=urllib.request.Request(url,headers={'User-Agent':'ReStock-AI-academic-dataset/3.0'})
            with urllib.request.urlopen(req,timeout=35) as r:return r.read()
        except (OSError,urllib.error.HTTPError) as exc:
            if attempt==tries-1:raise
            time.sleep(1.5*(2**attempt))

def rows(offset):
    params=urllib.parse.urlencode(dict(dataset=DATASET,config='raw',split='train',offset=offset,length=100))
    payload=json.loads(get('https://datasets-server.huggingface.co/rows?'+params))
    return payload['rows']

def download(entry,destination):
    r=entry['row'];idx=int(entry['row_idx']);label=int(r['label']);fruit=r['fruit_type'].lower()
    out=destination/f'{fruit}_{label}_{idx:04d}.jpg'
    if out.exists():return True
    try:
        data=get(r['image']['src'])
        with Image.open(io.BytesIO(data)) as im:
            im=ImageOps.exif_transpose(im).convert('RGB');im.thumbnail((320,320),Image.Resampling.LANCZOS)
            im.save(out.with_suffix('.tmp'),format='JPEG',quality=91)
        out.with_suffix('.tmp').replace(out)
        return True
    except Exception as e:
        print(f'Failed row {idx}: {type(e).__name__}: {str(e)[:120]}',flush=True)
        return False

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--stride',type=int,default=1,choices=[1,2,4]);p.add_argument('--workers',type=int,default=16);args=p.parse_args()
    dest=args.output;dest.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        entries=[r for batch in ex.map(rows,range(0,3200,100)) for r in batch]
    if len(entries)!=3200 or len({r['row_idx'] for r in entries})!=3200:raise RuntimeError('Raw dataset total did not match 3200 unique rows')
    # Spread early completed downloads across every class; useful if network interrupted.
    entries.sort(key=lambda a:(a['row_idx']%100,a['row_idx']//100))
    entries=[r for r in entries if int(r['row_idx'])%args.stride==0]
    print(f'Acquiring {len(entries)} raw rows (stride={args.stride})',flush=True)
    total=0;ok=0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures=[ex.submit(download,r,dest) for r in entries]
        for f in as_completed(futures):
            ok+=int(f.result());total+=1
            if total%64==0:print(f'{total}/{len(entries)} completed; {ok} successful',flush=True)
    print(f'{ok}/{len(entries)} saved',flush=True)
    if ok!=len(entries):raise SystemExit('Some rows failed; rerun to resume')

if __name__=='__main__':main()
