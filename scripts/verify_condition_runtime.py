"""End-to-end replay of all reserved condition-labelled and unknown test photos.
Use --app-root to compare an unmodified release using exactly the same records."""
import argparse,json,sys,collections,time
from pathlib import Path
from multiprocessing import Pool
from PIL import Image

def init(root):
    sys.path.insert(0,root)
def one(r):
    from app.produce_vision import inspect
    with Image.open(r['path']) as im:out=inspect(im)
    typ=r['species'];label=r['label'];identity=out['identified_produce'];result=out['result'];d=collections.Counter(images=1)
    if typ=='unknown':
        d['unknown_rejected' if identity=='unknown' else 'unknown_accepted']+=1
        if result=='fresh-looking':d['unknown_fresh']+=1
        elif result=='visibly spoiled':d['unknown_spoiled']+=1
    else:
        d['identity_correct' if identity==typ else 'identity_review' if identity=='unknown' else 'identity_wrong']+=1
        d['condition_labelled']+=1
        d['fresh_total' if label==0 else 'spoiled_total']+=1
        if result=='uncertain':d['condition_review']+=1
        elif identity==typ and (result=='visibly spoiled')==bool(label):
            d['condition_correct']+=1
            d['fresh_correct' if label==0 else 'spoiled_correct']+=1
        else:d['condition_wrong']+=1
        if label==1 and result=='fresh-looking':d['false_fresh']+=1
        if label==0 and result=='visibly spoiled':d['false_spoiled']+=1
    if out.get('candidate_produce'):d['provisional']+=1
    return ('external' if r['partition']=='external' else 'unknown' if typ=='unknown' else 'test'),typ,dict(d)
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--app-root',default=str(Path(__file__).resolve().parents[1]));p.add_argument('--output',required=True);p.add_argument('--workers',type=int,default=5);a=p.parse_args()
    root=str(Path(a.app_root).resolve());rows=json.loads(Path(a.data+'.json').read_text())
    wm=json.loads((Path(root)/'models/vision_wide_meta.json').read_text());types=wm['legacy_condition_types']+wm['condition_types']
    rr=[r for r in rows if (r['species'] in types and r['partition'] in ('test','external') and r['label'] in (0,1)) or (r['species']=='unknown' and r['partition']=='unknown_test')]
    by=collections.defaultdict(lambda:collections.defaultdict(collections.Counter));st=time.monotonic()
    with Pool(a.workers,initializer=init,initargs=(root,)) as pool:
        for j,(fold,typ,counts) in enumerate(pool.imap(one,rr,chunksize=4)):
            by[fold][typ].update(counts)
            if j%400==0:print(j,len(rr),'seconds',round(time.monotonic()-st),flush=True)
    totals={}
    for fold,v in by.items():
        c=collections.Counter()
        for d in v.values():c.update(d)
        totals[fold]=dict(c)
    out=dict(method='All reserved condition-labelled test and source-held-out photos plus unknown-test photos, actual inspect(auto) with original input files',totals=totals,by_type={fold:{k:dict(v) for k,v in t.items()} for fold,t in by.items()})
    Path(a.output).write_text(json.dumps(out,indent=2));print(json.dumps(totals),flush=True)
if __name__=='__main__':main()
