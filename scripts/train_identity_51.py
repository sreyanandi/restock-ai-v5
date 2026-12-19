"""Train nonlinear broad identity challenger and cache honest held-out detector results.
Training only on existing fit partitions; selection uses validation."""
import argparse,collections,hashlib,json,sys,os,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.preprocessing import StandardScaler
from PIL import Image
from multiprocessing import Pool

def load_data(root,old):
    """Return original split records with paths and embeddings."""
    root,old=Path(root),Path(old)
    rows=json.loads((root/'wide-records.json').read_text());E={};oldmap={}
    for st in ['base','large','ood-produce']:
        rr=json.loads((old/(st+'-records.json')).read_text());X=np.load(old/(st+'-features.npz'))['X']
        for r,e in zip(rr,X):oldmap[r['source'],r['key']]=r;E[r['source'],r['key']]=e
    new=[r for r in rows if (r['source'],r['key']) not in E]
    for r,e in zip(new,np.load(root/'wide-features.npz')['X']):E[r['source'],r['key']]=e
    for r in json.loads(Path('docs/produce_v4_split_manifest.json').read_text()):
        if r['source']=='ood-produce':continue
        q=dict(oldmap[r['source'],r['key']],partition=r['partition'])
        if q['partition'].startswith('unknown'):q['species']='unknown'
        rows.append(q)
    m=json.loads(Path('models/vision_wide_meta.json').read_text())
    names=m['identity_classes']
    rows=[r for r in rows if r['species'] in names]
    return rows,E,names
def cache_one(r):
    from app.produce_detector import consistent_detect
    try:
        with Image.open(r['path']) as im:ds=consistent_detect(im.convert('RGB'))
        d=ds[0] if ds else None
        return (r['source'],r['key'],d)
    except Exception as e:raise RuntimeError(r['path']) from e

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--old',required=True);p.add_argument('--cache',required=True);p.add_argument('--stage',choices=['train','detector'],required=True);p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    rows,E,names=load_data(a.root,a.old)
    if a.stage=='detector':
        pool=[r for r in rows if r['partition'] in ('validation','unknown_validation','test','unknown_test','external')]
        # Existing detector cache predates the 50-class sources. Use only
        # fully matching original filenames if possible; rerun to guarantee parity.
        print('detector cache count',len(pool),flush=True)
        result=[]
        with Pool(a.workers) as p:
            for k,x in enumerate(p.imap(cache_one,pool,chunksize=8)):
                result.append(x)
                if k%500==0:print('detected',k,flush=True)
        Path(a.cache).write_text(json.dumps(result));return
    fit=[r for r in rows if r['partition'] in ('train','unknown_train')]
    X=np.array([E[r['source'],r['key']] for r in fit],dtype='f').reshape(-1,576)
    y=np.repeat([names.index(r['species']) for r in fit],2)
    sc=StandardScaler().fit(X);X=sc.transform(X).astype('f');sw=compute_sample_weight('balanced',y)
    # Fixed-seed nonlinear multilayer perceptron classifier. No validation
    # or test examples in fitting; sample-weighting prevents majority classes winning.
    clf=MLPClassifier(hidden_layer_sizes=(192,96),activation='relu',alpha=.02,batch_size=256,
                      learning_rate_init=.001,max_iter=55,random_state=615,tol=1e-4,n_iter_no_change=8,verbose=True)
    clf.fit(X,y,sample_weight=sw)
    assert list(clf.classes_)==list(range(len(names)))
    h=dict(mean=sc.mean_.astype('f'),scale=sc.scale_.astype('f'))
    for i,(w,b) in enumerate(zip(clf.coefs_,clf.intercepts_)):h[f'w{i}']=w.astype('f');h[f'b{i}']=b.astype('f')
    model=Path('models/vision_identity_mlp.npz');np.savez_compressed(model,**h)
    print('weights',model.stat().st_size,'fit images',len(fit),'sha',hashlib.sha256(model.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
