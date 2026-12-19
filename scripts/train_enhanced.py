"""Train two spatial condition challengers and a broad spatial identity MLP.
Only original training partitions and deterministic augmentations enter fitting."""
import json,argparse,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight
from concurrent.futures import ThreadPoolExecutor

def fit_mlp(x,y,w,hidden,iters,seed):
    c=MLPClassifier(hidden_layer_sizes=hidden,activation='relu',alpha=.035,batch_size=256,
                    learning_rate_init=.0007,max_iter=iters,random_state=seed,tol=.00015,n_iter_no_change=8,verbose=False)
    c.fit(x,y,sample_weight=w)
    return c

def dump_mlp(d,prefix,c):
    for i,(w,b) in enumerate(zip(c.coefs_,c.intercepts_)):
        d[prefix+'w'+str(i)]=w.astype('f');d[prefix+'b'+str(i)]=b.astype('f')

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--aug',required=True);p.add_argument('--target',choices=['condition','identity'],required=True);a=p.parse_args()
    rows=json.loads(Path(a.data+'.json').read_text());X=np.load(a.data+'.npy',mmap_mode='r')
    A=np.load(a.aug+'.npy',mmap_mode='r');ai=np.array(json.loads(Path(a.aug+'.json').read_text()))
    wi=json.loads(Path('models/vision_wide_meta.json').read_text());old=json.loads(Path('models/vision_produce_meta.json').read_text())
    names=wi['identity_classes'];types=old['produce']+wi['condition_types']
    train=np.array([r['partition'] in ('train','unknown_train') for r in rows]);species=np.array([r['species'] for r in rows]);lab=np.array([r['label'] for r in rows])
    if a.target=='condition':train &= (lab>=0)&np.isin(species,types)
    tr=np.flatnonzero(train);au=np.flatnonzero(train[ai]);orig_idx=np.concatenate([tr,ai[au]])
    x=np.concatenate([X[tr],A[au]],axis=0).reshape(-1,1728)
    sp=np.repeat(species[orig_idx],2);y=np.repeat(lab[orig_idx],2)
    scale=StandardScaler().fit(x);x=scale.transform(x).astype('f')
    d={'mean':scale.mean_.astype('f'),'scale':scale.scale_.astype('f')}
    print(a.target,'unique fit records',len(tr),'augmented copies',len(au),'views',len(x),flush=True)
    if a.target=='identity':
        y=np.array([names.index(v) for v in sp]);c=fit_mlp(x,y,compute_sample_weight('balanced',y),(192,96),42,527)
        assert list(c.classes_)==list(range(len(names)));dump_mlp(d,'',c)
        np.savez_compressed('models/vision_identity_spatial.npz',**d)
        print('identity MLP completed',c.n_iter_,flush=True)
    else:
        # Independent per-produce spatial classifiers plus one shared conditional
        # neural network. Balanced sampling counters class/type imbalance.
        w=[];b=[]
        for typ in types:
            mask=sp==typ
            c=LogisticRegression(C=.035,max_iter=400,class_weight='balanced',random_state=527).fit(x[mask],y[mask])
            w.append(c.coef_[0]);b.append(c.intercept_[0]);print('spatial linear',typ,int(mask.sum()),flush=True)
        d['linear_w']=np.array(w,dtype='f');d['linear_b']=np.array(b,dtype='f')
        one=np.zeros((len(x),len(types)),dtype='f');one[np.arange(len(x)),[types.index(v) for v in sp]]=4.
        z=np.concatenate([x,one],axis=1)
        c=fit_mlp(z,y,compute_sample_weight('balanced',np.array([str(t)+'|'+str(k) for t,k in zip(sp,y)])),(192,96),45,528)
        assert list(c.classes_)==[0,1];dump_mlp(d,'neural_',c)
        np.savez_compressed('models/vision_condition_spatial.npz',**d)
        print('condition MLP completed',c.n_iter_,flush=True)
    Path('../training_'+a.target+'.json').write_text(json.dumps(dict(original_fit=len(tr),augmented=len(au),views=len(x),types=types if a.target=='condition' else names)))
if __name__=='__main__':main()
