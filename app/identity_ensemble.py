"""Lightweight dual-head identity inference and independently localized recognition.
Only thresholds selected from validation data are deployed. No online APIs."""
from functools import lru_cache
from pathlib import Path
import hashlib,json
import numpy as np
from .produce_common import compute
ROOT=Path(__file__).resolve().parents[1]

def softmax(v):
    v=np.exp(v-v.max(axis=-1,keepdims=True));return v/v.sum(axis=-1,keepdims=True)

@lru_cache(maxsize=1)
def load_identity():
    d=ROOT/'models';p=d/'vision_identity_mlp.npz';m=json.loads((d/'vision_identity_policy.json').read_text())
    if hashlib.sha256(p.read_bytes()).hexdigest()!=m['mlp_sha256']:raise RuntimeError('Identity MLP checksum mismatch')
    if hashlib.sha256((d/'vision_wide_heads.npz').read_bytes()).hexdigest()!=m['linear_sha256']:raise RuntimeError('Identity linear checksum mismatch')
    with np.load(p,allow_pickle=False) as data:h={k:data[k] for k in data.files}
    n=len(m['identity_classes']);shapes={'mean':(576,),'scale':(576,),'w0':(576,192),'b0':(192,),'w1':(192,96),'b1':(96,),'w2':(96,n),'b2':(n,)}
    if set(h)!=set(shapes) or any(h[k].shape!=v or not np.isfinite(h[k]).all() for k,v in shapes.items()) or np.any(h['scale']<=0):raise RuntimeError('Invalid identity model arrays')
    return h,m

def neural_prob(emb,h):
    z=(emb-h['mean'])/h['scale']
    for i in range(2):z=np.maximum(z@h[f'w{i}']+h[f'b{i}'],0)
    return softmax(z@h['w2']+h['b2'])

def ensemble_features(emb,linear,neural,weight):
    # Single image or batch; the penultimate dimension is the two views.
    _,lin,sim=compute(emb,linear);ml=neural_prob(emb,neural)
    p=(1-weight)*lin+weight*ml;avg=p.mean(axis=-2);idx=avg.argmax(axis=-1)
    score=np.take_along_axis(avg,idx[...,None],axis=-1)[...,0]
    ss=np.take_along_axis(sim.mean(axis=-2),np.minimum(idx,sim.shape[-1]-1)[...,None],axis=-1)[...,0]
    margin=np.sort(avg,axis=-1)[...,-1]-np.sort(avg,axis=-1)[...,-2]
    agree=np.all(p.argmax(axis=-1)==idx[...,None],axis=-1)
    heads_agree=(lin.mean(axis=-2).argmax(axis=-1)==idx)&(ml.mean(axis=-2).argmax(axis=-1)==idx)
    return idx,score,ss,margin,agree,heads_agree

def base_accept(features,unknown,policy):
    idx,score,ss,margin,agree,heads_agree=features
    return (idx!=unknown)&(score>=policy['confidence'])&(ss>=policy['similarity'])&(margin>=policy['margin'])&agree&((heads_agree) if policy['heads_agree'] else True)

def route_identity(name,score,similarity,accepted,detection,policy,head_agreement=False):
    """Strong consistent detections may resolve conflicts only through a
    class-specific validated gate. Ambiguous conflicting evidence abstains.
    Detector-only accepted identity never authorizes a fresh-looking decision."""
    source='classifier' if accepted else 'rejected';provisional=False
    if detection:
        dn,ds=detection['name'],float(detection['score'])
        threshold=policy['detector_thresholds'].get(dn,1.01)
        if accepted and name==dn:
            return name,score,similarity,True,'agreement',False
        if accepted and score>=policy['protect_confidence'] and head_agreement:
            return name,score,similarity,True,'classifier',False
        if ds>=threshold:
            return dn,ds,None,True,'detector',False
        if ds>=policy['conflict_floor']:
            return dn,ds,None,False,'detector-candidate',True
    return name,score,similarity,accepted,source,provisional

def identify(emb,linear,wide):
    neural,policy=load_identity()
    if policy['identity_classes']!=wide['identity_classes']:raise RuntimeError('Identity label order mismatch')
    ft=ensemble_features(emb,linear,neural,policy['weight'])
    idx,sc,ss,_,_,_=ft
    return wide['identity_classes'][int(idx)],float(sc),float(ss),bool(base_accept(ft,len(wide['species']),policy)),bool(ft[5])
