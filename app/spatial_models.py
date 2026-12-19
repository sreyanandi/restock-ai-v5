"""CPU inference for trained spatial-feature challengers, with validated artifacts."""
from functools import lru_cache
from pathlib import Path
import hashlib,json
import numpy as np
from .transfer_common import sigmoid
from .produce_common import compute
from .identity_ensemble import neural_prob,load_identity,softmax,base_accept
ROOT=Path(__file__).resolve().parents[1]

def _read(name,sha,shapes):
    p=ROOT/'models'/name
    if hashlib.sha256(p.read_bytes()).hexdigest()!=sha:raise RuntimeError(name+' checksum mismatch')
    with np.load(p,allow_pickle=False) as f:d={k:f[k] for k in f.files}
    if set(d)!=set(shapes) or any(d[k].shape!=v or not np.isfinite(d[k]).all() for k,v in shapes.items()) or np.any(d['scale']<=0):
        raise RuntimeError(name+' invalid arrays')
    return d

@lru_cache(maxsize=1)
def load_spatial():
    m=json.loads((ROOT/'models/vision_spatial_policy.json').read_text())
    types=m['condition_types'];names=m['identity_classes'];n=len(types)
    c=_read('vision_condition_spatial.npz',m['condition_sha256'],{'mean':(1728,),'scale':(1728,),'linear_w':(n,1728),'linear_b':(n,),
       'neural_w0':(1728+n,192),'neural_b0':(192,),'neural_w1':(192,96),'neural_b1':(96,),'neural_w2':(96,1),'neural_b2':(1,)})
    i=_read('vision_identity_spatial.npz',m['identity_sha256'],{'mean':(1728,),'scale':(1728,),'w0':(1728,192),'b0':(192,),'w1':(192,96),'b1':(96,),'w2':(96,len(names)),'b2':(len(names),)})
    if (len(types)!=len(set(types)) or len(names)!=len(set(names)) or names[-1]!='unknown' or not set(types).issubset(names)
        or set(m['condition_policies'])!=set(types)):raise RuntimeError('Invalid spatial model label order')
    for p in m['condition_policies'].values():
        if len(p['weights'])!=3 or not np.isclose(sum(p['weights']),1) or min(p['weights'])<0 or not 0<=p['fresh']<p['spoil']<=1.01 or not 0<=p['other']<=1:raise RuntimeError('Invalid condition policy')
    return c,i,m

def spatial_prob(feat,h):
    z=(feat-h['mean'])/h['scale']
    for j in range(2):z=np.maximum(z@h[f'w{j}']+h[f'b{j}'],0)
    return softmax(z@h['w2']+h['b2'])

def identity_components(feat,linear,old_neural,old_policy,new_neural):
    _,lin,sim=compute(feat[...,:576],linear)
    oldml=neural_prob(feat[...,:576],old_neural)
    oldp=(1-old_policy['weight'])*lin+old_policy['weight']*oldml
    newp=spatial_prob(feat,new_neural)
    return lin,oldml,oldp,newp,sim

def identity_features(parts,weight):
    lin,oldml,oldp,newp,sim=parts
    p=(1-weight)*oldp+weight*newp;avg=p.mean(axis=-2);idx=avg.argmax(axis=-1)
    score=np.take_along_axis(avg,idx[...,None],axis=-1)[...,0]
    ss=np.take_along_axis(sim.mean(axis=-2),np.minimum(idx,sim.shape[-1]-1)[...,None],axis=-1)[...,0]
    margin=np.sort(avg,axis=-1)[...,-1]-np.sort(avg,axis=-1)[...,-2]
    agree=np.all(p.argmax(axis=-1)==idx[...,None],axis=-1)
    if weight==0:heads=(lin.mean(axis=-2).argmax(axis=-1)==idx)&(oldml.mean(axis=-2).argmax(axis=-1)==idx)
    else:heads=(oldp.mean(axis=-2).argmax(axis=-1)==idx)&(newp.mean(axis=-2).argmax(axis=-1)==idx)
    return idx,score,ss,margin,agree,heads

def identify_spatial(feat,linear,wide):
    _,new,m=load_spatial();old,op=load_identity()
    if m['identity_classes']!=wide['identity_classes']:raise RuntimeError('Spatial identity label mismatch')
    policy=m['identity_policy']
    ft=identity_features(identity_components(feat,linear,old,op,new),policy['weight'])
    idx,score,ss,_,_,_=ft
    return wide['identity_classes'][int(idx)],float(score),float(ss),bool(base_accept(ft,len(wide['species']),policy)),bool(ft[5])

def condition_challengers(feat,h,idx,n):
    z=(feat-h['mean'])/h['scale']
    linear=sigmoid(z@h['linear_w'][idx]+h['linear_b'][idx])
    typ=np.zeros(z.shape[:-1]+(n,),dtype='f');typ[...,idx]=4.
    a=np.concatenate([z,typ],axis=-1)
    for j in range(2):a=np.maximum(a@h[f'neural_w{j}']+h[f'neural_b{j}'],0)
    neural=sigmoid((a@h['neural_w2']+h['neural_b2'])[...,0])
    return linear,neural

def condition_mix(old,feat,h,typ,m):
    idx=m['condition_types'].index(typ);p=m['condition_policies'][typ]
    spatial,neural=condition_challengers(feat,h,idx,len(m['condition_types']))
    w=p['weights'];score=w[0]*old+w[1]*spatial+w[2]*neural
    return score,spatial,neural

def decide_condition(score,p):
    lo=np.min(score,axis=-1);hi=np.max(score,axis=-1)
    fresh=(hi<=p['fresh'])&p['fresh_enabled'];bad=(hi>=p['spoil'])&(lo>=p['other'])
    return np.where(fresh,0,np.where(bad,1,2))

def condition_cam(f,features,h,typ,m,old_score,old_weight,old_scale):
    """Relative gradient × feature activation for the actual selected blend.
    Max-pool gradient is distributed across ties; std uses its derivative."""
    j=m['condition_types'].index(typ);weights=m['condition_policies'][typ]['weights']
    z=(features-h['mean'])/h['scale'];n=len(m['condition_types'])
    old_grad=weights[0]*float(old_score*(1-old_score))*old_weight/old_scale
    pl=float(sigmoid(z@h['linear_w'][j]+h['linear_b'][j]))
    g=weights[1]*pl*(1-pl)*h['linear_w'][j]/h['scale']
    typv=np.zeros(n,dtype='f');typv[j]=4.
    u=np.concatenate([z,typv]);a=u@h['neural_w0']+h['neural_b0'];b=np.maximum(a,0)@h['neural_w1']+h['neural_b1'];pn=float(sigmoid((np.maximum(b,0)@h['neural_w2']+h['neural_b2'])[0]))
    back=((h['neural_w2'][:,0]*(b>0))@h['neural_w1'].T)*(a>0)
    g+=weights[2]*pn*(1-pn)*(back@h['neural_w0'].T)[:1728]/h['scale']
    mean=f.mean(axis=(-2,-1),keepdims=True);N=f.shape[-1]*f.shape[-2]
    ismax=f==f.max(axis=(-2,-1),keepdims=True);maxgrad=ismax/np.maximum(ismax.sum(axis=(-2,-1),keepdims=True),1)
    std=features[1152:1728,None,None]
    grad=(g[:576]+old_grad)[:,None,None]/N+g[576:1152,None,None]*maxgrad+g[1152:,None,None]*(f-mean)/(N*np.maximum(std,1e-6))
    return (grad*f).sum(axis=0)
