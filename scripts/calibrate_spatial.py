"""Select using validation only; evaluate frozen selection on previously reserved tests."""
import argparse,json,sys,hashlib,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from app.identity_ensemble import load_identity,base_accept
from app.spatial_models import identity_components,identity_features,condition_challengers,decide_condition
from app.produce_common import compute
from app.transfer_common import sigmoid

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def metrics(y,p):
    f=y==0;s=y==1
    return dict(images=len(y),fresh=int(f.sum()),spoiled=int(s.sum()),correct=int(np.sum(p==y)),wrong=int(np.sum((p!=2)&(p!=y))),review=int(np.sum(p==2)),false_fresh=int(np.sum(s&(p==0))),false_spoiled=int(np.sum(f&(p==1))),fresh_correct=int(np.sum(f&(p==0))),spoiled_correct=int(np.sum(s&(p==1))))
def imetrics(y,p,unknown):
    k=y!=unknown
    return dict(images=len(y),known=int(k.sum()),correct=int(np.sum(k&(p==y))),wrong=int(np.sum(k&(p!=y)&(p!=unknown))),manual_reviews=int(np.sum(k&(p==unknown))),unknown=int((~k).sum()),unknown_rejected=int(np.sum(~k&(p==unknown))),unknown_accepted=int(np.sum(~k&(p!=unknown))))
def route(ft,p,dn,ds,unknown):
    idx,conf,_,_,_,heads=ft;ac=base_accept(ft,unknown,p);out=np.where(ac,idx,unknown)
    conflict=(dn!=unknown)&(dn!=out);protected=ac&(conf>=p['protect_confidence'])&heads
    # V5.1 found insufficient precision to let detector-only candidates count
    # as confirmed identity. Preserve that safeguard.
    return np.where(conflict&~protected&(ds>=p['conflict_floor']),unknown,out)
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--detector',required=True);a=p.parse_args()
    rows=json.loads(Path(a.data+'.json').read_text());X=np.load(a.data+'.npy',mmap_mode='r')
    sp=np.array([r['species'] for r in rows]);label=np.array([r['label'] for r in rows]);part=np.array([r['partition'] for r in rows])
    wmeta=json.loads(Path('models/vision_wide_meta.json').read_text());ometa=json.loads(Path('models/vision_produce_meta.json').read_text())
    wh=dict(np.load('models/vision_wide_heads.npz'));oh=dict(np.load('models/vision_produce_heads.npz'));c=dict(np.load('models/vision_condition_spatial.npz'));new=dict(np.load('models/vision_identity_spatial.npz'));old,op=load_identity()
    types=ometa['produce']+wmeta['condition_types'];names=wmeta['identity_classes'];unk=len(names)-1
    # Select per-type condition mixtures and two-view thresholds on validation.
    def condition_data(x,typ):
        if typ in ometa['produce']:
            k=ometa['produce'].index(typ);z=(x[...,:576]-oh['mean'])/oh['scale'];o=sigmoid(z@oh['produce_w'][k]+oh['produce_b'][k]);lo,hi=ometa['condition_thresholds'][typ]
        else:
            k=wmeta['condition_types'].index(typ);z=(x[...,:576]-wh['condition_mean'])/wh['condition_scale'];o=sigmoid(z@wh['condition_w'][k]+wh['condition_b'][k]);lo,hi=wmeta['thresholds'][typ]
        _,p,s=compute(x[...,:576],oh);avg=p.mean(1);i=avg.argmax(1);sim=s.mean(1)[np.arange(len(i)),np.minimum(i,s.shape[-1]-1)];ok=(i<len(ometa['produce']))&(avg.max(1)>=ometa['identity_threshold'])&(sim>=ometa['similarity_threshold'])&(p.argmax(-1)==i[:,None]).all(1)
        narrow=ok&(np.array(ometa['identity_classes'])[i]==typ)
        fresh_enabled=typ not in ometa['fresh_disabled'] and typ not in wmeta['fresh_disabled'] and typ!='potato'
        lin,nn=condition_challengers(x,c,types.index(typ),len(types))
        return o,lin,nn,narrow,dict(fresh=lo,spoil=hi,other=0.,fresh_enabled=fresh_enabled,weights=[1.,0.,0.])
    def run(p,ss,narrow):return np.where((decide_condition(ss,p)==0)&~narrow,2,decide_condition(ss,p))
    condpol={};condreport={part:{} for part in ('validation','test','external')}
    mixes=[(1,0,0),(0,1,0),(0,0,1),(0,.5,.5),(.2,.4,.4),(.5,.25,.25),(.4,.6,0),(.4,0,.6),(.25,.5,.25)]
    for typ in types:
        ix=(sp==typ)&(part=='validation')&np.isin(label,[0,1]);x=np.asarray(X[ix]);y=label[ix]
        o,l,n,narrow,baseline=condition_data(x,typ)
        best=None
        for weights in mixes:
            score=weights[0]*o+weights[1]*l+weights[2]*n;raw=(score.mean(1)>=.5).astype(int);rawgood=int((raw==y).sum())
            lo=score.min(1);hi=score.max(1)
            for fresh,spoil,other in itertools.product([0.,.01,.025,.05,.1,.15,.2,.25,.3,.35,.4,.45,.5],[.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,.99,1.01],[0,.15,.3,.5]):
                if fresh>=spoil:continue
                pred=np.where((hi<=fresh)&baseline['fresh_enabled']&narrow,0,np.where((hi>=spoil)&(lo>=other),1,2));res=metrics(y,pred)
                if res['false_fresh']>max(1,int(.02*res['spoiled'])) or res['false_spoiled']>int(.05*res['fresh']):continue
                key=(res['correct']-5*res['false_fresh']-3*res['false_spoiled'],res['correct'],rawgood,-res['wrong'])
                if best is None or key>best[0]:best=(key,dict(weights=list(weights),fresh=fresh,spoil=spoil,other=other,fresh_enabled=baseline['fresh_enabled']))
        if best is None:raise RuntimeError('No condition policy '+typ)
        q=best[1];condpol[typ]=q
        for fold in condreport:
            ix=(sp==typ)&(part==fold)&np.isin(label,[0,1]);y=label[ix]
            if not len(y):continue
            o,l,n,narrow,b=condition_data(np.asarray(X[ix]),typ)
            sc=q['weights'][0]*o+q['weights'][1]*l+q['weights'][2]*n
            condreport[fold][typ]={'baseline':dict(metrics(y,run(b,o,narrow)),raw_correct=int(((o.mean(1)>=.5)==y).sum())),'enhanced':dict(metrics(y,run(q,sc,narrow)),raw_correct=int(((sc.mean(1)>=.5)==y).sum()))}
        print('condition',typ,q,'validation',best[0],flush=True)
    def total(report):
        return {mode:{k:sum(v[mode][k] for v in report.values()) for k in next(iter(report.values()))[mode]} for mode in ['baseline','enhanced']}
    totals={fold:total(r) for fold,r in condreport.items()};print('CONDITION TOTALS',totals,flush=True)
    # Identity validation: reuse the localization results from the raw source
    # photos; report the old policy and new one on precisely the same examples.
    det={(s,k):d for s,k,d in json.loads(Path(a.detector).read_text())}
    def identity_data(fold):
        ii=np.flatnonzero(np.isin(part,[fold,'unknown_'+fold]));x=np.asarray(X[ii]);y=np.array([names.index(v) for v in sp[ii]])
        ds=[det[rows[j]['source'],rows[j]['key']] for j in ii]
        dn=np.array([names.index(d['name']) if d else unk for d in ds]);dr=np.array([d['score'] if d else 0 for d in ds])
        return ii,identity_components(x,wh,old,op,new),y,dn,dr
    ii,com,y,dn,ds=identity_data('validation');best=None
    oldq=dict(op,weight=0.)
    for weight in [0.,.25,.5,.75,1.]:
        ft=identity_features(com,weight)
        for conf,mar,protect,agree in itertools.product([.45,.55,.65,.75,.85,.9],[.05,.15,.25],[.75,.85,.95],[False,True]):
            q=dict(weight=weight,confidence=conf,similarity=.35,margin=mar,heads_agree=agree,protect_confidence=protect,conflict_floor=.65,detector_thresholds=op['detector_thresholds'])
            pred=route(ft,q,dn,ds,unk);v=imetrics(y,pred,unk)
            if v['wrong']>int(.015*v['known']) or v['unknown_accepted']>int(.05*v['unknown']):continue
            key=(v['correct']-3*v['wrong']-3*v['unknown_accepted'],v['correct'],-v['wrong'],-v['unknown_accepted'])
            if best is None or key>best[0]:best=(key,q)
    if best is None:raise RuntimeError('No valid identity policy')
    iq=best[1];print('identity selected',best,flush=True)
    idreport={}
    for fold in ['validation','test','external']:
        ii,com,y,dn,ds=identity_data(fold);bp=route(identity_features(com,0),oldq,dn,ds,unk);ep=route(identity_features(com,iq['weight']),iq,dn,ds,unk)
        idreport[fold]={'baseline':imetrics(y,bp,unk),'enhanced':imetrics(y,ep,unk)}
        for tag,pr in [('baseline',bp),('enhanced',ep)]:
            idreport[fold][tag]['by_type']={typ:dict(images=int((y==j).sum()),correct=int(((y==j)&(pr==j)).sum()),wrong=int(((y==j)&(pr!=j)&(pr!=unk)).sum()),review=int(((y==j)&(pr==unk)).sum())) for j,typ in enumerate(names[:-1]) if (y==j).any()}
        print('IDENTITY',fold,{k:{kk:vv for kk,vv in v.items() if kk!='by_type'} for k,v in idreport[fold].items()},flush=True)
    meta=dict(version='5.2.0',condition_types=types,identity_classes=names,condition_policies=condpol,identity_policy=iq,condition_sha256=sha('models/vision_condition_spatial.npz'),identity_sha256=sha('models/vision_identity_spatial.npz'),condition_evaluation=condreport,condition_totals=totals,identity_evaluation=idreport)
    Path('models/vision_spatial_policy.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':main()
