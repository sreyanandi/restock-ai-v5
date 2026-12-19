"""Calibrate dual classifiers and detector arbitration on validation only.
Report reused test and original source-held-out results separately."""
import sys,argparse,json,hashlib,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scripts.train_identity_51 import load_data
from app.identity_ensemble import ensemble_features,base_accept
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--old',required=True);p.add_argument('--cache',required=True);a=p.parse_args()
 rows,E,names=load_data(a.root,a.old);unknown=len(names)-1
 wh=dict(np.load('models/vision_wide_heads.npz'));h=dict(np.load('models/vision_identity_mlp.npz'))
 cache={(s,k):d for s,k,d in json.loads(Path(a.cache).read_text())}
 def arrays(part):
  rr=[r for r in rows if r['partition'] in (part,'unknown_'+part)];X=np.array([E[r['source'],r['key']] for r in rr],dtype='f')
  y=np.array([names.index(r['species']) for r in rr]);ds=[cache[r['source'],r['key']] for r in rr]
  dn=np.array([names.index(d['name']) if d else unknown for d in ds]);score=np.array([d['score'] if d else 0 for d in ds])
  return rr,X,y,dn,score
 rr,X,y,dn,ds=arrays('validation');known=y!=unknown
 def stats(pred,y):
  known=y!=unknown;ac=pred!=unknown
  return (int(np.sum(known&ac&(pred==y))),int(np.sum(known&ac&(pred!=y))),int(np.sum(~known&ac)))
 def route(idx,ac,confidence,heads_agree,dn,ds,thresholds,floor,protect):
  pred=np.where(ac,idx,unknown);conflict=(pred!=dn)&(dn!=unknown)
  protected=ac&(confidence>=protect)&heads_agree
  override=conflict&~protected&(ds>=thresholds[dn]);review=conflict&~protected&~override&(ds>=floor)
  return np.where(override,dn,np.where(review,unknown,pred))
 # Restrict accepted detector overrides to thresholds that actually have
 # sufficient validation examples and >=95% correctness for disagreements.
 # Use a conservative default (no override) when validation lacks support.
 best=None;cls=['apple','banana','orange','carrot']
 for weight in [.25,.5,.75]:
  f=ensemble_features(X,wh,h,weight);idx=f[0]
  for conf,sim,margin,ag in itertools.product([.45,.55,.65,.75,.85,.9],[.35,.5,.6],[.05,.15,.25],[False,True]):
   q=dict(weight=weight,confidence=conf,similarity=sim,margin=margin,heads_agree=ag);ac=base_accept(f,unknown,q)
   baseline=np.where(ac,idx,unknown)
   th=np.full(len(names),1.01)
   for sp in cls:
    j=names.index(sp);eligible=[]
    conflict=(baseline!=dn)&(dn==j)
    for threshold in [.65,.7,.75,.8,.825,.85,.875,.9,.925,.95]:
     mask=conflict&(ds>=threshold);n=int(mask.sum());good=int((mask&(y==j)).sum())
     if n>=5 and good/n>=.95:eligible.append((good,-(n-good),threshold))
    if eligible:th[j]=max(eligible)[-1]
   for floor,protect in itertools.product([.65],[.75,.8,.85,.9,.95]):
    pred=route(idx,ac,f[1],f[5],dn,ds,th,floor,protect);good,wrong,bad=stats(pred,y)
    # Require <=1.5% incorrect known and <=5% false acceptance of unknown
    # on validation; optimize a conservative utility: correct minus triple incorrect/unknown acceptance, not accuracy via mass abstention.
    if wrong>int(.015*known.sum()) or bad>int(.05*(~known).sum()):continue
    key=(good-3*wrong-3*bad,good,-wrong,-bad)
    if best is None or key>best[0]:best=(key,q,th.copy(),floor,protect)
 if best is None:raise RuntimeError('No suitable policy on validation')
 key,policy,th,floor,protect=best;policy.update(detector_thresholds={sp:float(th[names.index(sp)]) for sp in cls},conflict_floor=floor,protect_confidence=protect)
 print('selected',key,policy,flush=True)
 def report(part):
  rr,X,y,dn,ds=arrays(part);f=ensemble_features(X,wh,h,policy['weight']);ac=base_accept(f,unknown,policy)
  pred=route(f[0],ac,f[1],f[5],dn,ds,th,floor,protect);good,wrong,bad=stats(pred,y);known=y!=unknown
  base=np.where(ac,f[0],unknown);base_good,base_wrong,base_bad=stats(base,y)
  d={n:dict(images=int((y==j).sum()),correct=int(((y==j)&(pred==j)).sum()),wrong=int(((y==j)&(pred!=j)&(pred!=unknown)).sum()),review=int(((y==j)&(pred==unknown)).sum())) for j,n in enumerate(names[:-1]) if (y==j).any()}
  info=dict(images=len(rr),known=int(known.sum()),correct=good,wrong=wrong,manual_reviews=int(known.sum())-good-wrong,unknown=int((~known).sum()),unknown_rejected=int((~known).sum())-bad,unknown_accepted=bad,by_type=d,ensemble_only=dict(correct=base_good,wrong=base_wrong,unknown_accepted=base_bad))
  for sp in cls:
   j=names.index(sp);mask=(base!=dn)&(dn==j)&(ds>=th[j])&~(ac&(f[1]>=protect)&f[5]);info.setdefault('detector_rescues',{})[sp]=dict(count=int(mask.sum()),correct=int((mask&(y==j)).sum()))
  return info
 ev={p:report(p) for p in ['validation','test','external']}
 policy.update(version='5.1.0',identity_classes=names,mlp_sha256=hashlib.sha256(Path('models/vision_identity_mlp.npz').read_bytes()).hexdigest(),linear_sha256=hashlib.sha256(Path('models/vision_wide_heads.npz').read_bytes()).hexdigest(),evaluation=ev,fit_count=sum(r['partition'] in ('train','unknown_train') for r in rows))
 Path('models/vision_identity_policy.json').write_text(json.dumps(policy,indent=2))
 for p,v in ev.items():print(p,{k:w for k,w in v.items() if k!='by_type'},flush=True)
if __name__=='__main__':main()
