"""Train broad produce identity and extra binary condition heads on real
labelled photos. CPU frozen MobileNetV3 features; old condition heads unchanged."""
import argparse,collections,hashlib,json,sys,os,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,onnxruntime as ort
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix,accuracy_score
from app.transfer_common import input_views,sigmoid
from scripts.train_produce_v4 import policy

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--old',type=Path,required=True);a=p.parse_args()
 # New manifest paths are for training only; omit them in deployed manifest.
 rows=json.loads((a.root/'wide-records.json').read_text());oldmeta=json.loads(Path('models/vision_produce_meta.json').read_text())
 oldh=dict(np.load('models/vision_produce_heads.npz',allow_pickle=False));oldrows=json.loads(Path('docs/produce_v4_split_manifest.json').read_text())
 E={};oldE={}
 for st in ['base','large','ood-produce']:
  rr=json.loads((a.old/(st+'-records.json')).read_text());X=np.load(a.old/(st+'-features.npz'))['X']
  oldE.update({(r['source'],r['key']):e for r,e in zip(rr,X)})
 # Only old known positives and unrelated ImageNet objects are carried over.
 # Former OOD produce species are now legitimate identity classes.
 for r in oldrows:
  if r['source']=='ood-produce':continue
  q=dict(r);q['partition']=r['partition']
  if q['partition'].startswith('unknown'):q['species']='unknown'
  rows.append(q);E[q['source'],q['key']]=oldE[q['source'],q['key']]
 opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
 sess=ort.InferenceSession('models/vision_transfer.onnx',sess_options=opts,providers=['CPUExecutionProvider'])
 new=[r for r in rows if (r['source'],r['key']) not in E]
 cache=a.root/'wide-features.npz'
 if cache.exists():
  X=np.load(cache)['X'];assert len(X)==len(new)
 else:
  X=[]
  for st in range(0,len(new),24):
   v=[]
   for r in new[st:st+24]:
    with Image.open(r['path']) as im:v.extend(input_views(im)[0])
   x=sess.run(['features'],{'image':np.stack(v)})[0].mean((2,3)).reshape(-1,2,576);X.extend(x)
   if st%1200==0:print('embedded',st,len(new),flush=True)
  X=np.array(X,dtype='f');np.savez_compressed(cache,X=X)
 for r,e in zip(new,X):E[r['source'],r['key']]=e
 def vec(r):return E[r['source'],r['key']]
 allsp=sorted({r['species'] for r in rows if r['species']!='unknown'})
 counts=collections.Counter((r['species'],r['partition']) for r in rows)
 # Require actual independent test and validation samples; otherwise no deploy label.
 species=[s for s in allsp if counts[s,'train']>=15 and counts[s,'validation']>=3 and counts[s,'test']>=3]
 print('identities',len(species),species,'excluded',set(allsp)-set(species),flush=True)
 rows=[r for r in rows if r['species'] in species+['unknown']]
 train=[r for r in rows if r['partition'] in ('train','unknown_train')]
 val=[r for r in rows if r['partition'] in ('validation','unknown_validation')]
 tests=[r for r in rows if r['partition'] in ('test','unknown_test')]
 ext=[r for r in rows if r['partition']=='external']
 def flatten(rs):return np.array([vec(r) for r in rs],dtype='f').reshape(-1,576)
 xt=flatten(train);yt=np.repeat([r['species'] for r in train],2)
 sc=StandardScaler().fit(xt);z=sc.transform(xt)
 clf=LogisticRegression(C=.12,max_iter=450,class_weight='balanced',random_state=531).fit(z,yt)
 names=species+['unknown'];idx=[list(clf.classes_).index(s) for s in names]
 w=clf.coef_[idx].astype('f');b=clf.intercept_[idx].astype('f')
 cent=[]
 for s in species:
  q=xt[yt==s];q=q/np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-6);c=q.mean(0);cent.append(c/max(1e-6,np.linalg.norm(c)))
 cent=np.array(cent,dtype='f')
 H=dict(mean=sc.mean_.astype('f'),scale=sc.scale_.astype('f'),identity_w=w,identity_b=b,centroids=cent)
 def feats(rs):
  x=np.array([vec(r) for r in rs],dtype='f');z=(x-H['mean'])/H['scale'];l=z@w.T+b;p=np.exp(l-l.max(-1,keepdims=True));p/=p.sum(-1,keepdims=True)
  av=p.mean(1);i=av.argmax(1);n=np.array(names)[i];cs=av[np.arange(len(n)),i]
  q=x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-6);sim=(q@cent.T).mean(1);si=np.where(i<len(species),sim[np.arange(len(n)),np.minimum(i,len(species)-1)],-1)
  agr=(p.argmax(-1)==i[:,None]).all(1);return n,cs,si,agr
 va=feats(val);truth=np.array([r['species'] for r in val]);known=truth!='unknown';unknown=~known
 best=None
 for conf in [.45,.55,.65,.70,.75,.80,.85,.90,.93,.95,.97,.99]:
  for sim in [.35,.45,.50,.55,.60,.65,.70,.75,.80]:
   n,cs,si,agr=va;accept=(n!='unknown')&(cs>=conf)&(si>=sim)&agr;good=int(np.sum(accept&known&(n==truth)));wrong=int(np.sum(accept&known&(n!=truth)));bad=int(np.sum(accept&unknown))
   if wrong>max(1,int(.02*known.sum())) or bad>max(1,int(.05*unknown.sum())):continue
   key=(good,-wrong,-bad,conf,sim)
   if best is None or key>best:best=key
 if best is None:best=(0,0,0,1.01,1.01)
 conf,sim=best[-2:];print('validated gates',conf,sim,'correct wrong unknown accepted',best[:3],flush=True)
 def ident(rs):
  n,cs,si,agr=feats(rs);return np.where((n!='unknown')&(cs>=conf)&(si>=sim)&agr,n,'unknown')
 # Fit only additional types for which labelled freshness evidence exists.
 candidates=sorted({r['species'] for r in new if r['label'] in (0,1)})
 cweights=[];cbias=[];condition_types=[];thresholds={};condition_metrics={};disabled=[]
 for sp in candidates:
  rr={part:[r for r in new if r['species']==sp and r['label'] in (0,1) and r['partition']==part] for part in ('train','validation','test')}
  cc={k:dict(collections.Counter(r['label'] for r in v)) for k,v in rr.items()}
  if sp not in species or any(min(cc[k].get(0,0),cc[k].get(1,0))<minn for k,minn in [('train',20),('validation',5),('test',5)]):print('no condition model',sp,cc,flush=True);continue
  x=(flatten(rr['train'])-oldh['mean'])/oldh['scale'];y=np.repeat([r['label'] for r in rr['train']],2)
  cb=LogisticRegression(C=.10,max_iter=400,class_weight='balanced',random_state=531).fit(x,y)
  ww=cb.coef_[0].astype('f');bb=np.float32(cb.intercept_[0])
  def score(rs):
   e=np.array([vec(r) for r in rs]);return sigmoid((e-oldh['mean'])/oldh['scale']@ww+bb)
  pv=score(rr['validation']);yv=np.array([r['label'] for r in rr['validation']]);bestc=None
  for lo in [0,.05,.1,.15,.2,.25,.3,.35]:
   for hi in [.55,.65,.75,.85,.95,1.01]:
    pred=np.where(pv.max(1)<=lo,0,np.where(pv.max(1)>=hi,1,2));res=policy(yv,pred)
    if res['spoiled_as_fresh']>max(0,int(.05*res['spoiled_total'])) or res['fresh_as_spoiled']>max(0,int(.05*res['fresh_total'])):continue
    key=(res['correct_decisions'],-res['wrong_decisions'],-lo,hi)
    if bestc is None or key>bestc:bestc=key
  lo,hi=(-bestc[-2],bestc[-1]) if bestc is not None else (0,1.01)
  pt=score(rr['test']);ytc=np.array([r['label'] for r in rr['test']]);raw=(pt.mean(1)>=.5).astype(int)
  d=np.where(pt.max(1)<=lo,0,np.where(pt.max(1)>=hi,1,2));rp=policy(ytc,d)
  # New source groups are approximate, not verified independent specimens;
  # prevent automatic fresh decisions for newly introduced heads.
  disabled.append(sp);d[d==0]=2
  deployed=policy(ytc,d);idpred=ident(rr['test']);joint=policy(ytc,np.where(idpred==sp,d,2))
  condition_types.append(sp);thresholds[sp]=[lo,hi];cweights.append(ww);cbias.append(bb)
  condition_metrics[sp]=dict(counts=cc,raw_accuracy=float(accuracy_score(ytc,raw)),raw_confusion=confusion_matrix(ytc,raw,labels=[0,1]).tolist(),raw_threshold_policy=rp,condition_policy=deployed,end_to_end_policy=joint)
  print('new condition',sp,cc,'accuracy',condition_metrics[sp]['raw_accuracy'],'joint',joint['correct_decisions'],flush=True)
 H['condition_w']=np.array(cweights,dtype='f').reshape(-1,576);H['condition_b']=np.array(cbias,dtype='f')
 H['condition_mean']=oldh['mean'];H['condition_scale']=oldh['scale']
 def report(rs):
  if not rs:return {}
  pr=ident(rs);tr=np.array([r['species'] for r in rs]);known=tr!='unknown';u=~known
  by={}
  for sp in species:
   f=tr==sp
   if f.any():by[sp]=dict(images=int(f.sum()),correct=int(np.sum(f&(pr==sp))),wrong=int(np.sum(f&(pr!='unknown')&(pr!=sp))),review=int(np.sum(f&(pr=='unknown'))))
  return dict(images=len(rs),known=int(known.sum()),correct=int(np.sum(known&(pr==tr))),wrong=int(np.sum(known&(pr!='unknown')&(pr!=tr))),manual_reviews=int(np.sum(known&(pr=='unknown'))),unknown=int(u.sum()),unknown_rejected=int(np.sum(u&(pr=='unknown'))),unknown_accepted=int(np.sum(u&(pr!='unknown'))),by_type=by)
 # Report old vs new source split separately, not inflate numbers using studio images alone.
 rpt={'validation':report(val),'test':report(tests),'external':report(ext),'by_source':{s:report([r for r in tests if r['source']==s]) for s in sorted({r['source'] for r in tests})}}
 model=Path('models/vision_wide_heads.npz');np.savez_compressed(model,**H)
 meta=dict(version='5.0.0',species=species,identity_classes=names,condition_types=condition_types,legacy_condition_types=oldmeta['produce'],thresholds=thresholds,fresh_disabled=disabled,identity_threshold=conf,similarity_threshold=sim,counts=dict(train=len(train),validation=len(val),test=len(tests),external=len(ext),new_records=len(new)),condition_metrics=condition_metrics,evaluation=rpt,artifact_sha256=hashlib.sha256(model.read_bytes()).hexdigest())
 Path('models/vision_wide_meta.json').write_text(json.dumps(meta,indent=2))
 Path('docs/wide_split_manifest.json').write_text(json.dumps([{k:v for k,v in r.items() if k!='path'} for r in new],indent=2))
 print('RESULT',len(species),condition_types, {k:{j:v for j,v in x.items() if j not in ('by_type','by_source')} for k,x in rpt.items() if k!='by_source'},flush=True)
if __name__=='__main__':main()
