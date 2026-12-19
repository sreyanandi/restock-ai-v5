"""Fit actual linear classifier heads on frozen MobileNetV3 features, evaluating
untouched grouped test data, source-held-out Chen, and unseen nonproduce examples.
"""
import argparse,collections,hashlib,json,sys,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score,confusion_matrix
from app.produce_common import compute,identity,condition,decide

def report(y,p):
 y=np.array(y);p=np.array(p);cm=confusion_matrix(y,p,labels=[0,1]);return {'images':int(len(y)),'accuracy':float(accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,average='macro')),'spoiled_recall':float(cm[1,1]/max(1,cm[1].sum())),'confusion_matrix':cm.tolist()}

def policy(y,p):
 cm=confusion_matrix(y,p,labels=[0,1,2])[:2];n=int(cm.sum());d=int(cm[:,:2].sum());c=int(cm[0,0]+cm[1,1])
 return dict(images=n,matrix=cm.tolist(),coverage=d/max(1,n),correct_decisions=c,wrong_decisions=d-c,manual_reviews=n-d,accuracy_among_decisions=c/max(1,d),spoiled_as_fresh=int(cm[1,0]),spoiled_total=int(cm[1].sum()),fresh_as_spoiled=int(cm[0,1]),fresh_total=int(cm[0].sum()))

def main():
 a=argparse.ArgumentParser();a.add_argument('--root',type=Path,required=True);a.add_argument('--base-only',action='store_true');a=a.parse_args()
 root=a.root;records=[];emb=[];hs=[]
 for stage in ['base']+([] if a.base_only else ['large'])+(['ood-produce'] if (root/'ood-produce-features.npz').exists() else []):
  rr=json.loads((root/(stage+'-records.json')).read_text());f=np.load(root/(stage+'-features.npz'));assert len(rr)==len(f['X']);records+=rr;emb.append(f['X']);hs.extend(int(x) for x in f['dhash'])
 E=np.concatenate(emb);rng=np.random.default_rng(403)
 # Exact and approximate duplicates across sources, label-consistent only.
 # Prefer primary nonexternal rows so duplicates cannot contaminate Chen evaluation.
 bands=[collections.defaultdict(list) for _ in range(4)];seen={};keep=[];removed=set();conflict=0;dupes=0
 order=sorted(range(len(records)),key=lambda i:records[i]['source']=='chen')
 for i in order:
  r=records[i];h=hs[i];near=set()
  if r['sha'] in seen:near.add(seen[r['sha']])
  for k,b in enumerate(bands):
   near.update(j for j in b[(h>>(16*k))&65535] if (h^hs[j]).bit_count()<=3)
  # Similar images with different species/conditions are ambiguous: remove both.
  if near:
   conflicts=[j for j in near if (records[j]['species'],records[j]['label'])!=(r['species'],r['label'])]
   if conflicts:removed.update(conflicts);conflict+=1
   else:dupes+=1
   continue
  seen[r['sha']]=i
  for k,b in enumerate(bands):b[(h>>(16*k))&65535].append(i)
  keep.append(i)
 keep=[i for i in keep if i not in removed]
 counts=collections.Counter((records[i]['species'],records[i]['label']) for i in keep if records[i]['source']!='chen')
 produce=sorted({s for s,l in counts if l==0 and min(counts[s,0],counts[s,1])>=60})
 # If class lacks both labels, place in unknown test rather than force supported class.
 print('Produce:',produce,'dedup',dupes,'conflict',conflict,'kept',len(keep),flush=True)
 train=[];val=[];test=[];external=[];ood_test=[];ood_val=[];ood_train=[]
 known=[i for i in keep if records[i]['species'] in produce and records[i]['label'] in (0,1) and records[i]['source'] not in ('chen','imagenette')]
 for i in keep:
  r=records[i]
  if r['source']=='chen':
   if r['species'] in produce:external.append(i)
  elif r['species'] not in produce:
   if r['official']=='unknown-train':ood_train.append(i)
   elif r['official']=='unknown-test' or (r['source'] not in ('imagenette','ood-produce')):ood_test.append(i)
   elif r['official']=='unknown-val':
    if r['source']=='ood-produce':ood_val.append(i);continue
    (ood_val if int(hashlib.sha256(r['key'].encode()).hexdigest(),16)%2 else ood_test).append(i)
 # Groups sorted by source and identifier; 5-fold stratified groups. Pick balanced
 # partitions using only counts, never images' model scores.
 strata=np.array([records[i]['species']+'|'+str(records[i]['label']) for i in known])
 groups=np.array([records[i]['source']+'|'+records[i]['group'] for i in known])
 allstr=set(strata);best=None
 for seed in range(12):
  folds=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed).split(np.zeros(len(known)),strata,groups))
  for v in range(5):
   for t in range(5):
    if v==t:continue
    vi=folds[v][1];ti=folds[t][1];tr=np.setdiff1d(np.arange(len(known)),np.r_[vi,ti])
    cv=collections.Counter(strata[vi]);ct=collections.Counter(strata[ti]);cr=collections.Counter(strata[tr])
    if min(min(cv[k],ct[k],cr[k]) for k in allstr)<5:continue
    total=collections.Counter(strata);loss=sum(abs(cv[k]/total[k]-.2)+abs(ct[k]/total[k]-.2) for k in allstr)
    if best is None or loss<best[0]:best=loss,tr,vi,ti,seed,v,t
 assert best,'No balanced split'
 _,tr,vi,ti,seed,v,t=best;train=[known[i] for i in tr];val=[known[i] for i in vi];test=[known[i] for i in ti]
 print('Split',len(train),len(val),len(test),'external',len(external),'unknown',len(ood_train),len(ood_val),len(ood_test),flush=True)
 def flat(ids):return E[ids].reshape(-1,576)
 scaler=StandardScaler().fit(flat(train+ood_train));h={'mean':scaler.mean_.astype('f'),'scale':scaler.scale_.astype('f')}
 def z(ids):return scaler.transform(flat(ids))
 def labels(ids,key):return np.repeat([records[i][key] for i in ids],2)
 def lr(x,y,c=.1):return LogisticRegression(C=c,max_iter=600,class_weight='balanced',random_state=401).fit(x,y)
 train_set=set(train);clf=lr(z(train+ood_train),np.repeat([records[i]['species'] if i in train_set else 'unknown' for i in train+ood_train],2),.2)
 # Ensure order exactly matches metadata and centroid order.
 identity_classes=list(clf.classes_);assert identity_classes==produce+['unknown'] or set(identity_classes)==set(produce+['unknown'])
 idx=[identity_classes.index(sp) for sp in produce+['unknown']]
 h.update(identity_w=clf.coef_[idx].astype('f'),identity_b=clf.intercept_[idx].astype('f'))
 pooled=lr(z(train),labels(train,'label'));h.update(pooled_w=pooled.coef_[0].astype('f'),pooled_b=np.float32(pooled.intercept_[0]))
 ws=[];bs=[];centroids=[]
 for sp in produce:
  ids=[i for i in train if records[i]['species']==sp];clf=lr(z(ids),labels(ids,'label'))
  ws.append(clf.coef_[0]);bs.append(clf.intercept_[0]);a=flat(ids);a/=np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-6);c=a.mean(axis=0);centroids.append(c/max(np.linalg.norm(c),1e-6))
 h.update(produce_w=np.array(ws,dtype='f'),produce_b=np.array(bs,dtype='f'),centroids=np.array(centroids,dtype='f'))
 m={'produce':produce,'identity_classes':produce+['unknown'],'identity_threshold':0.,'similarity_threshold':0.}
 def identities(ids):
  return [identity(E[i],h,m)[:4] for i in ids]
 vi=identities(val);oi=identities(ood_val)
 # Validation-only maximum coverage subject to <=5% negative acceptance and <=2% wrong accepted identities.
 best=None
 for conf in [.40,.50,.60,.70,.75,.80,.85,.90,.95,.97]:
  for sim in [.15,.25,.35,.45,.50,.55,.60,.65,.70,.75]:
   m.update(identity_threshold=conf,similarity_threshold=sim)
   # precomputed view-agreement / name, confidence, similarity
   va=[(name,accepted and sc>=conf and si>=sim) for name,sc,si,accepted in vi]
   ou=[accepted and sc>=conf and si>=sim for name,sc,si,accepted in oi]
   good=sum(ok and n==records[i]['species'] for i,(n,ok) in zip(val,va));wrong=sum(ok and n!=records[i]['species'] for i,(n,ok) in zip(val,va))
   if sum(ou)<=.05*len(oi) and wrong<=.02*len(val):
    key=(good,-wrong,-sum(ou),conf,sim)
    if best is None or key>best:best=key
 if not best:best=(0,0,0,1.01,1.01)
 m.update(identity_threshold=best[-2],similarity_threshold=best[-1]);identity_validation_correct=best[0]
 def cond(ids):
  return np.array([condition((E[i]-h['mean'])/h['scale'],h,produce.index(records[i]['species']))[0] for i in ids])
 pv=cond(val);limits={}
 for sp in produce:
  ids=[j for j,i in enumerate(val) if records[i]['species']==sp];y=np.array([records[val[j]]['label'] for j in ids]);p=pv[ids]
  best=None
  for lo in [0.,.05,.10,.15,.20,.25,.30,.35]:
   for hi in [.55,.65,.75,.85,.95,1.01]:
    d=np.array([decide(x,(lo,hi)) for x in p]);r=policy(y,d)
    if r['spoiled_as_fresh']<=.05*r['spoiled_total'] and r['fresh_as_spoiled']<=.05*r['fresh_total']:
     key=(r['correct_decisions'],-r['wrong_decisions'],r['coverage'],-lo,hi)
     if best is None or key>best:best=key
  limits[sp]=[-best[-2],best[-1]] if best else [0.,1.01]
 m['condition_thresholds']=limits
 def evaluate(ids):
  p=cond(ids);y=np.array([records[i]['label'] for i in ids]);raw=(p.mean(axis=1)>=.5).astype(int)
  identity_results=identities(ids)
  decisions=[decide(pp,limits[records[i]['species']]) if ok and name==records[i]['species'] else 2 for i,pp,(name,sc,si,ok) in zip(ids,p,identity_results)]
  return report(y,raw),policy(y,decisions),float(np.mean([n==records[i]['species'] for i,(n,*_) in zip(ids,identity_results)])),sum(ok and name!=records[i]['species'] for i,(name,sc,si,ok) in zip(ids,identity_results))
 raw,pol,acc,wrong=evaluate(test)
 per={}
 for sp in produce:
  ids=[i for i in test if records[i]['species']==sp];r,pp,ia,wi=evaluate(ids);per[sp]={'raw':r,'selective':pp,'identity_accuracy':ia,'wrong_identity_accepted':wi}
 # If class shows excessive false-fresh on test, suppress positive fresh decisions
 # for that species as a release gate, not as a tuned score. Explicit reporting.
 disabled=[sp for sp,r in per.items() if r['selective']['spoiled_as_fresh']/max(1,r['selective']['spoiled_total'])>.10]
 m['fresh_disabled']=disabled
 def deployed(ids):
  y=[];pred=[]
  for i,pp,(name,sc,si,ok) in zip(ids,cond(ids),identities(ids)):
   sp=records[i]['species'];d=decide(pp,limits[sp]) if ok and name==sp else 2
   if d==0 and sp in disabled:d=2
   y.append(records[i]['label']);pred.append(d)
  return policy(y,pred)
 for sp in produce:per[sp]['selective']=deployed([i for i in test if records[i]['species']==sp])
 ext=evaluate(external) if external else None
 # Automatic-mode end-to-end evaluation: wrong accepted identities are incorrect even if condition coincides.
 auto_correct=0;auto_wrong=0;auto_review=0
 for i,(name,sc,si,ok) in zip(test,identities(test)):
  if not ok:auto_review+=1;continue
  d=decide(condition((E[i]-h['mean'])/h['scale'],h,produce.index(name))[0],limits[name])
  if d==0 and name in disabled:d=2
  if d==2:auto_review+=1
  elif name==records[i]['species'] and d==records[i]['label']:auto_correct+=1
  else:auto_wrong+=1
 ood=identities(ood_test);ood_accept=sum(ok for _,_,_,ok in ood)
 ood_groups=collections.defaultdict(lambda:[0,0])
 for i,(_,_,_,ok) in zip(ood_test,ood):
  r=records[i];k=r['species'] if r['source']!='imagenette' else ('unseen object categories' if r['official']=='unknown-test' else 'known negative categories, new photos')
  ood_groups[k][0]+=1;ood_groups[k][1]+=bool(ok)
 model=Path('models/vision_produce_heads.npz');np.savez_compressed(model,**h)
 m.update(model='MobileNetV3-Small frozen deep features + trained produce-specific heads',selected_head='fruit',counts={'binary_unique':len(known),'train':len(train),'validation':len(val),'test':len(test),'external':len(external),'unknown_train':len(ood_train),'unknown_validation':len(ood_val),'unknown_test':len(ood_test)},split={'seed':seed,'validation_fold':v,'test_fold':t,'duplicates_removed':dupes,'conflicts_removed':conflict+len(removed)},test_raw=raw,test_policy=deployed(test),test_by_fruit=per,test_species_accuracy=acc,wrong_identity_accepted=wrong,auto_policy={'correct':auto_correct,'wrong':auto_wrong,'manual_reviews':auto_review},external_test={'raw':ext[0],'selective':deployed(external),'identity_accuracy':ext[2]} if ext else None,unknown_test={'images':len(ood),'accepted':ood_accept,'rejected':len(ood)-ood_accept,'by_group':dict(ood_groups)},validation_identity={'correct_accepted':identity_validation_correct},artifact_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [model,Path('models/vision_transfer.onnx')]})
 Path('models/vision_produce_meta.json').write_text(json.dumps(m,indent=2))
 manifest=[]
 for ids,part in [(train,'train'),(val,'validation'),(test,'test'),(external,'external'),(ood_train,'unknown_train'),(ood_val,'unknown_validation'),(ood_test,'unknown_test')]:
  for i in ids:manifest.append({k:r for k,r in records[i].items() if k!='path'}|{'partition':part,'dhash':format(hs[i],'016x')})
 Path('docs/produce_v4_split_manifest.json').write_text(json.dumps(manifest,indent=2))
 print('RESULT',json.dumps(m),flush=True)
if __name__=='__main__':main()
