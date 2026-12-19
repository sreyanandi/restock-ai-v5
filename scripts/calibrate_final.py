"""Validation-only final gating for the retrained recognition head and two-view detector.
The fixed V4 test sets are replayed as regression benchmarks, not fresh untouched tests."""
import argparse,json,sys,hashlib,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from app.produce_common import compute,condition,decide
from app.produce_detector import consistent_detect
from scripts.train_produce_v4 import policy
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--detector',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--extra',type=Path,required=True);a=p.parse_args()
 mp=Path('models/vision_produce_meta.json');m=json.loads(mp.read_text());model=Path('models/vision_produce_heads.npz')
 with np.load(model,allow_pickle=False) as f:h={k:f[k] for k in f.files}
 with np.load(a.baseline/'models/vision_produce_heads.npz',allow_pickle=False) as f:old={k:f[k] for k in f.files}
 oldm=json.loads((a.baseline/'models/vision_produce_meta.json').read_text())
 manifest=json.loads(Path('docs/produce_v4_split_manifest.json').read_text());E={}
 for st in ('base','large','ood-produce'):
  rr=json.loads((a.root/(st+'-records.json')).read_text());ee=np.load(a.root/(st+'-features.npz'))['X']
  E.update({(r['source'],r['key']):e for r,e in zip(rr,ee)})
 det={(s,k):d for s,k,d in json.loads(a.detector.read_text())}
 def features(rows,heads):
  vs=[]
  for r in rows:
   key=(r['source'],r['key']);e=E[key];z,p,s=compute(e,heads);v=p.mean(0);i=v.argmax();sp=m['identity_classes'][i]
   ds=det.get(key,[]);candidate=ds[0] if ds else None
   p_scores={k:decide(condition(z,heads,n)[0],m['condition_thresholds'][k]) for n,k in enumerate(m['produce'])}
   vs.append((sp,float(v[i]),float(s[:,i].mean()) if i<len(m['produce']) else -1.,bool(np.all(p.argmax(1)==i)),candidate,p_scores))
  return vs
 def choose(v,c,si,d,known):
  n,sc,s,agree,det,ps=v
  if n!='unknown' and sc>=c and s>=si and agree:return n,'classifier'
  if det and det['score']>=d:return det['name'],'detector'
  return 'unknown','rejected'
 def truth(r):return 'unknown' if r['partition'].startswith('unknown') else r['species']
 def calc(rows,vs,c,si,d,base=False):
  good=wrong=reject=fa=ur=resc=auto_c=auto_w=auto_r=uf=0
  y=[];sel=[];per=collections.defaultdict(lambda:[[],[]])
  for r,v in zip(rows,vs):
   t=truth(r);n,src=choose(v,c,si,d,t);resc+=src=='detector'
   if t=='unknown':
    if n=='unknown':ur+=1
    else:fa+=1;uf+=v[-1][n]==0
    continue
   if n==t:good+=1
   elif n=='unknown':reject+=1
   else:wrong+=1
   dec=2 if n=='unknown' else v[-1][n]
   if dec==0 and n in m['fresh_disabled']:dec=2
   # A detector-only fresh result is always routed to manual review;
   # visible-spoilage suspicion can be issued if identity and condition pass.
   if src=='detector' and dec==0 and not base:dec=2
   if dec==2:auto_r+=1
   elif n==t and dec==r['label']:auto_c+=1
   else:auto_w+=1
   y.append(r['label']);pred=dec if n==t else 2;sel.append(pred);per[t][0].append(r['label']);per[t][1].append(pred)
  result={'identity':dict(known=good+wrong+reject,unknown=fa+ur,correct_identity=good,wrong_identity=wrong,known_rejected=reject,unknown_accepted=fa,unknown_rejected=ur,detector_rescues=resc),'auto_policy':dict(correct=auto_c,wrong=auto_w,manual_reviews=auto_r),'unknown_marked_fresh':0 if not base else uf}
  # Compute actual unknown fresh separately (classifier fresh results remain possible).
  result['unknown_marked_fresh']=sum(truth(r)=='unknown' and n!='unknown' and v[-1][n]==0 and (src!='detector' or base) for r,v in zip(rows,vs) for n,src in [choose(v,c,si,d,None)])
  if y:result.update(policy=policy(y,sel),by_type={k:policy(yy,pp) for k,(yy,pp) in per.items()})
  return result
 val=[r for r in manifest if r['partition'] in ('validation','unknown_validation')]
 new=features(val,h);orig=features(val,old)
 baseline=calc(val,orig,oldm['identity_threshold'],oldm['similarity_threshold'],1.1,True)
 print('baseline',baseline['identity'],flush=True)
 # Optimize identity on validation only. Prioritize high precision: no increase in validation
 # unknown acceptance and at most 1.5% wrong known identity, no user photo.
 best=None
 original_new={k:v.copy() for k,v in h.items()}
 truths=np.array([truth(r) for r in val]);known=truths!='unknown'
 # Calibrate combinations of the independently fitted old and new identity
 # heads (same feature scaling), without changing either condition head.
 for blend in [0.,.25,.5,.75,1.]:
  hh={k:v.copy() for k,v in original_new.items()}
  for k in ('identity_w','identity_b','centroids'):hh[k]=(blend*original_new[k]+(1-blend)*old[k]).astype('f')
  hh['centroids']/=np.maximum(np.linalg.norm(hh['centroids'],axis=1,keepdims=True),1e-6)
  v=features(val,hh)
  names=np.array([x[0] for x in v]);scores=np.array([x[1] for x in v]);sims=np.array([x[2] for x in v]);agrees=np.array([x[3] for x in v]);dn=np.array([x[4]['name'] if x[4] else 'unknown' for x in v]);ds=np.array([x[4]['score'] if x[4] else -1 for x in v])
  for c in [.70,.75,.80,.85,.90,.93,.95,.97,.98,.99]:
   for si in [.55,.60,.65,.70,.75,.80]:
    accepted=(names!='unknown')&(scores>=c)&(sims>=si)&agrees
    for d in [.65,.70,.75,.80,.85,.90,.95,1.1]:
     pred=np.where(accepted,names,np.where(ds>=d,dn,'unknown'))
     good=int(np.sum(known&(pred==truths)));wrong=int(np.sum(known&(pred!='unknown')&(pred!=truths)));fa=int(np.sum(~known&(pred!='unknown')))
     if fa>baseline['identity']['unknown_accepted'] or wrong>int(.015*baseline['identity']['known']):continue
     key=(good,-wrong,-fa,blend,-d,c,si)
     if best is None or key>best[0]:best=(key,c,si,d,blend,hh)
 if best is None:raise RuntimeError('No acceptable calibration')
 _,c,si,d,blend,h=best;new=features(val,h);print('selected blend',blend,c,si,d,best[0],flush=True)
 np.savez_compressed(model,**h);m['artifact_sha256'][model.name]=hashlib.sha256(model.read_bytes()).hexdigest();m['identity_blend_retrained_fraction']=blend
 m.update(identity_threshold=c,similarity_threshold=si,detector_threshold=d,detector_consistency=True,detector_fresh_review=True,validation_identity_final=calc(val,new,c,si,d)['identity'])
 report={}
 for part in ('test','external','unknown_test'):
  rows=[r for r in manifest if r['partition']==part]
  r=calc(rows,features(rows,h),c,si,d);r['v4_identity']=calc(rows,features(rows,old),oldm['identity_threshold'],oldm['similarity_threshold'],1.1,True)['identity'];report[part]=r
 # Re-evaluate identity-only held-out supplement using actual runtime features and detector.
 import onnxruntime as ort
 from app.transfer_common import input_views
 o=ort.SessionOptions();o.intra_op_num_threads=1;sess=ort.InferenceSession('models/vision_transfer.onnx',sess_options=o,providers=['CPUExecutionProvider'])
 ex=[r for r in json.loads((a.extra/'identity-extra-records.json').read_text()) if r['partition']=='test']
 for r in ex:
  with Image.open(r['path']) as im:
   key=(r['source'],r['key']);E[key]=sess.run(['features'],{'image':input_views(im)[0]})[0].mean((2,3));det[key]=consistent_detect(im)
 def identity_only(vs,c,si,d):
  q=collections.Counter()
  for r,v in zip(ex,vs):
   n,src=choose(v,c,si,d,r['species']);q['correct_identity' if n==r['species'] else 'known_rejected' if n=='unknown' else 'wrong_identity']+=1;q['detector_rescues']+=src=='detector'
  return dict(known=len(ex),correct_identity=q['correct_identity'],known_rejected=q['known_rejected'],wrong_identity=q['wrong_identity'],detector_rescues=q['detector_rescues'])
 report['identity_extra_test']={'identity':identity_only(features(ex,h),c,si,d),'v4_identity':identity_only(features(ex,old),oldm['identity_threshold'],oldm['similarity_threshold'],1.1)}
 m['final_evaluation']=report;mp.write_text(json.dumps(m,indent=2))
 print('RESULT',json.dumps({k:{x:y for x,y in v.items() if x!='by_type'} for k,v in report.items()}),flush=True)
if __name__=='__main__':main()
