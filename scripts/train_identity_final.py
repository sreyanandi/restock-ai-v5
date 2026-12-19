"""Train additional classifier on fixed V4 training partition and supplemental identity-only images.
Condition heads are retained unchanged. Select thresholds on validation only.
"""
import sys,json,hashlib,argparse,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.linear_model import LogisticRegression
from PIL import Image,ImageEnhance
from app.transfer_common import input_views,normalized
from app.produce_common import compute,condition,decide
from app.produce_detector import detect
from scripts.train_produce_v4 import policy
import onnxruntime as ort
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--extra',type=Path,required=True);p.add_argument('--detector',type=Path,required=True);a=p.parse_args()
 meta_path=Path('models/vision_produce_meta.json');m=json.loads(meta_path.read_text());model=Path('models/vision_produce_heads.npz')
 with np.load(model,allow_pickle=False) as f:h={k:f[k] for k in f.files}
 old={k:v.copy() for k,v in h.items()};oldmeta=dict(m)
 manifest=json.loads(Path('docs/produce_v4_split_manifest.json').read_text())
 rec={};E={}
 for stage in ('base','large','ood-produce'):
  rows=json.loads((a.root/(stage+'-records.json')).read_text());feat=np.load(a.root/(stage+'-features.npz'))['X']
  for row,e in zip(rows,feat):key=(row['source'],row['key']);row['path']=str(a.root/'samples'/Path(row['path']).name);rec[key]=row;E[key]=e
 for r in manifest:r['key_tuple']=(r['source'],r['key'])
 ex=json.loads((a.extra/'identity-extra-records.json').read_text());opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1
 sess=ort.InferenceSession('models/vision_transfer.onnx',sess_options=opts,providers=['CPUExecutionProvider'])
 rng=np.random.default_rng(827)
 def embed(inputs):
  return sess.run(['features'],{'image':np.stack(inputs)})[0].mean((2,3))
 extra_e={}
 for start in range(0,len(ex),24):
  x=[]
  for r in ex[start:start+24]:
   with Image.open(r['path']) as im:x.extend(input_views(im)[0])
  es=embed(x).reshape(-1,2,576)
  for r,e in zip(ex[start:start+24],es):extra_e[r['key']]=e
 print('extra embeddings',len(extra_e),flush=True)
 train=[r for r in manifest if r['partition'] in ('train','unknown_train')]
 X=[];Y=[]
 for r in train:
  X.extend(E[r['key_tuple']]);Y.extend([r['species'] if r['partition']=='train' else 'unknown']*2)
 for r in ex:
  if r['partition']=='train':X.extend(extra_e[r['key']]);Y.extend([r['species']]*2)
 # Training-only jitter on real photos. One additional crop with variable zoom,
 # offset and brightness. Identity labels unchanged; no augmented test images.
 aug=[(r['species'],rec[r['key_tuple']]['path']) for r in train if r['partition']=='train']+[(r['species'],r['path']) for r in ex if r['partition']=='train']
 for start in range(0,len(aug),48):
  inputs=[]
  for label,path in aug[start:start+48]:
   with Image.open(path) as im:
    im=im.convert('RGB');w,ht=im.size
    side=int(min(w,ht)*rng.uniform(.60,.96));side=max(1,side)
    cx=w/2+rng.uniform(-.10,.10)*w;cy=ht/2+rng.uniform(-.10,.10)*ht
    x=max(0,min(w-side,int(cx-side/2)));y=max(0,min(ht-side,int(cy-side/2)))
    im=im.crop((x,y,x+side,y+side)).resize((224,224),Image.Resampling.LANCZOS)
    im=ImageEnhance.Brightness(im).enhance(float(rng.uniform(.78,1.22)))
    inputs.append(normalized(im))
  X.extend(embed(inputs));Y.extend(label for label,_ in aug[start:start+48])
  if start%960==0:print('augmented',start,len(aug),flush=True)
 X=np.array(X,dtype='f');Y=np.array(Y);z=(X-h['mean'])/h['scale']
 clf=LogisticRegression(C=.15,max_iter=600,class_weight='balanced',random_state=827).fit(z,Y)
 idx=[list(clf.classes_).index(sp) for sp in m['identity_classes']]
 h['identity_w']=clf.coef_[idx].astype('f');h['identity_b']=clf.intercept_[idx].astype('f')
 # Keep multiple independent features, with centroid rejection recalculated on training photos.
 cents=[]
 for sp in m['produce']:
  v=X[Y==sp];v=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-6);c=v.mean(0);cents.append(c/max(1e-6,np.linalg.norm(c)))
 h['centroids']=np.array(cents,dtype='f')
 det={(s,k):d for s,k,d in json.loads(a.detector.read_text())}
 # Evaluate both trained and original heads against exactly the same validation rows.
 val=[r for r in manifest if r['partition'] in ('validation','unknown_validation')]
 def cached(rows,heads,extra=False):
  arr=[]
  for r in rows:
   e=extra_e[r['key']] if extra else E[r['key_tuple']]
   x,p,s=compute(e,heads);mean=p.mean(0);i=int(mean.argmax());name=m['identity_classes'][i]
   sim=float(s[:,i].mean()) if i<len(m['produce']) else -1
   ds=det.get(r.get('key_tuple'),[])
   arr.append((name,float(mean[i]),sim,bool(np.all(p.argmax(1)==i)),ds))
  return arr
 def choose(v,conf,sim,detcut):
  name,score,similarity,agree,ds=v
  if name!='unknown' and score>=conf and similarity>=sim and agree:return name,'classifier'
  if ds and ds[0]['score']>=detcut and (len(ds)==1 or ds[0]['score']-ds[1]['score']>=.15):return ds[0]['name'],'detector'
  return 'unknown','rejected'
 def truth(r):return r['species'] if r['partition'] not in ('unknown_validation','unknown_test') else 'unknown'
 def identity_metrics(rows,vs,c,si,d):
  y=[truth(r) for r in rows];pred=[choose(v,c,si,d) for v in vs]
  known=sum(t!='unknown' for t in y);unk=len(y)-known
  good=sum(t==n and t!='unknown' for t,(n,_) in zip(y,pred));wrong=sum(t!=n and n!='unknown' and t!='unknown' for t,(n,_) in zip(y,pred));fa=sum(t=='unknown' and n!='unknown' for t,(n,_) in zip(y,pred))
  return dict(known=known,unknown=unk,correct_identity=good,wrong_identity=wrong,known_rejected=known-good-wrong,unknown_accepted=fa,unknown_rejected=unk-fa,detector_rescues=sum(s=='detector' for _,s in pred))
 v_old=cached(val,old);v_new=cached(val,h)
 base=identity_metrics(val,v_old,oldmeta['identity_threshold'],oldmeta['similarity_threshold'],1.1)
 print('baseline validation',base,flush=True)
 best=None
 for mode,vs in [('retrained',v_new),('original',v_old)]:
  for c in [.65,.70,.75,.80,.85,.90,.95,.97]:
   for si in [.55,.60,.65,.70,.75,.80]:
    for d in [.50,.55,.60,.65,.70,.75,.80,.85,.90,.95,1.1]:
     r=identity_metrics(val,vs,c,si,d)
     if r['unknown_accepted']>max(base['unknown_accepted'],int(.05*r['unknown'])) or r['wrong_identity']>max(base['wrong_identity'],int(.02*r['known'])):continue
     # Prefer more correct automatic identity predictions, then fewer errors.
     key=(r['correct_identity'],-r['wrong_identity'],-r['unknown_accepted'],int(mode=='retrained'),-d,c,si)
     if best is None or key>best[0]:best=(key,mode,c,si,d,r)
 if best is None:raise RuntimeError('No validated identity gate')
 _,mode,c,si,d,vr=best;heads=h if mode=='retrained' else old
 print('chosen',mode,c,si,d,vr,flush=True)
 # The detector must not be selected post-hoc on the user screenshot. Thresholds are validation-only.
 m.update(identity_threshold=c,similarity_threshold=si,detector_threshold=d,identity_head=mode,validation_identity_final=vr,validation_identity_v4=base,detector_model='YOLOX-Tiny COCO',identity_extra_train=sum(r['partition']=='train' for r in ex),identity_extra_test=sum(r['partition']=='test' for r in ex),identity_train_augmented=len(aug))
 def eval_part(part):
  rows=[r for r in manifest if r['partition']==part];vs=cached(rows,heads);basevs=cached(rows,old)
  cur=identity_metrics(rows,vs,c,si,d);v4=identity_metrics(rows,basevs,oldmeta['identity_threshold'],oldmeta['similarity_threshold'],1.1)
  y=[];sel=[];correct=wrong=review=unknown_fresh=0
  per=collections.defaultdict(lambda:[[],[]])
  for r,v in zip(rows,vs):
   n,src=choose(v,c,si,d);sp=r['species'];z=(E[r['key_tuple']]-heads['mean'])/heads['scale']
   if n=='unknown':dec=2
   else:
    pp,_=condition(z,heads,m['produce'].index(n));dec=decide(pp,m['condition_thresholds'][n])
    if dec==0 and n in m['fresh_disabled']:dec=2
   if part.startswith('unknown'):unknown_fresh+=dec==0;continue
   y.append(r['label']);sel.append(dec if n==sp else 2);per[sp][0].append(r['label']);per[sp][1].append(dec if n==sp else 2)
   if dec==2:review+=1
   elif n==sp and dec==r['label']:correct+=1
   else:wrong+=1
  result={'identity':cur,'v4_identity':v4}
  if y:result.update(policy=policy(y,sel),auto_policy={'correct':correct,'wrong':wrong,'manual_reviews':review},by_type={k:policy(yy,pp) for k,(yy,pp) in per.items()})
  else:result['unknown_marked_fresh']=unknown_fresh
  return result
 report={part:eval_part(part) for part in ('test','external','unknown_test')}
 # Independent identity-only benchmark, no condition ground truth. Run actual detector.
 xt=[r for r in ex if r['partition']=='test']
 for r in xt:
  r['key_tuple']=('recognition-extra',r['key'])
  with Image.open(r['path']) as im:det[r['key_tuple']]=detect(im)
 vv=cached(xt,heads,True);oo=cached(xt,old,True);report['identity_extra_test']={'identity':identity_metrics(xt,vv,c,si,d),'v4_identity':identity_metrics(xt,oo,oldmeta['identity_threshold'],oldmeta['similarity_threshold'],1.1)}
 print('RESULT',json.dumps(report),flush=True)
 np.savez_compressed(model,**heads)
 m['final_evaluation']=report
 m['artifact_sha256'][model.name]=hashlib.sha256(model.read_bytes()).hexdigest();p=Path('models/vision_detector.onnx');m['artifact_sha256'][p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
 meta_path.write_text(json.dumps(m,indent=2));Path('docs/identity_final_split_manifest.json').write_text(json.dumps([{k:v for k,v in r.items() if k not in ('path','key_tuple')} for r in ex],indent=2))
if __name__=='__main__':main()
