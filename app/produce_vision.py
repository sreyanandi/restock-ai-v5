"""V4 produce identity, rejection, condition heads and explainable CPU inference."""
import hashlib,json
from functools import lru_cache
from pathlib import Path
from threading import Lock
import numpy as np
from PIL import Image,ImageOps
from .transfer_common import input_views,FRUITS, sigmoid
from .produce_common import identity,condition,decide
from .produce_detector import consistent_detect as detect, load_detector
from .identity_ensemble import route_identity
from .enhanced_features import spatial_features
from .spatial_models import load_spatial,identify_spatial,condition_mix,decide_condition,condition_cam
from .transfer_vision import evidence_image,DIAGNOSTIC_FOCUS
from .vision import image_issue,InvalidScan,ModelUnavailable,inspect as legacy_inspect
ROOT=Path(__file__).resolve().parents[1]; POLICY_VERSION='produce-5';LOAD_LOCK=Lock()
@lru_cache(maxsize=1)
def load():
 import onnxruntime as ort
 d=ROOT/'models';m=json.loads((d/'vision_produce_meta.json').read_text())
 for name in ('vision_transfer.onnx','vision_produce_heads.npz','vision_detector.onnx'):
  if hashlib.sha256((d/name).read_bytes()).hexdigest()!=m['artifact_sha256'][name]:raise ModelUnavailable('Final scanner artifact checksum mismatch')
 with np.load(d/'vision_produce_heads.npz',allow_pickle=False) as data:h={k:data[k] for k in data.files}
 n=len(m['produce']);shapes={'mean':(576,),'scale':(576,),'pooled_w':(576,),'pooled_b':(),'produce_w':(n,576),'produce_b':(n,),'identity_w':(n+1,576),'identity_b':(n+1,),'centroids':(n,576)}
 if set(h)!=set(shapes) or any(h[k].shape!=v or not np.isfinite(h[k]).all() for k,v in shapes.items()) or np.any(h['scale']<=0):raise ModelUnavailable('Invalid V4 model arrays')
 if m['identity_classes']!=m['produce']+['unknown']:raise ModelUnavailable('Invalid V4 label order')
 opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1;opts.enable_cpu_mem_arena=False
 return ort.InferenceSession(str(d/'vision_transfer.onnx'),sess_options=opts,providers=['CPUExecutionProvider']),h,m

@lru_cache(maxsize=1)
def load_wide():
 d=ROOT/'models';m=json.loads((d/'vision_wide_meta.json').read_text());p=d/'vision_wide_heads.npz'
 if hashlib.sha256(p.read_bytes()).hexdigest()!=m['artifact_sha256']:raise ModelUnavailable('Broad scanner checksum mismatch')
 with np.load(p,allow_pickle=False) as data:h={k:data[k] for k in data.files}
 n=len(m['species']);c=len(m['condition_types'])
 shapes={'mean':(576,),'scale':(576,),'identity_w':(n+1,576),'identity_b':(n+1,),'centroids':(n,576),'condition_mean':(576,),'condition_scale':(576,),'condition_w':(c,576),'condition_b':(c,)}
 if set(h)!=set(shapes) or any(h[k].shape!=v or not np.isfinite(h[k]).all() for k,v in shapes.items()) or np.any(h['scale']<=0) or np.any(h['condition_scale']<=0):raise ModelUnavailable('Invalid broad scanner arrays')
 if m['identity_classes']!=m['species']+['unknown'] or not set(m['condition_types']+m['legacy_condition_types']).issubset(m['species']):raise ModelUnavailable('Invalid broad scanner label order')
 return h,m

def wide_identity(emb,h,m):
 return identify_spatial(emb,h,m)

def inspect(img,fruit='auto',focus='auto'):
 with LOAD_LOCK:sess,h,m=load();wh,wm=load_wide();ch,_,sm=load_spatial()
 if fruit not in wm['species']+['auto','unknown']:raise InvalidScan('Unsupported produce type; choose automatic identification or manual review.')
 if focus not in DIAGNOSTIC_FOCUS:raise InvalidScan('Unknown diagnostic model')
 img=ImageOps.exif_transpose(img).convert('RGB')
 issue=image_issue(img);warning='Visual quality only; no food-safety certification. Model outputs are uncalibrated. Always inspect manually. Hidden spoilage and contamination cannot be ruled out.'
 base=dict(model='MobileNetV3-Small · spatial + neural ensemble · YOLOX-Tiny',result='uncertain',confidence=None,reason=issue,decision_policy=POLICY_VERSION,focus=focus,fruits=wm['species'],model_scores=[],legacy_model_scores=[],species=None,heatmap=None,view_count=0,warning=warning,identified_produce='unknown',condition_scores=None)
 if issue:return base
 if fruit=='unknown':base['reason']='Unsupported produce selected. Manual inspection required.';return base
 inputs,box=input_views(img);f=sess.run(['features'],{'image':inputs})[0]
 if f.ndim!=4 or f.shape[:2]!=(2,576) or not np.isfinite(f).all():raise ModelUnavailable('Invalid model feature tensor')
 emb=f.mean((2,3));sf=spatial_features(f);name,score,sim,accepted,head_agreement=wide_identity(sf,wh,wm)
 # Always run the independent object detector, even when the broad
 # classifier accepts. This closes the V5 early-return bypass.
 policy=sm['identity_policy']
 broad_name,broad_score,broad_accepted=name,score,accepted
 candidates=detect(img)
 detection=candidates[0] if candidates else None
 name,score,sim,accepted,source,provisional=route_identity(name,score,sim,accepted,detection,policy,head_agreement)
 base.update(species=dict(predicted=name if accepted or provisional else 'unknown',score=round(score,4) if accepted or provisional else None,similarity=None if sim is None or not accepted else round(sim,4),selected=fruit,mismatch=fruit!='auto' and (accepted or provisional) and name!=fruit,accepted=accepted,source=source,localized_box=detection['box'] if detection and detection['name']==name else None,model_disagreement=bool(detection and detection['name']!=broad_name and (broad_accepted or detection['score']>=policy['conflict_floor']))),view_count=2)
 if not accepted and not provisional:base['reason']='Produce could not be confidently identified by either recognition model. Photograph one item closer, in good light, or request manual review.';return base
 if fruit!='auto' and name!=fruit:base['species']['accepted']=False;base['reason']='Selected produce disagrees with the detected identity. Verify the photograph or selection.';return base
 sp=name
 if sp not in sm['condition_types']:
  base.update(identified_produce=sp if accepted else 'unknown',reason='Identified '+sp+'; visual condition has not been trained for this type. Inspect manually. No condition score is available.')
  return base
 if sp in m['produce']:
  i=m['produce'].index(sp);x=(emb-h['mean'])/h['scale'];original,pooled=condition(x,h,i);weight=h['produce_w'][i];scale=h['scale']
 else:
  i=wm['condition_types'].index(sp);z=(emb-wh['condition_mean'])/wh['condition_scale'];weight=wh['condition_w'][i];scale=wh['condition_scale'];original=sigmoid(z@weight+wh['condition_b'][i])
 cp=sm['condition_policies'][sp];specific,spatial,neural=condition_mix(original,sf,ch,sp,sm)
 if not all(np.isfinite(a).all() for a in (specific,spatial,neural,original)):raise ModelUnavailable('Invalid condition scores')
 lim=[cp['fresh'],cp['spoil']];disabled=not cp['fresh_enabled'] or cp['fresh']==0
 d=int(decide_condition(specific,cp))
 if d==0 and (disabled or source=='detector'):d=2
 if d==0:
  # For fresh-looking outcomes, also require agreement with the original narrower identity model.
  old_name,_,_,old_ok,_=identity(emb,h,m)
  if not old_ok or old_name!=sp:d=2
 if provisional:d=2
 reason=['Both views meet the validated low visual-spoilage threshold.','Combined local and global image evidence meets the validated visible-spoilage policy.','Uncertain condition or release safeguard; inspect manually.'][d]
 if provisional:reason='Likely '+sp+' from consistent object detections. '+('Visible spoilage is suspected for this candidate. ' if (specific.max()>=lim[1] and specific.min()>=cp['other']) else 'The condition estimate is provisional. ')+'Confirm the produce type and inspect manually.'
 elif source=='detector':reason='Object identity accepted by the independently localized detector. '+('Visible spoilage is suspected; confirm manually.' if d==1 else 'Condition requires manual inspection; detector-only identification cannot issue a fresh-looking decision.')
 rows=[]
 for code,title,s in [('transfer',sp.title()+'-specific head (validated blend)',specific),('pooled','Spatial condition classifier',spatial),('fruit','Shared neural condition classifier',neural)]:
  rows.append(dict(id=code,name=title,whole_spoilage=round(float(s[0]),4),close_spoilage=round(float(s[1]),4),fresh_score=round(1-float(s[0]),4),spoilage_score=round(float(s[0]),4),whole_photo_spoilage_score=round(float(s[0]),4)))
 # Gradient-times-activation of the deployed score, including local max
 # pooling, variance, the linear and neural classifiers. Relative evidence only.
 cam=condition_cam(f[0],sf[0],ch,sp,sm,original[0],weight,scale)
 cam_heads={'pooled_w':np.ones(1),'fruit_w':np.ones((len(FRUITS),1)),'scale':np.ones(1)}
 heat=evidence_image(img,cam[None],box,cam_heads,'apple','fruit')
 legacy=legacy_inspect(img,sp,focus)['model_scores'] if focus in ('rf','mlp','cnn') and sp in FRUITS else []
 base.update(result=['fresh-looking','visibly spoiled','uncertain'][d],confidence=round(float(1-specific.max() if d==0 else specific.max()),4) if d!=2 else None,reason=reason,model_scores=rows,legacy_model_scores=legacy,heatmap=heat,identified_produce=sp if not provisional else 'unknown',candidate_produce=sp if provisional else None,candidate_condition=('visible spoilage suspected' if (specific.max()>=lim[1] and specific.min()>=cp['other']) else 'fresh-looking evidence' if specific.max()<=lim[0] else 'uncertain condition') if provisional else None,thresholds={'fresh_at_most':lim[0],'suspected_at_least':lim[1],'other_view_at_least':cp['other']},fresh_enabled=not disabled and not provisional and source!='detector',condition_scores={'fresh_looking':round(float(1-specific.max()),4),'visible_spoilage':round(float(specific.max()),4),'basis':'maximum of the two validated condition-ensemble view scores; not physical spoilage percentage'})
 return base

def probe():
 sess,h,m=load();wh,wm=load_wide();ch,_,sm=load_spatial()
 img=Image.fromarray(np.tile(np.arange(128,dtype=np.uint8),(128,1))).convert('RGB')
 inp,_=input_views(img);f=sess.run(['features'],{'image':inp})[0];sf=spatial_features(f);name,sc,sim,ok,x=identity(f.mean((2,3)),h,m)
 p,_=condition(x,h,0);sp=m['produce'][0]
 mix,lin,mlp=condition_mix(p,sf,ch,sp,sm)
 detect(img);_,ws,_,_,_=wide_identity(sf,wh,wm)
 return bool(np.isfinite(ws) and all(np.isfinite(a).all() and a.shape==(2,) for a in (mix,lin,mlp,p)) and np.isfinite(sc))
