"""Production transfer learning: ONNX Runtime CPU, fruit-conditioned heads and
whole/close-view analysis. No paid API, torch, GPU or extra image storage.
"""
import base64,hashlib,io,json
from functools import lru_cache
from threading import Lock
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from .transfer_common import FRUITS, input_views, scores, decision
from .vision import image_issue,InvalidScan,ModelUnavailable,inspect as legacy_inspect

POLICY_VERSION='transfer-1'
ROOT=Path(__file__).resolve().parents[1]
LOAD_LOCK=Lock()
ARTIFACTS=('vision_transfer.onnx','vision_transfer_heads.npz')
DIAGNOSTIC_FOCUS=('auto','transfer','pooled','fruit','rf','mlp','cnn')

@lru_cache(maxsize=1)
def load():
    import onnxruntime as ort
    md=ROOT/'models';meta=json.loads((md/'vision_transfer_meta.json').read_text())
    for name in ARTIFACTS:
        if hashlib.sha256((md/name).read_bytes()).hexdigest()!=meta['artifact_sha256'][name]:raise ModelUnavailable('Transfer model artifact integrity check failed')
    with np.load(md/ARTIFACTS[1],allow_pickle=False) as file:heads={k:file[k] for k in file.files}
    shapes={'mean':(576,),'scale':(576,),'pooled_w':(576,),'pooled_b':(),'fruit_w':(8,576),'fruit_b':(8,),'species_w':(8,576),'species_b':(8,)}
    if set(heads)!=set(shapes) or any(heads[k].shape!=s or not np.isfinite(heads[k]).all() for k,s in shapes.items()) or np.any(heads['scale']<=0):
        raise ModelUnavailable('Transfer model head validation failed')
    if meta['selected_head'] not in ('pooled','blend','fruit') or not (0<=meta['fresh_limit']<meta['spoil_limit']<=1.01):
        raise ModelUnavailable('Transfer decision thresholds invalid')
    opts=ort.SessionOptions();opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
    opts.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_cpu_mem_arena=False
    sess=ort.InferenceSession(str(md/ARTIFACTS[0]),sess_options=opts,providers=['CPUExecutionProvider'])
    return sess,heads,meta

def infer(img,fruit):
    with LOAD_LOCK:sess,heads,meta=load()
    inputs,box=input_views(img);features=sess.run(['features'],{'image':inputs})[0]
    if features.shape[0:2]!=(2,576) or features.ndim!=4 or not np.isfinite(features).all():raise ModelUnavailable('Invalid backbone inference result')
    embeddings=features.mean(axis=(2,3))
    primary,pooled,specific,species=scores(embeddings,heads,fruit,meta['selected_head'])
    if any(not np.isfinite(a).all() or (a<0).any() or (a>1).any() for a in (primary,pooled,specific,species)) or not np.allclose(species.sum(axis=1),1,atol=1e-4):
        raise ModelUnavailable('Invalid transfer classifier output')
    return (primary,pooled,specific,species,features,box,heads,meta)

def evidence_image(img, feature, box, heads, fruit, mode):
    # Exact class activation map (CAM) for the linear head over global average
    # pooled features. Relative spatial evidence, not a calibrated defect mask.
    w0=heads['pooled_w'];w1=heads['fruit_w'][FRUITS.index(fruit)]
    w={'pooled':w0,'fruit':w1,'blend':(w0+w1)/2}[mode]/heads['scale']
    cam=np.einsum('c,chw->hw',w,feature)
    if not np.isfinite(cam).all() or float(np.ptp(cam))<1e-6:return None
    cam=(cam-cam.min())/(cam.max()-cam.min())
    heat=Image.fromarray(np.uint8(cam*255)).resize((224,224),Image.Resampling.BILINEAR).crop(box)
    original=ImageOps.contain(ImageOps.exif_transpose(img).convert('RGB'),(360,360),Image.Resampling.LANCZOS)
    a=np.asarray(heat.resize(original.size,Image.Resampling.BILINEAR),dtype=np.float32)/255
    # Warm overlay on higher relative contribution; preserve source photo.
    strength=np.maximum((a-.45)/.55,0)*.58
    color=np.stack([np.full_like(a,255),180*(1-a)+35,np.full_like(a,30)],axis=2)
    out=np.asarray(original,dtype=float)*(1-strength[:,:,None])+color*strength[:,:,None]
    buf=io.BytesIO();Image.fromarray(np.uint8(np.clip(out,0,255))).save(buf,format='JPEG',quality=88)
    return 'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode('ascii')

def inspect(img,fruit,focus='auto'):
    if fruit not in FRUITS:raise InvalidScan('Unsupported fruit type; select a listed fruit.')
    if focus not in DIAGNOSTIC_FOCUS:raise InvalidScan('Unknown diagnostic model')
    img=ImageOps.exif_transpose(img).convert('RGB')
    issue=image_issue(img);warning='Visual quality only; not a food-safety assessment. Scores are model outputs, not calibrated safety probabilities. Always inspect produce manually; conclusions do not detect hidden contamination.'
    base={'model':'MobileNetV3-Small transfer learning','result':'uncertain','confidence':None,'reason':issue,'decision_policy':POLICY_VERSION,'focus':focus,'fruits':list(FRUITS),'model_scores':[],'legacy_model_scores':[],'species':None,'heatmap':None,'view_count':0,'warning':warning}
    if issue:return base
    p,pooled,specific,species,features,box,heads,meta=infer(img,fruit)
    label,reason=decision(p,species,fruit,meta['fresh_limit'],meta['spoil_limit'])
    if label==0 and not meta['fresh_enabled']:
        label=2;reason='The release validation gate withheld automatic fresh-looking decisions. Inspect manually.'
    result=['fresh-looking','visibly spoiled','uncertain'][label]
    support=(1-float(p.max())) if label==0 else float(p.max()) if label==1 else None
    identity=species.mean(axis=0);i=int(identity.argmax())
    rows=[]
    for code,name,values in [('transfer','Selected transfer head',p),('pooled','Shared condition head',pooled),('fruit',f'{fruit.title()}-specific head',specific)]:
        rows.append(dict(id=code,name=name,whole_spoilage=round(float(values[0]),4),close_spoilage=round(float(values[1]),4),fresh_score=round(1-float(values[0]),4),spoilage_score=round(float(values[0]),4),whole_photo_spoilage_score=round(float(values[0]),4)))
    # Legacy RF / MLP / CNN diagnostics remain accessible but cannot change the
    # deployed transfer policy and do not add unnecessary compute by default.
    legacy=[]
    if focus in ('rf','mlp','cnn'):
        old=legacy_inspect(img,fruit,focus)
        legacy=old['model_scores']
    heat=evidence_image(img,features[0],box,heads,fruit,meta['selected_head'])
    base.update(result=result,confidence=round(support,4) if support is not None else None,
        reason=reason,model_scores=rows,legacy_model_scores=legacy,
        species={'predicted':FRUITS[i],'score':round(float(identity[i]),4),'selected':fruit,'mismatch':FRUITS[i]!=fruit},
        heatmap=heat,view_count=2,selected_head=meta['selected_head'],fresh_enabled=meta['fresh_enabled'],
        thresholds={'fresh_at_most':meta['fresh_limit'],'suspected_at_least':meta['spoil_limit']})
    return base

def probe():
    img=Image.fromarray(np.tile(np.arange(128,dtype=np.uint8),(128,1))).convert('RGB')
    p,*_=infer(img,'apple')
    return bool(p.shape==(2,) and np.isfinite(p).all())
