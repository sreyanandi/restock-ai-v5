"""Independent COCO object localization for four overlapping produce classes.
YOLOX-Tiny Apache-2.0 detector, CPU-only ONNX. Class scores are not calibrated.
"""
from pathlib import Path
from functools import lru_cache
import hashlib
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
CLASSES={46:'banana',47:'apple',49:'orange',51:'carrot'}
SIZE=416
def _grid():
 a=[];b=[]
 for stride in (8,16,32):
  y,x=np.meshgrid(np.arange(SIZE//stride),np.arange(SIZE//stride),indexing='ij')
  a.append(np.stack((x,y),axis=-1).reshape(-1,2));b.append(np.full((x.size,1),stride))
 return np.concatenate(a),np.concatenate(b)
GRID,STRIDE=_grid()
@lru_cache(maxsize=1)
def load_detector():
 import onnxruntime as ort
 o=ort.SessionOptions();o.intra_op_num_threads=1;o.inter_op_num_threads=1;o.enable_cpu_mem_arena=False
 return ort.InferenceSession(str(ROOT/'models/vision_detector.onnx'),sess_options=o,providers=['CPUExecutionProvider'])
def detect(img):
 s=load_detector();w,h=img.size;r=min(SIZE/w,SIZE/h)
 rw,rh=max(1,int(w*r)),max(1,int(h*r))
 a=np.full((SIZE,SIZE,3),114,np.uint8)
 a[:rh,:rw]=np.asarray(img.convert('RGB').resize((rw,rh),Image.Resampling.BILINEAR))[:,:,::-1]
 out=s.run(None,{s.get_inputs()[0].name:np.ascontiguousarray(a.transpose(2,0,1)[None],dtype=np.float32)})[0][0]
 if out.shape!=(len(GRID),85) or not np.isfinite(out).all():raise RuntimeError('Invalid object detection model output')
 xy=(out[:,:2]+GRID)*STRIDE;wh=np.exp(np.clip(out[:,2:4],-15,15))*STRIDE
 boxes=np.concatenate((xy-wh/2,xy+wh/2),axis=1)/r
 boxes[:,[0,2]]=np.clip(boxes[:,[0,2]],0,w);boxes[:,[1,3]]=np.clip(boxes[:,[1,3]],0,h)
 scores=out[:,4,None]*out[:,5:]
 # One top candidate per supported class. Ignore tiny background detections.
 result=[]
 for c,name in CLASSES.items():
  valid=np.where(((boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1])>=.08*w*h)&(scores[:,c]>=.15))[0]
  if not len(valid):continue
  i=valid[scores[valid,c].argmax()]
  box=boxes[i];pad=.07*max(box[2]-box[0],box[3]-box[1])
  crop=(max(0,int(box[0]-pad)),max(0,int(box[1]-pad)),min(w,int(np.ceil(box[2]+pad))),min(h,int(np.ceil(box[3]+pad))))
  result.append(dict(name=name,score=float(scores[i,c]),box=crop))
 return sorted(result,key=lambda x:x['score'],reverse=True)

def consistent_detect(img):
 """A second zoomed view must localize the same type. Report the weaker score."""
 w,h=img.size;x=int(w*.09);y=int(h*.09)
 full=detect(img);close=detect(img.crop((x,y,w-x,h-y)))
 if not full or not close or full[0]['name']!=close[0]['name']:return []
 a,b=full[0],close[0]
 if (len(full)>1 and a['score']-full[1]['score']<.15) or (len(close)>1 and b['score']-close[1]['score']<.15):return []
 return [dict(name=a['name'],score=min(a['score'],b['score']),box=a['box'])]
