"""Deterministic training-only illumination and flip augmentation."""
import argparse,json,sys,time,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image,ImageOps,ImageEnhance
from app.enhanced_features import spatial_features
from app.transfer_common import input_views
import onnxruntime as ort
from concurrent.futures import ThreadPoolExecutor

def preprocess(r):
    seed=int(hashlib.sha256((r['source']+':'+r['key']).encode()).hexdigest()[:8],16)
    rng=np.random.default_rng(seed)
    with Image.open(r['path']) as im:
        im=ImageOps.exif_transpose(im).convert('RGB')
        if rng.random()<.5:im=ImageOps.mirror(im)
        im=ImageEnhance.Brightness(im).enhance(float(rng.uniform(.8,1.2)))
        im=ImageEnhance.Contrast(im).enhance(float(rng.uniform(.89,1.11)))
        im=ImageEnhance.Color(im).enhance(float(rng.uniform(.9,1.1)))
        return input_views(im)[0]
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--output',required=True);p.add_argument('--threads',type=int,default=6);a=p.parse_args()
    rows=json.loads(Path(a.data+'.json').read_text());idx=[i for i,r in enumerate(rows) if r['partition'] in ('train','unknown_train')]
    o=ort.SessionOptions();o.intra_op_num_threads=a.threads;o.inter_op_num_threads=1
    s=ort.InferenceSession('models/vision_transfer.onnx',sess_options=o,providers=['CPUExecutionProvider'])
    X=np.lib.format.open_memmap(a.output+'.npy',mode='w+',dtype='float32',shape=(len(idx),2,1728))
    st=time.monotonic()
    with ThreadPoolExecutor(4) as pool:
        for i in range(0,len(idx),32):
            q=idx[i:i+32];v=np.concatenate(list(pool.map(preprocess,[rows[j] for j in q])),axis=0)
            X[i:i+len(q)]=spatial_features(s.run(['features'],{'image':v})[0]).reshape(len(q),2,1728)
            if i%1024==0:print(i,len(idx),'seconds',round(time.monotonic()-st),flush=True)
    X.flush();Path(a.output+'.json').write_text(json.dumps(idx));print('complete',len(idx),flush=True)
if __name__=='__main__':main()
