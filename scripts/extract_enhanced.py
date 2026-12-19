"""Re-extract spatial features from the same verified public-photo manifests.
This is reproducible offline and does not change the splits."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.train_identity_51 import load_data
from app.transfer_common import input_views
from app.enhanced_features import spatial_features
import numpy as np
from PIL import Image,ImageOps
import onnxruntime as ort
from concurrent.futures import ThreadPoolExecutor

def preprocess(r):
    with Image.open(r['path']) as im:return input_views(ImageOps.exif_transpose(im).convert('RGB'))[0]
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--old',required=True);p.add_argument('--output',required=True);p.add_argument('--threads',type=int,default=6);a=p.parse_args()
    rows,E,names=load_data(a.root,a.old)
    rows=[r for r in rows if r['partition'] in ('train','validation','test','external','unknown_train','unknown_validation','unknown_test')]
    # Ensure deterministic ordering, and preserve every original label and key.
    o=ort.SessionOptions();o.intra_op_num_threads=a.threads;o.inter_op_num_threads=1
    sess=ort.InferenceSession('models/vision_transfer.onnx',sess_options=o,providers=['CPUExecutionProvider'])
    dest=Path(a.output);dest.parent.mkdir(parents=True,exist_ok=True)
    X=np.lib.format.open_memmap(str(dest)+'.npy',mode='w+',dtype='float32',shape=(len(rows),2,1728))
    st=time.monotonic();errors=[]
    with ThreadPoolExecutor(4) as pool:
        for i in range(0,len(rows),32):
            rr=rows[i:i+32];a0=np.concatenate(list(pool.map(preprocess,rr)),axis=0)
            f=sess.run(['features'],{'image':a0})[0]
            f=spatial_features(f).reshape(len(rr),2,1728)
            X[i:i+len(rr)]=f
            if i%1024==0:print(i,len(rows),'seconds',round(time.monotonic()-st),flush=True)
    X.flush()
    Path(str(dest)+'.json').write_text(json.dumps(rows))
    print('complete',len(rows),'seconds',round(time.monotonic()-st),flush=True)
if __name__=='__main__':main()
