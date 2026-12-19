"""Compact CNN inference using NumPy on CPU, with the exact trained Torch weights.
No PyTorch installation or external inference service required in the web container.
"""
from pathlib import Path
from functools import lru_cache
from PIL import Image,ImageOps
import numpy as np

@lru_cache(maxsize=1)
def weights():
    path=Path(__file__).resolve().parents[1]/'models'/'vision_cnn.npz'
    with np.load(path,allow_pickle=False) as data:return {k:data[k] for k in data.files}

def _conv(x,w,b):
    # PyTorch Conv2d uses cross-correlation, zero padding, stride=1.
    patches=np.lib.stride_tricks.sliding_window_view(np.pad(x,((0,0),(1,1),(1,1))), (3,3),axis=(1,2))
    c,h,y,_,_=patches.shape
    matrix=patches.transpose(1,2,0,3,4).reshape(h*y,c*9)
    return (matrix@w.reshape(w.shape[0],-1).T+b).reshape(h,y,-1).transpose(2,0,1)

def cnn_probs(img):
    v=weights();x=(np.asarray(ImageOps.fit(img.convert('RGB'),(64,64)),dtype=np.float32)/255).transpose(2,0,1)
    for i,j in ((0,1),(4,5),(8,9)):
        x=_conv(x,v[f'{i}.weight'],v[f'{i}.bias'])
        get=lambda k:v[f'{j}.{k}'][:,None,None]
        x=np.maximum((x-get('running_mean'))/np.sqrt(get('running_var')+1e-5)*get('weight')+get('bias'),0)
        c,h,w=x.shape;x=x.reshape(c,h//2,2,w//2,2).max(axis=(2,4))
    # 64 -> 32 -> 16 -> 8 -> adaptive average pooling to 4x4.
    x=x.reshape(48,4,2,4,2).mean(axis=(2,4)).reshape(-1)
    x=np.maximum(v['14.weight']@x+v['14.bias'],0)
    z=v['17.weight']@x+v['17.bias'];e=np.exp(z-z.max());return e/e.sum()

def cnn_predict(img):
    probs=cnn_probs(img);i=int(probs.argmax());return ['fresh-looking','visibly spoiled'][i],float(probs[i])
