"""Shared, deterministic input preparation for MobileNetV3 training and inference."""
from PIL import Image,ImageOps
import numpy as np
SIZE=224
MEAN=np.array([.485,.456,.406],np.float32)
STD=np.array([.229,.224,.225],np.float32)
FRUITS=('apple','banana','grape','guava','jujube','orange','pomegranate','strawberry')
def normalized(rgb):
    a=np.asarray(rgb,dtype=np.float32)/255.
    return np.ascontiguousarray(((a-MEAN)/STD).transpose(2,0,1),dtype=np.float32)
def whole_rgb(image,size=SIZE):
    image=ImageOps.exif_transpose(image).convert('RGB')
    im=ImageOps.contain(image,(size,size),Image.Resampling.LANCZOS)
    a=np.asarray(im);py=size-a.shape[0];px=size-a.shape[1]
    top=py//2;left=px//2
    return Image.fromarray(np.pad(a,((top,py-top),(left,px-left),(0,0)),mode='edge')), (left,top,left+a.shape[1],top+a.shape[0])
def center_rgb(image,size=SIZE):
    image=ImageOps.exif_transpose(image).convert('RGB')
    w,h=image.size
    # A central, square close view provides additional evidence; the complete
    # first view is always retained and can veto a fresh-looking decision.
    side=max(1,int(min(w,h)*.87));x=(w-side)//2;y=(h-side)//2
    return image.crop((x,y,x+side,y+side)).resize((size,size),Image.Resampling.LANCZOS)
def input_views(img):
    whole,box=whole_rgb(img)
    return np.stack([normalized(whole),normalized(center_rgb(img))]),box
def sigmoid(z):
    z=np.clip(z,-50,50);return 1/(1+np.exp(-z))
def scores(emb,heads,fruit,mode):
    x=(emb-heads['mean'])/heads['scale']
    pooled=x@heads['pooled_w']+heads['pooled_b']
    specific=x@heads['fruit_w'][FRUITS.index(fruit)]+heads['fruit_b'][FRUITS.index(fruit)]
    z={'pooled':pooled,'fruit':specific,'blend':(pooled+specific)/2}[mode]
    # Species scores are diagnostic only, not generalized object detection.
    species=x@heads['species_w'].T+heads['species_b'];es=np.exp(species-species.max(axis=-1,keepdims=True));species=es/es.sum(axis=-1,keepdims=True)
    return sigmoid(z),sigmoid(pooled),sigmoid(specific),species
def decision(scores,sp,fruit,fresh_limit,spoil_limit):
    """Selective policy: retain worst visible-condition score across two views.
    A species mismatch only vetoes the condition decision when confidently detected.
    """
    idx=FRUITS.index(fruit);identity=sp.mean(axis=0);actual=int(identity.argmax())
    if actual!=idx and identity[actual]>=.75:return 2,'Fruit identity mismatch; choose the actual fruit or photograph a single supported fruit.'
    hi=float(np.max(scores))
    if hi<=fresh_limit:return 0,'Both image views scored below the validated review threshold for visible spoilage.'
    if hi>=spoil_limit:return 1,'At least one image view showed strong learned visual-defect evidence. Confirm under direct inspection.'
    return 2,'The image scores are within the review interval. Inspect directly or photograph other sides.'
