"""Shared V4 score/decision functions. No model selection during inference."""
import numpy as np
from .transfer_common import sigmoid

def compute(emb,h):
 x=(emb-h['mean'])/h['scale']
 logits=x@h['identity_w'].T+h['identity_b'];ex=np.exp(logits-logits.max(axis=-1,keepdims=True));prob=ex/ex.sum(axis=-1,keepdims=True)
 norm=emb/np.maximum(np.linalg.norm(emb,axis=-1,keepdims=True),1e-6)
 sims=norm@h['centroids'].T
 return x,prob,sims

def identity(emb,h,meta):
 x,p,s=compute(emb,h);avg=p.mean(axis=0);i=int(avg.argmax());name=meta['identity_classes'][i]
 score=float(avg[i]);similarity=float(s[:,i].mean()) if i<len(meta['produce']) else -1.
 accepted=(name!='unknown' and score>=meta['identity_threshold'] and similarity>=meta['similarity_threshold'] and np.all(p.argmax(axis=1)==i))
 return name,score,similarity,bool(accepted),x

def condition(x,h,i):
 pooled=sigmoid(x@h['pooled_w']+h['pooled_b'])
 specific=sigmoid(x@h['produce_w'][i]+h['produce_b'][i])
 return specific,pooled

def decide(p,limits):
 high=float(p.max())
 if high<=limits[0]:return 0
 if high>=limits[1]:return 1
 return 2
