"""Forecasting and image features shared by training and production inference."""
from pathlib import Path
import json, numpy as np
from datetime import date
from PIL import Image, ImageOps
ROOT=Path(__file__).resolve().parents[1]
def features(history, day):
    a=np.asarray(history[-28:],dtype=float)
    scale=max(float(a.mean()),0.1)
    x=np.array([a[-1],a[-2],a[-7],a[-14],a[-7:].mean(),a[-14:].mean(),a.mean(),a[-7:].std(),a[-14:].std(),a[-7:].max(),a[-7:].min()])/scale
    w=day.weekday()
    return np.r_[x,np.sin(w*2*np.pi/7),np.cos(w*2*np.pi/7)],scale
def image_features(img):
    # Preserve chromatic and local texture information while reducing dimensionality.
    img=ImageOps.exif_transpose(img).convert('RGB')
    a=np.asarray(ImageOps.fit(img,(24,24)),dtype=np.float32)/255
    hist=np.concatenate([np.histogram(a[:,:,i],bins=12,range=(0,1))[0]/576 for i in range(3)])
    hsv=np.asarray(ImageOps.fit(img,(32,32)).convert('HSV'),dtype=float)/255
    hh=np.concatenate([np.histogram(hsv[:,:,i],bins=12,range=(0,1))[0]/1024 for i in range(3)])
    return np.r_[a[::2,::2].ravel(), hist,hh, np.abs(np.diff(a,axis=0)).mean(axis=(0,1)), np.abs(np.diff(a,axis=1)).mean(axis=(0,1))]
def metadata():
    f=ROOT/'models'/'metrics.json'
    return json.loads(f.read_text()) if f.exists() else {}
