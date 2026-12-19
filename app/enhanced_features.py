"""Spatial summaries of the original frozen convolutional backbone.
All features are deterministic, including the stronger localized responses."""
import numpy as np

FEATURE_DIM=1728
def spatial_features(f):
    # Per-channel global mean, local maximum, and spatial variation.
    # The two views remain separate, to avoid hiding a visible defect.
    f=np.asarray(f,dtype=np.float32)
    if f.ndim<3 or f.shape[-3]!=576 or not np.isfinite(f).all():
        raise ValueError('Invalid spatial feature tensor')
    mean=f.mean(axis=(-2,-1))
    top=f.max(axis=(-2,-1))
    var=np.sqrt(np.maximum((f*f).mean(axis=(-2,-1))-mean*mean,0)+1e-6)
    return np.concatenate([mean,top,var],axis=-1).astype(np.float32)
