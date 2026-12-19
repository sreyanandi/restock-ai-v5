"""Export trained checkpoint to data-only NumPy arrays. Requires torch during future retraining.
The included .npz is exported from the project checkpoint, not random/retrained weights.
"""
from pathlib import Path
import numpy as np
import torch
root=Path(__file__).resolve().parents[1]
weights=torch.load(root/'models/vision_cnn.pt',map_location='cpu',weights_only=True)
np.savez_compressed(root/'models/vision_cnn.npz',**{k:v.numpy() for k,v in weights.items()})
