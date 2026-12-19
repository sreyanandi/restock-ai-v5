"""Static release compatibility checks (no network or deployment)."""
from pathlib import Path
import json,py_compile
root=Path(__file__).resolve().parents[1]
required=['compose.production.yml','compose.managed.yml','Dockerfile','deploy/Caddyfile','app/admin.py','app/worker.py','app/vision.py','models/vision_rf.joblib','models/forecast.joblib','models/vision.joblib','models/vision_cnn.pt','models/vision_cnn.npz','models/vision_transfer.onnx','models/vision_transfer_heads.npz','models/vision_transfer_meta.json','models/vision_condition_spatial.npz','models/vision_identity_spatial.npz','models/vision_spatial_policy.json','app/spatial_models.py','app/enhanced_features.py','models/vision_identity_mlp.npz','models/vision_identity_policy.json','app/identity_ensemble.py','models/vision_wide_heads.npz','models/vision_wide_meta.json','models/vision_produce_heads.npz','models/vision_produce_meta.json','app/produce_vision.py','app/produce_detector.py','models/vision_detector.onnx','render.yaml','docs/FREE_CLOUD_DEPLOYMENT.md','models/metrics.json','static/index.html','static/app.js']
for r in required:assert (root/r).is_file(),r
for folder in ('app','scripts','deploy','tests'):
    for f in (root/folder).glob('*.py'):py_compile.compile(str(f),doraise=True)
assert json.loads((root/'models/metrics.json').read_text())['forecast']['test_examples']>0
print('Release assets and Python syntax passed')
