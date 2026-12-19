"""CPU-only selective visual inspection. Classifier scores are not calibrated probabilities of safety.

The original image models were trained on a small public photo benchmark. No single
model (including CNN) is allowed to issue a positive fresh-looking decision.
The operator must inspect the item; this code never authorizes sale or donation.
"""
from functools import lru_cache
from threading import BoundedSemaphore, Lock
import numpy as np
import joblib
from PIL import Image, ImageOps
from .ml import image_features, ROOT
from .neural import cnn_probs

POLICY_VERSION = 'consensus-1'
MODEL_NAMES = {'rf': 'Image Random Forest', 'mlp': 'Deep image MLP', 'cnn': 'Compact CNN (CPU)'}
FRESH_THRESHOLD = .80
SPOIL_THRESHOLD = .65
LABELS = ('fresh-looking', 'visibly spoiled')
INFERENCE_SLOT = BoundedSemaphore(1)
LOAD_LOCK = Lock()

class ModelUnavailable(RuntimeError):
    pass

class InvalidScan(ValueError):
    pass

@lru_cache(maxsize=1)
def artifacts():
    vision = joblib.load(ROOT / 'models' / 'vision.joblib')
    rf = joblib.load(ROOT / 'models' / 'vision_rf.joblib')
    if not vision.get('fruits') or not vision.get('model'):
        raise ModelUnavailable('Invalid MLP artifact')
    return vision, rf

def checked_scores(values, classes=LABELS):
    """Validate class order and numerical output instead of trusting argmax indices."""
    scores = np.asarray(values, dtype=float)
    names = tuple(str(x) for x in classes)
    if set(names) != set(LABELS) or len(names) != 2 or scores.shape != (2,):
        raise ModelUnavailable('Unexpected model output or class labels')
    if not np.isfinite(scores).all() or np.any(scores < 0) or np.any(scores > 1) or not np.isclose(scores.sum(), 1, atol=1e-5):
        raise ModelUnavailable('Invalid inference scores')
    return float(scores[names.index(LABELS[1])])

def _scores(img):
    with LOAD_LOCK:
        bundle, rf = artifacts()
    features = image_features(img)
    mlp = bundle['model']
    return {
        'rf': checked_scores(rf.predict_proba([features])[0], rf.classes_),
        'mlp': checked_scores(mlp.predict_proba([features])[0], mlp.classes_),
        'cnn': checked_scores(cnn_probs(img)),
    }

def image_issue(img):
    width, height = img.size
    if min(width, height) < 64:
        return 'Image resolution is too low. Upload a clear, close photograph.'
    if max(width, height) / min(width, height) > 3:
        return 'Image is unusually narrow or wide. Retake a close photograph of one item.'
    a = np.asarray(img.convert('L').resize((64, 64)), dtype=float)
    if float(a.std()) < 5:
        return 'Image has very little visible detail. Use better lighting and focus.'
    return None

def views(img):
    # The training pipeline uses a square centre crop. For elongated photographs
    # that crop can remove the ends of the fruit. A second square view with the
    # entire original image and edge-replicated borders can veto a fresh decision.
    # It is a robustness check, not independent evidence or another trained model.
    img = ImageOps.exif_transpose(img).convert('RGB')
    yield 'standard', img
    w, h = img.size
    if max(w,h)/min(w,h) >= 1.15:
        image = ImageOps.contain(img, (128,128), Image.Resampling.LANCZOS)
        a = np.asarray(image)
        py, px = 128-a.shape[0], 128-a.shape[1]
        a = np.pad(a, ((py//2,py-py//2),(px//2,px-px//2),(0,0)), mode='edge')
        yield 'whole_photo', Image.fromarray(a)

def decide(results):
    """Fixed, conservative thresholds; no test-set optimization.

    Final fresh-looking requires every model's fresh score >= .80 on every view.
    A defect is suspected when two models score spoiled >= .65 on the standard
    view. Any other case abstains. Alternative view can block fresh but cannot
    invent an affirmative spoilage finding alone.
    """
    if not results or 'standard' not in results or any(set(v)!=set(MODEL_NAMES) for v in results.values()):
        raise ModelUnavailable('Incomplete ensemble inference')
    if all(1-p >= FRESH_THRESHOLD for v in results.values() for p in v.values()):
        return 'fresh-looking', min(1-p for v in results.values() for p in v.values()), 'All three classifiers agreed on the fresh-looking class across the checked views. Inspect every surface manually.'
    s = sorted(results['standard'].values(), reverse=True)
    if s[1] >= SPOIL_THRESHOLD:
        return 'visibly spoiled', s[1], 'At least two classifiers detected a visually spoiled pattern. Hold for manual inspection; do not infer internal condition from the photo.'
    if (any(p >= SPOIL_THRESHOLD for v in results.values() for p in v.values()) or
        (any(p > .5 for v in results.values() for p in v.values()) and any(p < .5 for v in results.values() for p in v.values()))):
        return 'uncertain', None, 'The classifiers or image views disagree about visible spoilage. A fresh-looking decision has been withheld. Inspect the mark and photograph other sides.'
    return 'uncertain', None, 'The model scores do not meet the agreement threshold. Retake a close photo and inspect the item manually.'

def inspect(img, fruit, focus='auto'):
    if focus not in ('auto', *MODEL_NAMES):
        raise InvalidScan('Unknown diagnostic model')
    with LOAD_LOCK:
        bundle, _ = artifacts()
    if fruit not in bundle['fruits']:
        raise InvalidScan('Unsupported fruit type; choose a listed type')
    img = ImageOps.exif_transpose(img).convert('RGB')
    issue = image_issue(img)
    result, confidence, reason = 'uncertain', None, issue
    raw = {}
    if not issue:
        raw = {name:_scores(view) for name,view in views(img)}
        result,confidence,reason = decide(raw)
    details = []
    for code,name in MODEL_NAMES.items():
        if raw:
            standard = raw['standard'][code]
            details.append({'id':code, 'name':name, 'fresh_score':round(1-standard,4),
                            'spoilage_score':round(standard,4),
                            'whole_photo_spoilage_score':round(raw['whole_photo'][code],4) if 'whole_photo' in raw else None})
    return {
        'result':result, 'confidence':round(confidence,4) if confidence is not None else None,
        'model':'Consensus inspection (RF + MLP + CNN)', 'reason':reason,
        'decision_policy':POLICY_VERSION, 'focus':focus, 'model_scores':details,
        'view_count':len(raw), 'fruits':bundle['fruits'],
        'warning':'Visual assessment only. Model scores are not calibrated safety probabilities. Always inspect before sale or donation; this cannot detect hidden spoilage or contamination.'
    }

def run_inspection(img, fruit, focus='auto'):
    """Single concurrent image inference per small cloud worker; never fallback silently."""
    if not INFERENCE_SLOT.acquire(blocking=False):
        raise TimeoutError('Scanner is busy. Try again in a moment.')
    try:
        from .produce_vision import inspect as transfer_inspect
        return transfer_inspect(img,fruit,focus)
    finally:
        INFERENCE_SLOT.release()

def model_smoke():
    """Exercise the actual deployed model artifacts, rather than their filenames only."""
    from datetime import date
    from .ml import features
    results = {}
    # Synthetic deterministic gradient is an execution probe, *not* an accuracy test.
    img = Image.fromarray(np.tile(np.arange(128,dtype=np.uint8),(128,1))).convert('RGB')
    try:
        with LOAD_LOCK:
            bundle, rf = artifacts()
        x = image_features(img)
        for code, model in [('mlp',bundle['model']),('rf',rf)]:
            try:
                checked_scores(model.predict_proba([x])[0],model.classes_)
                results[code] = True
            except Exception:results[code] = False
    except Exception:
        results.update(mlp=False,rf=False)
    try:
        checked_scores(cnn_probs(img));results['cnn']=True
    except Exception:results['cnn']=False
    try:
        f=joblib.load(ROOT/'models'/'forecast.joblib')
        x,scale=features([float(1+i%7) for i in range(28)],date(2026,1,1))
        v=np.asarray(f['model'].predict([x]),dtype=float)
        results['forecast']=v.shape==(1,) and bool(np.isfinite(v).all()) and np.isfinite(scale).item()
    except Exception:results['forecast']=False
    try:
        from .produce_vision import probe
        results['transfer']=probe()
    except Exception:results['transfer']=False
    return results
