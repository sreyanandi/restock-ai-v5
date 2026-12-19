# ReStock AI 5.1.0 — recognition correction

## Reported problem and correction
V5 allowed the broad logistic recognition classifier to accept a class before running the independent YOLOX detector. An incorrect lime output (73.57%) could bypass evidence of an apple. V5.1 runs both trained recognition heads and the independent detector on every quality-eligible supported scan. The new 192/96-hidden-unit multilayer perceptron has actually been fitted on 13,467 original fit records (26,934 two-view features); neither screenshot nor validation/test photos were fitted. The frozen MobileNetV3 backbone and existing condition heads are retained. The linear and nonlinear scores share features; they are not independent sensors. The policy blends their uncalibrated scores and checks agreement, score/margin, centroid similarity, and independently localized detector evidence.

The detector only knows four supported types (apple, banana, carrot, orange). Validation showed that it can confidently mistake other produce types for these four. **Do not automatically override a strongly supported broad identity with limited detector labels.** A weak conflicting classification is replaced by a clearly marked provisional localized candidate; no fresh-looking decision is authorized by a detector-only candidate. Broad predictions are protected only when both heads agree and blended score meets the validated protection gate. The detector-only acceptance gate was not supported by validation for any of the four classes, so V5.1 never treats a detector-only candidate as a confirmed identity. These rules apply to all types, not a hardcoded apple exception.

## Actual screenshot regression
The crop of the displayed produce (not the original uploaded PNG, which was not provided) produced:
- likely apple, localized detector score 84.83%;
- visible spoilage suspected; apple-specific model visible-spoilage evidence 99.09%;
- uncertain/confirm produce type, not a food-safety decision or physical percent spoiled.

20 correlated regression cases (current screenshot crop, two previous crops, resized, JPEG-compressed, slightly cropped and brightness-adjusted versions) all suggested apple, none suggested lime or fresh-looking. These are regression variants, not 20 independent produce samples. Private input crops are not shipped. See docs/reported_apple_regression.json and scripts/replay_reported_photo.py.

## Recognition evaluation and policy trade-off
Same pre-existing fitting/validation/test splits and public data sources as docs/WIDE_5.md. All detector outputs were re-evaluated on 10,196 manifest-listed validation/test/source-held-out images; the model blend, thresholds and conflict rules were selected using validation only. Objective: correct identities minus triple wrong-known/false-unknown acceptance; enforce at most 1.5% wrong known and 5% unknown false acceptance on validation. Validation 4,243 known: 3,931 correct, 46 wrong, 266 reviews; unknown 294/295 rejected.

| Metric | V5 linear policy | V5.1 combined policy |
|---|---:|---:|
| Known held-out images | 4,581 | 4,581 |
| Correct accepted | 4,251 | 4,230 |
| Incorrect accepted | 94 | 61 |
| Manual reviews | 236 | 290 |
| Correct among issued identities | 97.84% | 98.58% |
| Correct among all known | 92.80% | 92.34% |
| Unknown rejected | 372/400 | 385/400 |
| Independent-source correct | 644/677 | 649/677 |

These are mixed official/approximate grouped source partitions reused from V5, not a new independent field trial. Some physical specimens may recur across groups. Fewer false identities and improved unknown rejection are achieved at the cost of additional review. The 450-photo stratified actual inference sample is separately documented in docs/wide_runtime_evaluation.json; the actual runtime sample includes unknown objects. Scores are not calibrated classification probabilities. The condition classifier still has only 17 trained types; no invented scores for 33 identity-only classes.

## Deployment and reproduction
No API key, new database, GPU, or additional Python dependency. The additional NumPy weight file is around 0.5 MB. Peak local API process RSS observed about 236 MB; Render memory and latency still need verification. Update the existing repository and redeploy; the DB schema and environment variables are unchanged. /api/model-health must show version 5.1.0 and policy produce-4, all execution probes true. The previously deployed site remains unchanged until the owner deploys these files.

Training with the original downloaded source records and cached embeddings:

    python scripts/train_identity_51.py --root /path/to/vision-wide --old /path/to/vision-v4 --cache /tmp/detection.json --stage train
    python scripts/train_identity_51.py --root /path/to/vision-wide --old /path/to/vision-v4 --cache /tmp/detection.json --stage detector --workers 4
    python scripts/calibrate_identity_51.py --root /path/to/vision-wide --old /path/to/vision-v4 --cache /tmp/detection.json
    python scripts/verify_wide_runtime.py --root /path/to/vision-wide --old /path/to/vision-v4

No training is required for deployment. The full trained artifacts, validation results, and CI workflow are included. Real retailer trials, actual cloud deployment and managed-email delivery remain unverified for this version.
