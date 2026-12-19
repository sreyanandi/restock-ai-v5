> Historical v2.2 release guide. For v3, use [TRANSFER_LEARNING_V3.md](TRANSFER_LEARNING_V3.md).

# ReStock AI v2.2.0 — Inference reliability update

## What was wrong?

The prior scanner allowed one selected model to issue a fresh-looking decision
when its highest score passed 0.65. A small public benchmark is not sufficient
evidence of accurate predictions for real shop photos. In particular, a visible
surface mark on an apple in the user's screenshot received a high CNN score
for fresh-looking while RF was uncertain. We tested a crop of that displayed
photo (not the unavailable original upload); the crop gave RF fresh 65.44%,
MLP visibly spoiled 99.92%, CNN fresh 95.48%. The whole-photo check also produced
CNN spoiled 71.18%. This is genuine disagreement, not a class-label inversion.
The user photo is not bundled with this project.

## Changes

* All three original trained artifacts (RF, MLP and NumPy CNN) execute on every
  usable submission. Diagnostic focus is presentation-only.
* A fresh-looking decision requires all three fresh-class scores >= 0.80 on
  every checked view. Two standard-view spoilage scores >= 0.65 trigger
  suspected visible spoilage. Other cases require manual review.
* On elongated photos, an additional aspect-preserving whole-photo view checks
  information discarded by original square cropping. It can veto a fresh
  decision; it alone cannot generate a spoilage finding.
* EXIF orientation is normalized. Very small, unusually narrow/wide or nearly
  uniform photos require review. This is basic image QA, not a reliable
  detector of arbitrary non-fruit objects, blur, or unsupported fruit types.
  The selected fruit is for recording; current models are binary pooled
  fruit-condition classifiers, not a fruit-species identifier.
* Class labels, score vectors and numerical validity are checked. A model
  failure returns HTTP 503 and records no decision, rather than falling back
  silently. One image inference at a time on the low-resource worker;
  overlapping requests receive a retryable busy message. Run inference in
  the threadpool rather than blocking the async server event loop.
* Confidence is null for abstention; supporting score is not calibrated
  probability of accuracy or safety. Individual model scores are shown.
  Previous scan rows are untouched and reflect the older policy.
* A public, cached actual execution probe is available at /api/model-health.
  It exercises RF, MLP, CNN and forecast artifacts (not just filenames),
  without credentials or real store records. It is not an accuracy benchmark.
* No new paid APIs, weights, GPU, Torch runtime, database migration, or
  changes to email, accounts, authorization, suppliers, inventory or design.

## Measured results: original held-out photos

Same 96-image retrospective split (48 fresh-looking, 48 visibly spoiled;
12 photos per fruit, not an independent new field set). Raw argmax model
classification reproduced exactly.

| Model | Correct | Raw accuracy | Spoiled predicted fresh |
|---|---:|---:|---:|
| Random Forest | 91/96 | 94.79% | 3/48 |
| MLP | 88/96 | 91.67% | 4/48 |
| CNN | 87/96 | 90.62% | 5/48 |
| Consensus policy | 45/96 decided correctly | 100% among 45 decisions | 0/48 |

The consensus policy had **46.88% decision coverage; 51/96 abstentions** and
only 6 fresh-looking decisions. Of the 48 spoiled photos, 39 were marked
suspected spoilage and 9 were referred for review. The 51 abstentions are
not correct predictions. A 0/48 observed false-fresh count does not imply a
zero error rate outside the sample. Related captures may span the prior
train/holdout split; field accuracy remains unknown. This policy intentionally
prioritizes caution over automatic classification coverage; it does not
retrain models or improve their individual raw accuracies.

Forecast artifact (Deep MLP) executed on the 5,456 original chronological
one-step holdout examples: MAE 0.3562, RMSE 0.5964, WAPE 29.74%; seven-day mean
baseline MAE 0.3587, RMSE 0.5796, WAPE 29.96%. The MLP marginally improves
MAE/WAPE, but baseline has lower RMSE. Not a seven-day forecast validation
or evidence of local store accuracy. The archived LSTM is a benchmark
candidate, not part of deployed forecast inference.

## Updating your existing free cloud deployment

**If you already have a local Git checkout of the v2.1.1 project:** back up any
local changes and export a Neon database backup first. Verify that the checkout
root contains `app/`, `static/`, `render.yaml` and `models/`. Extract the
inference patch ZIP into a temporary directory. Copy its ReStockAI contents
into this existing project root, preserving folder paths and replacing the
matching files. Do not copy into a new nested ReStockAI folder, and do not
replace credentials, .env, runtime data, database, existing Git history or
the Render service. The patch is based on v2.1.1; if you have modified the project,
review the changes instead of blindly overwriting files.

PowerShell in your existing Git checkout:

    git status
    git add app/main.py app/vision.py static/app.js static/index.html models/metrics.json scripts/evaluate_inference.py scripts/evaluate_forecast_inference.py tests/test_vision_consensus.py tests/test_workflows.py tests/test_public_check.py tests/browser_smoke.py verify_public.py deploy/check_release.py docs/INFERENCE_UPDATE.md docs/inference-verification.txt README.md START_HERE.md
    git diff --cached --stat
    git commit -m "Improve produce inference reliability with consensus and review"
    git push origin main

If your default branch is not main, push the branch your Render service uses.
If you uploaded through GitHub's web UI instead, use Add file > Upload files
from the existing repository root, preserving these directories, and commit
the changed files together. Never upload secrets.

Open the existing Render service, wait for checks and automatic deployment,
or select Manual Deploy > Deploy latest commit, then confirm successful
startup. No new service, database or environment variables are required.
If CI fails or free cloud quota is exhausted, inspect the logs rather than
deleting records. Old scans remain historical; rescan suspect items.

## Verify the new deployment

1. Open /api/model-health on the existing public Render URL. Expected:
   status ok, version 2.2.0, policy consensus-1, and true for mlp/rf/cnn/forecast.
2. /api/health must report status ok and database postgresql.
3. Sign in to the existing account, open Freshness Scanner and hard-refresh
   the tab (Ctrl+Shift+R). New heading is Diagnostic focus.
4. Upload the actual apple photo again; inspect the individual scores and
   review reason. The displayed screenshot crop returned manual review
   required in local testing; the original uploaded image may differ.
5. Select a different diagnostic focus and rescan the same image: the final
   result must be unchanged. Verify low-quality photos abstain.
6. Use the Model Lab to see the retrospective test coverage and metrics.
7. Confirm existing store stock/sales/history still match your records.

## Validation commands

From the project root using its pinned requirements:

    python -m unittest discover -s tests -v
    python scripts/evaluate_inference.py --output vision-evaluation.json
    python scripts/evaluate_forecast_inference.py
    python verify_public.py https://restock-ai-ik85.onrender.com

The reports reproduce the original holdout; they are not independent.
For field evaluation, gather separately consented, manually labeled close
photos of individual supported fruits with varying backgrounds/lighting,
including subtle bruises, mold-like marks, clear defects, fresh-looking fruits
and uncertain conditions. Capture multiple angles, but group photos of the
same item/store/date together when later building training and independent
test sets. Do not include personally identifying backgrounds. Keep photos
and labels private and outside Git. Have ambiguous images reviewed by the
store operator; exclude uncertain labels from binary ground truth rather than
inventing labels. Evaluate both false-fresh errors and review rate.

Example external field manifest (relative paths resolved from this CSV):

    path,fruit,label
    photos/apple_001.jpg,apple,visibly spoiled
    photos/banana_014.jpg,banana,fresh-looking

    python scripts/evaluate_inference.py --field-manifest C:/private/field_labels.csv --output field-results.json

Measure per fruit, use a separate test dataset untouched by threshold selection
or training, and keep a signed-off manual workflow. Do not infer food safety
from image classification, regardless of model scores. If retraining or
changing weights, regenerate the benchmark reports and select thresholds using
a dedicated development/validation set, not the test set. A larger independent
domain-specific dataset is needed for credible commercial performance claims.
