# ReStock AI 3.0.1 — produce vision transfer learning

## Upgrade the existing cloud deployment
Use the V3.0.1 full archive for a fresh deployment. If already running v3.0.0, use the V3.0.1 verification patch. The previous V3 patch is based on v2.2.0 (not v2.1). Extract the archive, then copy the
files inside the patch's ReStockAI directory into the root of your existing
Git checkout, overwriting matching source files. Do not overwrite .git, .env,
render.yaml, existing runtime data, credentials or the Neon database. The patch
does not contain these. Changes are compatible with the existing scan schema.
The full archive is an alternative for a separate fresh deployment, not necessary
for an existing store.

In PowerShell, in your existing Git repository (the directory containing app,
static, models, requirements.txt and .git):

    git status
    git add app static models scripts tests deploy docs requirements.txt requirements-transfer-training.txt verify_public.py README.md START_HERE.md
    git diff --cached --stat
    git commit -m "Upgrade produce vision to fruit-specific MobileNetV3"
    git push origin main

Use the branch actually connected to Render if not main. Check staged files
for secrets and unrelated changes; do not add .env or a nested project/repo.
GitHub Actions runs release checks and an isolated PostgreSQL acceptance test.
Wait for the checks, then Render's automatic deploy, or choose Manual Deploy >
Deploy latest commit in the existing service. Keep its Neon and Brevo credentials,
free plan, and existing public URL. Leave INSTALL_CNN=0, OPENBLAS_NUM_THREADS=1
and OMP_NUM_THREADS=1. No API keys, extra services, GPU or training are needed.

Open https://YOUR-SERVICE.onrender.com/api/model-health. The response should
contain version 3.0.1, policy transfer-1, status ok, and five true execution
probes (rf, mlp, cnn, transfer and forecast). Run python verify_public.py and
supply your actual HTTPS URL. The first request may wake the service.
Refresh the app, open Freshness Scanner and select the actual fruit. The default
MobileNetV3 transfer model always controls the decision. Try the original apple
photo and photos of unrelated fresh and visibly damaged fruits; do not test with
only one example. Also verify existing business accounts, history and inventory.

For a fresh deployment only: follow docs/FREE_CLOUD_DEPLOYMENT.md. Choose a
unique Render service name and a separate Neon database if you intentionally
want a separate store. Do not point disposable tests at a real database.

## Model architecture
A frozen MobileNetV3-Small ImageNet convolutional feature extractor generates
576-channel feature maps. Global average pooling and a training-only fitted
StandardScaler feed a shared logistic classifier, eight fruit-specific logistic
classifiers and a multiclass fruit identity classifier. Validation selected the
fruit-specific head (not the test set). Transfer learning here refers to training
the classifier heads against pretrained deep features, not fine-tuning the full
backbone. Both complete, aspect-preserving 224x224 and central close views
use the same normalization as training. Brightness/color variations and flips
are performed only on training photographs. ONNX Runtime CPU executes the
frozen backbone, with NumPy for classifier heads. The old CNN, MLP and RF are
available as historical diagnostics, never as a substitute or vote.

The whole-photo class activation map displays relative positive learned spatial
evidence from the linear head. It is not segmentation, object detection or a
validated defect mask. Its color intensity cannot estimate severity or safety.

## Data, provenance and licensing
- Project-AgML: https://huggingface.co/datasets/Project-AgML/fresh_rotten_fruit_classification
  Raw subset, 3,200 original photos (1,600 per binary class), eight fruits.
  CC BY 4.0, attribution to AgML and original Sultana et al., Data in Brief 44,
  108552 (2022), DOI https://doi.org/10.1016/j.dib.2022.108552. Images resized
  for training; augmented dataset NOT used.
- Zijian Chen: https://github.com/zijianchen98/Fruit-freshness-detection-dataset
  Manually annotated apple, orange, banana photos. Only one annotated object
  per image and recognized condition/fruit labels were accepted (1,506 photos).
  Repository declares Apache-2.0; original image provenance and rights are
  not independently established. Do not assume the repository license settles
  rights to every source image. Confirm rights before commercial distribution
  or retrain using verified/licensed or partner-collected photographs.
- Torchvision MobileNet_V3_Small_Weights.IMAGENET1K_V1:
  https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html
  Pretrained weight provenance; https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth.
  Review applicable upstream terms before commercial distribution.

Raw external photographs and the private test screenshot are not included in
this archive. The previously bundled AgML research samples remain for historical
regression tests. The split manifest records source IDs, SHA-256, labels and
partition/group for each accepted image. Same-label near duplicates are pruned
using dHash and mean-color similarity; exact duplicate and conflicting-label
sets are handled before splitting; source-ID adjacency and cross-label similar
images are grouped. These heuristics reduce leakage, but cannot establish true
photographer, acquisition-session or individual-fruit independence.

## Results (actual training, December 19, 2026)
3,987 unique-ish binary photos after duplicate control, plus 148 non-binary
"normal" examples held aside for ambiguity analysis. Binary train 2,391,
validation 797, test 799. 7,173 training views (not extra independent photos).
Raw binary argmax test:

| Model | Accuracy | Macro F1 | Spoilage recall |
|---|---:|---:|---:|
| Random Forest baseline, same split | 90.86% | 90.86% | 90.27% |
| Selected fruit-specific MobileNetV3 | 98.25% | 98.25% | 97.51% |

Raw test confusion matrix, rows true fresh/spoiled, columns predicted fresh/spoiled:
[[394, 4], [10, 391]].

Validation-only threshold selection: maximum spoilage score across two views
<= 0.35 => no visible spoilage detected; >= 0.55 => suspected visible spoilage;
otherwise manual review. Strong fruit identity mismatch (>= 0.75) also defers
and poor-quality images are rejected. These thresholds were selected on
validation only. Release gate checked source-level false-fresh; positive
fresh-looking outputs remain enabled.

Actual deployed policy matrix on the 799 labeled images (after all quality
checks; columns fresh/spoiled/review): [[393,5,0],[6,392,3]]. Correct 785,
wrong 11, review 3. Decision coverage 99.62%; accuracy on decisions 98.62%.
Six of 401 labeled spoiled images were marked fresh-looking (1.50%); five of
398 fresh images marked spoiled. In particular grapes had 4 false-fresh among
40 labeled spoiled test grapes. The app is not a substitute for direct checks.
AgML test 635 images, raw accuracy 98.58%; second-source test 164 images,
raw accuracy 96.95%. Eight-class identity accuracy 99.25% on the internal test.
"Normal" subset (not binary ground truth): 46 fresh-looking, 72 spoilage
suspected, 30 manual reviews. Borderline deterioration remains difficult.

The actual exported ONNX implementation reproduced both confusion matrices
on all 799 test photos, including the production quality gate. See
transfer_runtime_verification.json, vision_transfer_meta.json and manifest
for reproducible evidence. The original user's screenshot crop returned
"visible spoilage suspected", 99.77% whole and 99.92% close-view spoilage model
scores, with a low-strength fruit-identity disagreement (pomegranate 60.95%).
This is a single post-training spot check, not independent field validation,
and scores are not calibrated probabilities of safety.

## Optional reproduction (not part of deployment)
Linux Python 3.12, free CPU or a compatible training environment:
1. Create a training virtual environment; install requirements.txt, then
   requirements-transfer-training.txt; install CPU torch and torchvision:
   pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
2. Download the four raw/train Parquet shards from the AgML dataset's Files
   tab (roughly 2.8 GB; omit augmented). Put them in raw-parquet. Save the
   Chen dataset ZIP from its GitHub Code > Download ZIP as external.zip.
   Exact input content matters; source hashes in the manifest identify inputs.
3. python scripts/extract_raw_agml.py --parquet-dir raw-parquet --output raw-images
4. python scripts/train_transfer.py --raw-dir raw-images --external-zip external.zip --external-dir external-images --work training-work --threads 6
5. python scripts/verify_transfer_holdout.py --raw-dir raw-images --external-dir external-images --manifest training-work/transfer_split_manifest.json
6. Review any changed metrics, group membership and deployment gate before
   replacing the production artifacts; update models/metrics.json's transfer
   object from the new models/vision_transfer_meta.json, then rerun tests.

The current release uses the full Parquet extraction, not the optional viewer
fetch script. No data source is downloaded during inference.

## Acceptance status
See [RELEASE_QA_V3_0_1.md](RELEASE_QA_V3_0_1.md) for the expanded test results.
The trained vision artifacts and 799-image benchmark are unchanged from 3.0.0.
The current release was verified with SQLite, a disposable PostgreSQL 16.2
database, native PostgreSQL dump and restore, and actual Chromium desktop and
mobile browsers. Docker build, target Render/Neon deployment, live Brevo inbox
delivery and independently observed retailer pilot remain deployment-specific.
Local peak RAM and latency are illustrative, not a sustained cloud load test.
Free service quotas, cold starts and concurrency limits remain.

## Retail pilot acceptance
A prospective, consented collection of photos from a local retailer across
light, device, fruit variety and condition; label by direct human inspection
without looking at the model prediction. Keep all photos of the same fruit
and same session together. Evaluate false-fresh, false-spoiled, coverage,
per-fruit and per-store metrics, and log override decisions. Ensure the
shop never approves sale or donation from model scores alone. Do not
advertise this as food safety certification, a measured shelf-life predictor,
unlimited cloud hosting, or a field-validated commercial model.
