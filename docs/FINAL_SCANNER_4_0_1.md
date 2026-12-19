# ReStock AI 4.0.1 — final scanner update
The rest of ReStock AI 4.0, database schema, original UI, business workflows, Render Blueprint, Neon and Brevo configuration are unchanged. Upgrade by replacing the complete source tree in your existing GitHub repository, then wait for CI and redeployment. Keep provider secrets and database unchanged. No retraining or paid API needed. Back up before updating. For a fresh deployment read START_HERE.md.

## What changed
The original V4 classifier confused a user photograph of an apple held in a hand with a carrot. The final pipeline blends two trained identity heads (75% original V4 logits, 25% newly fitted logits) using validation-selected weights and confidence gates; the produce-specific condition heads remain unchanged. The new identity head was fitted on 5,691 existing condition-labelled training photographs, 912 original unknown training photographs, 537 additional real known identity-only photographs, and 6,228 training-only random crop/brightness variations. The added data comes from the official train split of https://huggingface.co/datasets/Nattakarn/fruit-and-vegetable-image-recognition ; exact SHA and approximate dHash overlap with existing manifests and supplementary test samples was filtered. 141 distinct supplementary known identity-only photographs from its test split were retained for evaluation; no freshness label was inferred.

A separate YOLOX-Tiny pretrained COCO object detector covers apple, banana, orange, and carrot. It runs when the blended produce identity classifier rejects a photo. Two detector views (original and centered 82% crop) must agree on a class and sufficient object area. A score of at least 0.85 is required for an accepted detector-only identity; a consistent 0.65–0.85 score is shown only as a provisional candidate, not a confirmed identification. A detector-only identity cannot issue a fresh-looking decision. If the identity remains unconfirmed but a provisional candidate exists, its produce-specific binary condition scores and evidence map are shown with an explicit review requirement. If neither pathway provides a candidate, no scores are fabricated. Explicit manual type disagreements still trigger review. All 14 V4 produce types remain supported; the new detection path supports only four of them.

Detector source: https://huggingface.co/hr16/yolox-onnx/blob/main/yolox_tiny.onnx (Apache-2.0); original YOLOX project https://github.com/Megvii-BaseDetection/YOLOX . License included in models/YOLOX_LICENSE.txt. Model SHA-256 is in the metadata and checked when loaded. Supplemental raw photos and the user's screenshot are not redistributed. Confirm source image rights before commercial deployment. Existing V4 model and dataset attribution: docs/PRODUCE_V4.md (historical baseline).

## Screenshot regression
Two crops of the supplied screenshots were checked, not the original camera file. Full displayed photo crop: original V4 predicted carrot and rejected. Final detector consistently proposed apple (84.17% object score); because it narrowly missed the validation gate, the UI correctly displayed **Likely apple — visible spoilage suspected**, with provisional freshness-looking evidence 2.98%, visible spoilage evidence 97.02%. Current screenshot crop (bottom clipped by viewport): likely apple (71.49% object score), 7.29% fresh-looking evidence and 92.71% visible-spoilage evidence. The full crop was also uploaded through the real-browser interface and the result was verified. Neither example was used for training or choosing validation thresholds. The candidate is not a confirmed identity; manually inspect and confirm. These percentages are complementary model evidence scores, NOT physical rotten area, shelf life, calibrated probabilities, or food safety. The training data contains binary condition labels rather than annotated damage fractions.

## Regression benchmarks
The same V4 grouped benchmark and independent source benchmark were replayed to compare versions. These are reused regression sets, not newly untouched test sets. Separate additional identity-only benchmark has 141 photos.
| Metric | V4 | Final |
|---|---:|---:|
| Grouped correct accepted identity | 1462/1896 | 1537/1896 |
| Grouped wrong accepted identity | 15 | 16 |
| Grouped end-to-end automatic correct decisions | 1331 | 1385 |
| Grouped automatic wrong decisions | 26 | 22 |
| Grouped automatic review | 539 | 489 |
| Independent-source correct accepted identity | 547/677 | 601/677 |
| Independent-source wrong accepted identity | 3 | 0 |
| Independent-source automatic correct decisions | 529 | 579 |
| Independent-source automatic wrong decisions | 17 | 16 |
| Supplementary known identity accepted correctly | 46/141 | 63/141 |
| Unknown rejected | 542/558 | 529/558 |
| Unknown incorrectly accepted | 16 | 29 |
| Unknown marked fresh-looking | 10 | 11 |

Improved known-produce recognition and coverage comes with a tradeoff: unknown rejection on this reused benchmark decreased. Provisional suggestions have lower precision, and must not be treated as accepted identity (35 correct / 25 incorrect suggestions on grouped test). Raw condition benchmark remains 97.36% with known identity, unchanged; this is not end-to-end accuracy or a field trial. Actual known-selection decision accuracy among issued decisions: 98.999% (1,385 correct of 1,399 issued); 497 reviews. Ten of 969 spoiled images were mistakenly flagged fresh-looking. The application is visual decision support only, never approval of food safety, sale or donation.

## Reproducibility
Original V4 partitions and source labels remain in docs/produce_v4_split_manifest.json. Run original preparation and embedding steps in docs/PRODUCE_V4.md, obtain three train parquet files from the Nattakarn source as rec-train-0.parquet etc., and use the official test parquet. Retain original V4 package as baseline. With Python 3.12 and requirements.txt plus pyarrow:
- scripts/prepare_identity_final.py builds identity-only records and manifest.
- scripts/cache_detector_final.py builds detector cache from fixed V4 partitions.
- scripts/train_identity_final.py fits new identity heads; for reproducing the intermediate single-view gate use cache script with detect instead of consistent_detect. This intermediate is superseded by final calibration.
- scripts/calibrate_final.py uses fixed validation sets, original V4 baseline artifacts and new identity weights, blends logits and calibrates threshold without the screenshot.
- scripts/verify_produce_v4.py replays the actual final scanner and writes docs/produce_final_runtime_evaluation.json.
Use --help for required paths. Training is not needed for deployment; all final model weights are packaged.

## Release identification
Version 4.0.1, policy produce-2. On the live service /api/model-health should show version 4.0.1, policy produce-2, all execution probes true. Python API and browser tests were run, plus production-mode tests against disposable PostgreSQL. Model probe and scanner measured peak Python process RSS about 249 MiB in this environment; actual Render memory / cold starts must be monitored. Live cloud deployment, managed provider email, Docker build and retailer field evaluation are not verified in this release.
