# ReStock AI 5.2.0 — trained spatial recognition and condition upgrade

Only the freshness scanner, its health checks, model metadata and evaluation documentation change. The original Neo-Brutalist styling, routes, database schema, authentication, retail data, forecasts, POS and remaining operations are retained. No paid API, GPU runtime or retraining is necessary for deployment. Render Free's existing compute and availability limits still apply.

## Actual training and inference

The earlier condition heads use global average pooled MobileNetV3 features. These can suppress small localized defects. The new challengers retain global mean, spatial maximum and spatial standard deviation per channel (1,728 features). The frozen ONNX backbone is unchanged. We actually fitted a 192/96-unit recognition MLP, 17 per-type logistic condition heads, and a shared 192/96-unit species-conditioned MLP. The deployed identity blend combines the prior two-model classifier (75%) with the new neural classifier (25%). The per-type condition blend and its thresholds are selected by validation; spoilage evidence across both views, recognized type, unknown rejection and existing narrow-model agreement for fresh-looking predictions are retained. Relative gradient × feature activation explains the selected condition blend; it is not pixel-level spoilage segmentation.

Training fit: 13,467 distinct identity/unknown labelled source photos; 7,940 condition-labelled source photos. Each original fit image contributes two views and one deterministic augmented counterpart (flip plus moderate brightness/contrast/saturation), resulting in 53,868 and 31,760 training feature views respectively. Augmentations are not independent photos. The original grouped splits and source manifests are retained. See WIDE_5.md and PRODUCE_V4.md for actual data provenance, source links, approximate acquisition grouping, licensing and class restrictions. The scripts extract_enhanced.py, augment_enhanced.py, train_enhanced.py and calibrate_spatial.py reproduce the process given the original acquired datasets and manifests. No original private test photo was used for fitting. Three new artifacts add about 2.8 MB; no new runtime dependencies.

## End-to-end scanner evaluation (actual original image files)

The previous release and current release were run with inspect(auto) on **every** reserved condition-labelled grouped test and separate-source photo and 400 unknown test photos. The scripts/verify_condition_runtime.py runner and both JSON reports are included. A correct automatic decision requires correct identity AND correct condition. Provisional labels and manual reviews are not counted as correct automatic decisions.

| Dataset and outcome | V5.1 | V5.2 |
|---|---:|---:|
| Grouped condition test (2,596) correct | 1,821 | 1,924 |
| Wrong | 50 | 46 |
| Review | 725 | 626 |
| Accuracy among issued decisions | 97.33% | 97.66% |
| Visibly spoiled correctly recognized | 1,096 | 1,199 |
| Spoiled marked fresh-looking | 7 | 5 |
| Fresh marked spoiled | 20 | 21 |
| Separate Chen source (677) correct | 601 | 603 |
| Wrong | 21 | 9 |
| Review | 55 | 65 |
| Accuracy among issued decisions | 96.62% | 98.53% |
| Spoiled marked fresh-looking | 1 | 1 |
| Fresh marked spoiled | 15 | 4 |
| Unknown objects rejected (400) | 385 | 391 |

Separate recognition evaluation (4,581 known grouped test photos + 400 unknown): correct known identities 4,230 → 4,253; incorrect 61 → 48; reviews 290 → 280. Accepted known identity accuracy 98.58% → 98.88%. Known type condition evaluation (identity deliberately supplied): raw binary accuracy 2,524/2,596 (97.23%) → 2,531/2,596 (97.50%); correct decisions 1,925 → 2,038, wrong 27 → 27, reviews 644 → 531. For the 677 separate-source photos with known type, raw accuracy 657/677 → 661/677; wrong issued decisions 19 → 7; reviews 36 → 52. These known-type numbers are not automatic scanner accuracy.

Grouping is approximate; datasets and test partitions have been reused across earlier releases. The thresholds were selected on validation, but the policy design was iterated after seeing earlier benchmark results, so these are comparative benchmark results, not a newly untouched independent evaluation or a guarantee of field performance. The separate Chen source was not used for fitting or threshold selection. More fresh items were incorrectly labelled spoiled on the grouped test (21 vs 20 end-to-end); more separate-source photos require review. The improvements are not uniform across every type.

The earlier reported apple screenshot crop and a second crop, plus 17 correlated resizes, compressions, crops and lighting changes, all produced an apple candidate rather than another fruit and none were marked fresh-looking. The original two crops were provisional apple with strong visible-spoilage evidence; the exact original uploaded photograph was unavailable. The private photos are not included; the results and replay script are included.

## Supported scope and safety

50 named identity types; 17 trained visual-condition types (apple, banana, bell pepper, carrot, cucumber, grape, guava, jujube, mango, orange, pomegranate, potato, strawberry, tomato, lemon, lulo, tamarillo). The other 33 are identity-only. Potato, lemon, lulo and tamarillo cannot be automatically certified fresh-looking under the conservative policy; visible spoilage may be flagged, otherwise review is required. Unknown and difficult photos may require review. Scores reflect model evidence, not percentage of rotten mass, time until expiry, contamination, or food safety. No visual model can guarantee freshness on every fruit/vegetable image. Use trained store personnel for sale/donation decisions and obtain new store-specific validation photographs before operational reliance.

## Deployment

See START_HERE.md and PATCH_README_5_2.md. This release requires the bundled new NPZ files and JSON policy as well as the unchanged ONNX backbone and detector. Keep your existing Render secrets and database, ensure successful build, check /api/model-health for version 5.2.0 and policy produce-5, then hard refresh the browser. No production database or live Render account was accessed during release verification.
