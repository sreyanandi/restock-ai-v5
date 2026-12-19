# ReStock AI 4.0 — broad visual produce assessment
Release 4.0.0, scanner policy produce-1. Existing database schema, authentication, UI layout, retail workflows, forecasting, OCR, integrations and cloud configuration are retained. Replace the source tree in an existing repository as one release; no database reset or model training on Render. Back up before deploying. For a separate deployment, follow START_HERE.md and FREE_CLOUD_DEPLOYMENT.md.

## Supported types
Apple, banana, bell pepper, carrot, cucumber, grape, guava, jujube, mango, orange, pomegranate, potato, strawberry and tomato. This is not universal produce classification. Unsupported produce can be explicitly selected for manual review. Automatic mode attempts identification; manual type selection is checked independently. Carrot and potato thresholds currently permit fresh-looking or manual review, not an automatic visibly-spoiled result (validation did not support a suitable high-confidence spoilage cutoff). The selection mode and diagnostic focus cannot bypass rejection. Legacy models remain research comparisons for their original eight types only.

## Data lineage
Actual labelled public photographs, original archive downloads and fixed-seed class sampling; no generated image training data.
- AgML fresh/rotten fruit classification: https://huggingface.co/datasets/Project-AgML/fresh_rotten_fruit_classification (declared CC BY 4.0; original 3,200 rows). Existing V3 acquisition and backbone.
- Roboflow Freshness Fruits and Vegetables v7: https://universe.roboflow.com/college-74jj5/freshness-fruits-and-vegetables/dataset/7 ; downloaded Kaggle mirror https://www.kaggle.com/datasets/tinsaeshemalise/freshness-fruit-and-vegetables . Dataset README declares CC BY 4.0; only single-object files with matching class and filename used.
- FruitQuality1: https://www.kaggle.com/datasets/zlatan599/fruitquality1 (aggregate declared MIT; verify underlying image rights; 29,291 source files; 6,400 sampled). This aggregate may have shared origins with other public collections.
- Source-held-out Chen: https://github.com/zijianchen98/Fruit-freshness-detection-dataset ; curated single-object binary-labelled subset. No Chen image used for head fitting or threshold tuning.
- Imagenette: https://github.com/fastai/imagenette ; non-produce ImageNet photos including held-out object categories.
- Unsupported produce identity-only photos: https://huggingface.co/datasets/Nattakarn/fruit-and-vegetable-image-recognition ; 23 species allocated by complete species to train/validation/test. Freshness was not inferred from identity labels.
Source archives and new source images are not redistributed. Public availability or an aggregate license does not establish all downstream commercial rights. Confirm source licenses and original rights before commercial use. Existing original V3 sample assets retained; see V3 attribution documentation.

## Training and reproducibility
Frozen ImageNet MobileNetV3-Small convolutional backbone (existing 3.7 MB ONNX graph); global-average pooled 576-dimensional features from full letterboxed and close-crop views. Actual new CPU training: StandardScaler plus class-balanced logistic heads (15-way identity including unknown, pooled binary and 14 type-specific binary heads). Training only on training partitions, validation selects identity score, centroid cosine similarity and condition cutoffs. No end-to-end fine-tuning or new CNN backbone training. Identity passes only with agreement across views, 0.85 average model score and 0.70 mean centroid similarity. Fresh-looking requires both views below the type-specific validation cutoff; visible spoilage requires at least one view above the spoilage cutoff; otherwise manual review. Thresholds are uncalibrated model outputs, not safety probabilities. CAM overlays relative spatial contributions of the actual linear condition head on the whole view, not defect segmentation or safety proof.

9,484 known unique development photographs after exact SHA and approximate 64-bit dHash (Hamming <=3) cross-source screening, conflict removal and grouped partitions by source adjacency. Deduplication is approximate; similar objects or original captures can remain across public sources, especially repackaged collections. 5,691 fit, 1,897 validation, 1,896 grouped test. 677 source-held-out Chen images after screening. Unknown negatives 912 train, 372 validation, 558 test. Split manifest records source, source key, label, group, partition and hashes. Source-specific filename and label mapping in scripts. For exact recreation, obtain the same source revisions and source files; source revisions can change. Training scripts do not run in deployment.

Reproduction: create a sibling training directory containing kaggle-small.zip, fruitquality.zip, imagenette.tgz, unknown-produce.parquet and the original V3 sibling vision-v3/raw-images and vision-v3/external-images with manifest paths used by prepare_produce_v4.py. V3 acquisition scripts and source documentation are included. Use Python 3.12, requirements.txt plus pyarrow for the parquet stage. Execute from project root:
```bash
python scripts/prepare_produce_v4.py --root /absolute/training-root --stage base
python scripts/prepare_produce_v4.py --root /absolute/training-root --stage large
python scripts/prepare_ood_produce.py --root /absolute/training-root
# Repeat for base, large, ood-produce:
python scripts/embed_produce_v4.py --records /absolute/training-root/base-records.json --output /absolute/training-root/base-features.npz
python scripts/train_produce_v4.py --root /absolute/training-root
python scripts/verify_produce_v4.py --root /absolute/training-root
```
Production uses the bundled trained artifacts, not the raw datasets or training stack. Training metadata and exact model hashes are in models/vision_produce_meta.json. Runtime replay is in docs/produce_v4_runtime_evaluation.json. The training script has a conservative post-test release gate for any type with over 10% false-fresh; no type triggered that gate. Type-specific condition thresholds are from validation only.

## Measured performance, not a field guarantee
| Measurement | Grouped test | Source-held-out Chen |
|---|---:|---:|
| Images | 1,896 | 677 |
| Raw condition accuracy, known type and no rejection | 97.36% | 97.05% |
| Manual selected-type policy correct | 1,331 | 529 |
| Incorrect | 14 | 14 |
| Manual review | 551 | 134 |
| Accuracy among issued decisions | 98.96% | 97.42% |
| Fraction issued | 70.94% | 80.21% |
| Spoiled wrongly called fresh-looking | 10/969 | 1/342 |
| Automatic identity + condition correct / wrong / review | 1331 / 26 / 539 | 529 / 17 / 131 |

Actual runtime replay reproduced reported decisions on all 3,131 held-out images including unknowns. Unknown identity rejection: 542/558 (97.13%); 16 unsupported produce photos were accepted by identity gate; 10 unknown images were incorrectly assigned a fresh-looking result. Non-produce object subset rejected 383/383, unsupported produce subset rejected 159/175. Do not extrapolate to all novel foods or objects. Grouped test median scanner time 10.26 ms, p95 14.98 ms including CAM on this test CPU, not network time or a Render guarantee. Benchmark images were resized to max 384 pixels for this experiment; original uncropped phone photos and shop lighting require separate validation.

Visual quality only; never auto-approve sale, donation, disposal or food safety based solely on a photo. Store staff should inspect all produce and verify any recommendation; hidden spoilage and contamination cannot be detected. Pilot on real, consented retailer images and measure per-type false-fresh, false-spoiled and abstention before reliance. No field data or live production deployment tested in this release.

## Deployment and verification
Use the existing Render, Neon, Brevo configuration, no external model API or GPU. Free tiers have provider quotas, sleep and uncertain availability; do not assume SLA or commercial uptime. Run `python verify_public.py` against actual public HTTPS URL after deployment. Verify /api/model-health reports 4.0.0, produce-1 and successful probes. Cloud integration and browser tests do not send actual mail or create cloud resources.
