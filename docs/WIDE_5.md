# ReStock AI 5.0.0 — broad recognition release
## Scope
This release preserves existing store operations and frontend design. No model training or paid inference API is needed when deployed. The identity classifier now has 50 known produce classes plus unknown. Exactly 17 classes have binary visual-condition training. The other 33 are identity-only; the API never fabricates a freshness score for a correctly recognized identity-only item. A type selection cannot override recognition rejection. The model is neither a universal identifier nor a food-safety system.

### Condition-trained types
apple, banana, bell pepper, carrot, cucumber, grape, guava, jujube, mango, orange, pomegranate, potato, strawberry, tomato, lemon, lulo, tamarillo

### Identification only
beetroot, bitter gourd, bottle gourd, brinjal, broccoli, cabbage, cauliflower, cherry, chilli pepper, corn, dragon fruit, garlic, ginger, green bean, kiwi, lettuce, lime, okra, onion, papaya, peach, pear, peas, persimmon, pineapple, plum, pumpkin, radish, soybean, spinach, sweet potato, turnip, watermelon

## Actual training and data provenance
The same frozen ImageNet MobileNetV3-Small ONNX backbone produces 576-dimensional, dual-view embeddings. Actual class-balanced multinomial logistic regression was trained for all 50 types and unknown; new per-type binary logistic heads were independently fitted for lemon, lulo and tamarillo. Original 14 condition classifiers are retained unchanged; this is transfer learning, not new end-to-end CNN training. Feature scalers, heads and centroids ship in vision_wide_heads.npz; checksums and label order are verified at startup. The existing YOLOX detector may suggest an apple, banana, carrot or orange when identity rejection occurs, but is provisional and cannot override rejection. The condition evidence map is a relative activation map, not an annotated defect boundary.

12,171 additional retained real labelled records (identity and/or condition) were prepared. Fit 13,467, validation 4,538, test 4,981, external 677 across new and prior sources after eligibility filtering. All are real source photos, no synthetic generated photographs. Original V4 condition data and independent Chen source are documented in PRODUCE_V4.md. New sources:
- [Nattakarn fruit-and-vegetable-image-recognition](https://huggingface.co/datasets/Nattakarn/fruit-and-vegetable-image-recognition), recognition-only; canonical aliases merged.
- [Vegetable Image Dataset](https://www.kaggle.com/datasets/misrakahmed/vegetable-image-dataset), recognition-only; official folds.
- [Fruits360](https://www.kaggle.com/datasets/moltean/fruits), identity-only; studio captures, approximate sequence grouping within original training, official test; lychee/raspberry/carambola used as distinct unknown examples.
- [Freshness44](https://www.kaggle.com/datasets/siavash93/freshness44), Kaggle archive dataset 8045882 version archive 12729478; retained lime records for identity only.
- Freshness50 source Kaggle archive dataset ID 11269897, archive version ID 18189917, used lemon/lulo/tamarillo files (original train/test archive folders pooled, approximate sequence blocks resplit). Source IDs are recorded rather than inventing an unverified public slug.
- [Fresh and Rotten Classification](https://www.kaggle.com/datasets/swoyam2609/fresh-and-stale-classification), okra data retained for identity but not deployed condition head.

Exact raw content SHA and approximate dHash <=3 were screened against old and newly retained data; group/official splits used where possible. Recognition validation uses deterministic per-item sampling; source grouping is approximate and does not guarantee separation of physical specimens. Papaya, peach, persimmon and watermelon freshness sources were dominated by sequential captures; bitter gourd had few original fresh captures, pear appeared questionable, lime lacked sufficient fresh groups, okra had only nine rotten training photos. These are deliberately not deployed condition models. Avocado was excluded because insufficient validation remained after deduplication. AgriFreshNET download was blocked and its images were not used. Source photos are not redistributed apart from the previously bundled V3 examples. Check source licences/underlying rights before commercial rollout.

## Measured results
The frozen policy selected identity confidence >=0.45, centroid similarity >=0.35, and both views must agree. On mixed official/approximate grouped test photos:
- 4,581 known: 4,251 correct accepted, 94 wrong accepted, 236 reviews. 92.80% of all known correct, 97.84% among accepted.
- 400 unknown objects: 372 rejected, 28 accepted (93% rejection).
- 677 independent-source Chen known images: 644 correct, 10 wrong, 23 review. Same source-held-out photographs as V4; not used to fit this new model.
- New condition raw test accuracy (known true type, without policy): lemon 206/223 (92.38%), lulo 221/223 (99.10%), tamarillo 251/254 (98.82%). These are binary scores, not percent material spoiled. New classes are restricted to visible-spoilage suspicion or manual review: group labels do not establish independent physical specimens. See metadata for actual threshold and joint end-to-end confusion matrices.
- Actual runtime stratified sample: 450 photos, 257 condition-labelled; first replay 178 correct, 12 wrong, 67 reviews, one spoiled classified fresh. Post-review release safeguard: suppress potato fresh-looking and require the original narrow recognition model to agree before any fresh-looking result. **Same sample regression recheck**, not a new independent test: 166 correct, 8 wrong, 83 reviews, zero spoiled marked fresh in this sample. Identity remained 369 correct of 420 known, 16 wrong, 35 reviews; 27 of 30 unknown rejected. Provisional detector results never issue final decisions. Some unknown items still pass the classifier. No promise of zero errors. Do not treat test recheck as an unbiased estimate of improved safety.
- Original user-provided apple photograph crop: likely apple (provisional), visible spoilage suspected, 97.02% model evidence; cropped variant 92.71%. Neither percentage is physical rot or safety probability. Private screenshot not bundled.

## Reproduction
See historical V4 source/feature preparation instructions in PRODUCE_V4.md. Retrieve the above source archive revisions, extract the source folders named in scripts/prepare_wide.py and download the original recognition train shards and test parquet. From the application root (Python 3.12, requirements.txt + pyarrow):
  python scripts/prepare_wide.py --root /absolute/new-data-root --recognition /absolute/recognition-data --recognition-test /absolute/recognition-test.parquet
  python scripts/train_wide.py --root /absolute/new-data-root --old /absolute/v4-training-root
  python scripts/verify_wide_runtime.py --root /absolute/new-data-root --old /absolute/v4-training-root
The sampling scripts require original extracted images; source dataset revisions may change. The manifest includes selected keys, source hashes and splits; exact replay needs the same extracted records/preparation. New raw photos, cached features and data archives are not included in deployment ZIP; all weights needed for inference are included.

## Real deployment
Follow START_HERE.md for a new private GitHub repository and separate Render/Neon/Brevo deployment. Existing modules, schema, environment variables and cloud configuration remain intact. Free hosting remains limited by providers. Before relying on the scanner, use consenting retailer field photographs with specimen-level labels, new stores/cameras, low-light and clutter scenarios and independent test sets. Current results are development benchmarks. Manual inspection remains necessary. Cloud deployment, real provider email delivery and commercial/field validation are not claimed.
