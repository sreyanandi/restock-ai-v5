# Data attribution and provenance

## Forecast benchmark

Dingdong Inc., **FreshRetailNet-50K**, CC BY 4.0. Dataset: https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K ; technical report: https://arxiv.org/abs/2505.16319 . Original train file: https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K/resolve/main/data/train.parquet

The bundled retail_benchmark.csv.gz is an adapted slice: sampled 65 evenly spaced Parquet row groups, selected contiguous complete store-product series, retained 5 columns, converted dates to readable CSV. Original train parquet SHA256: 6706832db892bbae4969c19d87e07975d2543d2ba7d7d4756360654785de5a3d. No price/quantity unit conversion into Indian rupees. Anonymized dataset identifiers remain encoded; do not assign product names. Model metrics and training code included. Source terms: https://creativecommons.org/licenses/by/4.0/.

## Produce image benchmark

Project-AgML, **Fresh Rotten Fruit Classification**, dataset card: https://huggingface.co/datasets/Project-AgML/fresh_rotten_fruit_classification ; license declared CC BY 4.0. Raw split, 12 rows sampled every 100 rows (384 images). Image photos adapted by downsampling to a maximum 160 pixels and JPEG encoding. Raw dataset includes fresh and rotten examples of 8 fruits. Original dataset references are available on source dataset card; original photos remain attributed to their dataset creators. File identities and modified image SHA256 hashes are in vision_manifest.json. Data script scripts/fetch_vision.py reproduces the row acquisition from the public dataset viewer; signed image URLs are fetched at run time. Source terms: https://creativecommons.org/licenses/by/4.0/.

These datasets are historical and published benchmarks. Neither is live stock or current retailer pricing in India. Each retailer must import/store their real local measurements. Demo data is generated, fictional, and identified by a persistent workspace banner.
