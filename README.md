# ReStock AI 5.2.0 — Spatial recognition and freshness

**Start here:** [V5.2 freshness correction and validation](docs/SPATIAL_5_2.md) · [V5 datasets and class list](docs/WIDE_5.md). [Deployment instructions](START_HERE.md). All prior business modules and Neo-Brutalist design retained; 50 identity types, 17 condition-trained types, CPU-only inference. Earlier scanner benchmarks below are historical. No retraining required.

# ReStock AI — Cloud & Student Edition 2.1

Read [START_HERE.md](START_HERE.md) first. Release 2.1.1 targets GitHub, Render, Neon and Brevo. See docs/cloud-all-test-results.txt for the eleven local checks. Cloud integration tests run separately in GitHub Actions.

New in 2.x: PostgreSQL, business/branch isolation, branch switching, staff invitations, verified public registration and recovery, stock counts and day closure, atomic POS baskets and idempotent integrations, supplier/NGO response links, durable outbox and notifications, branch-trained Ridge challenger, NumPy CNN inference, cloud-worker configuration, backup/migration scripts. The existing application workflows and original UI remain. No GPU or paid model API is needed. The separate PyTorch training scripts are optional.

The following legacy local-development guide is retained for training and offline testing; use the cloud guide for deployment. The CNN now works even without PyTorch, and supplier/NGO links are available in the live system. Do not expose the local SQLite setup publicly.

# ReStock AI — Retail, reimagined.

A full-stack, local-first retail decision-support application. Original cream/pink/green/blue Neo-Brutalist interface inspired by the provided visual direction. **No paid API key, cloud database, Node installation, or GPU is required for the base app.** The database and models are local. This is a runnable pilot-quality engineering project, not an audited commercial service or automatic food safety system.

## Quick start (Windows 10/11 + PowerShell)

1. Extract this ZIP. Open the ReStockAI folder in VS Code. Open a PowerShell terminal.
2. Install Python 3.12 64-bit if not already installed. In the terminal run:
    
    ```powershell
    python --version
    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    $env:OPENBLAS_NUM_THREADS = "2"
    $env:OMP_NUM_THREADS = "2"
    .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
    ```
    
3. Open http://127.0.0.1:8000 in Chrome/Edge. Select **Explore live demo** for a separate fictional store, or **Create a store** for your real business. Each demo creates a fresh private workspace. Real registration starts empty; no demo rows are copied.
4. For OCR, install Tesseract 5 for Windows from a trusted distribution and add the installation directory to PATH. Restart VS Code, run `tesseract --version`. OCR does not need an API key. All other modules work without Tesseract.
5. Optional genuine compact CNN inference: run
    ```powershell
    .\.venv\Scripts\python.exe -m pip install -r requirements-neural.txt
    ```
    The scanner runs the compact CNN through NumPy alongside RF and MLP, regardless of the diagnostic model selected. PyTorch is needed only for retraining. The LSTM model is an evaluated benchmark candidate, not the production forecast engine.
6. To restart later, simply run the same uvicorn command; do not reinstall dependencies or delete runtime/restock.db. Alternatively run `powershell -ExecutionPolicy Bypass -File .\start.ps1` (only if you trust the supplied script). It creates the venv and installs packages automatically.

macOS/Linux: `bash start.sh`. Docker option: `docker compose up --build` then open the same URL. Docker base includes OCR and MLP inference; add PyTorch for optional CNN. The API docs are at http://127.0.0.1:8000/docs.

## Recommended demonstration

1. Explore Overview, Inventory, Demand Forecast, Restock Planner, Expiry & Waste, Model Lab.
2. Add a product with a SKU, correct unit, purchase/selling price, lead time, safety stock and shelf life.
3. Receive two lots with differing future expiry dates. Record a sale; FEFO allocates earliest valid stock and uses approved batch prices. Expiry date is treated as blocked starting that local calendar date.
4. Import actual completed daily sales by `sku,date,quantity`. Existing imported totals replace duplicates from prior imports; same-file duplicates are rejected. Historical import **does not** change stock or create revenue. Include explicit zeros, because missing dates are unknown. Import yesterday and at least six preceding consecutive daily totals. For neural transfer forecast use at least 28 days.
5. Generate forecasts; review projected demand and shelf-life-aware order quantities. Add supplier, create purchase order, receive against a batch; no live supplier message is sent.
6. Upload a supported fruit photograph in Freshness Scanner. Sample photos are in data/vision_samples. Compare MLP and optional CNN (not a food safety determination).
7. Upload a label photograph to OCR, verify extracted text/date, manually receive into stock.
8. Review near-expiry items and approve markdowns after manual inspection. Record actual waste. Plan eligible donation with a vetted partner; confirm actual handover to deduct stock.
9. Ask Copilot questions about stock, revenue, expiry and ordering; responses come from authorized database queries. Export inventory/sales/history/waste as CSV. Add employee; employee cannot modify catalog, approve markdowns, create purchases, view audit, or add staff.

## What is actually included

| Module | Implementation |
|---|---|
| Auth and multi-tenant store isolation | salted scrypt passwords; opaque hashed sessions, HttpOnly/SameSite cookies, same-origin checks, basic in-process auth throttling |
| Inventory / billing | product and batch CRUD (catalog edit, immutable receipt history), FEFO, transactional stock decrements, actual sale revenue/gross profit, waste ledger |
| Forecasts | genuine pre-trained 3-hidden-layer MLP selected over 7-day mean / random forest / gradient boosting by MAE; 7-day moving-average fallback; chronological data checks |
| Deep learning comparisons | trained compact 3-convolution-layer CNN, deep image MLP, trained LSTM forecast benchmark; image random forest benchmark |
| Restocking | projected sales, safety stock, inbound purchase orders, shelf-life cap; recommendations require approval |
| Waste & discounts | projected unsold quantity using FEFO and sales forecast; risk share is percentage of quantity, not probability; conservative rule-based margin floor |
| Vision | 8 supported fruit types, MLP, Random Forest or optional CNN; uncertainty below score threshold; scans persisted |
| OCR | real local Tesseract executable, extracted text/date candidates, manual confirmation |
| Suppliers | purchase order workflow / receiving / cancellation, supplier lead times |
| Donations | manually vetted recipients, plan and confirm handover, no public NGO marketplace |
| Copilot | grounded natural-language intent routing; not a generative LLM |
| Analytics / reports | computed actual data, CSV exports, notifications panel via expiring batches, activity audit |
| Model Lab | real training metrics, dataset provenance and limitations; trained artifacts bundled |

## What is not claimed

No real Indian retailer has validated the application. No live national prices, guarantees of predictive accuracy, food-safety certification, external POS/payment/billing tax compliance, online donation partner marketplace, supplier-facing portal, WhatsApp/email messages, PostgreSQL migration, cloud credentials or autonomous price changes are included. A single-organization store is the operational unit (multiple organizations isolated), not multi-location chain logistics. SQLite is intentional for local pilot and portability; before chain deployment, use PostgreSQL, migrations, external job scheduling, rate limiting and an audited HTTPS configuration. Copilot is intent-based instead of an LLM so it works without fees and never invents figures. The waste forecast and markdown logic are deterministic decisions based on forecasts, not separately trained waste/price elasticity models. Accurate retailer-specific waste/discount labels are needed for valid supervised training. The RF image benchmark outscored both neural models in this small split. Since v2.2.0, all three models execute for each usable photograph, and disagreement or low scores require manual review. The selection only highlights diagnostic scores. The score is not a calibrated safety probability.

## Data and research

- 61,150 real published FreshRetailNet-50K observations across 681 contiguous store-product series; 18,988 training and 5,456 held-out target observations. Test days with annotated stockout hours are excluded. History may include censored sales. Models predict **observed sales**, not true unconstrained demand. LSTM comparison uses same split.
- 384 actual raw fruit photographs from AgML, stratified 288/96 training-test split, exact image hash deduplication. CNN uses inner validation checkpoint. Related captures could cross split; no testing in uncontrolled real stores. See `data/ATTRIBUTION.md`.
- `models/metrics.json` contains measured results, not fabricated metrics. Forecast model artifacts selected based on held-out MAE; report selection bias accordingly. The 7-day recursive forecast is not separately validated by these one-step metrics.
- `data/retail_benchmark.csv.gz` is a real attributed historical slice; `data/vision_samples/` contains downsampled labeled images. Never import benchmark anonymized sales into a real store mapped to fictional product names.
- Reproduce: download original train.parquet from attribution; install training deps; run scripts/train_forecast.py [path]; train_vision.py; optional train_cnn.py and train_lstm.py. The training pipeline uses the official published source slice, not synthetic data.
- `docs/IMPLEMENTATION.md` contains architecture, pilot checklist and research evaluation.

## Verification

Run from project root:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
The test suite uses a temporary isolated database. It verifies auth isolation, staff permissions, FEFO, overdraw rejection, order lifecycle, markdown floor, donation stock deduction, history ingestion, model inference, CSV, origin check and OCR when installed. Optional browser smoke: install Playwright and its Chromium browser, run `python tests/browser_smoke.py`. Screenshots captured during development are in docs. No production database is included.

## Backup and production pilot

Use `python scripts/backup.py backup-YYYYMMDD.db` for a consistent snapshot. Store it securely. Restore only while server is stopped by replacing configured database file after making a separate backup. Do not transmit real passwords/business information in screenshots.

By default the server listens on loopback only. A trusted LAN test can set host to 0.0.0.0; restrict firewall access and do not expose port 8000 to the Internet. For HTTPS behind a trusted proxy, set RESTOCK_ORIGIN to public origin and RESTOCK_SECURE_COOKIE=1, RESTOCK_DISABLE_DEMO=1, RESTOCK_DB to a persistent private path. Set proxy forwarded headers from trusted IP only. Require TLS, reverse-proxy limits, monitoring/backups, local regulations review and security audit before public commercial use. See docs.

## Folder map

```
app/                 FastAPI + SQLite + inference
static/              responsive UI (native ES modules, CSS, HTML)
models/              trained artifacts + measured metrics
data/                sourced benchmark slice, photos, attribution
scripts/             reproducible training and backup
tests/               workflow tests and browser smoke
docs/                screenshots, pilot and architecture guide
```

No third-party UI is copied. The design is original and references the requested palette and broad design direction.
