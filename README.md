# **ReStock AI**

**Intelligent retail inventory management and food waste reduction**

ReStock AI is a full-stack retail management platform designed for grocery stores, produce retailers and small supermarkets. It combines everyday inventory operations with demand forecasting, computer vision and decision-support tools to help retailers plan purchases, identify waste risks and manage perishable stock.

The application supports multiple businesses and branches, with a responsive web interface and cloud deployment configuration. AI inference runs on the application's CPU, without an external paid AI API.

**Release:** 5.2.0 | **Deployment:** Docker, Render, Neon PostgreSQL

**Live application:** [ReStock AI](https://restock-ai-v5.onrender.com/)

[![ReStock AI dashboard](<img width="1887" height="904" alt="Screenshot 2026-12-19 205348" src="https://github.com/user-attachments/assets/b16ee117-b9b9-4575-855a-5ce925e2f57f" />
)](<img width="1887" height="904" alt="Screenshot 2026-12-19 205348" src="https://github.com/user-attachments/assets/0a6e12a8-a4d9-43a9-a43a-d1fc30ba22e5" />
)

## **Contents**

- [Features](#features)
- [Technology stack](#technology-stack)
- [System architecture](#system-architecture)
- [AI and machine learning](#ai-and-machine-learning)
- [Model evaluation](#model-evaluation)
- [Run locally](#run-locally)
- [Cloud deployment](#cloud-deployment)
- [Repository structure](#repository-structure)
- [Testing](#testing)
- [Intended use and limitations](#intended-use-and-limitations)
- [Data attribution](#data-attribution)

---

## **Features**

| Module | What it does |
| --- | --- |
| Inventory management | Maintains products, SKUs, stock quantities, batches, shelf life, expiry dates and physical stock adjustments. |
| Sales and billing | Records sales and transactional stock deductions using first-expiry-first-out (FEFO) allocation. |
| Demand forecasting | Uses historical sales to estimate upcoming demand and compares trained models with simple baselines. |
| Restock planner | Recommends order quantities using forecast demand, lead times, safety stock, pending orders and shelf-life constraints. |
| Freshness scanner | Identifies supported fruits and vegetables, evaluates visible condition for trained types and flags uncertain images for review. |
| Label scanner | Uses Tesseract OCR to extract text and candidate expiry dates from product labels for manual confirmation. |
| Expiry and waste management | Highlights near-expiry batches, estimates unsold stock risk and records actual waste. |
| Smart discounts | Suggests controlled markdowns to reduce potential waste while protecting margins. |
| Supplier management | Handles suppliers, purchase orders, order responses and batch receipt. |
| Food donations | Coordinates surplus-stock donation planning and confirmed handover to vetted recipients. |
| ReStock Copilot | Answers supported questions about stock, revenue, expiry and ordering from authorized business records. |
| Reports and administration | Provides dashboards, CSV exports, notifications, branch management, staff roles and activity records. |

## **Technology stack**

| Layer | Technology |
| --- | --- |
| Frontend | HTML, CSS, JavaScript; responsive Neo-Brutalist interface |
| Backend | Python 3.12, FastAPI, Uvicorn, REST APIs |
| Database | PostgreSQL for cloud deployment; SQLite for local development |
| Machine learning | Scikit-learn, NumPy, Pandas, Ridge regression, MLP, forecasting baselines |
| Deep learning and vision | MobileNetV3-Small transfer learning, YOLOX, neural classifiers, ONNX Runtime |
| OCR | Tesseract, Pillow |
| Infrastructure | Docker, Render, Neon, Brevo, GitHub Actions |

## **System architecture**

```mermaid
flowchart TD
    UI["Responsive web interface"] --> API["FastAPI backend"]
    API --> AUTH["Authentication and business operations"]
    AUTH --> DB[("PostgreSQL / SQLite")]
    API --> FORECAST["Forecasting and restock logic"]
    FORECAST --> DB
    API --> VISION["Produce identification and visual condition"]
    VISION --> MODELS["ONNX and trained model artifacts"]
    API --> OCR["Tesseract OCR"]
    API --> MAIL["Transactional email and notifications"]
```

The backend handles authentication, business and branch isolation, transactions and inference. Trained artifacts are bundled with the project; training frameworks and paid inference services are not required to start the application.

## **AI and machine learning**

### **Demand forecasting and restocking**

The forecasting component uses lagged sales, rolling statistics and calendar features derived from historical sales. A trained multilayer perceptron is compared against moving-average, Random Forest, Gradient Boosting and LSTM benchmarks. A branch-specific Ridge model can be fitted when sufficient consecutive sales history is available; simpler baselines remain available for limited data.

Forecasts feed the restock planner, which accounts for existing stock, expected sales, supplier lead time, safety stock and shelf life. Order recommendations and markdown suggestions require review rather than being applied automatically.

The forecast benchmark contains 61,150 published retail observations from 681 store-product series in [FreshRetailNet-50K](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K). The evaluation uses a chronological one-step observed-sales holdout; it does not measure unconstrained demand or seven-day forecast performance.

### **Produce recognition and freshness classification**

The scanner uses a MobileNetV3-Small feature extractor with global and spatial summaries, an ensemble of trained recognition heads, and YOLOX object localization. Visual condition is estimated with produce-specific logistic classifiers and a shared neural network. Multiple image views and recognition checks limit unsupported or ambiguous predictions. Relative activation maps provide visual explanations of model evidence.

- 50 named fruit and vegetable identity classes, plus unknown rejection.
- 17 visual-condition classes with labelled training data: apple, banana, bell pepper, carrot, cucumber, grape, guava, jujube, mango, orange, pomegranate, potato, strawberry, tomato, lemon, lulo and tamarillo.
- 13,467 distinct identity/unknown training photos and 7,940 condition-labelled training photos. Training augmentation and multiple views are not counted as additional independent photographs.
- Other recognized types are identity-only. Some condition-trained types also require manual review before a fresh-looking decision can be issued.

## **Model evaluation**

The following results are recorded in the release's model evaluation reports.

| Benchmark | Correct | Incorrect | Manual review | Accuracy among issued decisions |
| --- | ---: | ---: | ---: | ---: |
| Produce identity, grouped test (4,581 known photos) | 4,253 | 48 | 280 | 98.88% |
| Automatic identity and visual condition, grouped test (2,596 photos) | 1,924 | 46 | 626 | 97.66% |
| Automatic identity and visual condition, separate-source test (677 photos) | 603 | 9 | 65 | 98.53% |

Unknown rejection: **391 of 400** test images. Manual reviews are excluded from accuracy among issued decisions, but are shown separately so coverage is clear.

The selected demand forecast achieved MAE 0.3562 and WAPE 29.74% on 5,456 chronological one-step observed-sales test targets, compared with MAE 0.3587 and WAPE 29.96% for the seven-day moving-average baseline. Model selection and repeated benchmark use limit the conclusions that can be drawn from these results.

Source grouping is approximate and the test sets have been reused for release comparisons. Separate-source photographs were not used for model fitting or threshold selection. These results are benchmark measurements, not evidence of universal accuracy or a validated commercial field trial.

For dataset provenance, class coverage, training methods, comparisons and limitations, see:

- [Release 5.2 model evaluation](docs/SPATIAL_5_2.md)
- [Vision datasets and supported produce](docs/WIDE_5.md)
- [Data attribution](data/ATTRIBUTION.md)
- [Full model metrics](models/metrics.json)

## **Run locally**

Python 3.12 (64-bit) is recommended. Open a terminal at the repository root.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:OPENBLAS_NUM_THREADS = "2"
$env:OMP_NUM_THREADS = "2"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**macOS / Linux**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Local exploration can use the clearly marked fictional demo store or a newly created store. Install Tesseract OCR and make it available on the system PATH to use the label scanner.

Alternatively, run `docker compose up --build` to use the included local Docker configuration. Local SQLite is intended for development, not public production deployment.

## **Cloud deployment**

The repository includes a Render Blueprint and Dockerfile configured for a cloud pilot with persistent PostgreSQL storage.

1. Create a Neon PostgreSQL database and a verified Brevo transactional email sender.
2. Connect the repository to Render using the included `render.yaml`.
3. Supply `DATABASE_URL`, `SMTP_FROM` and `BREVO_API_KEY` through Render's environment settings. Never commit secret values.
4. Deploy, then run `python verify_public.py` and enter the deployed HTTPS URL to check the public application and inference health.
5. Complete account, email, database persistence and business-isolation checks before relying on the service.

See [START_HERE.md](START_HERE.md) and the [deployment and pilot guide](docs/FREE_CLOUD_DEPLOYMENT.md) for the complete setup.

Free cloud plans are suitable for supervised pilots, subject to provider quotas, cold starts and availability. A dependable commercial rollout requires appropriate infrastructure, monitoring, backups, security review and field validation.

## **Repository structure**

```text
.
|-- app/                    FastAPI, business logic, database and model inference
|-- static/                 Responsive HTML, CSS and JavaScript
|-- models/                 Trained model artifacts and measured metrics
|-- data/                   Benchmark samples and dataset attribution
|-- scripts/                Data preparation, training and evaluation utilities
|-- tests/                  API, model and browser regression tests
|-- docs/                   Architecture, validation and deployment documentation
|-- deploy/                 Cloud deployment and maintenance utilities
|-- .github/workflows/      Automated verification and scheduled operations
|-- Dockerfile
|-- render.yaml
|-- requirements.txt
|-- START_HERE.md
```

## **Project files and documentation**

| File or folder | Purpose |
| --- | --- |
| [app/](app/) | Backend and inference |
| [static/](static/) | Frontend |
| [models/](models/) | Trained models |
| [scripts/](scripts/) | Training and evaluation |
| [tests/](tests/) | Regression tests |
| [docs/](docs/) | Project documentation |
| [Dockerfile](Dockerfile) | Container configuration |
| [render.yaml](render.yaml) | Cloud deployment |
| [requirements.txt](requirements.txt) | Python dependencies |
| [verify_public.py](verify_public.py) | Public deployment verification |

## **Testing**

Release 5.2 passed 42 local automated tests and browser regression checks covering registration, inventory, billing, forecasts, OCR, supplier orders, donations, reports and staff access.

Run the automated suite using the configured Python environment:

```bash
python -m unittest discover -s tests -v
python deploy/check_release.py
```

GitHub Actions also defines an isolated PostgreSQL integration test and Docker build. The 5.2 release report does not claim a new live cloud deployment, managed database verification or real retailer trial.

See [release test results](docs/RELEASE_QA_5_2.txt).

## **Intended use and limitations**

ReStock AI is developed as an academic engineering project and a pilot-ready retail decision-support platform, with practical workflows for small retailers.

Visual inspection estimates visible condition only; it does not certify food safety or detect internal spoilage or contamination. Unsupported or ambiguous produce needs human review. Store-specific forecasts require accurate daily sales history, including recorded zero-sale days. Copilot uses intent-based database queries, not a generative chatbot. No savings or reduction in waste are claimed until measured in an actual retailer pilot.

## **Data attribution**

Benchmark datasets and third-party assets retain their respective ownership and licensing terms. Dataset references and adaptations are recorded in [data/ATTRIBUTION.md](data/ATTRIBUTION.md), [docs/PRODUCE_V4.md](docs/PRODUCE_V4.md) and [docs/WIDE_5.md](docs/WIDE_5.md). Review these terms before public redistribution or commercial use.

Do not commit credentials, live database records, customer information, private produce photographs or real store exports.
