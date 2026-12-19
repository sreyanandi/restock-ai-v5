# ReStock AI Cloud & Student Edition — deployment and pilot runbook

**Current v3.0.1:** See [RELEASE_QA_V3_0_1.md](RELEASE_QA_V3_0_1.md) for local PostgreSQL, browser and backup/restore results. The provider setup instructions below are retained; older release-status paragraphs are historical.

## 1. What you will have

A public HTTPS application (not a localhost tunnel) with accounts, persistent PostgreSQL records and real ML/DL inference. It is designed for a small, supervised operational pilot in an independent grocery/produce shop. Start with one or two stores and expand only after confirming performance, provider quotas, backup recovery and model validity. Anyone may request registration; the account is created only after the email capability is used to choose a password. No demo dataset is inserted into a production business. The project does not need paid LLM APIs, GPU services, paid domains or SMS services.

Use GitHub, Render Free, Neon PostgreSQL and Brevo. Start with the checklist in START_HERE.md. The VM deployment route is excluded from this guide. Render Free is intended for testing. Keep your existing stock records authoritative during a supervised evaluation. Review current provider terms before any operational rollout.

Free-tier conditions checked December 2026: Render 750 free web-service instance hours/month, a single instance with idle spin-down after 15 minutes, approximately one-minute wake-up, ephemeral filesystem, no free persistent disk or background worker; SMTP ports are blocked. Neon Free 1 GB storage/project and 100 CU-hours/month per project (check dashboard; quotas change). Brevo Free 300 messages/day, including transactional messages, subject to approval, sender policies and delivery limits. GitHub hosted minutes in private repos are limited; use standard Linux runners, no paid jobs, and check the available quota. Plans may change, free resources may be suspended, and heavy use may make the free route impractical. Do not enter a payment method or upgrade for route A if you want a hard no-spend boundary; stop at any checkout requesting a paid plan. A provider can require identity verification or decline an account. No permanent zero-cost universal production SLA is promised.

Primary provider docs:
- https://render.com/docs/free
- https://render.com/docs/docker
- https://render.com/docs/blueprint-spec
- https://render.com/docs/outbound-connections
- https://neon.com/pricing
- https://help.brevo.com/hc/en-us/articles/208580669-FAQs-What-are-the-limits-of-the-Free-plan
- https://developers.brevo.com/docs/send-a-transactional-email
- https://docs.github.com/en/actions/concepts/billing-and-usage

## 2. Route A: Free Render + Neon + Brevo from Windows

### Step A1 — GitHub (do not upload secrets)

Extract the ZIP and open the inner ReStockAI folder in VS Code. Create a new **Private** GitHub repository named restock-ai. Do not initialize it with README if using the commands below. Install Git for Windows if needed. In PowerShell in that folder:

    git init
    git add .
    git status
    git commit -m "ReStock AI cloud pilot release"
    git branch -M main
    git remote add origin https://github.com/YOUR_USERNAME/restock-ai.git
    git push -u origin main

Replace YOUR_USERNAME. If the repo already exists, use a fresh repo or review its existing files before pushing. Never include .env, database dumps, runtime databases, POS keys, real shop CSVs or customer details. The archive includes public benchmark samples, not private retailer data. Verify benchmark dataset licensing and attribution before publishing/re-distributing them commercially. The private repo is preferable for a student pilot; no real inventory data belongs in Git.

### Step A2 — create a database

1. Open https://console.neon.tech/ and create an account/project on the Free plan. Name it restock-ai. Choose a region close to your chosen Render region where available. Use PostgreSQL 16 or newer. Create an empty database (the default neondb is fine).
2. Select Connect, select that database and its role and choose the **direct** connection (not pooled) in the connection dialog. Copy the full connection string with sslmode=require or verify-full. It resembles postgresql://ROLE:PASSWORD@HOST/DB?sslmode=require. Do not add it to Git or send it publicly. Keep the app on a separate DB/project from other applications. A direct URL is used with session-local settings and the app's small pool.
3. Leave scale-to-zero and free compute limits enabled. Do NOT use Render's expiring free database. Note Neon storage and compute dashboard. Schema creation occurs automatically at app startup. Keep an external backup.

### Step A3 — email verification without paid SMTP hosting

1. Create a free account at https://www.brevo.com/. Complete required account/sender verification. In settings, open Senders, Domains & Dedicated IPs and add a sender you control; verify it using the confirmation email. Domain authentication is recommended; Brevo may rewrite an unauthenticated sender to its own sending domain. Do not purchase a domain just for this pilot. If Brevo requires a custom domain or declines transactional access for your account, open registration must remain unavailable until you obtain an approved free sender or alternate mail transport. Do not bypass verification.
2. In SMTP & API settings choose API keys, generate a key for the application. Save privately. Do not use the key in the frontend, GitHub source, browser console or screenshots.
3. The application uses HTTPS to api.brevo.com, not SMTP, because Render blocks SMTP ports on Free. The setting SMTP_ENABLED=1 is a historical name for enabling transactional email; MAIL_TRANSPORT=brevo selects REST. Test a real email to your own address and another consenting tester before onboarding retailers. Provider acceptance does not prove inbox delivery; check spam and provider logs.

### Step A4 — deploy the web application

1. Sign in at https://dashboard.render.com/ and connect GitHub. Choose New > Blueprint, select the private restock-ai repository, main branch and render.yaml. Check the plan is FREE and there is ONLY one web service, no paid database or worker. If name is taken, Render will allocate a URL or ask for a new service name. Select a region near the DB if offered. Use default Docker context; no frontend build or separate Node server is required.
2. Set the three secret values asked for by the blueprint:

   DATABASE_URL = full Neon direct URL (including TLS parameter)
   SMTP_FROM = verified sender email
   BREVO_API_KEY = API key

   The blueprint already sets RESTOCK_ENV=production, RESTOCK_REGISTRATION=verified, RESTOCK_INLINE_WORKER=1, RESTOCK_DB_POOL=3, SMTP_ENABLED=1, MAIL_TRANSPORT=brevo, INSTALL_CNN=0. The app uses Render's RENDER_EXTERNAL_URL automatically as its public origin. Only if using a different approved custom domain, set RESTOCK_ORIGIN to its exact HTTPS base URL. Do not set localhost. Make certain the URL matches the public hostname exactly. No custom domain purchase is required.
3. Apply the Blueprint and watch Logs. Docker will install OCR and the pinned Python requirements. It will NOT install Torch. The trained CNN uses NumPy with bundled weights; the MLP, Random Forest, forecasting models and OCR all remain available. Training is done offline, not on the 512 MB instance. Bind port is 8000 and the service has /api/live for health checks. /api/health checks DB readiness and models. Logs should show successful startup. If build, memory or database access fails, inspect the exact error; don't switch to a paid plan automatically.
4. Copy the actual Render HTTPS URL. Open in browser. The landing page should show Create a store and Sign in, with no demo button. Open /api/health appended to the real URL and expect status ok, database postgresql, forecast_model true, vision_model true, ocr true. The provider might show a wake-up screen after inactivity. This is expected on the free tier. Do not use ping services to bypass sleep.
5. Click Create a store. Enter a real test email and store name. Open the emailed one-time link, set name and password, then sign in. If an email is delayed, visit the site again later, inspect Brevo logs and confirm the key/sender, free quota and delivery approval. Pending work persists in PostgreSQL. A recovery link is also email verified. Do not use a local .env with production secrets in a public development server.

### Step A5 — optional autonomous daily processing at zero subscription cost

The default free web service has an event-driven worker: registration, reset, mutations, dashboard and notifications cause queued work to run while the server is awake. It performs no idle DB polling; expiry alerts may be delayed until activity. For real shop pilots, enable the supplied **Daily ReStock operations** GitHub Actions workflow (one scheduled run/day at approximately 07:07 IST plus manual dispatch; schedules can be delayed). It accesses PostgreSQL directly, not the sleeping web URL. It is off by default through an explicit opt-in variable.

1. In the same private GitHub repo choose Settings > Secrets and variables > Actions. Under Secrets add DATABASE_URL, SMTP_FROM and BREVO_API_KEY using the same values as Render. Under Variables set RESTOCK_ORIGIN to the actual HTTPS Render URL (no trailing slash) and ENABLE_DAILY_WORKER to true.
2. In GitHub Actions choose the workflow and Run workflow. Inspect success and Brevo logs. Never echo secrets. The runner installs just database and HTTPS mail dependencies, not training dependencies. Workflow jobs are limited to five minutes and run on standard Linux. Daily alerts are idempotent per branch/date; outbox retry is durable. Email is at-least-once and a crash following provider acceptance could cause a duplicate.
3. Check account Actions usage and spending controls. If no free quota remains, disable the workflow and use the web-triggered worker or operator command. Do not configure paid overages. Scheduled jobs are best effort, not exact-time notification guarantees; the included workflow does not continually ping the web service. Private repo credentials are necessary but sensitive—restrict collaborators and workflow changes. Public repositories may have inactive schedules disabled; do not publish your DB secrets or real data.

### Step A6 — backups, updates and operational safety

Install the PostgreSQL client utilities on your trusted machine. Use pg_dump with a direct Neon connection from a private terminal, save the dump outside the repo, and encrypt/copy it to an independent secure location. Example in PowerShell (replace placeholders; avoid storing the URL in command history; Read-Host is plain text, so keep the screen private):

    $env:PGDATABASE = Read-Host 'Direct PostgreSQL connection URL'
    pg_dump --format=custom --no-owner --no-privileges --file=restock-backup.dump
    Remove-Item Env:PGDATABASE

Use a compatible pg_dump version. Restore practice should be against a separate disposable test database, never the live store. Verify record counts and a sample transaction after restoration. Establish a daily backup routine when the shop starts recording sales. For maintenance updates commit reviewed changes, let Render deploy, and rerun the test checklist. Back up first for schema changes. Never delete a database or reset a deployment to fix a bug without preserving live records. The operator CLI can be run on a trusted machine using environment variables to the DB for status/retry or manual owner enrollment, never expose this shell to the public.

## 4. Actual retailer onboarding and acceptance checklist

Before any real store relies on this system, get management consent and agree which employee data may be collected. No real customer names/payment details are needed. Do not use it as an authoritative GST tax invoice or payments processor; receipt functions are stock/basket records, not legal tax billing. No automatic transfer of inventory to suppliers/NGOs. Expiry and visual quality scores are not food-safety certification. Only a trained person may approve disposal, sale, donation or markdown according to store policy and law.

- [ ] Public URL loads from another mobile network (not your laptop Wi-Fi). HTTPS is valid. /api/health reports PostgreSQL, OCR and models.
- [ ] Verify public signup, recovery and two separate real test accounts; neither can see the other business. Verify separate branch membership and staff permission boundaries.
- [ ] Add actual SKU/catalog data, suppliers, on-hand lots with expiry dates and quantities, then compare to physical count. Configure rupee prices/costs/units, lead times and safety limits. Inventory should never become negative. Record a sale; verify FEFO lot allocation; reject duplicate external sale requests. Check idempotent retry on connection loss, check stock adjustments and audit records.
- [ ] Import consenting store's completed daily sales CSV (sku,date,quantity, including explicit zero days). Do not replace real stock with the public benchmark. Get at least 7 consecutive days for basic forecasts; 28 for transfer forecast; branch fitted challenger requires at least 70 days. Review forecast error on that actual shop before using suggestions. Missing and stockout-censored demand need interpretation; forecasts are advisory, no automatic purchases.
- [ ] Review restock quantities, purchase order, actual goods receipt, supplier acceptance, expiry/discount and actual waste, donation partner acceptance and physical handover. An acceptance link is not evidence of physical delivery.
- [ ] Scan supported produce images and expiry label OCR; validate with manual inspection. CNN, MLP, Random Forest are trained on public labeled photos with held-out evaluation; lighting, damage, packaging, wrong fruits and contamination can invalidate output. OCR dates always reviewed by a person.
- [ ] Test verification and daily alerts at actual inboxes; check mail provider quota and failed jobs. Daily job is once per branch/day and is best effort. Confirm notification and audit visibility.
- [ ] Test backup and restore, data export, restart, signout/login, no duplicate sale on retry, role isolation, security of provider credentials. Retain a manual offline backup workflow for internet/hosting outages. Restrict initial pilot to a low-volume non-critical inventory workflow. Keep data and workflow stable before scale-up.

## 5. What was verified in this release and what was not

Local end-to-end regression tests (SQLite mode) passed 4 cases, including inventory/sales workflows, isolation, forecast history access, and OCR/vision/CSRF. The compact NumPy CNN exactly reproduced the original saved confusion matrix of 44/4/5/43 on the 96 held-out benchmark images (87/96 correct); no Torch runtime is needed. Mock HTTPS mail payload/ack tests and source syntax checks passed. See docs/cloud-*-results.txt and cloud-cnn-validation.txt. The PostgreSQL integration suite and browser smoke suite are included for deployment acceptance. This execution environment lacks Docker, psycopg and a PostgreSQL server; the cloud variant could not be freshly executed against Postgres or a real provider, and live email delivery, backups on the target host, 512 MB sustained load, domain and security audit have not been validated here. No VPS/domain/email account has been purchased or created, and there is no deployed public URL yet. Do not treat test fixtures as evidence of a real retailer deployment. Run the launch checklist after provisioning.

## 6. Academic and resume evidence

Track actual pilot data with retailer permission. Record dated inventory baseline, number of stockouts, expired units and cost, forecast MAE/WAPE, OCR correction rate and false-positive visual review rate. Compare against prior/manual practice on the same products and time windows; don't promise a percentage improvement without measuring it. Retain anonymized test logs, architecture diagram, validation tables and screenshots. A truthful resume line: Built ReStock AI, a multi-tenant retail inventory decision-support system using FastAPI, PostgreSQL, ML demand forecasting, CPU CNN/MLP image classification, OCR, idempotent POS APIs, branch-based RBAC, Docker and HTTPS deployment configuration. Update the line to 'deployed and piloted' only after the real pilot.