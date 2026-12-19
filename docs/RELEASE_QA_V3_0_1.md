# ReStock AI 3.0.1 — release verification
Date: 19 December 2026. All test accounts, shops, quantities, labels and contacts
created by the QA runner are fictional and isolated from the user's deployment.

## Corrected defects
- Long supplier lead times: forecast horizon previously capped at 30 days,
  even though the product form supports up to 60 lead days. Replenishment now
  considers the full supported lead period. A seven-day history of five units
  daily with 60 lead days, no inventory/inbound/safety and sufficient shelf
  life produces a recommendation of 305 units (today plus 60 days).
- Employees were shown owner-only creation, edit, procurement, markdown and
  history import controls even though the server correctly returned 403.
  The frontend now removes inaccessible actions; API permissions still apply.
  Employees can change their own password from Team & Activity.
- Closed dialog contents persisted in the DOM, creating duplicated form IDs
  after sign-out and retaining hidden private values. Closed dialog content is
  cleared, including logout; newly opened result dialogs remain intact.
- Quantity formatting now displays up to three decimal places, matching the
  inventory precision; money and model-score formatting remain at two.
- The read-only public deployment checker verifies version 3.0.1, not merely
  the model policy, so it detects an old deployment.

## Verified feature matrix
| Area | Test evidence |
|---|---|
| Registration, sign-in and password management | Real-account Chromium flow, verified enrollment, duplicate suppression, one-use recovery, session revocation, employee password change |
| Multi-tenant, branch and employee permissions | PostgreSQL isolation, branch switch and stale-branch conflict, revoked staff remains revoked after initialization; staff UI controls tested |
| Inventory and physical stock count | Create, edit, receive, FEFO stock allocation, failed oversell, stale physical count and adjusted quantity |
| Sales, billing and receipts | Single sale, real basket UI, receipt totals, simultaneous sales, atomic failure rollback and request-id retry |
| POS integrations | Branch-scoped key, retry idempotency, mismatched content rejected, key revocation |
| Import, forecasting, restock | Actual CSV upload, 7-day projections, local Ridge challenger validation, export, 60-day reorder calculation |
| Expiry, waste and markdown | Recording waste, approved markdown applied to sale, price floor, duplicate/invalid actions |
| Supplier workflow | Supplier and order creation, private acceptance, actual stock receipt, duplicate receipt rejected |
| Donation workflow | Eligible listing, private NGO response, explicit handover and stock deduction, duplicate completion rejected |
| Image classifier | Actual trained ONNX, RF, MLP, CNN; model probe, photo upload, explanation map, failure gate; unchanged V3.0.0 held-out results |
| Label OCR | Tesseract 5.5.0, actual PNG upload and extraction of EXP 2027-01-20; date candidates rendered |
| Copilot and analytics | Grounded live record answer, real dashboard revenue and CSV export from browser |
| Notifications and email | Partner notification and mark-read UI; daily digest deduplication, outbox state transitions with injected send function, mocked Brevo HTTPS request and acknowledgement |
| Security | Cross-tenant denial, authenticated cookie checks, CSRF/origin checks, denied employee actions |
| Backup and recovery | Native PostgreSQL custom-format dump and restore into separate disposable database; compare counts of all 31 tables and selected full user/product/batch/receipt rows |
| Responsive UI | Chromium desktop/mobile navigation and 16 dashboard sections; actual clicks through separate full business workflow |

## Commands and actual outcomes
- Python 3.12, pinned production dependencies, PostgreSQL 16.2, Chromium
  158.0.8127.0, Tesseract 5.5.0.
- `python -m unittest discover -s tests -p 'test_*.py'`: **25 passed**.
- `python deploy/check_release.py && node --check static/app.js`: **passed**.
- `python tests/production_integration.py` with disposable PostgreSQL and
  RESTOCK_TEST_DISPOSABLE=YES: **all eight test groups passed**.
- `python tests/browser_smoke.py`: **passed** all 16 navigation sections,
  MobileNetV3 screenshot/result rendering, product creation, basket sale
  recording and mobile navigation. No JavaScript page errors.
- `python tests/browser_business.py`: **passed** fresh-account owner and
  staff workflows, OCR, manual review actions and exports. No JS page errors.
- Native PostgreSQL pg_dump -Fc and pg_restore: **passed**.
  Restore target was separately created; compared 31 table counts and
  selected operational rows. The dump was temporary and is not included.
- Model artifacts were unchanged; SHA-256:
  `vision_transfer.onnx`: 1d88153140194ee2259c6f882812f3d108581f9300c1481bfa51bd9859df6b35
  `vision_transfer_heads.npz`: 8aee8400b3e2ec497d5a50ff4025b1d6682964ef2dc761fe86a363150e143eaa
  V3 held-out replay and model limits remain in transfer_runtime_verification.json.
- Browser tests are optional local QA: install playwright then playwright
  install chromium (or set RESTOCK_CHROMIUM to a working executable).
  Neither browser/pgserver tooling is part of production requirements.

## Remaining deployment-specific checks
Docker engine is not available in this verification workspace, so the
Docker build is not freshly executed here (automated release workflow performs
it on GitHub Actions). Local PostgreSQL integration uses actual PostgreSQL,
not Neon; the actual managed connection, Render service restart, production
email delivery to a consenting inbox, provider quota checks and pilot retailer
validation must still be exercised on the user's deployment. No public cloud
service or user retailer data was changed, no live email sent, no purchases
made, and no production credentials accessed. Payment, GST invoicing and
food safety certification are not features claimed by this project.

## Deploying this release
If already on v3.0.0, merge the contents of the v3.0.1 patch's ReStockAI folder
into your existing Git repository, keeping your .git, render.yaml and env
settings; commit the changed files together and redeploy the existing Render
service. No database or schema changes and no new API keys. Otherwise use
the full release folder and START_HERE.md for a separate deployment.
Check /api/model-health: version 3.0.1, policy transfer-1 and five true probes,
and run python verify_public.py with your actual Render URL. Sign in to your
existing test store and run a non-destructive smoke check after deployment.
