# ReStock AI 5.1.0 — Start here

See [V5.1 scanner update](docs/IDENTITY_5_1.md) for supported produce, metrics and limitations. No retraining is required. To upgrade your existing deployment, back up the database, replace repository contents with this complete source tree (including hidden workflow files), keep your Render environment variables unchanged, push and verify the new version. For a separate deployment use the following guide.

**Fresh deployment only:** the steps below configure Render, Neon and Brevo. No retraining or paid AI key is needed.

## Launch order

1. Extract the archive. Put the contents of ReStockAI at the root of your private GitHub repository, including .github/workflows and render.yaml. The repository must contain no credentials, live database files, private photos or shop exports. Use Git to preserve hidden files. See docs/FREE_CLOUD_DEPLOYMENT.md for Windows steps.
2. On GitHub, check Actions → Verify ReStock release. Wait for a successful run before linking Render. It runs the local suite, starts an isolated PostgreSQL 16 service for the production integration tests and builds the image. Never point the integration tests at Neon or a shop database. Check free Actions usage and leave paid overages disabled.
3. Create a separate Neon Free project. Copy the direct TLS connection URL. In Brevo, verify a sender and create a transactional API key. Confirm transactional sending is allowed. Keep both credentials private.
4. Connect the private repository to a Render Blueprint. Inspect the plan before applying. It should request exactly one Free web service. Enter DATABASE_URL, SMTP_FROM and BREVO_API_KEY in the provider's secret inputs. No database, disk, cron or separate worker purchase is required. Render supplies the origin. The Blueprint requests successful CI checks for later automatic deployments.
5. In PowerShell run the following command in the extracted folder. Enter your actual HTTPS Render URL when prompted.

       python verify_public.py

   This performs read-only checks of the frontend, PostgreSQL health, model file presence, OCR, signup settings and unauthenticated endpoints. It does not send mail or create an account. Success does not establish inbox delivery or model quality.
6. Verify two business accounts with your own consenting testers. Add a product and two lots to one store. Record a sale and reconcile stock. Use an employee invitation, verify the owner cannot copy its token, and revoke access. Check the second store cannot see the first store's records. Restart the web service and confirm the records persist. Test password recovery and public access from a different network.
7. Configure the optional daily workflow following step A5 in the guide. Test it manually. The default worker runs when there is web activity. For daily monitoring, check real inboxes and provider delivery logs. Keep database credentials restricted to trusted maintainers.
8. Perform a backup and test restore to a separate database. Before any retailer relies on the app, complete the checklist in section 4. Render advises against Free for production. Use this deployment for supervised evaluation alongside existing records. Free hosting can sleep, throttle or stop. A critical rollout needs a suitable hosting plan, recovery tests and an operational review.

## Evidence for a pilot

Record the store's permission, dates, selected SKUs and quantities. Compare actual sales with predictions saved before those sales happened. Track total absolute error divided by total actual units where nonzero, days out of stock, discarded units and costs, and manual OCR corrections. Keep stockout days identifiable because lost demand is unobserved. Keep the original store records and log discrepancies. Do not report savings until measured.

The latest local tests are recorded in docs/RELEASE_QA_5_1.txt. Deployment, managed PostgreSQL, provider email, restart persistence and retailer outcomes remain unverified until you complete the relevant checks.
