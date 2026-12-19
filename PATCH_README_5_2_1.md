# ReStock AI 5.2.1 — registration email repair

This patch is for the existing complete ReStock AI 5.2.0 repository. It modifies the delivery worker, registration retry logic, Render worker default, verification confirmation text, version checker and associated regression tests. No database reset, model retraining, new infrastructure or new credentials are required to install it.

The live application was observed running 5.2.0, with PostgreSQL healthy and verification enabled. Those public endpoints do not expose provider delivery or private account state. The exact cause of the missing message on the live service remains unverified until Render and Brevo logs are inspected.

## Deploy

1. Extract this archive. Merge its inner ReStockAI folder into the root of the existing 5.2.0 project repository, replacing matching files only. Keep all other project files, model weights, README, Render settings and database.
2. On Render, check these existing environment variables:

   - RESTOCK_REGISTRATION=verified
   - RESTOCK_INLINE_WORKER=1
   - SMTP_ENABLED=1
   - MAIL_TRANSPORT=brevo
   - SMTP_FROM: a sender actually authorized by your Brevo account
   - BREVO_API_KEY: a valid Brevo transactional API key (keep secret)

   Do not delete or replace DATABASE_URL, change your billing plan, or switch to open/unverified registration.
3. Push the changed files to GitHub (review git status; never commit .env files or secret values).
4. Render: deploy the latest commit. Confirm the service is live and inspect /api/model-health for version 5.2.1 and the existing produce-5 policy. Run python verify_public.py against the public URL if desired.
5. Hard refresh the website, then use Create a store with an email you control that has not already registered. The confirmation says the request is queued, not delivered. Check inbox and spam. For previously registered emails use Sign in or password recovery; duplicate account registration is intentionally not permitted.

## Delivery diagnostics

Open Render > service > Logs and Brevo > Transactional > Logs. Compare timestamps after a registration request.

- "Mail provider accepted outbox record N": the provider accepted the message. Actual mailbox delivery must be checked in Brevo's log; acceptance is not inbox delivery.
- "Delivery failed ... HTTP/SMTP 401": inspect API key validity and transactional account authorization.
- "HTTP/SMTP 403": inspect provider account, sender authorization and any provider IP restrictions. Do not disable security controls broadly.
- "HTTP/SMTP 400/422": inspect the provider's transaction logs for sender/recipient/request validation.
- "HTTP/SMTP 429": inspect account quota and throttling.
- "ReadTimeout" or another transport failure: inspect service connectivity; transient failures stay queued with backoff.
- No mail log: check the inline worker setting and whether the email is already registered or has an outstanding verification request.

Definitive rejected requests stop automatic retry and can be requeued by submitting Create a store again when the five-minute cooldown has elapsed. The existing unexpired token is reused, not regenerated. Previously queued transient failures may still have their earlier backoff; reopening or resubmitting triggers the worker on the active service. Free hosting can suspend inactive instances and cannot guarantee background delivery. A provider rejection is not repairable solely in application code.

No raw provider response, API key, recipient address or verification link is added to the delivery logs. No public endpoint reveals whether an address exists.

## Local verification

47 automated tests passed, including five new regression tests for duplicate registration, provider errors/cooldown, reused tokens, priority delivery, and isolation from inventory alert failures. Existing model checks, business workflows, and release syntax checks also passed. Tests used disposable local SQLite and mocked delivery; no actual email or cloud PostgreSQL test was performed in this patch.
