# ReStock AI 5.2.2 — verification email on every new sign-in

Target: the existing 5.2.0 / 5.2.1 ReStock AI repository. This cumulative patch includes the previous registration-delivery repair. It changes authentication, its email delivery, the existing authentication screen and corresponding tests only. No model weights, forecasting, inventory, sales, OCR, CSS, business records or deployment plan changes.

## What happens now

- New store: Create a store, open the verification link, choose your password and activate the workspace. An unfinished registration can request a new link five minutes after the preceding link was accepted by the mail provider. Use the latest link. A pending delivery is retried instead of creating duplicates.
- Returning user: enter the same email and existing password on Sign in. An eight-digit one-time code is queued. Enter the emailed code on the Verify your sign-in screen. The existing store opens only after the code is verified. Signing out and then signing in again generates a fresh code, even with the same email.
- Codes expire after 15 minutes. Five incorrect entries invalidate the challenge. Correct credentials are required to request a code. Requests for a replacement code have a one-minute cooldown; at most 10 requests per account per 15 minutes are allowed. A newer challenge invalidates the previous one. Password changes invalidate earlier challenges.
- If you close the verification screen, return to Sign in and request another code after one minute. Existing logged-in sessions remain valid until normal expiry or logout. First-time registration and invitation acceptance remain as before.
- In production, email verification at returning-user sign-in is enabled by default. In local offline development, password-only sign-in is still the default; set RESTOCK_LOGIN_EMAIL_REQUIRED=1 and configure delivery for testing.

## Install the patch

1. Extract the ZIP. Open its inner ReStockAI folder.
2. Copy the contents (not the enclosing ReStockAI folder) over the existing project root that contains Dockerfile, app/, static/, render.yaml and tests/. Merge folders and replace matching files. Do not delete your current repository or upload an extra nested project folder.
3. Commit/push the overwritten and newly added files to your existing GitHub repository. Review changed files first and never commit credentials.
4. In Render, keep the existing DATABASE_URL unchanged. Check the existing environment variables:
   - RESTOCK_ENV=production
   - RESTOCK_REGISTRATION=verified
   - RESTOCK_INLINE_WORKER=1
   - SMTP_ENABLED=1
   - MAIL_TRANSPORT=brevo
   - SMTP_FROM (your actual verified Brevo sender)
   - BREVO_API_KEY (your valid confidential Brevo key)
   - RESTOCK_LOGIN_EMAIL_REQUIRED=1 (default in production; explicit value recommended)
5. Deploy latest commit from the Render service. The new login_verifications table and index are created automatically during startup. Existing tables and data are not reset. Keep a current database backup as normal deployment practice.
6. Verify /api/model-health shows version 5.2.2 and policy produce-5; /api/public-config shows login_verification_required true. Hard-refresh the site.

## Verify on your live site

First test actual transactional-email delivery using an account you control. With the update, an email-provider outage can prevent logging in, so check mail delivery before relying on the updated sign-in flow.

1. Open the site in a private window and click Sign in. Enter the email/password of an existing account.
2. Check your inbox and spam folder for "Your ReStock AI sign-in code". Enter the code.
3. Confirm your existing store opens. Sign out and repeat. A new code must arrive; the previous code must not work.
4. For incomplete registration, use Create a store and the same email after five minutes; follow the latest link once delivered. If the email already belongs to a verified account, use Sign in, not Create a store.

The confirmation screen reports queued delivery, not guaranteed mailbox receipt. If no email arrives, inspect Render service logs and Brevo Transactional Logs for provider acceptance, rejection, blocked/suppressed recipients or quotas. Do not change the verified sender to the user's email or expose your API key. When the provider is unavailable, you can temporarily set RESTOCK_LOGIN_EMAIL_REQUIRED=0 and redeploy to restore password sign-in while resolving delivery; this disables the new verification step, so re-enable it when mail works. It does not disable registration verification.

## Validation performed

55 automated local regression tests passed, including repeat login, invalid/replayed/expired codes, resend cool-down, no session before verification, unchanged user/store, registration retry, forecasting, vision and other existing business checks. Python release and JavaScript syntax checks passed. The local Chromium browser smoke test could not start because the Chromium executable was missing; live Render/Brevo delivery and cloud PostgreSQL were not tested. The included production integration test is updated for the new login flow and requires a disposable PostgreSQL test database, never your production database.
