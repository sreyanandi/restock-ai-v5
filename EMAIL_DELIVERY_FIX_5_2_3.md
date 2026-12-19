# ReStock AI 5.2.3 — transactional email delivery repair

This cumulative patch works with the ReStock AI 5.2 series (including 5.2.1 and 5.2.2). It preserves the existing store records, accounts, passwords, AI models, inventory, billing, suppliers, forecasts, OCR, and design. Only authentication mail, the related worker and verification screens, and tests are changed.

## Why this is different

The previous app said a request was queued even if the email provider was unavailable. The live site was observed reporting that verification was enabled, which only establishes the configuration flag, not delivery. This patch immediately attempts the exact login email through the configured mail transport after committing the record. It shows whether that attempt was accepted, pending, or rejected. A Check / retry email delivery button retries the same challenge after its backoff. Registration, password recovery, employee invitations and partner email are also scheduled for targeted delivery immediately following the request; background retries are retained. Public registration/recovery use privacy-preserving generic messages to avoid revealing existing accounts.

- Brevo's HTTPS API is preferred on Render when its API key is configured. Standard SMTP ports 25, 465, and 587 are blocked on free Render web services.
- Incorrect configuration is reported explicitly without preventing the rest of the site from starting.
- Mail provider errors are classified and redacted; no raw keys, recipient addresses, codes, links, or provider response bodies are logged.
- Provider-acknowledged messages are marked accepted with a provider message ID in the log. Accepted is not identical to delivered to the mailbox.
- Registration and password recovery can safely retry a still-valid request after failure; fresh links may be requested after a five-minute sent-message cooldown. Stale login and link mail is cancelled, and long leases left over from an earlier release are shortened at startup.
- No unverified login, security bypass, artificial keep-alive, paid API, or new service is introduced.

## Step 1 — Update the existing project

If your local Git working tree is clean, pull the newest remote changes before copying the patch:

    git status
    git pull --rebase origin main

If Git reports local edits or conflicts, stop and resolve/commit those safely first. Never force push.

Extract the ZIP and copy the *contents of its inner ReStockAI folder* over your existing D:\ReStockAI project root. Merge folders and overwrite matching files only. Do not move or delete your existing project, database, model files, or GitHub repository.

    git add app static tests verify_public.py EMAIL_DELIVERY_FIX_5_2_3.md
    git commit -m "Repair transactional email delivery and recovery"
    git push origin main

## Step 2 — Render environment

Keep DATABASE_URL and all existing secrets unchanged unless you determine they are incorrect. Inspect these variables in the existing Render service.

| Variable | Expected value |
| --- | --- |
| RESTOCK_ENV | production |
| RESTOCK_REGISTRATION | verified |
| SMTP_ENABLED | 1 |
| MAIL_TRANSPORT | brevo |
| RESTOCK_INLINE_WORKER | 1 |
| RESTOCK_LOGIN_EMAIL_REQUIRED | 1 |
| RESTOCK_AUTH_MAIL_DIRECT | 1 (already default in production) |
| SMTP_FROM | Your verified Brevo sender email |
| BREVO_API_KEY | A valid Brevo **API key**, not its SMTP key |

Do not use a placeholder value or another person's recipient address as the sender. Never commit credentials. On Render select Manual Deploy > Deploy latest commit. After a successful deployment check /api/model-health for version 5.2.3. /api/public-config should show mail_transport brevo, auth_mail_direct true, verification_available true, and login_verification_required true. Hard refresh with Ctrl+Shift+R.

## Step 3 — Confirm real mail delivery

Sign into an existing account with its correct password. The screen will show one of three outcomes:

- **Email provider accepted the message:** The provider acknowledged the send. Check inbox/spam and Brevo Transactional Logs to determine delivery.
- **Pending:** The provider call could not complete or is in progress. Wait for the short retry cooldown, then choose Check / retry email delivery. This reuses the current code, rather than issuing duplicates.
- **Failed:** The mail provider rejection is shown with a reference. Fix the specific condition in Step 4, then retry while the code remains valid or sign in again.

Repeat after sign out. Test registration and password recovery with an address you control. The email is required to complete authentication; an accepted provider request is not proof that a recipient actually received it.

## Step 4 — Fix the specific provider problem, if any

Go to Render > service > Logs. Look for "Email setup:", "Delivery failed for outbox record", or "Mail provider accepted outbox record". Cross-check the attempt in your Brevo Transactional Logs.

| Log/condition | What to do |
| --- | --- |
| brevo_key_missing or HTTP 401 / provider authentication | Make sure BREVO_API_KEY contains a valid, active Brevo API key, not an SMTP key. If it has been exposed, rotate it. |
| Brevo API IP authorization required | Open Brevo's Security / Authorized IPs page and authorize the legitimate observed Render outbound IP according to its documentation. Do not disable security or authorize an unknown IP. |
| sender_missing_or_invalid or provider rejected sender | In Brevo Settings > Senders, Domains & Dedicated IPs > Senders, verify your sender. Set SMTP_FROM to that sender's email. |
| render_smtp_port_blocked | Set MAIL_TRANSPORT to brevo and configure a valid API key. Do not change paid plan or use Gmail SMTP on this free Render service. |
| HTTP 429 / quota | Check Brevo quotas/account state. Free plan has a daily allowance. |
| Provider accepted, but no mail | In Brevo Transactional Logs search your recipient. Inspect Delivered, Blocked, Deferred or Bounce; check spam and recipient suppression. |
| No mail log after correct credentials | Check deployed version and auth_mail_direct, then the request's Render log and application errors. |

Brevo official help:
- https://help.brevo.com/hc/en-us/articles/40154654965778-Troubleshooting-Issues-with-API-keys
- https://help.brevo.com/hc/en-us/articles/5740111683858-Authorize-and-block-IP-addresses-for-API-and-SMTP-security
- https://help.brevo.com/hc/en-us/articles/115000188150-Troubleshooting-Issues-with-Brevo-SMTP
- https://render.com/articles/can-i-send-email-over-smtp-from-render

## Tests

66 automated local tests passed, including the real application routes, durable queue, simulated Brevo HTTP acceptance and rejection, direct delivery even when the inline worker is disabled, same-email repeated sign-in, registration retry, password reset, sender/key misconfiguration, HTTPS session enforcement, shorter legacy leases and existing business and AI feature regression checks. Tests used SQLite and simulated provider responses, not actual email delivery. JavaScript and Python release checks passed. The deployed service's private Render and Brevo logs were not accessible, so the real provider cause and inbox delivery have not been verified. The project has not been redeployed by the assistant.
