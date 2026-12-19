# Architecture and pilot guide

## System flow

Browser (HTML/CSS/JavaScript) -> same-origin JSON FastAPI endpoints -> permission/organization checks -> SQLite transactional ledger -> forecasting and visual inference -> owner decision -> stock events -> audit and reports. Models are read-only bundled artifacts. Data processing is synchronous for the single-store pilot. Local Tesseract OCR receives bounded images; only OCR text is returned and not automatically trusted.

## Data modelling

organizations 1:N users / products; products 1:N batches and daily history; batches 1:N sales, waste, donation records; suppliers 1:N purchase orders. Orders point to a product and create one new batch on receipt. Discounts are recorded by batch. Session keys are stored as digests. Every business-owned lookup is scoped by org. Actual costs and quantities are stored separately from history. Quantity supports fractional weights; unit label remains per product. Gross profit excludes overhead, tax and waste costs. Monetary amounts use float and display rounding: production tax/accounting implementation should use integer paise or decimal precision and regulatory billing support.

## Research methodology

Forecast input is 28 consecutive daily quantities normalized by mean plus lag/rolling and weekday features. Chronological per-series holdout (last 14 days) excludes stockout target dates. Compare 7-day mean, random forest, histogram boosting, deep MLP and LSTM using MAE, RMSE, WAPE. The MLP has hidden sizes 64,32,16. Image MLP includes image pixel/color/texture features. CNN has 3 conv blocks, batch norm, pooling, dense head and validation checkpoint. Image RF comparison shows that complexity alone does not guarantee performance. Use confusion matrices and actual results in models/metrics.json. No test set result should be called field accuracy. Use a second external retailer or held-out capture session for future validation.

## Real-store pilot (Mysuru example)

- Obtain owner consent; agree on 10–30 SKUs and 4–8 weeks of observations. Import historical completed daily totals from the store's POS; aggregate returns/cancellations according to a documented policy and include zero days. Avoid confidential customer details.
- Verify batch IDs, quantities and units, expiry, purchase and selling prices by manual receipt. For perishables, record daily waste reasons and physical inspection. Reconcile physical stock daily.
- Run a shadow pilot: recommendations only, owner continues ordinary ordering, compare one-step and seven-day forecasts with actual sold quantities. Log stockouts because sales during stockouts understate true demand.
- Next, conduct a supervised pilot with owner-approved restocks and markdowns; compare similar days/categories with baseline. Quantify MAE/WAPE, stockout-days, waste value, quantity wasted per category/unit, stockturn and gross margin. Do not sum kg and packs as a single physical total. Track delivery and actual donation confirmation.
- Use only food eligible under local rules and operating policy. Vetted partners and cold-chain/handling arrangements are outside the app. Visual model does not certify edibility.
- If performance is poor, stay on moving-average or manual ordering. Build reliable tenant-specific models with sufficient real data before making stronger claims.

## Production hardening checklist

Persistent storage and backups/restore drill; HTTPS, WAF and per-IP/account distributed rate limits; public registration/email verification and account recovery; password rotation and session revocation; access audit and staff offboarding; transaction concurrency under expected load; PostgreSQL migration and tests for multi-site scale; signed release/model artifacts; local dataset consent/licensing; POS reconciliation and tax invoices; monitoring, retention/privacy policy; accessibility review; legal and food-handling review. Model drift and local calibration must be monitored. No automatic purchase, sale of expired stock or donation without person-in-loop.

## Suggested final-year contribution

Evaluate the closed loop (sales observation -> forecasting -> shelf-life-aware replenishment -> FEFO -> waste measurement) rather than claiming individual algorithms are novel. Measure improvement with reproducible simulation and a controlled store pilot. An academic paper requires genuine results; benchmark numbers alone cannot establish waste reductions.
