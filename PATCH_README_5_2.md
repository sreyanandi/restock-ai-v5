# ReStock AI 5.2.0 upgrade

Use the complete archive for any version before 5.1.0 or if uncertain. The small patch is exclusively for an existing complete 5.1.0 source folder.

1. Back up the existing repository and database. Do NOT delete the Neon database, Render service, or environment variables.
2. Extract the patch and merge its contents into the existing ReStockAI source root, replacing matching files. Include the three new artifacts in models/ and files in app/.
3. From the source repository, run git status, then git add -A, git commit -m "Upgrade freshness scanner to 5.2.0", and git push. Never commit .env, private photos, live database files or credentials.
4. Wait for Render to deploy successfully (or use Manual Deploy → Deploy latest commit). Keep the current Render plan and environment values.
5. Open your deployed URL followed by /api/model-health. It must report status ok, version 5.2.0 and policy produce-5. Run python verify_public.py if convenient.
6. Hard refresh with Ctrl+Shift+R and test Freshness Scanner with actual photos. No paid inference API or retraining is needed. See docs/SPATIAL_5_2.md for test results, known limitations and supported types.
