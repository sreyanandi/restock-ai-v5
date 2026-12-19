# ReStock AI V5.1 update for existing V5.0 repository
This folder contains only files changed from the released V5.0 source package.
1. Open the folder containing your existing V5 repository's app/, static/, models/, render.yaml.
2. Extract this ZIP directly into that folder, merging folders and replacing the matching files. Do not delete the database or change environment variables. Do not upload your .env or credentials.
3. git add . ; git commit -m "Fix scanner recognition arbitration V5.1" ; git push
4. Wait for GitHub Actions to pass and Render to deploy the latest commit, or use Render Manual Deploy > Deploy latest commit.
5. Open https://YOUR-RENDER-HOST/api/model-health; verify version 5.1.0, policy produce-4 and status ok.
6. Hard reload the website (Ctrl+Shift+R), select Automatic identification, and re-upload the produce image.
Use the full standalone package instead if your repo is not the V5.0 release. No new database or store is needed.
