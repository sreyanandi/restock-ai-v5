#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
exec python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
