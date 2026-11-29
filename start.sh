#!/usr/bin/env bash
# One command: installs deps if missing, then runs backend (:8000) and frontend (:5173).
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x backend/.venv/bin/python ]; then
  PY=$(command -v python3.13 || command -v python3.12 || command -v python3)
  "$PY" -m venv backend/.venv
  backend/.venv/bin/pip install -q -r backend/requirements.txt
fi
[ -d frontend/node_modules ] || (cd frontend && npm install --silent)
# The embedding models are not in git; without them the app silently falls back to the word-list mock.
# The marker is written only after a complete download, so an interrupted run is retried.
[ -f .models/.prefetched ] || { backend/.venv/bin/python backend/ml/prefetch_embeddings.py && touch .models/.prefetched; }

MAYBEE_ENV=dev backend/.venv/bin/python -m uvicorn --no-access-log --no-proxy-headers --ws-max-size "${MAYBEE_MAX_BODY_BYTES:-16384}" app.main:app --app-dir backend --port 8000 &
BACK=$!
trap 'kill $BACK 2>/dev/null' EXIT INT TERM
echo "maybee: http://127.0.0.1:5173  (API http://127.0.0.1:8000/api/health)"
cd frontend && npm run dev -- --host 127.0.0.1
