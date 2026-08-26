#!/usr/bin/env bash
set -euo pipefail

# FinQ AI local setup: Python API + React frontend.
# The project no longer requires Kafka, Redis, Feast, MLflow, Spark, or Kubernetes.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"

if [ ! -d ".venv" ]; then
  "$PYTHON_BIN" -m venv .venv
fi

source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

if [ ! -d "frontend/node_modules" ]; then
  (cd frontend && npm install)
fi

if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "Created .env from .env.example. Add GROQ_API_KEY before starting the API."
fi

echo
echo "FinQ AI setup complete."
echo "Terminal 1: source .venv/bin/activate && uvicorn serving.api.main:app --reload --port 8000"
echo "Terminal 2: cd frontend && npm run dev"
