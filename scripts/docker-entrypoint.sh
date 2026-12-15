#!/usr/bin/env bash
# Container entrypoint: make sure the weights are present, then start the server.
# Weights land in /app/models — mount a host volume there to cache them across runs.
set -euo pipefail

bash /app/scripts/fetch_models.sh

exec python -m uvicorn server.app:app --host 0.0.0.0 --port "${PORT:-8000}"
