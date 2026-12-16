#!/usr/bin/env sh
# Prepare data on first start (kept in the mounted ./data volume), then run the command.
set -e
if [ ! -f data/olist.db ]; then
  echo "[entrypoint] building the Olist database (first start only)..."
  python scripts/download_data.py
  python -m olist_assistant.db.loader
fi
if [ ! -f data/models/router.joblib ]; then
  python scripts/train_router.py
fi
exec "$@"
