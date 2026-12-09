#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
    echo "Python 3.11+ is required. Install it from https://www.python.org/downloads/"
    exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
    echo "Creating local virtual environment..."
    python3 -m venv .venv
    echo "Installing dependencies from requirements.txt..."
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -r requirements.txt
fi

if [ ! -f "sim_database.sqlite" ] && [ ! -d "sim_csvs" ]; then
    echo "First-time local setup: building personal research backfills in sim_csvs/..."
    .venv/bin/python build_sim_csvs.py || echo "Warning: backfill build encountered an error; continuing with live data."
fi

echo "Launching Tactical Portfolio Lab..."
exec .venv/bin/python -m streamlit run main.py