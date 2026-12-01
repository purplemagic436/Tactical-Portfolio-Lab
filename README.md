# Tactical Portfolio Lab

Interactive volatility-gated ETF and Hybrid Asset Allocation (HAA) monitor and backtesting lab built with Streamlit.

## Features
- **Simplified Mode (Default):** Single clean screen. Pick a strategy, see today's live regime and plain-English reason based on up-to-date market data, and view exact target ETF weights.
- **Expert Mode:** Full multi-tab workspace with custom regime allocation editors, multi-ticker weighted benchmarks (e.g., `57% QQQ, 43% S&P 500`), Calendar-Year and customizable Rolling X-Year returns tables, local 2D Grid Search heatmaps, Train/Out-of-Sample Exhaustive Optimizer, and side-by-side strategy comparisons.
- **Privacy-Safe Cloud Mode:** When hosted on Streamlit Community Cloud (`TPL_CLOUD_MODE = "1"`), each visitor's Finnhub API key, account balance, and settings stay strictly private to their browser session and are never written to the server. Use **Download My Settings (.json)** and **Load Settings (.json)** in the sidebar to preserve settings locally.

## Run Locally on Your Computer (Power Users & Multi-Core Optimizer)
1. Click **Code -> Download ZIP** on GitHub and unzip the folder.
2. Make sure Python 3.11 or 3.12 is installed ([python.org/downloads](https://www.python.org/downloads/)).
3. Double-click **`run_windows.bat`** (Windows) or run **`./run_mac_linux.sh`** (macOS / Linux). The script creates a local `.venv`, installs dependencies automatically on first launch, and opens the app in your browser.
4. For deep 10,000+ multi-core parameter sweeps locally, run:
   ```bash
   python optimizer.py --strategy mid_ladder --start 1988-01-01 --split 2016-01-01 --metric "Robust UPI" --max-switches 6.0 --max-dd -55 --out mid_robust_upi.csv
   ```

## Deploying to Streamlit Community Cloud
1. Upload `main.py`, `config_data.py`, `engine.py`, `ui_views.py`, `optimizer.py`, `build_sim_csvs.py`, `requirements.txt`, `README.md`, `run_windows.bat`, `run_mac_linux.sh`, `.gitignore` (rename `gitignore.txt`), `.streamlit/config.toml` (rename `streamlit_config.toml`), and optionally your locally built `sim_database.sqlite` to GitHub.
2. Do **not** upload `ladder_config.json` or any personal API keys.
3. On [share.streamlit.io](https://share.streamlit.io), select your repo, set Main file path to `main.py`, pick Python **3.12** under **Advanced settings**, and paste `TPL_CLOUD_MODE = "1"` into **Secrets**.

## Disclaimer
Built for portfolio research and education. Past performance does not indicate future results. Nothing in this repository or application is financial, investment, legal, or tax advice. Consult a qualified financial professional before making investment decisions.
