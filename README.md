# Tactical Portfolio Lab

Interactive volatility-gated ETF and Hybrid Asset Allocation (HAA) monitor and backtesting lab built with Streamlit.

## Features
- **Simplified Mode (Default):** Single clean screen. Pick a strategy, see today's live regime and plain-English reason based on up-to-date market data, and view exact target ETF weights.
- **Expert Mode:** Full multi-tab workspace with custom regime allocation editors, multi-ticker weighted benchmarks (e.g., `57% QQQ, 43% S&P 500`), Calendar-Year and customizable Rolling X-Year returns tables, local 2D Grid Search heatmaps, Train/Out-of-Sample Exhaustive Optimizer, and side-by-side strategy comparisons.
- **Private Session Storage & Local Backups:** Your optional Finnhub API key, account balance, and custom settings stay private to your own browser session and are never stored on the server. Use **Save Settings File** / **Restore Settings File** in the sidebar to save or reload your configuration on your own device.

## Run Locally on Your Computer (Power Users & Multi-Core Optimizer)
1. Click **Code -> Download ZIP** on GitHub and unzip the folder.
2. Make sure Python 3.11 or 3.12 is installed ([python.org/downloads](https://www.python.org/downloads/)).
3. Double-click **`run_windows.bat`** (Windows) or run **`./run_mac_linux.sh`** (macOS / Linux). The script creates a local `.venv`, installs dependencies automatically on first launch, and opens the app in your browser.
4. For deep 10,000+ multi-core parameter sweeps locally, run:
   ```bash
   python optimizer.py --strategy mid_ladder --start 1988-01-01 --split 2016-01-01 --metric "Robust UPI" --max-switches 6.0 --max-dd -55 --out mid_robust_upi.csv
   ```
   
## Disclaimer
Built for portfolio research and education. Past performance does not indicate future results. Nothing in this repository or application is financial, investment, legal, or tax advice. Consult a qualified financial professional before making investment decisions.
