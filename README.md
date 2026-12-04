# Tactical Portfolio Lab

Interactive volatility-gated ETF and Hybrid Asset Allocation (HAA) monitor and backtesting lab built with Streamlit.  https://tactical-portfolio-lab.streamlit.app/

## Features
- **Simplified Mode (Default):** Single clean screen. Pick a strategy, see today's live regime and plain-English reason based on up-to-date market data, and view exact target ETF weights.
- **Expert Mode:** Full multi-tab workspace with custom regime allocation editors, multi-ticker weighted benchmarks (e.g., `57% QQQ, 43% S&P 500`), Calendar-Year and customizable Rolling X-Year returns tables, local 2D Grid Search heatmaps, Train/Out-of-Sample Exhaustive Optimizer, and side-by-side strategy comparisons.
- **Private Session Storage & Local Backups:** Your optional Finnhub API key, account balance, and custom settings stay private to your own browser session and are never stored on the server. Use **Save Settings File** / **Restore Settings File** in the sidebar to save or reload your configuration on your own device.

## Run Locally on Your Computer (Power Users & Multi-Core Optimizer)
1. Click **Code -> Download ZIP** on GitHub and unzip the folder.
2. Make sure Python 3.11 or 3.12 is installed ([python.org/downloads](https://www.python.org/downloads/)).
3. Double-click **`run_windows.bat`** (Windows) or run **`./run_mac_linux.sh`** (macOS / Linux). The script creates a local `.venv`, installs dependencies automatically on first launch, and opens the app in your browser.
4. For deep 10,000+ multi-core parameter sweeps locally, open a terminal in the project folder, activate the virtual environment created by the launcher script (`.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS/Linux), and run:
   ```bash
   python optimizer.py --strategy mid_ladder --start 1988-01-01 --split 2016-01-01 --metric "Robust UPI" --max-switches 6.0 --max-dd -55 --out mid_robust_upi.csv
   ```

### Optimizer Instruction Manual (`optimizer.py`)

#### 1. Preparing Data and Environment Before Running
- **Activate `.venv` first:** Always activate `.venv` in your terminal before running `optimizer.py` so the script uses the exact Python environment and packages set up by `run_windows.bat` or `run_mac_linux.sh`.
- **Local database vs. Yahoo Finance fallback:** `optimizer.py` first syncs any `sim_csvs.7z` archive or CSV files in `--csv-dir` into `sim_database.sqlite` and loads stored ticker histories. Any required tickers missing from the local database are downloaded automatically from Yahoo Finance.
- **Saved strategy config is respected:** If you customized a strategy's regime allocations or signal parameters in the app and saved them, `optimizer.py` loads those settings from your saved configuration and applies the candidate parameter grid on top.

#### 2. Command-Line Flags Reference

| Flag | Default | Valid Values / Format | What It Controls |
| :--- | :--- | :--- | :--- |
| `--strategy` | `lv_ladder` | `lv_ladder`, `mid_ladder`, `aggressive_ladder`, `haa_lab`, `haa_light` | Selects which strategy configuration to evaluate (`mid_ladder` is High Growth Switch; `lv_ladder` is Balanced Growth & Safety Switch; `aggressive_ladder` is Aggressive Tech Growth Switch; `haa_lab` is HAA & Leveraged HAA Lab; `haa_light` is Light Monthly Rotation). |
| `--csv-dir` | `sim_csvs` | Folder path | Directory containing pre-built or stitched ticker CSV files. |
| `--start` | `2001-01-01` | `YYYY-MM-DD` | Start date for the backtest simulation window. |
| `--split` | `2016-01-01` | `YYYY-MM-DD` or empty | Cutoff date splitting data into a **Train** period (before `--split`) and **Out-of-Sample (OOS)** period (from `--split` onward) to compute `Train UPI`, `OOS UPI`, and `Robust UPI`. |
| `--metric` | `Robust UPI` | `Robust UPI`, `OOS UPI`, `Full UPI`, `Full CAGR (%)`, `OOS CAGR (%)`, `Full Sharpe` | Ranking metric used to sort the printed top-15 table and the exported CSV leaderboard. |
| `--max-switches` | `6.0` | Positive number (switches/year) | Guardrail filter removing candidate parameter sets that switch regimes more often than this annual rate. |
| `--max-dd` | `-50.0` | Negative percentage (e.g., `-55`) | Guardrail filter removing candidate parameter sets whose full-period maximum drawdown is worse than this floor. |
| `--workers` | `max(1, CPU count - 1)` | Integer `>= 1` | Number of parallel worker processes used to evaluate parameter combinations across CPU cores. |
| `--out` | `exhaustive_results.csv` | Output `.csv` file path | Destination file path for the ranked results table. |

#### 3. How Different Strategy Modes Behave
- **Volatility-gated ladder strategies (`mid_ladder`, `lv_ladder`, `aggressive_ladder`):** Runs a multi-engine sweep across volatility engines, signal bases, volatility estimators (rolling, downside semivariance, EWMA, dual-speed), VIX term-structure assist states, rebalancing policies, and threshold/window grids, with a 1-day execution delay enforced across candidates.
- **HAA and Light Monthly Rotation (`haa_lab`, `haa_light`):** Instead of running a volatility-ladder parameter grid, `optimizer.py` evaluates all built-in HAA, return-stacked, and leveraged HAA variants on daily closes, reporting `Daily CAGR (%)`, `Daily Max DD (%)`, `Monthly Max DD (%)`, `Daily UPI`, `Monthly UPI`, `Train UPI`, `OOS UPI`, `Robust UPI`, `Sharpe`, and `Turnover (%/yr)`.
- **Guardrail fallback behavior:** If no tested candidate passes both `--max-switches` and `--max-dd`, `optimizer.py` prints a note explaining that zero configurations passed the filters and outputs the unfiltered results so you can still inspect the data.

#### 4. Reading the Output and Common Workflows
- **Interpreting the leaderboard:** Look at `Robust UPI` (the lower of Train UPI and OOS UPI), `OOS UPI`, and `Family Median UPI` alongside `Full CAGR (%)` and `Switches/Yr` rather than chasing raw full-sample return alone.
- **Focused out-of-sample check on Balanced Growth & Safety Switch:**
  ```bash
  python optimizer.py --strategy lv_ladder --start 2001-01-01 --split 2016-01-01 --metric "OOS UPI" --max-switches 5.0 --max-dd -45 --workers 4 --out lv_oos_upi.csv
  ```
- **HAA & Light Monthly Rotation variant comparison:**
  ```bash
  python optimizer.py --strategy haa_light --start 2001-01-01 --split 2016-01-01 --out haa_variants.csv
  ```

## Disclaimer
Built for portfolio research and education. Past performance does not indicate future results. Nothing in this repository or application is financial, investment, legal, or tax advice. Consult a qualified financial professional before making investment decisions.
