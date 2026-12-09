# Tactical Portfolio Lab

Interactive volatility-gated ETF and Hybrid Asset Allocation (HAA) monitor and backtesting lab built with Streamlit. Live web app: [https://tactical-portfolio-lab.streamlit.app/](https://tactical-portfolio-lab.streamlit.app/)

## Features
- **Simplified Mode (Default):** Single clean screen. Pick a strategy, see today's live regime and plain-English reason based on up-to-date market data, and view exact target ETF weights.
- **Expert Mode:** Full multi-tab workspace with custom regime allocation editors, multi-ticker weighted benchmarks (e.g., `57% QQQ, 43% S&P 500`), Calendar-Year and customizable Rolling X-Year returns tables, local 2D Grid Search heatmaps, Meta-Portfolio Blender, and side-by-side strategy comparisons.
- **Privacy-Safe Cloud Mode (Real Data Only):** The hosted app runs strictly on real market data with zero bundled price databases. Connect your own free personal [Tiingo](https://www.tiingo.com) API key (protected by a 61-minute session cooldown), optional [Finnhub](https://finnhub.io/register) intraday quote key, or upload your own `.csv`, `.zip`, or `.7z` price files. Keys, uploads, account balances, and settings stay strictly inside your browser session and are never written to the server.

## Using the Live Web App
1. Open [https://tactical-portfolio-lab.streamlit.app/](https://tactical-portfolio-lab.streamlit.app/).
2. Paste your free personal [Tiingo](https://www.tiingo.com) API token to load adjusted daily ETF prices, or upload your own daily price files (`.csv`, `.zip`, or `.7z`).
3. Optionally add a free [Finnhub](https://finnhub.io/register) key in the sidebar for live intraday quotes, and use **Download My Settings (.json)** / **Load Settings (.json)** to keep your preferences locally.

## Run Locally on Your Computer (Power Users & Multi-Core Optimizer)
1. Click **Code -> Download ZIP** on GitHub and unzip the folder.
2. Make sure Python 3.11 or 3.12 is installed ([python.org/downloads](https://www.python.org/downloads/)).
3. Double-click **`run_windows.bat`** (Windows) or run **`./run_mac_linux.sh`** (macOS / Linux). On first launch, the script creates a local `.venv`, installs dependencies, runs `build_sim_csvs.py` once to build personal-research history in `sim_csvs/` (auto-ingested into `sim_database.sqlite`), and opens the app in your browser. Subsequent launches start immediately and stitch the latest daily closes onto your local database in memory automatically.

### Multi-Core CLI Optimizer (`optimizer.py`)
`optimizer.py` runs parallel multi-core strategy discovery, robustness auditing, and meta-portfolio blending from the command line. By default it uses all detected CPU cores and evaluates candidates against four overfitting guardrails: Walk-Forward OOS UPI (Gate 1), Neighbor Plateau stability (Gate 2), Stress/Drawdown containment (Gate 3), and Deflated Sharpe Ratio (Gate 4).

If you used the launcher script to create `.venv`, run commands with `.venv\Scripts\python.exe optimizer.py ...` on Windows or `.venv/bin/python optimizer.py ...` on macOS/Linux (or plain `python optimizer.py ...` if your environment is already active). Run `python optimizer.py --help` at any time to view all options.

#### Available Modes (`--mode`)
| Mode | Purpose | Key Mode-Specific Flags |
|---|---|---|
| `discover` *(default)* | Samples and tests novel compositional strategies through all 4 robustness gates | `--budget 240`, `--family {all,daily,monthly}`, `--seed 42`, `--save-winners winners.json` |
| `audit` | Audits 6 curated academic hypotheses | `--hypotheses all` (or pick from `low_corr_haa`, `low_corr_baa`, `vol_parity_haa`, `macro_filter_haa`, `vol_gate_switch`, `sma_rate_router`) |
| `meta-audit` | Multi-core Meta-Portfolio synergy & 4-gate blender | `--anchor all-core`, `--sleeves {2,3}`, `--winners-file discovery_winners.json`, `--no-winners`, `--max-winners 15`, `--no-static`, `--allow-same-family`, `--max-blends 1500`, `--min-synergy 0.05`, `--max-stress-corr 0.65`, `--min-dd-saved 1.0`, `--save-meta meta_winners.json` |
| `hgsa-search` | Targeted search and single-pillar ablation suite for HGS-Adaptive | `--ablation-only`, `--require-meta-lift` |
| `civ-rbe-search` | Searches Continuous Inverse-Volatility Risk Budgeter (CIV-RBE) configurations | `--objective {upi,cagr}` *(default `upi`)*, `--budget`, `--seed`, `--save-winners` |
| `exhaustive` | Exhaustive parameter sweep on a single built-in strategy | `--strategy mid_ladder`, `--split-date 2016-01-01` |
| `haa-variants` | Sweeps monthly HAA / rotation variants across a train/OOS split | `--split-date 2016-01-01` |

#### Targeting UPI vs. CAGR (and Sorting Other Metrics)
- **CIV-RBE explicit target:** Pass `--mode civ-rbe-search --objective cagr` to search directly for CAGR, or `--objective upi` to optimize risk-adjusted Ulcer Performance Index.
- **All other modes (`discover`, `audit`, `meta-audit`, `exhaustive`, `haa-variants`, `hgsa-search`):** Candidates are gated on robustness (Walk-Forward UPI, Neighbor Plateau, MaxDD, and Deflated Sharpe Ratio). Add `--export report.csv` to save every tested strategy's full CAGR, UPI, Sharpe, MaxDD, and turnover metrics so you can sort by CAGR or any other metric in Excel, LibreOffice, or Python. Use `--all-gates` if you want full Gate 2 and Gate 3 diagnostics even for candidates that failed Gate 1 or Gate 4.

#### Common Command Examples
```bash
# 1. Discover 300 novel daily + monthly strategies offline and save passing configs for UI import
python optimizer.py --mode discover --budget 300 --family all --offline --export discovery_report.csv --save-winners discovery_winners.json

# 2. Audit curated academic hypotheses (or list specific ones)
python optimizer.py --mode audit --hypotheses all --offline --export audit_report.csv
python optimizer.py --mode audit --hypotheses low_corr_haa vol_gate_switch --offline

# 3. Search CIV-RBE targeting maximum CAGR vs. maximum UPI
python optimizer.py --mode civ-rbe-search --objective cagr --budget 300 --offline --export civ_cagr.csv --save-winners civ_cagr_winners.json
python optimizer.py --mode civ-rbe-search --objective upi --budget 300 --offline --export civ_upi.csv --save-winners civ_upi_winners.json

# 4. Run a 2-sleeve or 3-sleeve Meta-Portfolio synergy audit and export winners for the UI Blender tab
python optimizer.py --mode meta-audit --anchor all-core --sleeves 2 --min-synergy 0.05 --max-stress-corr 0.65 --min-dd-saved 1.0 --offline --export meta_report.csv --save-meta meta_winners.json

# 5. Run HGS-Adaptive single-pillar ablations or full search with FactorReal9 50/50 blend lift check
python optimizer.py --mode hgsa-search --ablation-only --offline
python optimizer.py --mode hgsa-search --require-meta-lift --offline --export hgsa_search.csv

# 6. Exhaustive sweep on a single strategy or HAA variants with custom train/OOS split
python optimizer.py --mode exhaustive --strategy mid_ladder --split-date 2016-01-01 --max-switches 6.0 --max-dd -55 --offline --export mid_exhaustive.csv
python optimizer.py --mode haa-variants --split-date 2016-01-01 --offline --export haa_variants.csv
```

#### Global Guardrail & Utility Flags
| Flag | Default | Description |
|---|---|---|
| `--workers <N>` | All CPU cores | Number of parallel worker processes |
| `--offline` | Off | Use local `sim_database.sqlite` only (skips Yahoo Finance downloads) |
| `--export <file.csv>` | None | Write the full evaluation table to CSV |
| `--save-winners <file.json>` | None | Save 4-gate passing strategies as JSON ready to import into the app |
| `--min-wf-upi <float>` | `0.75` | Gate 1 minimum Walk-Forward Out-of-Sample UPI |
| `--min-plateau <float>` | `0.85` | Gate 2 minimum Neighbor Plateau UPI ratio |
| `--min-dsr <float>` | `0.90` | Gate 4 minimum Deflated Sharpe Ratio probability |
| `--max-switches <float>` | `12.0` | Maximum allowed switches/rotations per year |
| `--max-dd <float>` | `-55.0` | Worst allowed full-sample Max Drawdown (%) |
| `--prior-trials <int>` | `0` | Extra prior trials from earlier runs to include in Gate 4 DSR multiple-testing penalty |
| `--all-gates` | Off | Run Gate 2 & Gate 3 even on candidates that already failed Gate 1 or Gate 4 |
| `--no-progress` | Off | Disable live CLI progress bar (useful when piping logs to a file) |

## License, Market Data Policy, and Disclaimer
- **Source Code License Only:** The open-source license in this repository applies strictly to the Python source code and documentation. This repository contains **zero** proprietary or redistributed historical market databases.
- **Hosted Web App (Real Data Only):** On Streamlit Community Cloud, visitors connect their own free personal Tiingo API key or upload their own daily CSV/ZIP/7z files. API keys and uploads stay strictly inside the visitor's browser session and are never saved to server disk or shared across users.
- **Local Personal Research:** Users who clone this repository locally may use `yfinance` or `build_sim_csvs.py` strictly for personal, non-commercial research in compliance with upstream data-provider Terms of Service, and must not redistribute generated CSV or SQLite files.
- **Non-Affiliation & Educational Use:** Tactical Portfolio Lab is not affiliated with or endorsed by Tiingo, Finnhub, Yahoo Finance, Stooq, Fidelity, or any ETF issuer. Past performance does not indicate future results. All backtests, regime signals, and order tickets are educational software outputs, not financial, investment, legal, or tax advice.
