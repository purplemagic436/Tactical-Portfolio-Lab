import copy
import datetime as dt
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import zipfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

CONFIG_FILE = "ladder_config.json"
SIM_CSV_DIR = "sim_csvs"
SIM_ARCHIVE_FILE = "sim_csvs.7z"
SIM_SQLITE_DB = "sim_database.sqlite"
CORE_ARCHIVE_TICKERS = ("GLDM", "QQQ", "QUAL", "RSBT", "SPMO", "TQQQ", "UPRO")
MAX_CLOUD_OPT_COMBOS = 1000


def is_cloud_mode() -> bool:
    """
    Detect hosted multi-user cloud mode (e.g., Streamlit Community Cloud).
    When True, server-disk writes (ladder_config.json and sim_database.sqlite)
    are disabled so each visitor's API key, balances, and edits stay strictly
    private to their own browser session.
    """
    env_flag = str(os.environ.get("TPL_CLOUD_MODE", "")).strip().lower()
    if env_flag in ("1", "true", "yes", "on"):
        return True
    if env_flag in ("0", "false", "no", "off"):
        return False

    try:
        sec_val = st.secrets.get("TPL_CLOUD_MODE", None)
        if sec_val is not None:
            s_str = str(sec_val).strip().lower()
            if s_str in ("1", "true", "yes", "on"):
                return True
            if s_str in ("0", "false", "no", "off"):
                return False
    except Exception:
        pass

    if os.environ.get("STREAMLIT_SHARING_MODE") or os.environ.get("IS_STREAMLIT_CLOUD"):
        return True

    norm_path = os.path.abspath(__file__).replace("\\", "/")
    if norm_path.startswith("/mount/src/"):
        return True

    return False

ALL_REGIMES = ["Ultra-Calm", "Calm Bull", "Volatile Bull", "Safe Assets"]

ENGINE_MODES = [
    "Binary S4 (Single Vol Gate)",
    "2-Tier Pure Volatility (Full / Half / Safe)",
    "4-Tier Unified Volatility (M&M Quintiles)",
    "Continuous Inverse-Vol (Moreira & Muir)",
    "Classic 3-Regime Ladder (EMA + Vol)",
    "Hybrid Asset Allocation (HAA)",
]

HAA_LEVERAGE_MODES = [
    "1x Native Tickers (or Return-Stacked ETFs)",
    "Synthetic Target Leverage (Daily Reset - Financing)",
    "2x Leveraged ETF Mapping (Auto-Swap)",
]

VOL_BASIS_OPTIONS = [
    "Single Ticker",
    "50/50 Blended (Signal + Secondary)",
    "Risk-On Sleeve (Portfolio Vol)",
]

VOL_ESTIMATOR_OPTIONS = [
    "Standard Rolling (Total)",
    "Zero-Mean Rolling (Total)",
    "Downside Semivariance (Rolling)",
    "Downside EWMA (Fast Decay)",
    "Total EWMA",
    "Dual-Speed Max(Fast, Slow)",
]

VIX_EXIT_ACTIONS = [
    "Step Down One Tier",
    "Force Safe Assets",
]

MM_SCALING_OPTIONS = [
    "1/RV (Inverse Volatility)",
    "1/RV^2 (Inverse Variance)",
]

LEGACY_NAME_MAP = {
    "(LV) Volatility-Gated QQQ-SPY Ladder": "Balanced Growth & Safety Switch",
    "Aggressive Mode (Volatility-Gated Nasdaq Ladder)": "Aggressive Tech Growth Switch",
    "Mid-High Growth Switch (40/30)": "High Growth Switch",
}

BENCHMARK_ALIASES = {
    "S&P 500": "SPY",
    "S&P500": "SPY",
    "SP 500": "SPY",
    "SP500": "SPY",
    "SPX": "SPY",
    "NASDAQ 100": "QQQ",
    "NASDAQ-100": "QQQ",
    "NASDAQ100": "QQQ",
    "NDX": "QQQ",
    "TOTAL US": "VTI",
    "US TOTAL": "VTI",
    "TOTAL WORLD": "VT",
    "GLOBAL": "VT",
    "GOLD": "GLDM",
    "T-BILL": "BIL",
    "T-BILLS": "BIL",
    "TBILL": "BIL",
    "TBILLS": "BIL",
    "CASH": "BIL",
}


def parse_benchmark_spec(raw_spec: str) -> Tuple[Dict[str, float], str]:
    """
    Parse single or multi-ticker weighted benchmark expressions into normalized
    decimal weights and a clean display label.

    Examples:
      "SPY" -> ({"SPY": 1.0}, "SPY")
      "57% QQQ, 43% S&P 500" -> ({"QQQ": 0.57, "SPY": 0.43}, "57% QQQ / 43% SPY")
      "QQQ 57%, SPY 43%" -> ({"QQQ": 0.57, "SPY": 0.43}, "57% QQQ / 43% SPY")
      "QQQ, SPY" -> ({"QQQ": 0.5, "SPY": 0.5}, "50% QQQ / 50% SPY")
    """
    text = str(raw_spec or "").strip()
    if not text:
        return {"SPY": 1.0}, "SPY"

    # Normalize separators (commas, semicolons, plus signs, newlines)
    parts = [p.strip() for p in re.split(r"[,;+\n]+", text) if p.strip()]
    if not parts:
        return {"SPY": 1.0}, "SPY"

    def _resolve_alias(tok: str) -> str:
        cleaned = re.sub(r"\s+", " ", tok.strip().upper())
        cleaned = cleaned.strip(":=/- ")
        if cleaned in BENCHMARK_ALIASES:
            return BENCHMARK_ALIASES[cleaned]
        return cleaned

    parsed_items: List[Tuple[str, Optional[float]]] = []
    # Pattern A: "57% QQQ" or "57.5 S&P 500"
    pat_num_first = re.compile(r"^([0-9]+(?:\.[0-9]+)?)\s*%?\s+(.+)$")
    # Pattern B: "QQQ 57%" or "S&P 500: 43%" or "SPY=43"
    pat_tkr_first = re.compile(r"^(.+?)[\s:=]+([0-9]+(?:\.[0-9]+)?)\s*%?$")

    for part in parts:
        m1 = pat_num_first.match(part)
        if m1:
            w_val = float(m1.group(1))
            tkr = _resolve_alias(m1.group(2))
            if tkr and w_val > 0:
                parsed_items.append((tkr, w_val))
            continue

        # Check full alias match first so "S&P 500" does not split "500" as a weight!
        whole_resolved = _resolve_alias(part)
        if re.sub(r"\s+", " ", part.strip().upper()) in BENCHMARK_ALIASES:
            parsed_items.append((whole_resolved, None))
            continue

        m2 = pat_tkr_first.match(part)
        if m2:
            tkr_cand = _resolve_alias(m2.group(1))
            w_val = float(m2.group(2))
            if tkr_cand and w_val > 0:
                parsed_items.append((tkr_cand, w_val))
            continue

        if whole_resolved:
            parsed_items.append((whole_resolved, None))

    if not parsed_items:
        return {"SPY": 1.0}, "SPY"

    # Combine weights; fill missing weights proportionally
    explicit_sum = sum(w for _, w in parsed_items if w is not None)
    missing_cnt = sum(1 for _, w in parsed_items if w is None)

    weights_raw: Dict[str, float] = {}
    if explicit_sum <= 0:
        eq_w = 100.0 / float(len(parsed_items))
        for tkr, _ in parsed_items:
            weights_raw[tkr] = weights_raw.get(tkr, 0.0) + eq_w
    else:
        rem = max(0.0, 100.0 - explicit_sum)
        fallback_w = (rem / missing_cnt) if (missing_cnt > 0 and rem > 0) else (explicit_sum / len(parsed_items))
        for tkr, w in parsed_items:
            use_w = w if w is not None else fallback_w
            weights_raw[tkr] = weights_raw.get(tkr, 0.0) + use_w

    total_w = sum(weights_raw.values())
    if total_w <= 0:
        return {"SPY": 1.0}, "SPY"

    norm_weights = {t: w / total_w for t, w in weights_raw.items() if w > 0}
    if len(norm_weights) == 1:
        only_t = next(iter(norm_weights.keys()))
        return {only_t: 1.0}, only_t

    label_parts = []
    for t, w in norm_weights.items():
        pct = w * 100.0
        pct_str = f"{pct:.0f}%" if abs(pct - round(pct)) < 0.05 else f"{pct:.1f}%"
        label_parts.append(f"{pct_str} {t}")
    return norm_weights, " / ".join(label_parts)


def is_haa_mode(engine_mode: str) -> bool:
    return engine_mode == "Hybrid Asset Allocation (HAA)"


def get_active_regimes(engine_mode: str) -> List[str]:
    if is_haa_mode(engine_mode):
        return ["Calm Bull", "Safe Assets"]
    if engine_mode == "Binary S4 (Single Vol Gate)":
        return ["Calm Bull", "Safe Assets"]
    if engine_mode == "Continuous Inverse-Vol (Moreira & Muir)":
        return ["Calm Bull", "Safe Assets"]
    if engine_mode == "4-Tier Unified Volatility (M&M Quintiles)":
        return ["Ultra-Calm", "Calm Bull", "Volatile Bull", "Safe Assets"]
    return ["Calm Bull", "Volatile Bull", "Safe Assets"]


def get_regime_display_label(regime: str, engine_mode: str) -> str:
    if is_haa_mode(engine_mode):
        return {
            "Calm Bull": "HAA Offensive (Risk-On)",
            "Safe Assets": "HAA Defensive (Risk-Off)",
        }.get(regime, regime)
    if engine_mode == "2-Tier Pure Volatility (Full / Half / Safe)":
        return {
            "Calm Bull": "Full Risk-On",
            "Volatile Bull": "Half Risk-On",
            "Safe Assets": "Safe Assets",
        }.get(regime, regime)
    if engine_mode == "4-Tier Unified Volatility (M&M Quintiles)":
        return {
            "Ultra-Calm": "Ultra-Calm (Peak Gear)",
            "Calm Bull": "Balanced Growth",
            "Volatile Bull": "Half Risk-On",
            "Safe Assets": "Safe Assets",
        }.get(regime, regime)
    return regime


def _default_haa_offensive_universe() -> List[Dict]:
    return [
        {"ticker": "SPY", "lev2x_ticker": "SSO", "label": "US Large Cap"},
        {"ticker": "IWM", "lev2x_ticker": "UWM", "label": "US Small Cap"},
        {"ticker": "EFA", "lev2x_ticker": "EFO", "label": "Intl Developed"},
        {"ticker": "EEM", "lev2x_ticker": "EET", "label": "Emerging Markets"},
        {"ticker": "VNQ", "lev2x_ticker": "URE", "label": "US REITs"},
        {"ticker": "DBC", "lev2x_ticker": "DBC", "label": "Commodities"},
        {"ticker": "IEF", "lev2x_ticker": "UST", "label": "Interm Treasuries"},
        {"ticker": "TLT", "lev2x_ticker": "UBT", "label": "Long Treasuries"},
    ]


def _default_haa_defensive_universe() -> List[Dict]:
    return [
        {"ticker": "IEF", "label": "Interm Treasuries"},
        {"ticker": "BIL", "label": "T-Bills (Cash)"},
    ]


def _base_haa_defaults(
    top_n: int = 4,
    leverage_mode: str = "1x Native Tickers (or Return-Stacked ETFs)",
    target_leverage: float = 1.0,
    apply_leverage_to_defensive: bool = False,
    offensive_universe: Optional[List[Dict]] = None,
    defensive_universe: Optional[List[Dict]] = None,
    cash_floor_pct: float = 0.0,
    cash_floor_ticker: str = "BIL",
) -> Dict:
    return {
        "canary_ticker": "TIP",
        "lookback_months": [1, 3, 6, 12],
        "top_n": int(top_n),
        "offensive_universe": copy.deepcopy(
            offensive_universe if offensive_universe is not None else _default_haa_offensive_universe()
        ),
        "defensive_universe": copy.deepcopy(
            defensive_universe if defensive_universe is not None else _default_haa_defensive_universe()
        ),
        "leverage_mode": leverage_mode,
        "target_leverage": float(target_leverage),
        "apply_leverage_to_defensive": bool(apply_leverage_to_defensive),
        "financing_spread_pct": 0.65,
        "swap_er_pct": 0.95,
        "rebalance_delay_days": 1,
        "cash_floor_pct": float(cash_floor_pct),
        "cash_floor_ticker": str(cash_floor_ticker).strip().upper() or "BIL",
    }


# Quick-load presets: Volatility-Gated Ladders + HAA / Return-Stacked / Leveraged HAA
STRATEGY_PRESETS: Dict[str, Dict] = {
    "High Growth Switch 40/30 Binary S4 (20d Downside Semivariance)": {
        "engine_mode": "Binary S4 (Single Vol Gate)",
        "vol_basis": "Single Ticker",
        "vol_estimator": "Downside Semivariance (Rolling)",
        "signal_ticker": "QQQ",
        "secondary_signal_ticker": "SPY",
        "signals": {
            "s4_vol_days": 20,
            "s4_vol_threshold": 34.0,
            "s4_tolerance_pct": 2.0,
            "s4_delay_days": 1,
            "use_vix_overlay": False,
        },
        "allocations": {
            "Calm Bull": [
                {"ticker": "TQQQ", "weight": 40.0},
                {"ticker": "UPRO", "weight": 30.0},
                {"ticker": "GLDM", "weight": 10.0},
                {"ticker": "RSBT", "weight": 20.0},
            ],
            "Safe Assets": [
                {"ticker": "GLDM", "weight": 20.0},
                {"ticker": "RSBT", "weight": 80.0},
            ],
        },
        "backtest": {
            "start_date": "1988-01-01",
            "benchmark_ticker": "17% TQQQ, 13% UPRO, 40% QQQ, 30% SPY",
            "trading_frequency": "Daily",
            "rebalance_policy": "Custom Drift Band",
            "drift_band_pct": 5.0,
            "annual_drag_pct": 0.05,
            "trading_cost_pct": 0.10,
            "use_crisis_slippage": True,
            "crisis_slippage_extra_pct": 0.15,
            "crisis_vol_trigger_pct": 30.0,
        },
    },
    "Balanced Factor Core Binary S4 (20d Downside Semivariance)": {
        "engine_mode": "Binary S4 (Single Vol Gate)",
        "vol_basis": "Single Ticker",
        "vol_estimator": "Downside Semivariance (Rolling)",
        "signal_ticker": "QQQ",
        "secondary_signal_ticker": "SPY",
        "signals": {
            "s4_vol_days": 20,
            "s4_vol_threshold": 34.0,
            "s4_tolerance_pct": 2.0,
            "s4_delay_days": 1,
            "use_vix_overlay": False,
        },
        "allocations": {
            "Calm Bull": [
                {"ticker": "TQQQ", "weight": 25.0},
                {"ticker": "UPRO", "weight": 10.0},
                {"ticker": "SPMO", "weight": 15.0},
                {"ticker": "QUAL", "weight": 10.0},
                {"ticker": "GLDM", "weight": 15.0},
                {"ticker": "RSBT", "weight": 25.0},
            ],
            "Safe Assets": [
                {"ticker": "GLDM", "weight": 20.0},
                {"ticker": "RSBT", "weight": 80.0},
            ],
        },
        "backtest": {
            "start_date": "1988-01-01",
            "benchmark_ticker": "20% SSO, 80% SPY",
            "trading_frequency": "Daily",
            "rebalance_policy": "Custom Drift Band",
            "drift_band_pct": 5.0,
            "annual_drag_pct": 0.05,
            "trading_cost_pct": 0.10,
            "use_crisis_slippage": True,
            "crisis_slippage_extra_pct": 0.15,
            "crisis_vol_trigger_pct": 30.0,
        },
    },
    "Aggressive Tech Binary S4 (20d Downside Semivariance)": {
        "engine_mode": "Binary S4 (Single Vol Gate)",
        "vol_basis": "Single Ticker",
        "vol_estimator": "Downside Semivariance (Rolling)",
        "signal_ticker": "QQQ",
        "secondary_signal_ticker": "SPY",
        "signals": {
            "s4_vol_days": 20,
            "s4_vol_threshold": 34.0,
            "s4_tolerance_pct": 2.0,
            "s4_delay_days": 1,
            "use_vix_overlay": False,
        },
        "allocations": {
            "Calm Bull": [
                {"ticker": "TQQQ", "weight": 100.0},
            ],
            "Safe Assets": [
                {"ticker": "RSBT", "weight": 80.0},
                {"ticker": "GLDM", "weight": 20.0},
            ],
        },
        "backtest": {
            "start_date": "1988-01-01",
            "benchmark_ticker": "60% TQQQ, 40% QQQ",
            "trading_frequency": "Daily",
            "rebalance_policy": "Custom Drift Band",
            "drift_band_pct": 5.0,
            "annual_drag_pct": 0.05,
            "trading_cost_pct": 0.10,
            "use_crisis_slippage": True,
            "crisis_slippage_extra_pct": 0.15,
            "crisis_vol_trigger_pct": 30.0,
        },
    },
    "Balanced 25/20 Binary S4 (Core Release)": {
        "engine_mode": "Binary S4 (Single Vol Gate)",
        "vol_basis": "Single Ticker",
        "vol_estimator": "Standard Rolling (Total)",
        "signal_ticker": "QQQ",
        "secondary_signal_ticker": "SPY",
        "signals": {
            "s4_vol_days": 20,
            "s4_vol_threshold": 32.0,
            "s4_tolerance_pct": 2.0,
            "s4_delay_days": 1,
            "use_vix_overlay": False,
        },
        "allocations": {
            "Calm Bull": [
                {"ticker": "TQQQ", "weight": 25.0},
                {"ticker": "UPRO", "weight": 20.0},
                {"ticker": "GLDM", "weight": 25.0},
                {"ticker": "RSBT", "weight": 30.0},
            ],
            "Safe Assets": [
                {"ticker": "GLDM", "weight": 20.0},
                {"ticker": "RSBT", "weight": 80.0},
            ],
        },
        "backtest": {
            "rebalance_policy": "Switch + 90-Day Quarterly",
            "trading_cost_pct": 0.05,
            "use_crisis_slippage": False,
        },
    },
    "Light HAA-Balanced (50% HAA / 50% T-Bills)": {
        "engine_mode": "Hybrid Asset Allocation (HAA)",
        "signal_ticker": "TIP",
        "haa": _base_haa_defaults(
            top_n=4,
            leverage_mode="1x Native Tickers (or Return-Stacked ETFs)",
            target_leverage=1.0,
            cash_floor_pct=50.0,
            cash_floor_ticker="BIL",
        ),
        "backtest": {
            "benchmark_ticker": "30% SPY, 70% IEF",
            "trading_cost_pct": 0.05,
            "annual_drag_pct": 0.05,
            "use_crisis_slippage": False,
        },
    },
    "Light HAA-Balanced (50% HAA / 50% PULS Ultra-Short Bond)": {
        "engine_mode": "Hybrid Asset Allocation (HAA)",
        "signal_ticker": "TIP",
        "haa": _base_haa_defaults(
            top_n=4,
            leverage_mode="1x Native Tickers (or Return-Stacked ETFs)",
            target_leverage=1.0,
            cash_floor_pct=50.0,
            cash_floor_ticker="PULS",
        ),
        "backtest": {
            "benchmark_ticker": "30% SPY, 70% IEF",
            "trading_cost_pct": 0.05,
            "annual_drag_pct": 0.05,
            "use_crisis_slippage": False,
        },
    },
    "HAA-Balanced (1x Classic Keller & Keuning)": {
        "engine_mode": "Hybrid Asset Allocation (HAA)",
        "signal_ticker": "TIP",
        "haa": _base_haa_defaults(
            top_n=4,
            leverage_mode="1x Native Tickers (or Return-Stacked ETFs)",
            target_leverage=1.0,
        ),
        "backtest": {
            "benchmark_ticker": "70% SPY, 30% IEF",
            "trading_cost_pct": 0.05,
            "annual_drag_pct": 0.05,
            "use_crisis_slippage": False,
        },
    },
    "HAA-Simple (1x SPY / IEF-BIL)": {
        "engine_mode": "Hybrid Asset Allocation (HAA)",
        "signal_ticker": "TIP",
        "haa": _base_haa_defaults(
            top_n=1,
            leverage_mode="1x Native Tickers (or Return-Stacked ETFs)",
            target_leverage=1.0,
            offensive_universe=[{"ticker": "SPY", "lev2x_ticker": "SSO", "label": "US Large Cap"}],
        ),
        "backtest": {
            "benchmark_ticker": "SPY",
            "trading_cost_pct": 0.05,
            "annual_drag_pct": 0.05,
            "use_crisis_slippage": False,
        },
    },
    "Return-Stacked HAA-Simple (RSST / IEF-BIL)": {
        "engine_mode": "Hybrid Asset Allocation (HAA)",
        "signal_ticker": "TIP",
        "haa": _base_haa_defaults(
            top_n=1,
            leverage_mode="1x Native Tickers (or Return-Stacked ETFs)",
            target_leverage=1.0,
            offensive_universe=[
                {"ticker": "RSST", "lev2x_ticker": "RSST", "label": "US Stocks + Managed Futures (2x Stacked)"}
            ],
            defensive_universe=[
                {"ticker": "IEF", "label": "Interm Treasuries"},
                {"ticker": "BIL", "label": "T-Bills (Cash)"},
            ],
        ),
        "backtest": {
            "benchmark_ticker": "SPY",
            "trading_cost_pct": 0.08,
            "annual_drag_pct": 0.05,
            "use_crisis_slippage": False,
        },
    },
    "Return-Stacked HAA-Max (RSST / RSBT-BIL)": {
        "engine_mode": "Hybrid Asset Allocation (HAA)",
        "signal_ticker": "TIP",
        "haa": _base_haa_defaults(
            top_n=2,
            leverage_mode="1x Native Tickers (or Return-Stacked ETFs)",
            target_leverage=1.0,
            offensive_universe=[
                {"ticker": "RSST", "lev2x_ticker": "RSST", "label": "US Stocks + Managed Futures"},
                {"ticker": "RSSB", "lev2x_ticker": "RSSB", "label": "Global Stocks + Treasuries"},
                {"ticker": "GLDM", "lev2x_ticker": "GLDM", "label": "Gold"},
                {"ticker": "DBC", "lev2x_ticker": "DBC", "label": "Commodities"},
                {"ticker": "TLT", "lev2x_ticker": "UBT", "label": "Long Treasuries"},
            ],
            defensive_universe=[
                {"ticker": "RSBT", "label": "Bonds + Managed Futures"},
                {"ticker": "BIL", "label": "T-Bills (Cash)"},
            ],
        ),
        "backtest": {
            "benchmark_ticker": "SPY",
            "trading_cost_pct": 0.08,
            "annual_drag_pct": 0.05,
            "use_crisis_slippage": False,
        },
    },
    "Leveraged HAA-Balanced 1.5x (Synthetic Financing)": {
        "engine_mode": "Hybrid Asset Allocation (HAA)",
        "signal_ticker": "TIP",
        "haa": _base_haa_defaults(
            top_n=4,
            leverage_mode="Synthetic Target Leverage (Daily Reset - Financing)",
            target_leverage=1.5,
            apply_leverage_to_defensive=False,
        ),
        "backtest": {
            "benchmark_ticker": "SPY",
            "trading_cost_pct": 0.08,
            "annual_drag_pct": 0.05,
            "use_crisis_slippage": True,
            "crisis_slippage_extra_pct": 0.10,
        },
    },
    "Leveraged HAA-Balanced 2.0x (Synthetic Financing)": {
        "engine_mode": "Hybrid Asset Allocation (HAA)",
        "signal_ticker": "TIP",
        "haa": _base_haa_defaults(
            top_n=4,
            leverage_mode="Synthetic Target Leverage (Daily Reset - Financing)",
            target_leverage=2.0,
            apply_leverage_to_defensive=False,
        ),
        "backtest": {
            "benchmark_ticker": "SPY",
            "trading_cost_pct": 0.08,
            "annual_drag_pct": 0.05,
            "use_crisis_slippage": True,
            "crisis_slippage_extra_pct": 0.15,
        },
    },
    "Leveraged HAA-Balanced 2x (Live 2x ETF Swaps)": {
        "engine_mode": "Hybrid Asset Allocation (HAA)",
        "signal_ticker": "TIP",
        "haa": _base_haa_defaults(
            top_n=4,
            leverage_mode="2x Leveraged ETF Mapping (Auto-Swap)",
            target_leverage=2.0,
            apply_leverage_to_defensive=False,
        ),
        "backtest": {
            "benchmark_ticker": "SPY",
            "trading_cost_pct": 0.10,
            "annual_drag_pct": 0.05,
            "use_crisis_slippage": True,
            "crisis_slippage_extra_pct": 0.15,
        },
    },
    "IRA Upgrade: Downside EWMA + VIX + Factor Core (SPMO/QUAL)": {
        "engine_mode": "2-Tier Pure Volatility (Full / Half / Safe)",
        "vol_basis": "50/50 Blended (Signal + Secondary)",
        "vol_estimator": "Downside EWMA (Fast Decay)",
        "signal_ticker": "QQQ",
        "secondary_signal_ticker": "SPY",
        "signals": {
            "ewma_span_days": 12,
            "s2_vol_days": 20,
            "s2_vol_threshold": 26.0,
            "s2_tolerance_pct": 2.0,
            "s2_delay_days": 1,
            "s4_vol_days": 20,
            "s4_vol_threshold": 32.0,
            "s4_tolerance_pct": 2.0,
            "s4_delay_days": 1,
            "use_vix_overlay": True,
            "vix_inversion_exit": 1.00,
            "vix_exit_action": "Step Down One Tier",
            "vix_enable_fast_reentry": True,
            "vix_contango_reentry": 0.95,
            "vix_reentry_max_vol": 45.0,
            "vix_delay_days": 1,
        },
        "allocations": {
            "Calm Bull": [
                {"ticker": "TQQQ", "weight": 25.0},
                {"ticker": "UPRO", "weight": 10.0},
                {"ticker": "SPMO", "weight": 15.0},
                {"ticker": "QUAL", "weight": 10.0},
                {"ticker": "GLDM", "weight": 15.0},
                {"ticker": "RSBT", "weight": 25.0},
            ],
            "Volatile Bull": [
                {"ticker": "TQQQ", "weight": 12.5},
                {"ticker": "SPMO", "weight": 12.5},
                {"ticker": "QUAL", "weight": 10.0},
                {"ticker": "GLDM", "weight": 15.0},
                {"ticker": "RSBT", "weight": 50.0},
            ],
            "Safe Assets": [
                {"ticker": "GLDM", "weight": 20.0},
                {"ticker": "RSBT", "weight": 80.0},
            ],
        },
        "backtest": {
            "rebalance_policy": "Custom Drift Band",
            "drift_band_pct": 5.0,
            "trading_cost_pct": 0.10,
            "use_crisis_slippage": True,
            "crisis_slippage_extra_pct": 0.15,
        },
    },
    "IRA Upgrade: Continuous 1/RV Downside EWMA + VIX": {
        "engine_mode": "Continuous Inverse-Vol (Moreira & Muir)",
        "vol_basis": "Single Ticker",
        "vol_estimator": "Downside EWMA (Fast Decay)",
        "signal_ticker": "QQQ",
        "secondary_signal_ticker": "SPY",
        "signals": {
            "ewma_span_days": 12,
            "mm_vol_days": 22,
            "mm_scaling_formula": "1/RV (Inverse Volatility)",
            "mm_target_vol": 20.0,
            "mm_deadband_pct": 15.0,
            "mm_use_crisis_cutoff": False,
            "mm_crisis_vol": 40.0,
            "mm_delay_days": 1,
            "use_vix_overlay": True,
            "vix_inversion_exit": 1.00,
            "vix_inversion_cap_pct": 50.0,
            "vix_enable_fast_reentry": True,
            "vix_contango_reentry": 0.95,
            "vix_reentry_max_vol": 45.0,
            "vix_delay_days": 1,
        },
        "allocations": {
            "Calm Bull": [
                {"ticker": "TQQQ", "weight": 25.0},
                {"ticker": "UPRO", "weight": 10.0},
                {"ticker": "SPMO", "weight": 15.0},
                {"ticker": "GLDM", "weight": 20.0},
                {"ticker": "RSBT", "weight": 30.0},
            ],
            "Safe Assets": [
                {"ticker": "GLDM", "weight": 20.0},
                {"ticker": "RSBT", "weight": 80.0},
            ],
        },
        "backtest": {
            "rebalance_policy": "Custom Drift Band",
            "drift_band_pct": 5.0,
            "trading_cost_pct": 0.10,
            "use_crisis_slippage": True,
            "crisis_slippage_extra_pct": 0.15,
        },
    },
    "IRA Upgrade: 4-Tier M&M Quintiles + Downside EWMA + VIX": {
        "engine_mode": "4-Tier Unified Volatility (M&M Quintiles)",
        "vol_basis": "Single Ticker",
        "vol_estimator": "Downside EWMA (Fast Decay)",
        "signal_ticker": "QQQ",
        "secondary_signal_ticker": "SPY",
        "signals": {
            "ewma_span_days": 12,
            "s0_vol_days": 20,
            "s0_vol_threshold": 19.0,
            "s0_tolerance_pct": 1.5,
            "s0_delay_days": 1,
            "s2_vol_days": 20,
            "s2_vol_threshold": 28.0,
            "s2_tolerance_pct": 2.0,
            "s2_delay_days": 1,
            "s4_vol_days": 20,
            "s4_vol_threshold": 33.0,
            "s4_tolerance_pct": 2.0,
            "s4_delay_days": 1,
            "use_vix_overlay": True,
            "vix_inversion_exit": 1.00,
            "vix_exit_action": "Step Down One Tier",
            "vix_enable_fast_reentry": True,
            "vix_contango_reentry": 0.95,
            "vix_reentry_max_vol": 45.0,
            "vix_delay_days": 1,
        },
        "allocations": {
            "Ultra-Calm": [
                {"ticker": "TQQQ", "weight": 40.0},
                {"ticker": "UPRO", "weight": 30.0},
                {"ticker": "GLDM", "weight": 10.0},
                {"ticker": "RSBT", "weight": 20.0},
            ],
            "Calm Bull": [
                {"ticker": "TQQQ", "weight": 25.0},
                {"ticker": "UPRO", "weight": 20.0},
                {"ticker": "GLDM", "weight": 25.0},
                {"ticker": "RSBT", "weight": 30.0},
            ],
            "Volatile Bull": [
                {"ticker": "TQQQ", "weight": 20.0},
                {"ticker": "UPRO", "weight": 15.0},
                {"ticker": "GLDM", "weight": 15.0},
                {"ticker": "RSBT", "weight": 50.0},
            ],
            "Safe Assets": [
                {"ticker": "GLDM", "weight": 20.0},
                {"ticker": "RSBT", "weight": 80.0},
            ],
        },
        "backtest": {
            "rebalance_policy": "Custom Drift Band",
            "drift_band_pct": 5.0,
            "trading_cost_pct": 0.10,
            "use_crisis_slippage": True,
            "crisis_slippage_extra_pct": 0.15,
        },
    },
    "High Growth 40/30 2-Tier Pure Vol (28% / 33%)": {
        "engine_mode": "2-Tier Pure Volatility (Full / Half / Safe)",
        "vol_basis": "Single Ticker",
        "vol_estimator": "Standard Rolling (Total)",
        "signal_ticker": "QQQ",
        "secondary_signal_ticker": "SPY",
        "signals": {
            "s2_vol_days": 20,
            "s2_vol_threshold": 28.0,
            "s2_tolerance_pct": 2.0,
            "s2_delay_days": 1,
            "s4_vol_days": 20,
            "s4_vol_threshold": 33.0,
            "s4_tolerance_pct": 2.0,
            "s4_delay_days": 1,
            "use_vix_overlay": False,
        },
        "allocations": {
            "Calm Bull": [
                {"ticker": "TQQQ", "weight": 40.0},
                {"ticker": "UPRO", "weight": 30.0},
                {"ticker": "GLDM", "weight": 10.0},
                {"ticker": "RSBT", "weight": 20.0},
            ],
            "Volatile Bull": [
                {"ticker": "TQQQ", "weight": 20.0},
                {"ticker": "UPRO", "weight": 15.0},
                {"ticker": "GLDM", "weight": 15.0},
                {"ticker": "RSBT", "weight": 50.0},
            ],
            "Safe Assets": [
                {"ticker": "GLDM", "weight": 20.0},
                {"ticker": "RSBT", "weight": 80.0},
            ],
        },
        "backtest": {
            "rebalance_policy": "Switch + 90-Day Quarterly",
            "trading_cost_pct": 0.05,
            "use_crisis_slippage": False,
        },
    },
    "Continuous 1/RV Scaling (Classic M&M Baseline)": {
        "engine_mode": "Continuous Inverse-Vol (Moreira & Muir)",
        "vol_basis": "Single Ticker",
        "vol_estimator": "Zero-Mean Rolling (Total)",
        "signal_ticker": "QQQ",
        "secondary_signal_ticker": "SPY",
        "signals": {
            "mm_vol_days": 22,
            "mm_scaling_formula": "1/RV (Inverse Volatility)",
            "mm_target_vol": 20.0,
            "mm_deadband_pct": 15.0,
            "mm_use_crisis_cutoff": False,
            "mm_crisis_vol": 40.0,
            "mm_delay_days": 1,
            "use_vix_overlay": False,
        },
        "allocations": {
            "Calm Bull": [
                {"ticker": "TQQQ", "weight": 25.0},
                {"ticker": "UPRO", "weight": 20.0},
                {"ticker": "GLDM", "weight": 25.0},
                {"ticker": "RSBT", "weight": 30.0},
            ],
            "Safe Assets": [
                {"ticker": "GLDM", "weight": 20.0},
                {"ticker": "RSBT", "weight": 80.0},
            ],
        },
        "backtest": {
            "rebalance_policy": "Switch + 90-Day Quarterly",
            "trading_cost_pct": 0.05,
            "use_crisis_slippage": False,
        },
    },
    "Classic 3-Regime Ladder (Original EMA + Vol)": {
        "engine_mode": "Classic 3-Regime Ladder (EMA + Vol)",
        "vol_basis": "Single Ticker",
        "vol_estimator": "Standard Rolling (Total)",
        "signal_ticker": "QQQ",
        "secondary_signal_ticker": "SPY",
        "signals": {
            "s1_ema_days": 100,
            "s1_tolerance_pct": 1.0,
            "s1_delay_days": 1,
            "s2_vol_days": 20,
            "s2_vol_threshold": 25.0,
            "s2_tolerance_pct": 2.0,
            "s2_delay_days": 1,
            "s4_vol_days": 20,
            "s4_vol_threshold": 32.0,
            "s4_tolerance_pct": 2.0,
            "s4_delay_days": 1,
            "use_s5": False,
            "use_vix_overlay": False,
        },
        "allocations": {
            "Calm Bull": [
                {"ticker": "TQQQ", "weight": 25.0},
                {"ticker": "UPRO", "weight": 20.0},
                {"ticker": "GLDM", "weight": 25.0},
                {"ticker": "RSBT", "weight": 30.0},
            ],
            "Volatile Bull": [
                {"ticker": "QLD", "weight": 25.0},
                {"ticker": "SPMO", "weight": 20.0},
                {"ticker": "GDE", "weight": 20.0},
                {"ticker": "RSBT", "weight": 35.0},
            ],
            "Safe Assets": [
                {"ticker": "GLDM", "weight": 20.0},
                {"ticker": "RSBT", "weight": 80.0},
            ],
        },
        "backtest": {
            "rebalance_policy": "Switch + 90-Day Quarterly",
            "trading_cost_pct": 0.05,
            "use_crisis_slippage": False,
        },
    },
}


def _base_signal_defaults(
    s0_th: float = 19.0,
    s2_th: float = 28.0,
    s4_th: float = 32.0,
    use_s5: bool = False,
    mm_target: float = 20.0,
) -> Dict:
    return {
        "s0_vol_days": 20,
        "s0_vol_threshold": s0_th,
        "s0_tolerance_pct": 1.5,
        "s0_delay_days": 1,
        "s1_ema_days": 100,
        "s1_tolerance_pct": 1.0,
        "s1_delay_days": 1,
        "s2_vol_days": 20,
        "s2_vol_threshold": s2_th,
        "s2_tolerance_pct": 2.0,
        "s2_delay_days": 1,
        "s4_vol_days": 20,
        "s4_vol_threshold": s4_th,
        "s4_tolerance_pct": 2.0,
        "s4_delay_days": 1,
        "use_s5": use_s5,
        "s5_vol_days": 5,
        "s5_vol_threshold": 28.0,
        "s5_tolerance_pct": 0.0,
        "s5_delay_days": 1,
        "mm_vol_days": 22,
        "mm_scaling_formula": "1/RV (Inverse Volatility)",
        "mm_target_vol": mm_target,
        "mm_deadband_pct": 15.0,
        "mm_use_crisis_cutoff": False,
        "mm_crisis_vol": 40.0,
        "mm_delay_days": 1,
        "ewma_span_days": 12,
        "dual_fast_days": 10,
        "dual_slow_days": 22,
        "dual_use_downside": True,
        "use_vix_overlay": False,
        "vix_inversion_exit": 1.00,
        "vix_exit_action": "Step Down One Tier",
        "vix_inversion_cap_pct": 50.0,
        "vix_enable_fast_reentry": True,
        "vix_contango_reentry": 0.95,
        "vix_reentry_max_vol": 45.0,
        "vix_delay_days": 1,
    }


def _base_backtest_defaults(
    benchmark: str = "SPY",
    start_date: str = "2001-01-01",
    rebalance_policy: str = "Switch + 90-Day Quarterly",
    use_crisis_slippage: bool = False,
    trading_cost_pct: float = 0.05,
) -> Dict:
    return {
        "starting_value": 10000.0,
        "start_date": start_date,
        "end_date": dt.date.today().isoformat(),
        "trading_frequency": "Daily",
        "weekly_offset": 4,
        "rebalance_policy": rebalance_policy,
        "drift_band_pct": 5.0,
        "annual_drag_pct": 0.05,
        "trading_cost_pct": float(trading_cost_pct),
        "use_crisis_slippage": use_crisis_slippage,
        "crisis_slippage_extra_pct": 0.15,
        "crisis_vol_trigger_pct": 30.0,
        "benchmark_ticker": benchmark,
        "rolling_years": 5,
        "recurring_cashflow": 0.0,
        "recurring_frequency": "Monthly",
        "one_time_cashflows": [],
    }


DEFAULT_CONFIG: Dict = {
    "ui_mode": "Simplified",
    "finnhub_api_key": "",
    "use_intraday_preview": False,
    "csv_merge_mode": "Stitch (Backfill older CSV + live Yahoo)",
    "strategies": {
        "lv_ladder": {
            "name": "Balanced Growth & Safety Switch",
            "technical_name": "Balanced Factor Core Binary S4 (20d Downside Semivariance < 34% +/- 2.0, 5% Drift Band)",
            "description": (
                "Binary S4 volatility-gated switch (25% TQQQ / 10% UPRO / 15% SPMO / 10% QUAL / 15% GLDM / "
                "25% RSBT when 20d QQQ Downside Semivariance < 34% +/- 2.0, else 20% GLDM / 80% RSBT) "
                "with 5% drift-band rebalancing and crisis-spread slippage."
            ),
            "engine_mode": "Binary S4 (Single Vol Gate)",
            "vol_basis": "Single Ticker",
            "vol_estimator": "Downside Semivariance (Rolling)",
            "signal_ticker": "QQQ",
            "secondary_signal_ticker": "SPY",
            "use_total_return": True,
            "signals": _base_signal_defaults(s0_th=19.0, s2_th=28.0, s4_th=34.0, use_s5=False, mm_target=20.0),
            "haa": _base_haa_defaults(),
            "allocations": {
                "Ultra-Calm": [
                    {"ticker": "TQQQ", "weight": 40.0},
                    {"ticker": "UPRO", "weight": 30.0},
                    {"ticker": "GLDM", "weight": 10.0},
                    {"ticker": "RSBT", "weight": 20.0},
                ],
                "Calm Bull": [
                    {"ticker": "TQQQ", "weight": 25.0},
                    {"ticker": "UPRO", "weight": 10.0},
                    {"ticker": "SPMO", "weight": 15.0},
                    {"ticker": "QUAL", "weight": 10.0},
                    {"ticker": "GLDM", "weight": 15.0},
                    {"ticker": "RSBT", "weight": 25.0},
                ],
                "Volatile Bull": [
                    {"ticker": "TQQQ", "weight": 20.0},
                    {"ticker": "UPRO", "weight": 15.0},
                    {"ticker": "GLDM", "weight": 15.0},
                    {"ticker": "RSBT", "weight": 50.0},
                ],
                "Safe Assets": [
                    {"ticker": "GLDM", "weight": 20.0},
                    {"ticker": "RSBT", "weight": 80.0},
                ],
            },
            "backtest": _base_backtest_defaults(
                benchmark="20% SSO, 80% SPY",
                start_date="1988-01-01",
                rebalance_policy="Custom Drift Band",
                use_crisis_slippage=True,
                trading_cost_pct=0.10,
            ),
            "live_account": {
                "account_value": 50000.0,
                "current_regime": "Calm Bull",
                "current_risk_on_pct": 100.0,
                "last_rebalance_date": dt.date.today().isoformat(),
                "current_shares": {},
            },
        },
        "mid_ladder": {
            "name": "High Growth Switch",
            "technical_name": "High Growth 40/30 Binary S4 (20d Downside Semivariance < 34% +/- 2.0, 5% Drift Band)",
            "description": (
                "Binary S4 volatility-gated switch (40% TQQQ / 30% UPRO / 10% GLDM / 20% RSBT when 20d QQQ "
                "Downside Semivariance < 34% +/- 2.0, else 20% GLDM / 80% RSBT) with 5% drift-band rebalancing "
                "and crisis-spread slippage."
            ),
            "engine_mode": "Binary S4 (Single Vol Gate)",
            "vol_basis": "Single Ticker",
            "vol_estimator": "Downside Semivariance (Rolling)",
            "signal_ticker": "QQQ",
            "secondary_signal_ticker": "SPY",
            "use_total_return": True,
            "signals": _base_signal_defaults(s0_th=19.0, s2_th=28.0, s4_th=34.0, use_s5=False, mm_target=20.0),
            "haa": _base_haa_defaults(),
            "allocations": {
                "Ultra-Calm": [
                    {"ticker": "TQQQ", "weight": 40.0},
                    {"ticker": "UPRO", "weight": 30.0},
                    {"ticker": "GLDM", "weight": 10.0},
                    {"ticker": "RSBT", "weight": 20.0},
                ],
                "Calm Bull": [
                    {"ticker": "TQQQ", "weight": 40.0},
                    {"ticker": "UPRO", "weight": 30.0},
                    {"ticker": "GLDM", "weight": 10.0},
                    {"ticker": "RSBT", "weight": 20.0},
                ],
                "Volatile Bull": [
                    {"ticker": "TQQQ", "weight": 20.0},
                    {"ticker": "UPRO", "weight": 15.0},
                    {"ticker": "GLDM", "weight": 15.0},
                    {"ticker": "RSBT", "weight": 50.0},
                ],
                "Safe Assets": [
                    {"ticker": "GLDM", "weight": 20.0},
                    {"ticker": "RSBT", "weight": 80.0},
                ],
            },
            "backtest": _base_backtest_defaults(
                benchmark="17% TQQQ, 13% UPRO, 40% QQQ, 30% SPY",
                start_date="1988-01-01",
                rebalance_policy="Custom Drift Band",
                use_crisis_slippage=True,
                trading_cost_pct=0.10,
            ),
            "live_account": {
                "account_value": 25000.0,
                "current_regime": "Calm Bull",
                "current_risk_on_pct": 100.0,
                "last_rebalance_date": dt.date.today().isoformat(),
                "current_shares": {},
            },
        },
        "aggressive_ladder": {
            "name": "Aggressive Tech Growth Switch",
            "technical_name": "Aggressive Tech 100% TQQQ Binary S4 (20d Downside Semivariance < 34% +/- 2.0, 5% Drift Band)",
            "description": (
                "High-octane Nasdaq Binary S4 switch (100% TQQQ when 20d QQQ Downside Semivariance "
                "< 34% +/- 2.0, else 80% RSBT / 20% GLDM) with 5% drift-band rebalancing "
                "and crisis-spread slippage."
            ),
            "engine_mode": "Binary S4 (Single Vol Gate)",
            "vol_basis": "Single Ticker",
            "vol_estimator": "Downside Semivariance (Rolling)",
            "signal_ticker": "QQQ",
            "secondary_signal_ticker": "SPY",
            "use_total_return": True,
            "signals": _base_signal_defaults(s0_th=19.0, s2_th=28.0, s4_th=34.0, use_s5=True, mm_target=18.0),
            "haa": _base_haa_defaults(),
            "allocations": {
                "Ultra-Calm": [{"ticker": "TQQQ", "weight": 100.0}],
                "Calm Bull": [{"ticker": "TQQQ", "weight": 100.0}],
                "Volatile Bull": [{"ticker": "QLD", "weight": 100.0}],
                "Safe Assets": [
                    {"ticker": "RSBT", "weight": 80.0},
                    {"ticker": "GLDM", "weight": 20.0},
                ],
            },
            "backtest": _base_backtest_defaults(
                benchmark="60% TQQQ, 40% QQQ",
                start_date="1988-01-01",
                rebalance_policy="Custom Drift Band",
                use_crisis_slippage=True,
                trading_cost_pct=0.10,
            ),
            "live_account": {
                "account_value": 25000.0,
                "current_regime": "Calm Bull",
                "current_risk_on_pct": 100.0,
                "last_rebalance_date": dt.date.today().isoformat(),
                "current_shares": {},
            },
        },
        "haa_lab": {
            "name": "HAA & Leveraged HAA Lab",
            "technical_name": "Hybrid Asset Allocation (TIP Canary / 13612U / 1x, 1.5x, 2x & Return-Stacked)",
            "description": (
                "Monthly Keller & Keuning Hybrid Asset Allocation evaluated on daily closes for apples-to-apples "
                "drawdown and UPI comparison against volatility-gated ladders. Switch between 1x HAA-Balanced, "
                "HAA-Simple, Return-Stacked HAA (RSST/RSSB/RSBT), 1.5x/2x synthetic leverage, or 2x ETF swaps."
            ),
            "engine_mode": "Hybrid Asset Allocation (HAA)",
            "vol_basis": "Single Ticker",
            "vol_estimator": "Standard Rolling (Total)",
            "signal_ticker": "TIP",
            "secondary_signal_ticker": "SPY",
            "use_total_return": True,
            "signals": _base_signal_defaults(),
            "haa": _base_haa_defaults(
                top_n=4,
                leverage_mode="1x Native Tickers (or Return-Stacked ETFs)",
                target_leverage=1.0,
            ),
            "allocations": {
                "Calm Bull": [{"ticker": "SPY", "weight": 100.0}],
                "Safe Assets": [
                    {"ticker": "IEF", "weight": 50.0},
                    {"ticker": "BIL", "weight": 50.0},
                ],
            },
            "backtest": _base_backtest_defaults("70% SPY, 30% IEF", start_date="2001-01-01"),
            "live_account": {
                "account_value": 50000.0,
                "current_regime": "Calm Bull",
                "current_risk_on_pct": 100.0,
                "last_rebalance_date": dt.date.today().isoformat(),
                "current_shares": {},
            },
        },
        "haa_light": {
            "name": "Light Monthly Rotation",
            "technical_name": "Light HAA-Balanced (50% HAA-Balanced / 50% Permanent PULS Ultra-Short Bond Floor)",
            "description": (
                "Lower-drawdown monthly rotation pairing a permanent 50% ultra-short investment-grade bond floor (PULS) "
                "with 50% classic HAA-Balanced (TIP canary + top 4 of 8 global asset classes) for gentler dips."
            ),
            "engine_mode": "Hybrid Asset Allocation (HAA)",
            "vol_basis": "Single Ticker",
            "vol_estimator": "Standard Rolling (Total)",
            "signal_ticker": "TIP",
            "secondary_signal_ticker": "SPY",
            "use_total_return": True,
            "signals": _base_signal_defaults(),
            "haa": _base_haa_defaults(
                top_n=4,
                leverage_mode="1x Native Tickers (or Return-Stacked ETFs)",
                target_leverage=1.0,
                cash_floor_pct=50.0,
                cash_floor_ticker="PULS",
            ),
            "allocations": {
                "Calm Bull": [{"ticker": "SPY", "weight": 50.0}, {"ticker": "PULS", "weight": 50.0}],
                "Safe Assets": [
                    {"ticker": "IEF", "weight": 50.0},
                    {"ticker": "PULS", "weight": 50.0},
                ],
            },
            "backtest": _base_backtest_defaults("30% SPY, 70% IEF", start_date="2001-01-01"),
            "live_account": {
                "account_value": 25000.0,
                "current_regime": "Calm Bull",
                "current_risk_on_pct": 50.0,
                "last_rebalance_date": dt.date.today().isoformat(),
                "current_shares": {},
            },
        },
    },
}


# =============================================================================
# CONFIGURATION PERSISTENCE & PRESET HELPERS
# =============================================================================
def deep_merge_defaults(defaults: Dict, loaded: Dict) -> Dict:
    """Recursively fill missing keys in a loaded config with defaults."""
    merged = copy.deepcopy(defaults)
    for k, v in loaded.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = deep_merge_defaults(merged[k], v)
        else:
            merged[k] = v
    return merged


def migrate_legacy_names(cfg: Dict) -> Dict:
    """Upgrade old technical strategy titles, rebalance names, and ensure HAA block exists."""
    for strat in cfg.get("strategies", {}).values():
        old_name = strat.get("name", "")
        if old_name in LEGACY_NAME_MAP:
            strat["name"] = LEGACY_NAME_MAP[old_name]
        bt = strat.get("backtest", {})
        if bt.get("rebalance_policy") == "5% Drift Band":
            bt["rebalance_policy"] = "Custom Drift Band"
            bt.setdefault("drift_band_pct", 5.0)
        if "haa" not in strat or not isinstance(strat["haa"], dict):
            strat["haa"] = _base_haa_defaults()
        else:
            strat["haa"].setdefault("cash_floor_pct", 0.0)
            strat["haa"].setdefault("cash_floor_ticker", "BIL")
    return cfg


def load_config() -> Dict:
    if is_cloud_mode():
        return copy.deepcopy(DEFAULT_CONFIG)
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            return migrate_legacy_names(deep_merge_defaults(DEFAULT_CONFIG, data))
        except Exception:
            return copy.deepcopy(DEFAULT_CONFIG)
    return copy.deepcopy(DEFAULT_CONFIG)


def save_config(cfg: Dict) -> Tuple[bool, str]:
    if is_cloud_mode():
        return (
            True,
            "Cloud Mode: Settings are active for this private session. Use Download Settings (.json) to keep them on your device.",
        )
    try:
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        return True, f"Saved configuration to {CONFIG_FILE}"
    except Exception as exc:
        return False, f"Failed to save configuration: {exc}"


def clear_strategy_widget_keys(strat_key: str) -> None:
    """Clear bound Streamlit widget keys so preset/reset values appear immediately."""
    prefix = f"{strat_key}_"
    for k in list(st.session_state.keys()):
        if k.startswith(prefix):
            del st.session_state[k]


def apply_preset_to_strategy(strat_key: str, preset_name: str) -> None:
    if preset_name not in STRATEGY_PRESETS:
        return
    preset = copy.deepcopy(STRATEGY_PRESETS[preset_name])
    strat = st.session_state["config"]["strategies"][strat_key]
    for field in [
        "engine_mode",
        "vol_basis",
        "vol_estimator",
        "signal_ticker",
        "secondary_signal_ticker",
    ]:
        if field in preset:
            strat[field] = preset[field]
    for sig_k, sig_v in preset.get("signals", {}).items():
        strat["signals"][sig_k] = sig_v
    if "haa" in preset:
        strat["haa"] = deep_merge_defaults(_base_haa_defaults(), preset["haa"])
    for reg_k, reg_rows in preset.get("allocations", {}).items():
        strat["allocations"][reg_k] = reg_rows
    for bt_k, bt_v in preset.get("backtest", {}).items():
        strat["backtest"][bt_k] = bt_v
    clear_strategy_widget_keys(strat_key)


def reset_strategy_to_default(strat_key: str) -> None:
    st.session_state["config"]["strategies"][strat_key] = copy.deepcopy(
        DEFAULT_CONFIG["strategies"][strat_key]
    )
    clear_strategy_widget_keys(strat_key)


def reset_all_to_defaults() -> None:
    st.session_state["config"] = copy.deepcopy(DEFAULT_CONFIG)
    for strat_key in DEFAULT_CONFIG["strategies"].keys():
        clear_strategy_widget_keys(strat_key)
    for k in ("sidebar_ui_mode_radio", "main_active_tab", "simple_selected_strat"):
        st.session_state.pop(k, None)
    if not is_cloud_mode():
        save_config(st.session_state["config"])


# =============================================================================
# PERMANENT LOCAL DATABASE (sim_csvs.7z + sim_csvs/*.csv -> sim_database.sqlite)
# =============================================================================
def _parse_dates_flexible(raw_series: pd.Series) -> pd.DatetimeIndex:
    numeric = pd.to_numeric(raw_series, errors="coerce")
    if numeric.notna().mean() > 0.8 and numeric.dropna().median() > 1e8:
        unit = "ms" if numeric.dropna().median() > 1e11 else "s"
        idx = pd.to_datetime(numeric, unit=unit, errors="coerce", utc=True)
        return idx.dt.tz_convert(None).dt.normalize()
    idx = pd.to_datetime(raw_series, errors="coerce", utc=True)
    return idx.dt.tz_convert(None).dt.normalize()


def _parse_single_csv_df(df: pd.DataFrame, raw_name: str) -> Tuple[Optional[str], Optional[pd.Series]]:
    if df is None or df.empty or len(df.columns) < 2:
        return None, None
    ticker = os.path.splitext(os.path.basename(raw_name))[0].strip().upper()
    if ticker in ("VIX", "VIX3M"):
        ticker = f"^{ticker}"
    date_col = next(
        (c for c in df.columns if any(k in c.lower() for k in ["date", "time", "timestamp"])),
        df.columns[0],
    )
    price_col = None
    for cand in [
        "adj close", "adjusted close", "adj_close", "close",
        "total return", "price", "value", "nav",
    ]:
        match = next((c for c in df.columns if c.lower().strip() == cand), None)
        if match is not None:
            price_col = match
            break
    if price_col is None:
        numeric_cols = [c for c in df.columns if c != date_col]
        price_col = numeric_cols[-1]
    dt_idx = _parse_dates_flexible(df[date_col])
    s = pd.Series(
        pd.to_numeric(df[price_col], errors="coerce").values,
        index=dt_idx,
        name=ticker,
    ).dropna()
    s = s[s.index.notna()].sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return (ticker, s) if not s.empty else (None, None)


def _init_sqlite_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS prices (
            ticker TEXT NOT NULL,
            dt TEXT NOT NULL,
            close REAL NOT NULL,
            PRIMARY KEY (ticker, dt)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS meta (
            ticker TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            mtime REAL NOT NULL,
            start_date TEXT NOT NULL,
            end_date TEXT NOT NULL,
            rows INTEGER NOT NULL
        )
        """
    )
    conn.commit()


def _extract_7z_archive(archive_path: str, dest_dir: str) -> Tuple[bool, str]:
    """Extract a .7z archive using py7zr or system 7z executable (Windows/Linux/macOS)."""
    os.makedirs(dest_dir, exist_ok=True)
    try:
        import py7zr  # type: ignore

        with py7zr.SevenZipFile(archive_path, mode="r") as zf:
            zf.extractall(path=dest_dir)
        return True, f"Extracted {os.path.basename(archive_path)} via py7zr."
    except ImportError:
        pass
    except Exception as exc:
        return False, f"py7zr extraction failed: {exc}"

    candidates = [
        shutil.which("7z"),
        shutil.which("7za"),
        r"C:\Program Files\7-Zip\7z.exe",
        r"C:\Program Files (x86)\7-Zip\7z.exe",
    ]
    exe = next((c for c in candidates if c and os.path.exists(c)), None)
    if exe:
        try:
            proc = subprocess.run(
                [exe, "x", "-y", f"-o{dest_dir}", archive_path],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if proc.returncode == 0:
                return True, f"Extracted {os.path.basename(archive_path)} via 7-Zip CLI."
            return False, f"7-Zip CLI error: {proc.stderr.strip() or proc.stdout.strip()}"
        except Exception as exc:
            return False, f"7-Zip CLI execution failed: {exc}"

    return False, (
        f"Found {os.path.basename(archive_path)} but neither `py7zr` nor 7-Zip CLI is installed. "
        "Install with `pip install py7zr` or extract the CSV files into the `sim_csvs/` folder."
    )


def save_series_to_permanent_db(
    series_map: Dict[str, pd.Series],
    source_label: str = "Local Import",
    db_path: str = SIM_SQLITE_DB,
) -> Tuple[bool, str]:
    """Persist one or more ticker price series permanently into sim_database.sqlite."""
    if is_cloud_mode():
        return False, "Cloud Mode keeps the shared database read-only. Use session CSV uploads instead."
    if not series_map:
        return False, "No valid series provided."
    try:
        conn = sqlite3.connect(db_path)
        _init_sqlite_schema(conn)
        now_ts = dt.datetime.now().timestamp()
        count = 0
        for ticker, s in series_map.items():
            clean = s.dropna().sort_index()
            clean = clean[~clean.index.duplicated(keep="last")]
            if clean.empty:
                continue
            rows = [
                (ticker, ts.strftime("%Y-%m-%d"), float(val))
                for ts, val in clean.items()
                if np.isfinite(val)
            ]
            if not rows:
                continue
            conn.execute("DELETE FROM prices WHERE ticker = ?", (ticker,))
            conn.executemany(
                "INSERT OR REPLACE INTO prices (ticker, dt, close) VALUES (?, ?, ?)",
                rows,
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO meta (ticker, source, mtime, start_date, end_date, rows)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    ticker,
                    source_label,
                    now_ts,
                    rows[0][1],
                    rows[-1][1],
                    len(rows),
                ),
            )
            count += 1
        conn.commit()
        conn.close()
        return True, f"Saved {count} ticker dataset(s) permanently into {db_path}."
    except Exception as exc:
        return False, f"Database save error: {exc}"


def import_archive_to_permanent_db(
    archive_bytes: bytes,
    filename: str,
    db_path: str = SIM_SQLITE_DB,
) -> Tuple[bool, str]:
    """Import an uploaded .7z or .zip archive of ticker CSVs permanently into SQLite and sim_csvs/."""
    if is_cloud_mode():
        return False, "Cloud Mode keeps the shared database read-only. Upload individual CSVs for your current session."
    lower = filename.lower()
    os.makedirs(SIM_CSV_DIR, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        arch_path = os.path.join(tmpdir, filename)
        with open(arch_path, "wb") as f:
            f.write(archive_bytes)
        extract_dir = os.path.join(tmpdir, "extracted")
        os.makedirs(extract_dir, exist_ok=True)

        if lower.endswith(".7z"):
            ok, msg = _extract_7z_archive(arch_path, extract_dir)
            if not ok:
                return False, msg
        elif lower.endswith(".zip"):
            try:
                with zipfile.ZipFile(arch_path, "r") as zf:
                    zf.extractall(extract_dir)
            except Exception as exc:
                return False, f"ZIP extraction failed: {exc}"
        else:
            return False, "Unsupported archive format. Upload a .7z or .zip file."

        imported: Dict[str, pd.Series] = {}
        for root, _, files in os.walk(extract_dir):
            for fn in files:
                if not fn.lower().endswith(".csv"):
                    continue
                src_csv = os.path.join(root, fn)
                dst_csv = os.path.join(SIM_CSV_DIR, fn)
                try:
                    shutil.copy2(src_csv, dst_csv)
                    df = pd.read_csv(dst_csv)
                    tkr, s = _parse_single_csv_df(df, fn)
                    if tkr and s is not None:
                        imported[tkr] = s
                except Exception:
                    continue

        if not imported:
            return False, f"No valid ticker CSV files found inside {filename}."
        ok, db_msg = save_series_to_permanent_db(
            imported, source_label=f"Archive ({filename})", db_path=db_path
        )
        return ok, f"{db_msg} Loaded: {', '.join(sorted(imported.keys()))}"


def _sync_local_sources_into_sqlite(
    csv_dir: str = SIM_CSV_DIR,
    archive_path: str = SIM_ARCHIVE_FILE,
    db_path: str = SIM_SQLITE_DB,
) -> List[str]:
    """Ensure sim_csvs.7z and sim_csvs/*.csv are ingested into sim_database.sqlite."""
    notes: List[str] = []
    conn = sqlite3.connect(db_path)
    _init_sqlite_schema(conn)

    cur = conn.execute("SELECT ticker, mtime FROM meta")
    existing_meta = {row[0]: float(row[1]) for row in cur.fetchall()}

    # Auto-extract sim_csvs.7z once if present and core tickers are not yet in DB or folder
    has_core_in_db = all(t in existing_meta for t in CORE_ARCHIVE_TICKERS)
    if os.path.exists(archive_path) and not has_core_in_db:
        ok, msg = _extract_7z_archive(archive_path, csv_dir)
        notes.append(msg)

    # Scan sim_csvs/ recursively for new or updated CSV files
    if os.path.isdir(csv_dir):
        for root, _, files in os.walk(csv_dir):
            for fn in sorted(files):
                if not fn.lower().endswith(".csv"):
                    continue
                fpath = os.path.join(root, fn)
                tkr_guess = os.path.splitext(fn)[0].strip().upper()
                if tkr_guess in ("VIX", "VIX3M"):
                    tkr_guess = f"^{tkr_guess}"
                try:
                    mtime = float(os.path.getmtime(fpath))
                    if tkr_guess in existing_meta and existing_meta[tkr_guess] >= (mtime - 1e-3):
                        continue
                    df = pd.read_csv(fpath)
                    tkr, s = _parse_single_csv_df(df, fn)
                    if not tkr or s is None or s.empty:
                        continue
                    rows = [
                        (tkr, ts.strftime("%Y-%m-%d"), float(val))
                        for ts, val in s.items()
                        if np.isfinite(val)
                    ]
                    if not rows:
                        continue
                    conn.execute("DELETE FROM prices WHERE ticker = ?", (tkr,))
                    conn.executemany(
                        "INSERT OR REPLACE INTO prices (ticker, dt, close) VALUES (?, ?, ?)",
                        rows,
                    )
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO meta (ticker, source, mtime, start_date, end_date, rows)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (tkr, f"Local DB ({fn})", mtime, rows[0][1], rows[-1][1], len(rows)),
                    )
                    existing_meta[tkr] = mtime
                except Exception as exc:
                    notes.append(f"Skipped {fn}: {exc}")

    conn.commit()
    conn.close()
    return notes


@st.cache_data(ttl=3600, max_entries=4, show_spinner=False)
def load_permanent_database(
    csv_dir: str = SIM_CSV_DIR,
    archive_path: str = SIM_ARCHIVE_FILE,
    db_path: str = SIM_SQLITE_DB,
) -> Tuple[Dict[str, pd.Series], Dict]:
    """Load permanently stored historical ticker datasets (read-only in Cloud Mode)."""
    cloud = is_cloud_mode()
    notes: List[str] = []
    if not cloud:
        notes = _sync_local_sources_into_sqlite(
            csv_dir=csv_dir, archive_path=archive_path, db_path=db_path
        )

    out: Dict[str, pd.Series] = {}
    meta_rows: List[Dict] = []

    if not os.path.exists(db_path):
        # In Cloud Mode, fall back to read-only CSV scan if sim_csvs/ was bundled instead of SQLite
        if cloud and os.path.isdir(csv_dir):
            for root, _, files in os.walk(csv_dir):
                for fn in sorted(files):
                    if not fn.lower().endswith(".csv"):
                        continue
                    try:
                        df_c = pd.read_csv(os.path.join(root, fn))
                        tkr, s = _parse_single_csv_df(df_c, fn)
                        if tkr and s is not None and not s.empty:
                            out[tkr] = s
                            meta_rows.append(
                                {
                                    "ticker": tkr,
                                    "source": f"Bundled CSV ({fn})",
                                    "start_date": s.index[0].strftime("%Y-%m-%d"),
                                    "end_date": s.index[-1].strftime("%Y-%m-%d"),
                                    "rows": int(len(s)),
                                }
                            )
                    except Exception:
                        continue
        return out, {"notes": notes, "meta": meta_rows}

    try:
        if cloud:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        else:
            conn = sqlite3.connect(db_path)
            _init_sqlite_schema(conn)
        m_df = pd.read_sql_query(
            "SELECT ticker, source, start_date, end_date, rows FROM meta ORDER BY ticker",
            conn,
        )
        p_df = pd.read_sql_query("SELECT ticker, dt, close FROM prices ORDER BY ticker, dt", conn)
        conn.close()

        if not p_df.empty:
            p_df["dt"] = pd.to_datetime(p_df["dt"])
            for tkr, grp in p_df.groupby("ticker", sort=False):
                s = pd.Series(grp["close"].to_numpy(dtype=float), index=grp["dt"], name=str(tkr))
                s = s[~s.index.duplicated(keep="last")].sort_index()
                if not s.empty:
                    out[str(tkr)] = s

        if not m_df.empty:
            meta_rows = m_df.to_dict(orient="records")
    except Exception as exc:
        notes.append(f"SQLite load warning: {exc}")

    return out, {"notes": notes, "meta": meta_rows}


def merge_csv_layers(
    permanent_map: Dict[str, pd.Series],
    uploaded_map: Dict[str, pd.Series],
) -> Dict[str, pd.Series]:
    """Combine permanent local database datasets with session-uploaded CSV overrides."""
    merged = dict(permanent_map)
    merged.update(uploaded_map)
    return merged


# =============================================================================
# LIVE MARKET DATA, CSV BACKFILL STITCHING & FINNHUB QUOTES
# =============================================================================
def collect_required_tickers(strat_cfg: Dict) -> List[str]:
    engine_mode = strat_cfg.get("engine_mode", ENGINE_MODES[0])
    bench_raw = strat_cfg["backtest"].get("benchmark_ticker", "SPY")
    bench_weights, _ = parse_benchmark_spec(bench_raw)
    tickers = set(bench_weights.keys())

    if is_haa_mode(engine_mode):
        haa_cfg = strat_cfg.get("haa", _base_haa_defaults())
        canary = str(haa_cfg.get("canary_ticker", "TIP")).strip().upper()
        if canary:
            tickers.add(canary)
        use_2x_map = haa_cfg.get("leverage_mode") == "2x Leveraged ETF Mapping (Auto-Swap)"
        for row in haa_cfg.get("offensive_universe", []):
            t = str(row.get("ticker", "")).strip().upper()
            if t:
                tickers.add(t)
            if use_2x_map:
                t2 = str(row.get("lev2x_ticker", "")).strip().upper()
                if t2:
                    tickers.add(t2)
        for row in haa_cfg.get("defensive_universe", []):
            t = str(row.get("ticker", "")).strip().upper()
            if t:
                tickers.add(t)
        # Include permanent cash floor ticker when configured
        if float(haa_cfg.get("cash_floor_pct", 0.0)) > 0.0:
            cf_t = str(haa_cfg.get("cash_floor_ticker", "BIL")).strip().upper()
            if cf_t:
                tickers.add(cf_t)
        # Include BIL for financing benchmark when synthetic leverage is enabled
        if haa_cfg.get("leverage_mode") == "Synthetic Target Leverage (Daily Reset - Financing)":
            tickers.add("BIL")
        return sorted(t for t in tickers if t)

    tickers.add(strat_cfg["signal_ticker"].strip().upper())
    if strat_cfg.get("vol_basis") == "50/50 Blended (Signal + Secondary)":
        sec = strat_cfg.get("secondary_signal_ticker", "SPY").strip().upper()
        if sec:
            tickers.add(sec)
    if strat_cfg.get("signals", {}).get("use_vix_overlay", False):
        tickers.add("^VIX")
        tickers.add("^VIX3M")
    active_regs = get_active_regimes(engine_mode)
    for reg_name in active_regs:
        for row in strat_cfg["allocations"].get(reg_name, []):
            t = row["ticker"].strip().upper()
            if t and abs(float(row["weight"])) > 1e-9:
                tickers.add(t)
    return sorted(t for t in tickers if t)


def collect_all_strategy_tickers(cfg: Dict) -> List[str]:
    all_t = set()
    for strat_cfg in cfg.get("strategies", {}).values():
        all_t.update(collect_required_tickers(strat_cfg))
    return sorted(all_t)


def parse_uploaded_csvs(uploaded_files) -> Dict[str, pd.Series]:
    """Parse user-uploaded daily CSV histories named by ticker (e.g., RSBT.csv, VIX.csv)."""
    parsed: Dict[str, pd.Series] = {}
    if not uploaded_files:
        return parsed
    for uf in uploaded_files:
        try:
            df = pd.read_csv(uf)
            tkr, s = _parse_single_csv_df(df, uf.name)
            if tkr and s is not None:
                parsed[tkr] = s
        except Exception as exc:
            st.sidebar.warning(f"Could not parse CSV {uf.name}: {exc}")
    return parsed


@st.cache_data(ttl=3600, max_entries=32, show_spinner=False)
def fetch_yahoo_history(
    tickers_tuple: Tuple[str, ...],
    use_total_return: bool = True,
    period: str = "max",
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Fetch real daily historical close prices via yfinance."""
    tickers = [t for t in tickers_tuple if t]
    if not tickers:
        return pd.DataFrame(), {}

    try:
        raw = yf.download(
            tickers=tickers,
            period=period,
            interval="1d",
            auto_adjust=use_total_return,
            progress=False,
            threads=True,
            group_by="ticker",
        )
    except Exception as exc:
        return pd.DataFrame(), {t: f"Yahoo download error: {exc}" for t in tickers}

    series_map: Dict[str, pd.Series] = {}
    errors: Dict[str, str] = {}

    if raw is None or raw.empty:
        return pd.DataFrame(), {t: "No data returned from Yahoo Finance." for t in tickers}

    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = set(raw.columns.get_level_values(0))
        lvl1 = set(raw.columns.get_level_values(1))
        for t in tickers:
            s = None
            if t in lvl0:
                sub = raw[t]
                col = "Close" if "Close" in sub.columns else ("Adj Close" if "Adj Close" in sub.columns else sub.columns[0])
                s = sub[col].dropna()
            elif t in lvl1:
                col_key = "Close" if "Close" in lvl0 else ("Adj Close" if "Adj Close" in lvl0 else list(lvl0)[0])
                s = raw[col_key][t].dropna()
            if s is not None and not s.empty:
                series_map[t] = s
            else:
                errors[t] = "Ticker not found or empty series."
    else:
        col = "Close" if "Close" in raw.columns else ("Adj Close" if "Adj Close" in raw.columns else raw.columns[0])
        s = raw[col].dropna()
        if not s.empty:
            series_map[tickers[0]] = s
        else:
            errors[tickers[0]] = "Empty price series."

    if not series_map:
        return pd.DataFrame(), errors

    df = pd.DataFrame(series_map)
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df, errors


def stitch_csv_with_yahoo(
    csv_series: pd.Series,
    yf_series: Optional[pd.Series],
    merge_mode: str,
    is_level_index: bool = False,
) -> Tuple[pd.Series, str]:
    """Ratio-scale older CSV history onto Yahoo Finance at the overlap boundary."""
    csv_s = csv_series.dropna().sort_index()
    if yf_series is None or yf_series.dropna().empty:
        return csv_s, "Local DB / CSV Only"

    yf_s = yf_series.dropna().sort_index()
    if merge_mode.startswith("Override"):
        return csv_s, "Local DB / CSV Override"

    yf_start = yf_s.index[0]
    older_csv = csv_s[csv_s.index < yf_start]
    if older_csv.empty:
        return yf_s, "Yahoo Live (DB not older)"

    if is_level_index:
        combined = pd.concat([older_csv, yf_s]).sort_index()
        combined = combined[~combined.index.duplicated(keep="last")]
        return combined, f"Stitched Levels (DB < {yf_start.strftime('%Y-%m-%d')} + Yahoo)"

    overlap = csv_s[csv_s.index >= yf_start]
    if not overlap.empty and (overlap.index[0] - yf_start).days <= 7:
        anchor_csv_dt = overlap.index[0]
        anchor_yf_idx = yf_s.index.get_indexer([anchor_csv_dt], method="nearest")[0]
        anchor_yf_dt = yf_s.index[anchor_yf_idx]
        csv_val = float(csv_s.loc[anchor_csv_dt])
        yf_val = float(yf_s.loc[anchor_yf_dt])
    else:
        csv_val = float(older_csv.iloc[-1])
        yf_val = float(yf_s.iloc[0])

    if csv_val > 0 and yf_val > 0:
        scale = yf_val / csv_val
        combined = pd.concat([older_csv * scale, yf_s]).sort_index()
    else:
        combined = pd.concat([older_csv, yf_s]).sort_index()

    combined = combined[~combined.index.duplicated(keep="last")]
    return combined, f"Stitched (DB < {yf_start.strftime('%Y-%m-%d')} + Yahoo)"


@st.cache_data(ttl=60, max_entries=100, show_spinner=False)
def fetch_finnhub_quote(ticker: str, api_key: str) -> Optional[Dict]:
    """Fetch real-time live quote from Finnhub /quote endpoint (skips ^ index symbols)."""
    if not api_key or not ticker or ticker.startswith("^"):
        return None
    try:
        resp = requests.get(
            "https://finnhub.io/api/v1/quote",
            params={"symbol": ticker.upper(), "token": api_key.strip()},
            timeout=6,
        )
        if resp.status_code != 200:
            return None
        payload = resp.json()
        if payload and payload.get("c", 0) and payload["c"] > 0:
            return {
                "price": float(payload["c"]),
                "prev_close": float(payload.get("pc", 0.0)),
                "change_pct": float(payload.get("dp", 0.0)),
                "timestamp": payload.get("t", 0),
                "source": "Finnhub",
            }
    except Exception:
        return None
    return None


def get_merged_prices_for_tickers(
    tickers: List[str],
    use_total_return: bool,
    csv_overrides: Dict[str, pd.Series],
    csv_merge_mode: str = "Stitch (Backfill older CSV + live Yahoo)",
    finnhub_key: str = "",
    include_intraday_preview: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, str], Dict[str, Dict], pd.DataFrame]:
    """Combine Yahoo Finance histories, permanent DB + CSV stitching, and optional Finnhub quotes."""
    req_tickers = sorted(set(t.strip().upper() for t in tickers if t))
    yahoo_fetch = [
        t for t in req_tickers
        if not (t in csv_overrides and csv_merge_mode.startswith("Override"))
    ]
    yf_df, yf_errors = fetch_yahoo_history(
        tuple(yahoo_fetch), use_total_return=use_total_return
    )

    merged_cols: Dict[str, pd.Series] = {}
    sources: Dict[str, str] = {}
    errors: Dict[str, str] = {}

    for t in req_tickers:
        yf_s = yf_df[t].dropna() if (not yf_df.empty and t in yf_df.columns) else None
        is_lvl = t.startswith("^")
        if t in csv_overrides:
            s_out, src_label = stitch_csv_with_yahoo(
                csv_overrides[t], yf_s, csv_merge_mode, is_level_index=is_lvl
            )
            merged_cols[t] = s_out
            sources[t] = src_label
        elif yf_s is not None and not yf_s.empty:
            merged_cols[t] = yf_s
            sources[t] = "Yahoo Finance"
        else:
            errors[t] = yf_errors.get(t, "Missing data.")

    if not merged_cols:
        return pd.DataFrame(), errors, {}, pd.DataFrame()

    df = pd.DataFrame(merged_cols).sort_index()
    df = df[~df.index.duplicated(keep="last")]

    live_quotes: Dict[str, Dict] = {}
    if finnhub_key:
        for t in req_tickers:
            q = fetch_finnhub_quote(t, finnhub_key)
            if q:
                live_quotes[t] = q

    if include_intraday_preview and live_quotes and not df.empty:
        today_ts = pd.Timestamp(dt.date.today())
        if today_ts not in df.index and dt.date.today().weekday() < 5:
            new_row = df.iloc[-1].copy()
            updated_any = False
            for t, q in live_quotes.items():
                if t in new_row.index:
                    new_row[t] = q["price"]
                    updated_any = True
            if updated_any:
                df.loc[today_ts] = new_row

    cov_rows = []
    for t in req_tickers:
        if t in df.columns and not df[t].dropna().empty:
            s = df[t].dropna()
            cov_rows.append(
                {
                    "Ticker": t,
                    "Source": sources.get(t, "Yahoo Finance"),
                    "Start Date": s.index[0].strftime("%Y-%m-%d"),
                    "End Date": s.index[-1].strftime("%Y-%m-%d"),
                    "Trading Days": int(len(s)),
                }
            )
        else:
            cov_rows.append(
                {
                    "Ticker": t,
                    "Source": "MISSING",
                    "Start Date": "-",
                    "End Date": "-",
                    "Trading Days": 0,
                }
            )
    coverage_df = pd.DataFrame(cov_rows)
    return df, errors, live_quotes, coverage_df


def get_merged_prices(
    strat_cfg: Dict,
    csv_overrides: Dict[str, pd.Series],
    csv_merge_mode: str = "Stitch (Backfill older CSV + live Yahoo)",
    finnhub_key: str = "",
    include_intraday_preview: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, str], Dict[str, Dict], pd.DataFrame]:
    tickers = collect_required_tickers(strat_cfg)
    return get_merged_prices_for_tickers(
        tickers=tickers,
        use_total_return=bool(strat_cfg.get("use_total_return", True)),
        csv_overrides=csv_overrides,
        csv_merge_mode=csv_merge_mode,
        finnhub_key=finnhub_key,
        include_intraday_preview=include_intraday_preview,
    )


def latest_ticker_price(
    ticker: str, prices_df: pd.DataFrame, live_quotes: Dict[str, Dict]
) -> Tuple[Optional[float], str]:
    """Return latest real price and source label (Finnhub Live or Yahoo Close)."""
    t = ticker.strip().upper()
    if t in live_quotes and live_quotes[t].get("price", 0) > 0:
        return float(live_quotes[t]["price"]), "Finnhub Live"
    if t in prices_df.columns:
        s = prices_df[t].dropna()
        if not s.empty:
            return float(s.iloc[-1]), f"Close {s.index[-1].strftime('%Y-%m-%d')}"
    return None, "Unavailable"