from collections.abc import Mapping
import copy
import csv
import datetime as dt
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time
import zipfile
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
if os.environ.get("TPL_CLI_MODE") == "1":
    st = None
else:
    try:
        import streamlit as st
    except ImportError:
        st = None


def _has_streamlit_runtime() -> bool:
    """Return True only when executing inside an active Streamlit server runtime."""
    if st is None:
        return False
    try:
        from streamlit.runtime import exists as _st_runtime_exists

        return bool(_st_runtime_exists())
    except Exception:
        return False


def _cache_data_if_runtime(*d_args, **d_kwargs):
    """Use st.cache_data in Streamlit; avoid noisy MemoryCacheStorageManager warnings in CLI/workers."""
    if _has_streamlit_runtime():
        return st.cache_data(*d_args, **d_kwargs)
    return lambda fn: fn


def _cache_resource_if_runtime(*d_args, **d_kwargs):
    """Use st.cache_resource in Streamlit; use a clean process singleton in CLI/workers."""
    if _has_streamlit_runtime():
        return st.cache_resource(*d_args, **d_kwargs)

    def _decorator(fn):
        _holder = {}

        def _wrapped(*f_args, **f_kwargs):
            if "value" not in _holder:
                _holder["value"] = fn(*f_args, **f_kwargs)
            return _holder["value"]

        return _wrapped

    return _decorator
import yfinance as yf

APP_VERSION = "0.3"
CONFIG_FILE = "ladder_config.json"
SIM_CSV_DIR = "sim_csvs"
SIM_ARCHIVE_FILE = "sim_csvs.7z"
SIM_SQLITE_DB = "sim_database.sqlite"
CORE_ARCHIVE_TICKERS = ("GLDM", "QQQ", "QUAL", "RSBT", "SPMO", "TQQQ", "UPRO")
MAX_CLOUD_OPT_COMBOS = 1000

STRATEGY_LAB_GROUPS: Dict[str, List[str]] = {
    "Neutrino Quant v1.0.6 (T0-T4)": ["nq_t0", "nq_t1", "nq_t2", "nq_t3", "nq_t4"],
    "Volatility Switches": ["mid_ladder", "mid_ladder_adaptive", "lv_ladder", "aggressive_ladder"],
    "Monthly Rotations": ["haa_lab", "haa_light", "factor_real9", "baa_g12", "vaa_g4", "gem_adm"],
    "Trend & Risk-Parity": ["sma_trend", "aaa_mv", "civ_rbe"],
    "Disc #172 Challengers": ["disc172_full", "disc172_m2_only", "disc172_zero_signal"],

}

CORE_COMPARE_KEYS: Tuple[str, ...] = (
    "nq_t0",
    "nq_t1",
    "nq_t2",
    "nq_t3",
    "nq_t4",
    "haa_lab",
    "haa_light",
)

META_REBALANCE_POLICIES: List[str] = [
    "Quarterly (90-Day)",
    "Monthly (Month-End, 5% Drift Band)",
    "Monthly (Month-End)",
    "5% Sleeve Drift Band",
    "10% Sleeve Drift Band",
    "Buy & Hold (No Meta-Rebalance)",
]

META_STATIC_TICKERS: List[str] = [
    "SPY",
    "QQQ",
    "GDE",
    "RSSB",
    "RSST",
    "RSBT",
    "GLDM",
    "IEF",
    "TLT",
    "PULS",
    "SGOV",
    "UBIL.U",
    "BIL",
    "VT",
    "VTI",
]


def get_strategy_group_name(strat_key: str) -> str:
    for grp_name, keys in STRATEGY_LAB_GROUPS.items():
        if strat_key in keys:
            return grp_name
    return "Custom"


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

    if st is not None and _has_streamlit_runtime():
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
    "Adaptive Dual-Sleeve Vol Switch (HGS-A)",
    "2-Tier Pure Volatility (Full / Half / Safe)",
    "4-Tier Unified Volatility (M&M Quintiles)",
    "Continuous Inverse-Vol (Moreira & Muir)",
    "Continuous Inverse-Vol Risk Budgeter (CIV-RBE)",
    "Classic 3-Regime Ladder (EMA + Vol)",
    "Hybrid Asset Allocation (HAA)",
    "Trend-Only SMA / Dual-SMA Switch",
    "Bold Asset Allocation (BAA-G12)",
    "Vigilant Asset Allocation (VAA-G4)",
    "Global / Accelerated Dual Momentum (GEM/ADM)",
    "Adaptive Asset Allocation (AAA)",
    "Discovery #172 Adaptive Switch",
    "Neutrino Quant v1.0.6",
]

HGSA_EQUITY_WEIGHT_MODES = [
    "Static (Base Weights)",
    "Inverse Vol (QQQ/SPY)",
    "Downside Inverse Vol (QQQ/SPY)",
]

HGSA_DEF_VALVE_MODES = [
    "Off",
    "IEF / SHY > SMA (Daily)",
    "IEF vs BIL 13612U > 0 (Monthly)",
]

HGSA_DEF_VALVE_SCOPES = [
    "Safe Assets & Partial Defense",
    "Safe Assets Only",
    "All Regimes",
]

HGSA_CREDIT_THROTTLE_MODES = [
    "Off",
    "HYG/IEF 13612U -> 2x (QLD/SSO)",
]

MONTHLY_ROTATION_MODES = (
    "Hybrid Asset Allocation (HAA)",
    "Bold Asset Allocation (BAA-G12)",
    "Vigilant Asset Allocation (VAA-G4)",
    "Global / Accelerated Dual Momentum (GEM/ADM)",
    "Adaptive Asset Allocation (AAA)",
)

SMA_MODE_OPTIONS = [
    "Single SMA (Price > SMA)",
    "Dual SMA (Fast SMA > Slow SMA)",
]

CREDIT_CANARY_MODES = [
    "Off",
    "Strict AND Gate (Canary & HYG/IEF)",
    "50/50 Split Canary (Canary + HYG/IEF)",
    "Replace Canary with HYG/IEF",
]

CREDIT_CANARY_SIGNALS = [
    "13612U Momentum > 0",
    "13612W Momentum > 0",
    "Above 126d SMA",
]

IEF_SHY_VETO_METHODS = [
    "Above 126d SMA",
    "6M Excess Return > 0",
]

IEF_SHY_VETO_SCOPES = [
    "IEF Only (Standard)",
    "All Duration Bonds (IEF, TLT, AGG, LQD)",
]

MONTHLY_SCORE_METHODS = [
    "13612U",
    "13612W",
    "SMA12 Ratio",
    "Lookback Avg",
]

AAA_WEIGHTING_METHODS = [
    "Equal Weight",
    "Minimum Variance",
    "Inverse Volatility",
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


def is_monthly_rotation_mode(engine_mode: str) -> bool:
    return engine_mode in MONTHLY_ROTATION_MODES


def is_haa_mode(engine_mode: str) -> bool:
    return is_monthly_rotation_mode(engine_mode)


def is_hgsa_mode(engine_mode: str) -> bool:
    return engine_mode == "Adaptive Dual-Sleeve Vol Switch (HGS-A)"

def is_disc172_mode(engine_mode: str) -> bool:
    return engine_mode == "Discovery #172 Adaptive Switch"


def _base_disc172_defaults() -> Dict:
    from disc172_engine import base_disc172_defaults
    return base_disc172_defaults()


def is_v106_mode(engine_mode: str) -> bool:
    return engine_mode == "Neutrino Quant v1.0.6"


def _base_v106_defaults(tier_key: str = "T2", idle_cash_ticker: str = "SGOV") -> Dict:
    from v106_engine import base_v106_defaults
    return base_v106_defaults(tier_key=tier_key, idle_cash_ticker=idle_cash_ticker)

def is_civ_rbe_mode(engine_mode: str) -> bool:
    return engine_mode == "Continuous Inverse-Vol Risk Budgeter (CIV-RBE)"

def get_active_regimes(engine_mode: str) -> List[str]:
    if is_monthly_rotation_mode(engine_mode):
        return ["Calm Bull", "Safe Assets"]
    if engine_mode in (
        "Binary S4 (Single Vol Gate)",
        "Continuous Inverse-Vol (Moreira & Muir)",
        "Continuous Inverse-Vol Risk Budgeter (CIV-RBE)",
        "Discovery #172 Adaptive Switch",
        "Trend-Only SMA / Dual-SMA Switch",
    ):
        return ["Calm Bull", "Safe Assets"]
    if engine_mode == "4-Tier Unified Volatility (M&M Quintiles)":
        return ["Ultra-Calm", "Calm Bull", "Volatile Bull", "Safe Assets"]
    return ["Calm Bull", "Volatile Bull", "Safe Assets"]


def get_regime_display_label(regime: str, engine_mode: str) -> str:
    if is_v106_mode(engine_mode):
        return {
            "Calm Bull": "v1.0.6 Active Risk-On",
            "Volatile Bull": "v1.0.6 Moderated / Split",
            "Safe Assets": "v1.0.6 Defensive / Cash Sweep",
        }.get(regime, regime)
    if is_disc172_mode(engine_mode):
        return {
            "Calm Bull": "Disc #172 RISK_ON (70% Off / 30% Def)",
            "Safe Assets": "Disc #172 SAFE (100% Def / SPAXX)",
        }.get(regime, regime)
    if is_civ_rbe_mode(engine_mode):
        return {
            "Calm Bull": "CIV-RBE Active Risk-Scaled",
            "Safe Assets": "CIV-RBE Defensive Floor",
        }.get(regime, regime)

    if is_hgsa_mode(engine_mode):
        return {
            "Calm Bull": "Full Risk-On (Both Sleeves Calm)",
            "Volatile Bull": "Half-Throttle (Single Sleeve Calm)",
            "Safe Assets": "Safe Assets (Both Sleeves Stressed)",
        }.get(regime, regime)
    if engine_mode == "Bold Asset Allocation (BAA-G12)":
        return {
            "Calm Bull": "BAA Offensive (Risk-On)",
            "Safe Assets": "BAA Defensive (Risk-Off)",
        }.get(regime, regime)
    if engine_mode == "Vigilant Asset Allocation (VAA-G4)":
        return {
            "Calm Bull": "VAA Offensive (All Canaries Positive)",
            "Safe Assets": "VAA Defensive (Breadth Alert)",
        }.get(regime, regime)
    if engine_mode == "Global / Accelerated Dual Momentum (GEM/ADM)":
        return {
            "Calm Bull": "Dual Momentum Equity (Risk-On)",
            "Safe Assets": "Dual Momentum Bonds/Cash (Risk-Off)",
        }.get(regime, regime)
    if engine_mode == "Adaptive Asset Allocation (AAA)":
        return {
            "Calm Bull": "AAA Momentum + Risk-Weighted",
            "Safe Assets": "AAA Defensive Fallback",
        }.get(regime, regime)
    if engine_mode == "Trend-Only SMA / Dual-SMA Switch":
        return {
            "Calm Bull": "Trend Risk-On (Above SMA)",
            "Safe Assets": "Defensive (Below SMA)",
        }.get(regime, regime)
    if is_monthly_rotation_mode(engine_mode):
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


def _default_factor_real9_offensive_universe() -> List[Dict]:
    return [
        {"ticker": "SPMO", "lev2x_ticker": "SPMO", "label": "US Momentum"},
        {"ticker": "QUAL", "lev2x_ticker": "QUAL", "label": "US Quality"},
        {"ticker": "QQQ", "lev2x_ticker": "QLD", "label": "Nasdaq-100"},
        {"ticker": "IWM", "lev2x_ticker": "UWM", "label": "US Small Cap"},
        {"ticker": "EFA", "lev2x_ticker": "EFO", "label": "Intl Developed"},
        {"ticker": "EEM", "lev2x_ticker": "EET", "label": "Emerging Markets"},
        {"ticker": "GLDM", "lev2x_ticker": "GLDM", "label": "Gold"},
        {"ticker": "DBC", "lev2x_ticker": "DBC", "label": "Commodities"},
        {"ticker": "TLT", "lev2x_ticker": "EDV", "label": "Long Treasuries"},
    ]


def _default_factor_real9_defensive_universe() -> List[Dict]:
    return [
        {"ticker": "TLT", "label": "Long Treasuries"},
        {"ticker": "IEF", "label": "Interm Treasuries"},
        {"ticker": "PULS", "label": "Ultra-Short IG Bond"},
    ]


def _default_baa_g12_offensive_universe() -> List[Dict]:
    return [
        {"ticker": "SPY", "lev2x_ticker": "SSO", "label": "US Large Cap"},
        {"ticker": "QQQ", "lev2x_ticker": "QLD", "label": "Nasdaq-100"},
        {"ticker": "IWM", "lev2x_ticker": "UWM", "label": "US Small Cap"},
        {"ticker": "VGK", "lev2x_ticker": "VGK", "label": "Europe Equities"},
        {"ticker": "EWJ", "lev2x_ticker": "EWJ", "label": "Japan Equities"},
        {"ticker": "EEM", "lev2x_ticker": "EET", "label": "Emerging Markets"},
        {"ticker": "VNQ", "lev2x_ticker": "URE", "label": "US REITs"},
        {"ticker": "DBC", "lev2x_ticker": "DBC", "label": "Commodities"},
        {"ticker": "GLDM", "lev2x_ticker": "GLDM", "label": "Gold"},
        {"ticker": "TLT", "lev2x_ticker": "UBT", "label": "Long Treasuries"},
        {"ticker": "HYG", "lev2x_ticker": "HYG", "label": "High-Yield Corp"},
        {"ticker": "LQD", "lev2x_ticker": "LQD", "label": "IG Corporate"},
    ]


def _default_baa_defensive_universe() -> List[Dict]:
    return [
        {"ticker": "TIP", "label": "TIPS"},
        {"ticker": "DBC", "label": "Commodities"},
        {"ticker": "BIL", "label": "T-Bills (Cash)"},
        {"ticker": "IEF", "label": "Interm Treasuries"},
        {"ticker": "TLT", "label": "Long Treasuries"},
        {"ticker": "LQD", "label": "IG Corporate"},
        {"ticker": "AGG", "label": "US Aggregate Bond"},
    ]


def _default_vaa_g4_offensive_universe() -> List[Dict]:
    return [
        {"ticker": "SPY", "lev2x_ticker": "SSO", "label": "US Large Cap"},
        {"ticker": "EFA", "lev2x_ticker": "EFO", "label": "Intl Developed"},
        {"ticker": "EEM", "lev2x_ticker": "EET", "label": "Emerging Markets"},
        {"ticker": "AGG", "lev2x_ticker": "AGG", "label": "US Aggregate Bond"},
    ]


def _default_vaa_g4_defensive_universe() -> List[Dict]:
    return [
        {"ticker": "LQD", "label": "IG Corporate"},
        {"ticker": "IEF", "label": "Interm Treasuries"},
        {"ticker": "SHY", "label": "Short Treasuries"},
    ]


def _default_gem_offensive_universe() -> List[Dict]:
    return [
        {"ticker": "SPY", "lev2x_ticker": "SSO", "label": "US Large Cap"},
        {"ticker": "EFA", "lev2x_ticker": "EFO", "label": "Intl Developed"},
    ]


def _default_adm_offensive_universe() -> List[Dict]:
    return [
        {"ticker": "SPY", "lev2x_ticker": "SSO", "label": "US Large Cap"},
        {"ticker": "SCZ", "lev2x_ticker": "SCZ", "label": "Intl Small Cap"},
    ]


def _default_aaa_universe() -> List[Dict]:
    return [
        {"ticker": "SPY", "lev2x_ticker": "SSO", "label": "US Large Cap"},
        {"ticker": "VGK", "lev2x_ticker": "VGK", "label": "Europe Equities"},
        {"ticker": "EWJ", "lev2x_ticker": "EWJ", "label": "Japan Equities"},
        {"ticker": "EEM", "lev2x_ticker": "EET", "label": "Emerging Markets"},
        {"ticker": "VNQ", "lev2x_ticker": "URE", "label": "US REITs"},
        {"ticker": "GLDM", "lev2x_ticker": "GLDM", "label": "Gold"},
        {"ticker": "DBC", "lev2x_ticker": "DBC", "label": "Commodities"},
        {"ticker": "TLT", "lev2x_ticker": "UBT", "label": "Long Treasuries"},
        {"ticker": "IEF", "lev2x_ticker": "UST", "label": "Interm Treasuries"},
        {"ticker": "SHY", "lev2x_ticker": "SHY", "label": "Short Treasuries"},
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
    canary_ticker: str = "TIP",
    canary_tickers: Optional[List[str]] = None,
    lookback_months: Optional[List[int]] = None,
    canary_score_method: str = "13612U",
    selection_score_method: str = "13612U",
    def_top_n: int = 1,
    def_cash_filter_ticker: str = "",
    require_positive_off: bool = True,
    abs_mom_ref_ticker: str = "",
    weighting_method: str = "Equal Weight",
    cov_lookback_days: int = 60,
    max_asset_weight_pct: float = 100.0,
    credit_canary_mode: str = "Off",
    credit_canary_signal: str = "13612U Momentum > 0",
    credit_canary_sma_days: int = 126,
    use_ief_shy_veto: bool = False,
    ief_shy_veto_method: str = "Above 126d SMA",
    ief_shy_sma_days: int = 126,
    ief_shy_veto_scope: str = "IEF Only (Standard)",
    ief_shy_veto_fallback: str = "PULS",
) -> Dict:
    return {
        "canary_ticker": str(canary_ticker).strip().upper(),
        "canary_tickers": [str(t).strip().upper() for t in (canary_tickers or []) if str(t).strip()],
        "lookback_months": list(lookback_months) if lookback_months is not None else [1, 3, 6, 12],
        "canary_score_method": canary_score_method,
        "selection_score_method": selection_score_method,
        "top_n": int(top_n),
        "def_top_n": max(1, int(def_top_n)),
        "def_cash_filter_ticker": str(def_cash_filter_ticker).strip().upper(),
        "require_positive_off": bool(require_positive_off),
        "abs_mom_ref_ticker": str(abs_mom_ref_ticker).strip().upper(),
        "weighting_method": weighting_method,
        "cov_lookback_days": max(15, int(cov_lookback_days)),
        "max_asset_weight_pct": float(max_asset_weight_pct),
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
        "credit_canary_mode": credit_canary_mode,
        "credit_canary_signal": credit_canary_signal,
        "credit_canary_sma_days": max(20, int(credit_canary_sma_days)),
        "use_ief_shy_veto": bool(use_ief_shy_veto),
        "ief_shy_veto_method": ief_shy_veto_method,
        "ief_shy_sma_days": max(20, int(ief_shy_sma_days)),
        "ief_shy_veto_scope": ief_shy_veto_scope,
        "ief_shy_veto_fallback": str(ief_shy_veto_fallback).strip().upper() or "PULS",
        "use_corr_filter": False,
        "corr_keep_n": 3,
        "corr_lookback_days": 252,
    }


def _base_hgsa_defaults(
    use_dual_sleeve_gate: bool = False,
    sleeve1_ticker: str = "TQQQ",
    sleeve1_2x_ticker: str = "QLD",
    sleeve1_weight: float = 40.0,
    sleeve1_signal_ticker: str = "QQQ",
    sleeve2_ticker: str = "UPRO",
    sleeve2_2x_ticker: str = "SSO",
    sleeve2_weight: float = 30.0,
    sleeve2_signal_ticker: str = "SPY",
    sleeve2_vol_days: int = 20,
    sleeve2_vol_threshold: float = 26.0,
    sleeve2_tolerance_pct: float = 2.0,
    equity_weight_mode: str = "Inverse Vol (QQQ/SPY)",
    inv_vol_days: int = 40,
    min_sleeve1_share_pct: float = 25.0,
    max_sleeve1_share_pct: float = 75.0,
    def_valve_mode: str = "Off",
    def_valve_sma_days: int = 126,
    def_valve_delay_days: int = 1,
    def_valve_scope: str = "Safe Assets & Partial Defense",
    credit_throttle_mode: str = "Off",
    risk_on_ballast: Optional[List[Dict]] = None,
    safe_primary: Optional[List[Dict]] = None,
    safe_rate_shock: Optional[List[Dict]] = None,
) -> Dict:
    return {
        "use_dual_sleeve_gate": bool(use_dual_sleeve_gate),
        "sleeve1_ticker": str(sleeve1_ticker).strip().upper(),
        "sleeve1_2x_ticker": str(sleeve1_2x_ticker).strip().upper(),
        "sleeve1_weight": float(sleeve1_weight),
        "sleeve1_signal_ticker": str(sleeve1_signal_ticker).strip().upper(),
        "sleeve2_ticker": str(sleeve2_ticker).strip().upper(),
        "sleeve2_2x_ticker": str(sleeve2_2x_ticker).strip().upper(),
        "sleeve2_weight": float(sleeve2_weight),
        "sleeve2_signal_ticker": str(sleeve2_signal_ticker).strip().upper(),
        "sleeve2_vol_days": max(5, int(sleeve2_vol_days)),
        "sleeve2_vol_threshold": float(sleeve2_vol_threshold),
        "sleeve2_tolerance_pct": float(sleeve2_tolerance_pct),
        "equity_weight_mode": equity_weight_mode,
        "inv_vol_days": max(10, int(inv_vol_days)),
        "min_sleeve1_share_pct": float(min_sleeve1_share_pct),
        "max_sleeve1_share_pct": float(max_sleeve1_share_pct),
        "def_valve_mode": def_valve_mode,
        "def_valve_sma_days": max(20, int(def_valve_sma_days)),
        "def_valve_delay_days": max(0, int(def_valve_delay_days)),
        "def_valve_scope": def_valve_scope,
        "credit_throttle_mode": credit_throttle_mode,
        "risk_on_ballast": copy.deepcopy(
            risk_on_ballast
            if risk_on_ballast is not None
            else [
                {"ticker": "GLDM", "weight": 33.3},
                {"ticker": "RSBT", "weight": 66.7},
            ]
        ),
        "safe_primary": copy.deepcopy(
            safe_primary
            if safe_primary is not None
            else [
                {"ticker": "GLDM", "weight": 20.0},
                {"ticker": "RSBT", "weight": 80.0},
            ]
        ),
        "safe_rate_shock": copy.deepcopy(
            safe_rate_shock
            if safe_rate_shock is not None
            else [
                {"ticker": "GLDM", "weight": 20.0},
                {"ticker": "RSBT", "weight": 80.0},
            ]
        ),
    }
def _base_civ_rbe_defaults(
    target_vol: float = 12.0,
    fast_window: int = 10,
    slow_window: int = 42,
    fast_multiplier: float = 1.15,
    vol_floor: float = 4.0,
    max_gross_leverage: float = 1.50,
    min_cash_weight_pct: float = 5.0,
    drift_band_pct: float = 3.0,
    defensive_ticker: str = "PULS",
    risk_sleeves: Optional[List[Dict]] = None,
) -> Dict:
    return {
        "target_vol": float(target_vol),
        "fast_window": max(3, int(fast_window)),
        "slow_window": max(10, int(slow_window)),
        "fast_multiplier": float(fast_multiplier),
        "vol_floor": max(1.0, float(vol_floor)),
        "max_gross_leverage": float(max_gross_leverage),
        "min_cash_weight_pct": float(min_cash_weight_pct),
        "drift_band_pct": float(drift_band_pct),
        "defensive_ticker": str(defensive_ticker).strip().upper() or "PULS",
        "risk_sleeves": copy.deepcopy(
            risk_sleeves
            if risk_sleeves is not None
            else [
                {"ticker": "RSSB", "prior_weight": 35.0},
                {"ticker": "RSST", "prior_weight": 30.0},
                {"ticker": "GDE", "prior_weight": 20.0},
                {"ticker": "KMLM", "prior_weight": 15.0},
            ]
        ),
    }

# Quick-load presets: Volatility-Gated Ladders + HGS-Adaptive + HAA / Return-Stacked / Leveraged HAA


STRATEGY_PRESETS: Dict[str, Dict] = {
    "FactorReal9 1.5x ETF Swap (Unleveraged Defense)": {
        "engine_mode": "Hybrid Asset Allocation (HAA)",
        "vol_basis": "Single Ticker",
        "vol_estimator": "Standard Rolling (Total)",
        "signal_ticker": "TIP",
        "secondary_signal_ticker": "SPY",
        "haa": {
            "canary_ticker": "TIP",
            "canary_tickers": ["TIP"],
            "lookback_months": [1, 3, 6, 12],
            "canary_score_method": "13612U",
            "selection_score_method": "13612U",
            "top_n": 4,
            "def_top_n": 1,
            "require_positive_off": True,
            "weighting_method": "Inverse Volatility",
            "cov_lookback_days": 40,
            "credit_canary_mode": "Strict AND Gate (Canary & HYG/IEF)",
            "credit_canary_signal": "13612U Momentum > 0",
            "leverage_mode": "2x Leveraged ETF Mapping (Auto-Swap)",
            "target_leverage": 1.5,
            "apply_leverage_to_defensive": False,
        },
        "backtest": {
            "start_date": "2001-01-01",
            "benchmark_ticker": "SPY",
            "trading_frequency": "Monthly",
            "rebalance_policy": "Switch + 90-Day Quarterly",
            "trading_cost_pct": 0.08,
        },
    },
    "HGS-Factor 50/10/10 (InvV40 + SPMO/QUAL, QQQ<34%)": {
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
                {"ticker": "TQQQ", "weight": 28.6},
                {"ticker": "UPRO", "weight": 21.4},
                {"ticker": "SPMO", "weight": 10.0},
                {"ticker": "QUAL", "weight": 10.0},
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
    "HGS-Adaptive (Mono QQQ<34% + 40d InvVol TQQQ/UPRO, No Valve)": {
        "engine_mode": "Adaptive Dual-Sleeve Vol Switch (HGS-A)",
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
        "hgsa": _base_hgsa_defaults(
            use_dual_sleeve_gate=False,
            equity_weight_mode="Inverse Vol (QQQ/SPY)",
            inv_vol_days=40,
            def_valve_mode="Off",
            credit_throttle_mode="Off",
        ),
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
    "HGS-Adaptive Experimental (Dual-Sleeve QQQ/SPY + InvVol40 + IEF/SHY -> KMLM/PULS)": {
        "engine_mode": "Adaptive Dual-Sleeve Vol Switch (HGS-A)",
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
        "hgsa": _base_hgsa_defaults(
            use_dual_sleeve_gate=True,
            sleeve2_vol_threshold=26.0,
            equity_weight_mode="Inverse Vol (QQQ/SPY)",
            inv_vol_days=40,
            def_valve_mode="IEF / SHY > SMA (Daily)",
            def_valve_sma_days=126,
            safe_rate_shock=[
                {"ticker": "GLDM", "weight": 20.0},
                {"ticker": "KMLM", "weight": 40.0},
                {"ticker": "PULS", "weight": 40.0},
            ],
        ),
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
    "HGS-Adaptive (Dual-Sleeve QQQ/SPY + InvVol40 + IEF/SHY -> DBMF/PULS)": {
        "engine_mode": "Adaptive Dual-Sleeve Vol Switch (HGS-A)",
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
        "hgsa": _base_hgsa_defaults(
            use_dual_sleeve_gate=True,
            sleeve2_vol_threshold=26.0,
            equity_weight_mode="Inverse Vol (QQQ/SPY)",
            inv_vol_days=40,
            def_valve_mode="IEF / SHY > SMA (Daily)",
            def_valve_sma_days=126,
            safe_rate_shock=[
                {"ticker": "GLDM", "weight": 20.0},
                {"ticker": "DBMF", "weight": 40.0},
                {"ticker": "PULS", "weight": 40.0},
            ],
        ),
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
    "HGS-Adaptive (Dual-Sleeve QQQ/SPY + InvVol40 + IEF/SHY -> 80% PULS)": {
        "engine_mode": "Adaptive Dual-Sleeve Vol Switch (HGS-A)",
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
        "hgsa": _base_hgsa_defaults(
            use_dual_sleeve_gate=True,
            sleeve2_vol_threshold=26.0,
            equity_weight_mode="Inverse Vol (QQQ/SPY)",
            inv_vol_days=40,
            def_valve_mode="IEF / SHY > SMA (Daily)",
            def_valve_sma_days=126,
            safe_rate_shock=[
                {"ticker": "GLDM", "weight": 20.0},
                {"ticker": "PULS", "weight": 80.0},
            ],
        ),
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
    "HAA-Balanced + HYG/IEF Strict AND + IEF/SHY Veto": {
        "engine_mode": "Hybrid Asset Allocation (HAA)",
        "signal_ticker": "TIP",
        "haa": _base_haa_defaults(
            top_n=4,
            credit_canary_mode="Strict AND Gate (Canary & HYG/IEF)",
            credit_canary_signal="13612U Momentum > 0",
            use_ief_shy_veto=True,
            ief_shy_veto_method="Above 126d SMA",
            ief_shy_veto_fallback="PULS",
        ),
        "backtest": {
            "benchmark_ticker": "70% SPY, 30% IEF",
            "trading_cost_pct": 0.05,
            "annual_drag_pct": 0.05,
            "use_crisis_slippage": False,
        },
    },
    "HAA-Balanced + HYG/IEF 50/50 Split + IEF/SHY Veto": {
        "engine_mode": "Hybrid Asset Allocation (HAA)",
        "signal_ticker": "TIP",
        "haa": _base_haa_defaults(
            top_n=4,
            credit_canary_mode="50/50 Split Canary (Canary + HYG/IEF)",
            credit_canary_signal="13612U Momentum > 0",
            use_ief_shy_veto=True,
            ief_shy_veto_method="Above 126d SMA",
            ief_shy_veto_fallback="PULS",
        ),
        "backtest": {
            "benchmark_ticker": "70% SPY, 30% IEF",
            "trading_cost_pct": 0.05,
            "annual_drag_pct": 0.05,
            "use_crisis_slippage": False,
        },
    },
    "FactorReal9 (TIP + HYG/IEF Strict AND / Top 4 InvV40 -> TLT/IEF/PULS)": {
        "engine_mode": "Hybrid Asset Allocation (HAA)",
        "signal_ticker": "TIP",
        "haa": _base_haa_defaults(
            top_n=4,
            canary_ticker="TIP",
            canary_tickers=["TIP"],
            lookback_months=[1, 3, 6, 12],
            canary_score_method="13612U",
            selection_score_method="Lookback Avg",
            def_top_n=1,
            require_positive_off=True,
            weighting_method="Inverse Volatility",
            cov_lookback_days=40,
            offensive_universe=_default_factor_real9_offensive_universe(),
            defensive_universe=_default_factor_real9_defensive_universe(),
            credit_canary_mode="Strict AND Gate (Canary & HYG/IEF)",
            credit_canary_signal="13612U Momentum > 0",
            credit_canary_sma_days=126,
            use_ief_shy_veto=False,
            cash_floor_pct=0.0,
            cash_floor_ticker="PULS",
        ),
        "backtest": {
            "start_date": "2001-01-01",
            "benchmark_ticker": "SPY",
            "rebalance_policy": "Switch + 90-Day Quarterly",
            "trading_cost_pct": 0.05,
            "annual_drag_pct": 0.05,
            "use_crisis_slippage": False,
        },
    },
    "BAA-G12 Balanced (Keller & Keuning 2022)": {
        "engine_mode": "Bold Asset Allocation (BAA-G12)",
        "signal_ticker": "SPY",
        "haa": _base_haa_defaults(
            top_n=6,
            canary_ticker="SPY",
            canary_tickers=["SPY", "EFA", "EEM", "AGG"],
            lookback_months=[1, 3, 6, 12],
            canary_score_method="13612W",
            selection_score_method="SMA12 Ratio",
            def_top_n=3,
            def_cash_filter_ticker="BIL",
            require_positive_off=False,
            offensive_universe=_default_baa_g12_offensive_universe(),
            defensive_universe=_default_baa_defensive_universe(),
        ),
        "backtest": {
            "start_date": "2001-01-01",
            "benchmark_ticker": "60% SPY, 40% AGG",
            "trading_cost_pct": 0.05,
            "annual_drag_pct": 0.05,
            "use_crisis_slippage": False,
        },
    },
    "BAA-G4 Aggressive (QQQ/EFA/EEM/AGG Top 1)": {
        "engine_mode": "Bold Asset Allocation (BAA-G12)",
        "signal_ticker": "SPY",
        "haa": _base_haa_defaults(
            top_n=1,
            canary_ticker="SPY",
            canary_tickers=["SPY", "EFA", "EEM", "AGG"],
            lookback_months=[1, 3, 6, 12],
            canary_score_method="13612W",
            selection_score_method="SMA12 Ratio",
            def_top_n=3,
            def_cash_filter_ticker="BIL",
            require_positive_off=False,
            offensive_universe=[
                {"ticker": "QQQ", "lev2x_ticker": "QLD", "label": "Nasdaq-100"},
                {"ticker": "EFA", "lev2x_ticker": "EFO", "label": "Intl Developed"},
                {"ticker": "EEM", "lev2x_ticker": "EET", "label": "Emerging Markets"},
                {"ticker": "AGG", "lev2x_ticker": "AGG", "label": "US Aggregate Bond"},
            ],
            defensive_universe=_default_baa_defensive_universe(),
        ),
        "backtest": {
            "start_date": "2001-01-01",
            "benchmark_ticker": "60% SPY, 40% AGG",
            "trading_cost_pct": 0.05,
            "annual_drag_pct": 0.05,
            "use_crisis_slippage": False,
        },
    },
    "VAA-G4 (Vigilant Asset Allocation, Keller & Keuning 2017)": {
        "engine_mode": "Vigilant Asset Allocation (VAA-G4)",
        "signal_ticker": "SPY",
        "haa": _base_haa_defaults(
            top_n=1,
            canary_ticker="SPY",
            canary_tickers=["SPY", "EFA", "EEM", "AGG"],
            lookback_months=[1, 3, 6, 12],
            canary_score_method="13612W",
            selection_score_method="13612W",
            def_top_n=1,
            require_positive_off=True,
            offensive_universe=_default_vaa_g4_offensive_universe(),
            defensive_universe=_default_vaa_g4_defensive_universe(),
        ),
        "backtest": {
            "start_date": "2001-01-01",
            "benchmark_ticker": "60% SPY, 40% AGG",
            "trading_cost_pct": 0.05,
            "annual_drag_pct": 0.05,
            "use_crisis_slippage": False,
        },
    },
    "Global Dual Momentum (GEM, Antonacci 2014)": {
        "engine_mode": "Global / Accelerated Dual Momentum (GEM/ADM)",
        "signal_ticker": "SPY",
        "haa": _base_haa_defaults(
            top_n=1,
            canary_ticker="",
            canary_tickers=[],
            lookback_months=[12],
            canary_score_method="Lookback Avg",
            selection_score_method="Lookback Avg",
            def_top_n=1,
            require_positive_off=True,
            abs_mom_ref_ticker="BIL",
            offensive_universe=_default_gem_offensive_universe(),
            defensive_universe=[{"ticker": "AGG", "label": "US Aggregate Bond"}],
        ),
        "backtest": {
            "start_date": "2001-01-01",
            "benchmark_ticker": "70% SPY, 30% EFA",
            "trading_cost_pct": 0.05,
            "annual_drag_pct": 0.05,
            "use_crisis_slippage": False,
        },
    },
    "Accelerated Dual Momentum (ADM: SPY/SCZ 1-3-6M -> TLT)": {
        "engine_mode": "Global / Accelerated Dual Momentum (GEM/ADM)",
        "signal_ticker": "SPY",
        "haa": _base_haa_defaults(
            top_n=1,
            canary_ticker="",
            canary_tickers=[],
            lookback_months=[1, 3, 6],
            canary_score_method="Lookback Avg",
            selection_score_method="Lookback Avg",
            def_top_n=1,
            require_positive_off=True,
            abs_mom_ref_ticker="",
            offensive_universe=_default_adm_offensive_universe(),
            defensive_universe=[{"ticker": "TLT", "label": "Long Treasuries"}],
        ),
        "backtest": {
            "start_date": "2001-01-01",
            "benchmark_ticker": "70% SPY, 30% EFA",
            "trading_cost_pct": 0.05,
            "annual_drag_pct": 0.05,
            "use_crisis_slippage": False,
        },
    },
    "200-Day SMA Trend + 2x Leverage (SSO / IEF->PULS Router)": {
        "engine_mode": "Trend-Only SMA / Dual-SMA Switch",
        "signal_ticker": "SPY",
        "signals": {
            "sma_mode": "Single SMA (Price > SMA)",
            "sma_fast_days": 50,
            "sma_slow_days": 200,
            "sma_tolerance_pct": 1.0,
            "sma_delay_days": 1,
            "use_ief_shy_router": True,
            "ief_shy_sma_days": 126,
            "ief_shy_delay_days": 1,
            "ief_shy_target_tickers": "IEF, UST, TYD",
            "ief_shy_fallback_spec": "PULS",
            "ief_shy_apply_all_regimes": False,
        },
        "allocations": {
            "Calm Bull": [{"ticker": "SSO", "weight": 100.0}],
            "Safe Assets": [{"ticker": "IEF", "weight": 100.0}],
        },
        "backtest": {
            "start_date": "1988-01-01",
            "benchmark_ticker": "SPY",
            "trading_frequency": "Daily",
            "rebalance_policy": "Switch-Only",
            "trading_cost_pct": 0.10,
            "use_crisis_slippage": True,
            "crisis_slippage_extra_pct": 0.10,
        },
    },
    "200-Day SMA Trend + 3x Leverage (UPRO / IEF->PULS Router)": {
        "engine_mode": "Trend-Only SMA / Dual-SMA Switch",
        "signal_ticker": "SPY",
        "signals": {
            "sma_mode": "Single SMA (Price > SMA)",
            "sma_fast_days": 50,
            "sma_slow_days": 200,
            "sma_tolerance_pct": 1.0,
            "sma_delay_days": 1,
            "use_ief_shy_router": True,
            "ief_shy_sma_days": 126,
            "ief_shy_delay_days": 1,
            "ief_shy_target_tickers": "IEF, UST, TYD",
            "ief_shy_fallback_spec": "PULS",
            "ief_shy_apply_all_regimes": False,
        },
        "allocations": {
            "Calm Bull": [{"ticker": "UPRO", "weight": 100.0}],
            "Safe Assets": [{"ticker": "IEF", "weight": 100.0}],
        },
        "backtest": {
            "start_date": "1988-01-01",
            "benchmark_ticker": "SPY",
            "trading_frequency": "Daily",
            "rebalance_policy": "Switch-Only",
            "trading_cost_pct": 0.10,
            "use_crisis_slippage": True,
            "crisis_slippage_extra_pct": 0.15,
        },
    },
    "Dual-SMA 50/200 Crossover (SSO / RSBT-GLDM)": {
        "engine_mode": "Trend-Only SMA / Dual-SMA Switch",
        "signal_ticker": "SPY",
        "signals": {
            "sma_mode": "Dual SMA (Fast SMA > Slow SMA)",
            "sma_fast_days": 50,
            "sma_slow_days": 200,
            "sma_tolerance_pct": 0.5,
            "sma_delay_days": 1,
            "use_ief_shy_router": False,
        },
        "allocations": {
            "Calm Bull": [{"ticker": "SSO", "weight": 100.0}],
            "Safe Assets": [
                {"ticker": "RSBT", "weight": 80.0},
                {"ticker": "GLDM", "weight": 20.0},
            ],
        },
        "backtest": {
            "start_date": "1988-01-01",
            "benchmark_ticker": "SPY",
            "trading_frequency": "Daily",
            "rebalance_policy": "Custom Drift Band",
            "drift_band_pct": 5.0,
            "trading_cost_pct": 0.10,
            "use_crisis_slippage": True,
            "crisis_slippage_extra_pct": 0.15,
        },
    },
    "Adaptive Asset Allocation (Min-Variance Top 5 of 10)": {
        "engine_mode": "Adaptive Asset Allocation (AAA)",
        "signal_ticker": "SPY",
        "haa": _base_haa_defaults(
            top_n=5,
            canary_ticker="",
            canary_tickers=[],
            lookback_months=[6],
            canary_score_method="Lookback Avg",
            selection_score_method="Lookback Avg",
            def_top_n=1,
            require_positive_off=False,
            weighting_method="Minimum Variance",
            cov_lookback_days=60,
            max_asset_weight_pct=100.0,
            offensive_universe=_default_aaa_universe(),
            defensive_universe=[
                {"ticker": "SHY", "label": "Short Treasuries"},
                {"ticker": "BIL", "label": "T-Bills (Cash)"},
            ],
        ),
        "backtest": {
            "start_date": "2001-01-01",
            "benchmark_ticker": "60% SPY, 40% IEF",
            "trading_cost_pct": 0.05,
            "annual_drag_pct": 0.05,
            "use_crisis_slippage": False,
        },
    },
    "Adaptive Asset Allocation (Inverse Volatility Top 5 of 10)": {
        "engine_mode": "Adaptive Asset Allocation (AAA)",
        "signal_ticker": "SPY",
        "haa": _base_haa_defaults(
            top_n=5,
            canary_ticker="",
            canary_tickers=[],
            lookback_months=[6],
            canary_score_method="Lookback Avg",
            selection_score_method="Lookback Avg",
            def_top_n=1,
            require_positive_off=False,
            weighting_method="Inverse Volatility",
            cov_lookback_days=60,
            max_asset_weight_pct=100.0,
            offensive_universe=_default_aaa_universe(),
            defensive_universe=[
                {"ticker": "SHY", "label": "Short Treasuries"},
                {"ticker": "BIL", "label": "T-Bills (Cash)"},
            ],
        ),
        "backtest": {
            "start_date": "2001-01-01",
            "benchmark_ticker": "60% SPY, 40% IEF",
            "trading_cost_pct": 0.05,
            "annual_drag_pct": 0.05,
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
        "sma_mode": "Single SMA (Price > SMA)",
        "sma_fast_days": 50,
        "sma_slow_days": 200,
        "sma_tolerance_pct": 1.0,
        "sma_delay_days": 1,
        "use_ief_shy_router": False,
        "ief_shy_sma_days": 126,
        "ief_shy_delay_days": 1,
        "ief_shy_target_tickers": "IEF, UST, TYD",
        "ief_shy_fallback_spec": "PULS",
        "ief_shy_apply_all_regimes": False,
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


DEFAULT_CONFIG: Dict = {'ui_mode': 'Simplified', 'finnhub_api_key': '', 'tiingo_api_key': '', 'use_intraday_preview': False, 'csv_merge_mode': 'Stitch (Backfill older CSV + live Yahoo)', 'meta_portfolio': {'sleeves': [{'source': 'mid_ladder_adaptive', 'weight': 60.0}, {'source': 'factor_real9_2_0x_minvar_50', 'weight': 40.0}], 'rebalance_policy': 'Monthly (Month-End, 5% Drift Band)', 'start_date': '2001-01-01', 'end_date': '2026-12-07', 'starting_value': 10000.0, 'benchmark_ticker': 'SPY', 'trading_cost_pct': 0.05, 'account_value': 50000.0, 'current_shares': {}, 'enable_min_trade_filter': False, 'min_trade_dollars': 250.0, 'min_trade_pct': 2.0}, 'strategies': {'factor_switch_50_10_10': {'name': 'High Growth Factor Switch (HGS-Factor 50/10/10)', 'technical_name': 'HGS-Factor 50/10/10 (QQQ < 34% +/- 2.0 | 50% TQQQ/UPRO + 10% SPMO + 10% QUAL + 10% GLDM + 20% RSBT)', 'description': 'UPI-tuned volatility switch pairing 50% leveraged US equity (TQQQ/UPRO) with 10% SPMO and 10% QUAL plus 10% GLDM and 20% RSBT when 20d QQQ Downside Semivariance < 34% (+/- 2.0), rotating to 20% GLDM / 80% RSBT in Safe Assets.', 'engine_mode': 'Binary S4 (Single Vol Gate)', 'vol_basis': 'Single Ticker', 'vol_estimator': 'Downside Semivariance (Rolling)', 'signal_ticker': 'QQQ', 'secondary_signal_ticker': 'SPY', 'use_total_return': True, 'signals': {'s0_vol_days': 20, 's0_vol_threshold': 19.0, 's0_tolerance_pct': 1.5, 's0_delay_days': 1, 's1_ema_days': 100, 's1_tolerance_pct': 1.0, 's1_delay_days': 1, 's2_vol_days': 20, 's2_vol_threshold': 28.0, 's2_tolerance_pct': 2.0, 's2_delay_days': 1, 's4_vol_days': 20, 's4_vol_threshold': 34.0, 's4_tolerance_pct': 2.0, 's4_delay_days': 1, 'use_s5': False, 's5_vol_days': 5, 's5_vol_threshold': 28.0, 's5_tolerance_pct': 0.0, 's5_delay_days': 1, 'mm_vol_days': 22, 'mm_scaling_formula': '1/RV (Inverse Volatility)', 'mm_target_vol': 20.0, 'mm_deadband_pct': 15.0, 'mm_use_crisis_cutoff': False, 'mm_crisis_vol': 40.0, 'mm_delay_days': 1, 'ewma_span_days': 12, 'dual_fast_days': 10, 'dual_slow_days': 22, 'dual_use_downside': True, 'use_vix_overlay': False, 'vix_inversion_exit': 1.0, 'vix_exit_action': 'Step Down One Tier', 'vix_inversion_cap_pct': 50.0, 'vix_enable_fast_reentry': True, 'vix_contango_reentry': 0.95, 'vix_reentry_max_vol': 45.0, 'vix_delay_days': 1, 'sma_mode': 'Single SMA (Price > SMA)', 'sma_fast_days': 50, 'sma_slow_days': 200, 'sma_tolerance_pct': 1.0, 'sma_delay_days': 1, 'use_ief_shy_router': False, 'ief_shy_sma_days': 126, 'ief_shy_delay_days': 1, 'ief_shy_target_tickers': 'IEF, UST, TYD', 'ief_shy_fallback_spec': 'PULS', 'ief_shy_apply_all_regimes': False}, 'haa': {'canary_ticker': 'TIP', 'canary_tickers': [], 'lookback_months': [1, 3, 6, 12], 'canary_score_method': '13612U', 'selection_score_method': '13612U', 'top_n': 4, 'def_top_n': 1, 'def_cash_filter_ticker': '', 'require_positive_off': True, 'abs_mom_ref_ticker': '', 'weighting_method': 'Equal Weight', 'cov_lookback_days': 60, 'max_asset_weight_pct': 100.0, 'offensive_universe': [{'ticker': 'SPY', 'lev2x_ticker': 'SSO', 'label': 'US Large Cap'}, {'ticker': 'IWM', 'lev2x_ticker': 'UWM', 'label': 'US Small Cap'}, {'ticker': 'EFA', 'lev2x_ticker': 'EFO', 'label': 'Intl Developed'}, {'ticker': 'EEM', 'lev2x_ticker': 'EET', 'label': 'Emerging Markets'}, {'ticker': 'VNQ', 'lev2x_ticker': 'URE', 'label': 'US REITs'}, {'ticker': 'DBC', 'lev2x_ticker': 'DBC', 'label': 'Commodities'}, {'ticker': 'IEF', 'lev2x_ticker': 'UST', 'label': 'Interm Treasuries'}, {'ticker': 'TLT', 'lev2x_ticker': 'UBT', 'label': 'Long Treasuries'}], 'defensive_universe': [{'ticker': 'IEF', 'label': 'Interm Treasuries'}, {'ticker': 'BIL', 'label': 'T-Bills (Cash)'}], 'leverage_mode': '1x Native Tickers (or Return-Stacked ETFs)', 'target_leverage': 1.0, 'apply_leverage_to_defensive': False, 'financing_spread_pct': 0.65, 'swap_er_pct': 0.95, 'rebalance_delay_days': 1, 'cash_floor_pct': 0.0, 'cash_floor_ticker': 'BIL', 'credit_canary_mode': 'Off', 'credit_canary_signal': '13612U Momentum > 0', 'credit_canary_sma_days': 126, 'use_ief_shy_veto': False, 'ief_shy_veto_method': 'Above 126d SMA', 'ief_shy_sma_days': 126, 'ief_shy_veto_scope': 'IEF Only (Standard)', 'ief_shy_veto_fallback': 'PULS', 'use_corr_filter': False, 'corr_keep_n': 3, 'corr_lookback_days': 252}, 'allocations': {'Ultra-Calm': [{'ticker': 'TQQQ', 'weight': 28.6}, {'ticker': 'UPRO', 'weight': 21.4}, {'ticker': 'SPMO', 'weight': 10.0}, {'ticker': 'QUAL', 'weight': 10.0}, {'ticker': 'GLDM', 'weight': 10.0}, {'ticker': 'RSBT', 'weight': 20.0}], 'Calm Bull': [{'ticker': 'TQQQ', 'weight': 28.6}, {'ticker': 'UPRO', 'weight': 21.4}, {'ticker': 'SPMO', 'weight': 10.0}, {'ticker': 'QUAL', 'weight': 10.0}, {'ticker': 'GLDM', 'weight': 10.0}, {'ticker': 'RSBT', 'weight': 20.0}], 'Volatile Bull': [{'ticker': 'SPMO', 'weight': 20.0}, {'ticker': 'QUAL', 'weight': 15.0}, {'ticker': 'GLDM', 'weight': 15.0}, {'ticker': 'RSBT', 'weight': 50.0}], 'Safe Assets': [{'ticker': 'GLDM', 'weight': 20.0}, {'ticker': 'RSBT', 'weight': 80.0}]}, 'backtest': {'starting_value': 10000.0, 'start_date': '1988-01-01', 'end_date': '2026-12-07', 'trading_frequency': 'Daily', 'weekly_offset': 4, 'rebalance_policy': 'Custom Drift Band', 'drift_band_pct': 5.0, 'annual_drag_pct': 0.05, 'trading_cost_pct': 0.1, 'use_crisis_slippage': True, 'crisis_slippage_extra_pct': 0.15, 'crisis_vol_trigger_pct': 30.0, 'benchmark_ticker': '17% TQQQ, 13% UPRO, 40% QQQ, 30% SPY', 'rolling_years': 5, 'recurring_cashflow': 0.0, 'recurring_frequency': 'Monthly', 'one_time_cashflows': []}, 'live_account': {'account_value': 25000.0, 'current_regime': 'Calm Bull', 'current_risk_on_pct': 100.0, 'last_rebalance_date': '2026-12-07', 'current_shares': {}}}, 'lv_ladder': {'name': 'Balanced Growth & Safety Switch', 'technical_name': 'Balanced Factor Core Binary S4 (20d Downside Semivariance < 34% +/- 2.0, 5% Drift Band)', 'description': 'Binary S4 volatility-gated switch (25% TQQQ / 10% UPRO / 15% SPMO / 10% QUAL / 15% GLDM / 25% RSBT when 20d QQQ Downside Semivariance < 34% +/- 2.0, else 20% GLDM / 80% RSBT) with 5% drift-band rebalancing and crisis-spread slippage.', 'engine_mode': 'Binary S4 (Single Vol Gate)', 'vol_basis': 'Single Ticker', 'vol_estimator': 'Downside Semivariance (Rolling)', 'signal_ticker': 'QQQ', 'secondary_signal_ticker': 'SPY', 'use_total_return': True, 'signals': {'s0_vol_days': 20, 's0_vol_threshold': 19.0, 's0_tolerance_pct': 1.5, 's0_delay_days': 1, 's1_ema_days': 100, 's1_tolerance_pct': 1.0, 's1_delay_days': 1, 's2_vol_days': 20, 's2_vol_threshold': 28.0, 's2_tolerance_pct': 2.0, 's2_delay_days': 1, 's4_vol_days': 20, 's4_vol_threshold': 34.0, 's4_tolerance_pct': 2.0, 's4_delay_days': 1, 'use_s5': False, 's5_vol_days': 5, 's5_vol_threshold': 28.0, 's5_tolerance_pct': 0.0, 's5_delay_days': 1, 'mm_vol_days': 22, 'mm_scaling_formula': '1/RV (Inverse Volatility)', 'mm_target_vol': 20.0, 'mm_deadband_pct': 15.0, 'mm_use_crisis_cutoff': False, 'mm_crisis_vol': 40.0, 'mm_delay_days': 1, 'ewma_span_days': 12, 'dual_fast_days': 10, 'dual_slow_days': 22, 'dual_use_downside': True, 'use_vix_overlay': False, 'vix_inversion_exit': 1.0, 'vix_exit_action': 'Step Down One Tier', 'vix_inversion_cap_pct': 50.0, 'vix_enable_fast_reentry': True, 'vix_contango_reentry': 0.95, 'vix_reentry_max_vol': 45.0, 'vix_delay_days': 1, 'sma_mode': 'Single SMA (Price > SMA)', 'sma_fast_days': 50, 'sma_slow_days': 200, 'sma_tolerance_pct': 1.0, 'sma_delay_days': 1, 'use_ief_shy_router': False, 'ief_shy_sma_days': 126, 'ief_shy_delay_days': 1, 'ief_shy_target_tickers': 'IEF, UST, TYD', 'ief_shy_fallback_spec': 'PULS', 'ief_shy_apply_all_regimes': False}, 'haa': {'canary_ticker': 'TIP', 'canary_tickers': [], 'lookback_months': [1, 3, 6, 12], 'canary_score_method': '13612U', 'selection_score_method': '13612U', 'top_n': 4, 'def_top_n': 1, 'def_cash_filter_ticker': '', 'require_positive_off': True, 'abs_mom_ref_ticker': '', 'weighting_method': 'Equal Weight', 'cov_lookback_days': 60, 'max_asset_weight_pct': 100.0, 'offensive_universe': [{'ticker': 'SPY', 'lev2x_ticker': 'SSO', 'label': 'US Large Cap'}, {'ticker': 'IWM', 'lev2x_ticker': 'UWM', 'label': 'US Small Cap'}, {'ticker': 'EFA', 'lev2x_ticker': 'EFO', 'label': 'Intl Developed'}, {'ticker': 'EEM', 'lev2x_ticker': 'EET', 'label': 'Emerging Markets'}, {'ticker': 'VNQ', 'lev2x_ticker': 'URE', 'label': 'US REITs'}, {'ticker': 'DBC', 'lev2x_ticker': 'DBC', 'label': 'Commodities'}, {'ticker': 'IEF', 'lev2x_ticker': 'UST', 'label': 'Interm Treasuries'}, {'ticker': 'TLT', 'lev2x_ticker': 'UBT', 'label': 'Long Treasuries'}], 'defensive_universe': [{'ticker': 'IEF', 'label': 'Interm Treasuries'}, {'ticker': 'BIL', 'label': 'T-Bills (Cash)'}], 'leverage_mode': '1x Native Tickers (or Return-Stacked ETFs)', 'target_leverage': 1.0, 'apply_leverage_to_defensive': False, 'financing_spread_pct': 0.65, 'swap_er_pct': 0.95, 'rebalance_delay_days': 1, 'cash_floor_pct': 0.0, 'cash_floor_ticker': 'BIL', 'credit_canary_mode': 'Off', 'credit_canary_signal': '13612U Momentum > 0', 'credit_canary_sma_days': 126, 'use_ief_shy_veto': False, 'ief_shy_veto_method': 'Above 126d SMA', 'ief_shy_sma_days': 126, 'ief_shy_veto_scope': 'IEF Only (Standard)', 'ief_shy_veto_fallback': 'PULS', 'use_corr_filter': False, 'corr_keep_n': 3, 'corr_lookback_days': 252}, 'allocations': {'Ultra-Calm': [{'ticker': 'TQQQ', 'weight': 40.0}, {'ticker': 'UPRO', 'weight': 30.0}, {'ticker': 'GLDM', 'weight': 10.0}, {'ticker': 'RSBT', 'weight': 20.0}], 'Calm Bull': [{'ticker': 'TQQQ', 'weight': 25.0}, {'ticker': 'UPRO', 'weight': 10.0}, {'ticker': 'SPMO', 'weight': 15.0}, {'ticker': 'QUAL', 'weight': 10.0}, {'ticker': 'GLDM', 'weight': 15.0}, {'ticker': 'RSBT', 'weight': 25.0}], 'Volatile Bull': [{'ticker': 'TQQQ', 'weight': 20.0}, {'ticker': 'UPRO', 'weight': 15.0}, {'ticker': 'GLDM', 'weight': 15.0}, {'ticker': 'RSBT', 'weight': 50.0}], 'Safe Assets': [{'ticker': 'GLDM', 'weight': 20.0}, {'ticker': 'RSBT', 'weight': 80.0}]}, 'backtest': {'starting_value': 10000.0, 'start_date': '1988-01-01', 'end_date': '2026-12-07', 'trading_frequency': 'Daily', 'weekly_offset': 4, 'rebalance_policy': 'Custom Drift Band', 'drift_band_pct': 5.0, 'annual_drag_pct': 0.05, 'trading_cost_pct': 0.1, 'use_crisis_slippage': True, 'crisis_slippage_extra_pct': 0.15, 'crisis_vol_trigger_pct': 30.0, 'benchmark_ticker': '20% SSO, 80% SPY', 'rolling_years': 5, 'recurring_cashflow': 0.0, 'recurring_frequency': 'Monthly', 'one_time_cashflows': []}, 'live_account': {'account_value': 50000.0, 'current_regime': 'Calm Bull', 'current_risk_on_pct': 100.0, 'last_rebalance_date': '2026-12-07', 'current_shares': {}}}, 'mid_ladder': {'name': 'High Growth Switch', 'technical_name': 'High Growth 40/30 Binary S4 (20d Downside Semivariance < 34% +/- 2.0, 5% Drift Band)', 'description': 'Binary S4 volatility-gated switch (40% TQQQ / 30% UPRO / 10% GLDM / 20% RSBT when 20d QQQ Downside Semivariance < 34% +/- 2.0, else 20% GLDM / 80% RSBT) with 5% drift-band rebalancing and crisis-spread slippage.', 'engine_mode': 'Binary S4 (Single Vol Gate)', 'vol_basis': 'Single Ticker', 'vol_estimator': 'Downside Semivariance (Rolling)', 'signal_ticker': 'QQQ', 'secondary_signal_ticker': 'SPY', 'use_total_return': True, 'signals': {'s0_vol_days': 20, 's0_vol_threshold': 19.0, 's0_tolerance_pct': 1.5, 's0_delay_days': 1, 's1_ema_days': 100, 's1_tolerance_pct': 1.0, 's1_delay_days': 1, 's2_vol_days': 20, 's2_vol_threshold': 28.0, 's2_tolerance_pct': 2.0, 's2_delay_days': 1, 's4_vol_days': 20, 's4_vol_threshold': 34.0, 's4_tolerance_pct': 2.0, 's4_delay_days': 1, 'use_s5': False, 's5_vol_days': 5, 's5_vol_threshold': 28.0, 's5_tolerance_pct': 0.0, 's5_delay_days': 1, 'mm_vol_days': 22, 'mm_scaling_formula': '1/RV (Inverse Volatility)', 'mm_target_vol': 20.0, 'mm_deadband_pct': 15.0, 'mm_use_crisis_cutoff': False, 'mm_crisis_vol': 40.0, 'mm_delay_days': 1, 'ewma_span_days': 12, 'dual_fast_days': 10, 'dual_slow_days': 22, 'dual_use_downside': True, 'use_vix_overlay': False, 'vix_inversion_exit': 1.0, 'vix_exit_action': 'Step Down One Tier', 'vix_inversion_cap_pct': 50.0, 'vix_enable_fast_reentry': True, 'vix_contango_reentry': 0.95, 'vix_reentry_max_vol': 45.0, 'vix_delay_days': 1, 'sma_mode': 'Single SMA (Price > SMA)', 'sma_fast_days': 50, 'sma_slow_days': 200, 'sma_tolerance_pct': 1.0, 'sma_delay_days': 1, 'use_ief_shy_router': False, 'ief_shy_sma_days': 126, 'ief_shy_delay_days': 1, 'ief_shy_target_tickers': 'IEF, UST, TYD', 'ief_shy_fallback_spec': 'PULS', 'ief_shy_apply_all_regimes': False}, 'haa': {'canary_ticker': 'TIP', 'canary_tickers': [], 'lookback_months': [1, 3, 6, 12], 'canary_score_method': '13612U', 'selection_score_method': '13612U', 'top_n': 4, 'def_top_n': 1, 'def_cash_filter_ticker': '', 'require_positive_off': True, 'abs_mom_ref_ticker': '', 'weighting_method': 'Equal Weight', 'cov_lookback_days': 60, 'max_asset_weight_pct': 100.0, 'offensive_universe': [{'ticker': 'SPY', 'lev2x_ticker': 'SSO', 'label': 'US Large Cap'}, {'ticker': 'IWM', 'lev2x_ticker': 'UWM', 'label': 'US Small Cap'}, {'ticker': 'EFA', 'lev2x_ticker': 'EFO', 'label': 'Intl Developed'}, {'ticker': 'EEM', 'lev2x_ticker': 'EET', 'label': 'Emerging Markets'}, {'ticker': 'VNQ', 'lev2x_ticker': 'URE', 'label': 'US REITs'}, {'ticker': 'DBC', 'lev2x_ticker': 'DBC', 'label': 'Commodities'}, {'ticker': 'IEF', 'lev2x_ticker': 'UST', 'label': 'Interm Treasuries'}, {'ticker': 'TLT', 'lev2x_ticker': 'UBT', 'label': 'Long Treasuries'}], 'defensive_universe': [{'ticker': 'IEF', 'label': 'Interm Treasuries'}, {'ticker': 'BIL', 'label': 'T-Bills (Cash)'}], 'leverage_mode': '1x Native Tickers (or Return-Stacked ETFs)', 'target_leverage': 1.0, 'apply_leverage_to_defensive': False, 'financing_spread_pct': 0.65, 'swap_er_pct': 0.95, 'rebalance_delay_days': 1, 'cash_floor_pct': 0.0, 'cash_floor_ticker': 'BIL', 'credit_canary_mode': 'Off', 'credit_canary_signal': '13612U Momentum > 0', 'credit_canary_sma_days': 126, 'use_ief_shy_veto': False, 'ief_shy_veto_method': 'Above 126d SMA', 'ief_shy_sma_days': 126, 'ief_shy_veto_scope': 'IEF Only (Standard)', 'ief_shy_veto_fallback': 'PULS', 'use_corr_filter': False, 'corr_keep_n': 3, 'corr_lookback_days': 252}, 'allocations': {'Ultra-Calm': [{'ticker': 'TQQQ', 'weight': 40.0}, {'ticker': 'UPRO', 'weight': 30.0}, {'ticker': 'GLDM', 'weight': 10.0}, {'ticker': 'RSBT', 'weight': 20.0}], 'Calm Bull': [{'ticker': 'TQQQ', 'weight': 40.0}, {'ticker': 'UPRO', 'weight': 30.0}, {'ticker': 'GLDM', 'weight': 10.0}, {'ticker': 'RSBT', 'weight': 20.0}], 'Volatile Bull': [{'ticker': 'TQQQ', 'weight': 20.0}, {'ticker': 'UPRO', 'weight': 15.0}, {'ticker': 'GLDM', 'weight': 15.0}, {'ticker': 'RSBT', 'weight': 50.0}], 'Safe Assets': [{'ticker': 'GLDM', 'weight': 20.0}, {'ticker': 'RSBT', 'weight': 80.0}]}, 'backtest': {'starting_value': 10000.0, 'start_date': '1988-01-01', 'end_date': '2026-12-07', 'trading_frequency': 'Daily', 'weekly_offset': 4, 'rebalance_policy': 'Custom Drift Band', 'drift_band_pct': 5.0, 'annual_drag_pct': 0.05, 'trading_cost_pct': 0.1, 'use_crisis_slippage': True, 'crisis_slippage_extra_pct': 0.15, 'crisis_vol_trigger_pct': 30.0, 'benchmark_ticker': '17% TQQQ, 13% UPRO, 40% QQQ, 30% SPY', 'rolling_years': 5, 'recurring_cashflow': 0.0, 'recurring_frequency': 'Monthly', 'one_time_cashflows': []}, 'live_account': {'account_value': 25000.0, 'current_regime': 'Calm Bull', 'current_risk_on_pct': 100.0, 'last_rebalance_date': '2026-12-07', 'current_shares': {}}}, 'mid_ladder_adaptive': {'name': 'High Growth Switch Adaptive (HGS-A)', 'technical_name': 'HGS-Adaptive Vol Switch (Mono QQQ < 34% +/- 2.0 | 40d InvVol TQQQ/UPRO Inside 70% Equity Bucket | 20% GLDM / 80% RSBT Safe)', 'description': 'Ablation-verified upgrade to High Growth Switch using the exact same 4 ETFs (TQQQ, UPRO, GLDM, RSBT) and 1988+ history: keeps the monolithic 20d QQQ Downside Semivariance < 34% (+/- 2.0) gate and 20% GLDM / 80% RSBT defensive bunker, while replacing the static 40/30 TQQQ/UPRO split with lagged 40-day inverse-volatility weighting (QQQ vs SPY) inside the 70% equity bucket on a 5% drift band.', 'engine_mode': 'Adaptive Dual-Sleeve Vol Switch (HGS-A)', 'vol_basis': 'Single Ticker', 'vol_estimator': 'Downside Semivariance (Rolling)', 'signal_ticker': 'QQQ', 'secondary_signal_ticker': 'SPY', 'use_total_return': True, 'signals': {'s0_vol_days': 20, 's0_vol_threshold': 19.0, 's0_tolerance_pct': 1.5, 's0_delay_days': 1, 's1_ema_days': 100, 's1_tolerance_pct': 1.0, 's1_delay_days': 1, 's2_vol_days': 20, 's2_vol_threshold': 28.0, 's2_tolerance_pct': 2.0, 's2_delay_days': 1, 's4_vol_days': 20, 's4_vol_threshold': 34.0, 's4_tolerance_pct': 2.0, 's4_delay_days': 1, 'use_s5': False, 's5_vol_days': 5, 's5_vol_threshold': 28.0, 's5_tolerance_pct': 0.0, 's5_delay_days': 1, 'mm_vol_days': 22, 'mm_scaling_formula': '1/RV (Inverse Volatility)', 'mm_target_vol': 20.0, 'mm_deadband_pct': 15.0, 'mm_use_crisis_cutoff': False, 'mm_crisis_vol': 40.0, 'mm_delay_days': 1, 'ewma_span_days': 12, 'dual_fast_days': 10, 'dual_slow_days': 22, 'dual_use_downside': True, 'use_vix_overlay': False, 'vix_inversion_exit': 1.0, 'vix_exit_action': 'Step Down One Tier', 'vix_inversion_cap_pct': 50.0, 'vix_enable_fast_reentry': True, 'vix_contango_reentry': 0.95, 'vix_reentry_max_vol': 45.0, 'vix_delay_days': 1, 'sma_mode': 'Single SMA (Price > SMA)', 'sma_fast_days': 50, 'sma_slow_days': 200, 'sma_tolerance_pct': 1.0, 'sma_delay_days': 1, 'use_ief_shy_router': False, 'ief_shy_sma_days': 126, 'ief_shy_delay_days': 1, 'ief_shy_target_tickers': 'IEF, UST, TYD', 'ief_shy_fallback_spec': 'PULS', 'ief_shy_apply_all_regimes': False}, 'haa': {'canary_ticker': 'TIP', 'canary_tickers': [], 'lookback_months': [1, 3, 6, 12], 'canary_score_method': '13612U', 'selection_score_method': '13612U', 'top_n': 4, 'def_top_n': 1, 'def_cash_filter_ticker': '', 'require_positive_off': True, 'abs_mom_ref_ticker': '', 'weighting_method': 'Equal Weight', 'cov_lookback_days': 60, 'max_asset_weight_pct': 100.0, 'offensive_universe': [{'ticker': 'SPY', 'lev2x_ticker': 'SSO', 'label': 'US Large Cap'}, {'ticker': 'IWM', 'lev2x_ticker': 'UWM', 'label': 'US Small Cap'}, {'ticker': 'EFA', 'lev2x_ticker': 'EFO', 'label': 'Intl Developed'}, {'ticker': 'EEM', 'lev2x_ticker': 'EET', 'label': 'Emerging Markets'}, {'ticker': 'VNQ', 'lev2x_ticker': 'URE', 'label': 'US REITs'}, {'ticker': 'DBC', 'lev2x_ticker': 'DBC', 'label': 'Commodities'}, {'ticker': 'IEF', 'lev2x_ticker': 'UST', 'label': 'Interm Treasuries'}, {'ticker': 'TLT', 'lev2x_ticker': 'UBT', 'label': 'Long Treasuries'}], 'defensive_universe': [{'ticker': 'IEF', 'label': 'Interm Treasuries'}, {'ticker': 'BIL', 'label': 'T-Bills (Cash)'}], 'leverage_mode': '1x Native Tickers (or Return-Stacked ETFs)', 'target_leverage': 1.0, 'apply_leverage_to_defensive': False, 'financing_spread_pct': 0.65, 'swap_er_pct': 0.95, 'rebalance_delay_days': 1, 'cash_floor_pct': 0.0, 'cash_floor_ticker': 'BIL', 'credit_canary_mode': 'Off', 'credit_canary_signal': '13612U Momentum > 0', 'credit_canary_sma_days': 126, 'use_ief_shy_veto': False, 'ief_shy_veto_method': 'Above 126d SMA', 'ief_shy_sma_days': 126, 'ief_shy_veto_scope': 'IEF Only (Standard)', 'ief_shy_veto_fallback': 'PULS', 'use_corr_filter': False, 'corr_keep_n': 3, 'corr_lookback_days': 252}, 'hgsa': {'use_dual_sleeve_gate': False, 'sleeve1_ticker': 'TQQQ', 'sleeve1_2x_ticker': 'QLD', 'sleeve1_weight': 40.0, 'sleeve1_signal_ticker': 'QQQ', 'sleeve2_ticker': 'UPRO', 'sleeve2_2x_ticker': 'SSO', 'sleeve2_weight': 30.0, 'sleeve2_signal_ticker': 'SPY', 'sleeve2_vol_days': 20, 'sleeve2_vol_threshold': 26.0, 'sleeve2_tolerance_pct': 2.0, 'equity_weight_mode': 'Inverse Vol (QQQ/SPY)', 'inv_vol_days': 40, 'min_sleeve1_share_pct': 25.0, 'max_sleeve1_share_pct': 75.0, 'def_valve_mode': 'Off', 'def_valve_sma_days': 126, 'def_valve_delay_days': 1, 'def_valve_scope': 'Safe Assets & Partial Defense', 'credit_throttle_mode': 'Off', 'risk_on_ballast': [{'ticker': 'GLDM', 'weight': 33.3}, {'ticker': 'RSBT', 'weight': 66.7}], 'safe_primary': [{'ticker': 'GLDM', 'weight': 20.0}, {'ticker': 'RSBT', 'weight': 80.0}], 'safe_rate_shock': [{'ticker': 'GLDM', 'weight': 20.0}, {'ticker': 'RSBT', 'weight': 80.0}]}, 'allocations': {'Ultra-Calm': [{'ticker': 'TQQQ', 'weight': 40.0}, {'ticker': 'UPRO', 'weight': 30.0}, {'ticker': 'GLDM', 'weight': 10.0}, {'ticker': 'RSBT', 'weight': 20.0}], 'Calm Bull': [{'ticker': 'TQQQ', 'weight': 40.0}, {'ticker': 'UPRO', 'weight': 30.0}, {'ticker': 'GLDM', 'weight': 10.0}, {'ticker': 'RSBT', 'weight': 20.0}], 'Volatile Bull': [{'ticker': 'UPRO', 'weight': 30.0}, {'ticker': 'GLDM', 'weight': 14.0}, {'ticker': 'RSBT', 'weight': 56.0}], 'Safe Assets': [{'ticker': 'GLDM', 'weight': 20.0}, {'ticker': 'RSBT', 'weight': 80.0}]}, 'backtest': {'starting_value': 10000.0, 'start_date': '1988-01-01', 'end_date': '2026-12-07', 'trading_frequency': 'Daily', 'weekly_offset': 4, 'rebalance_policy': 'Custom Drift Band', 'drift_band_pct': 5.0, 'annual_drag_pct': 0.05, 'trading_cost_pct': 0.1, 'use_crisis_slippage': True, 'crisis_slippage_extra_pct': 0.15, 'crisis_vol_trigger_pct': 30.0, 'benchmark_ticker': '17% TQQQ, 13% UPRO, 40% QQQ, 30% SPY', 'rolling_years': 5, 'recurring_cashflow': 0.0, 'recurring_frequency': 'Monthly', 'one_time_cashflows': []}, 'live_account': {'account_value': 25000.0, 'current_regime': 'Calm Bull', 'current_risk_on_pct': 100.0, 'last_rebalance_date': '2026-12-07', 'current_shares': {}}}, 'aggressive_ladder': {'name': 'Aggressive Tech Growth Switch', 'technical_name': 'Aggressive Tech 100% TQQQ Binary S4 (20d Downside Semivariance < 34% +/- 2.0, 5% Drift Band)', 'description': 'High-octane Nasdaq Binary S4 switch (100% TQQQ when 20d QQQ Downside Semivariance < 34% +/- 2.0, else 80% RSBT / 20% GLDM) with 5% drift-band rebalancing and crisis-spread slippage.', 'engine_mode': 'Binary S4 (Single Vol Gate)', 'vol_basis': 'Single Ticker', 'vol_estimator': 'Downside Semivariance (Rolling)', 'signal_ticker': 'QQQ', 'secondary_signal_ticker': 'SPY', 'use_total_return': True, 'signals': {'s0_vol_days': 20, 's0_vol_threshold': 19.0, 's0_tolerance_pct': 1.5, 's0_delay_days': 1, 's1_ema_days': 100, 's1_tolerance_pct': 1.0, 's1_delay_days': 1, 's2_vol_days': 20, 's2_vol_threshold': 28.0, 's2_tolerance_pct': 2.0, 's2_delay_days': 1, 's4_vol_days': 20, 's4_vol_threshold': 34.0, 's4_tolerance_pct': 2.0, 's4_delay_days': 1, 'use_s5': True, 's5_vol_days': 5, 's5_vol_threshold': 28.0, 's5_tolerance_pct': 0.0, 's5_delay_days': 1, 'mm_vol_days': 22, 'mm_scaling_formula': '1/RV (Inverse Volatility)', 'mm_target_vol': 18.0, 'mm_deadband_pct': 15.0, 'mm_use_crisis_cutoff': False, 'mm_crisis_vol': 40.0, 'mm_delay_days': 1, 'ewma_span_days': 12, 'dual_fast_days': 10, 'dual_slow_days': 22, 'dual_use_downside': True, 'use_vix_overlay': False, 'vix_inversion_exit': 1.0, 'vix_exit_action': 'Step Down One Tier', 'vix_inversion_cap_pct': 50.0, 'vix_enable_fast_reentry': True, 'vix_contango_reentry': 0.95, 'vix_reentry_max_vol': 45.0, 'vix_delay_days': 1, 'sma_mode': 'Single SMA (Price > SMA)', 'sma_fast_days': 50, 'sma_slow_days': 200, 'sma_tolerance_pct': 1.0, 'sma_delay_days': 1, 'use_ief_shy_router': False, 'ief_shy_sma_days': 126, 'ief_shy_delay_days': 1, 'ief_shy_target_tickers': 'IEF, UST, TYD', 'ief_shy_fallback_spec': 'PULS', 'ief_shy_apply_all_regimes': False}, 'haa': {'canary_ticker': 'TIP', 'canary_tickers': [], 'lookback_months': [1, 3, 6, 12], 'canary_score_method': '13612U', 'selection_score_method': '13612U', 'top_n': 4, 'def_top_n': 1, 'def_cash_filter_ticker': '', 'require_positive_off': True, 'abs_mom_ref_ticker': '', 'weighting_method': 'Equal Weight', 'cov_lookback_days': 60, 'max_asset_weight_pct': 100.0, 'offensive_universe': [{'ticker': 'SPY', 'lev2x_ticker': 'SSO', 'label': 'US Large Cap'}, {'ticker': 'IWM', 'lev2x_ticker': 'UWM', 'label': 'US Small Cap'}, {'ticker': 'EFA', 'lev2x_ticker': 'EFO', 'label': 'Intl Developed'}, {'ticker': 'EEM', 'lev2x_ticker': 'EET', 'label': 'Emerging Markets'}, {'ticker': 'VNQ', 'lev2x_ticker': 'URE', 'label': 'US REITs'}, {'ticker': 'DBC', 'lev2x_ticker': 'DBC', 'label': 'Commodities'}, {'ticker': 'IEF', 'lev2x_ticker': 'UST', 'label': 'Interm Treasuries'}, {'ticker': 'TLT', 'lev2x_ticker': 'UBT', 'label': 'Long Treasuries'}], 'defensive_universe': [{'ticker': 'IEF', 'label': 'Interm Treasuries'}, {'ticker': 'BIL', 'label': 'T-Bills (Cash)'}], 'leverage_mode': '1x Native Tickers (or Return-Stacked ETFs)', 'target_leverage': 1.0, 'apply_leverage_to_defensive': False, 'financing_spread_pct': 0.65, 'swap_er_pct': 0.95, 'rebalance_delay_days': 1, 'cash_floor_pct': 0.0, 'cash_floor_ticker': 'BIL', 'credit_canary_mode': 'Off', 'credit_canary_signal': '13612U Momentum > 0', 'credit_canary_sma_days': 126, 'use_ief_shy_veto': False, 'ief_shy_veto_method': 'Above 126d SMA', 'ief_shy_sma_days': 126, 'ief_shy_veto_scope': 'IEF Only (Standard)', 'ief_shy_veto_fallback': 'PULS', 'use_corr_filter': False, 'corr_keep_n': 3, 'corr_lookback_days': 252}, 'allocations': {'Ultra-Calm': [{'ticker': 'TQQQ', 'weight': 100.0}], 'Calm Bull': [{'ticker': 'TQQQ', 'weight': 100.0}], 'Volatile Bull': [{'ticker': 'QLD', 'weight': 100.0}], 'Safe Assets': [{'ticker': 'RSBT', 'weight': 80.0}, {'ticker': 'GLDM', 'weight': 20.0}]}, 'backtest': {'starting_value': 10000.0, 'start_date': '1988-01-01', 'end_date': '2026-12-07', 'trading_frequency': 'Daily', 'weekly_offset': 4, 'rebalance_policy': 'Custom Drift Band', 'drift_band_pct': 5.0, 'annual_drag_pct': 0.05, 'trading_cost_pct': 0.1, 'use_crisis_slippage': True, 'crisis_slippage_extra_pct': 0.15, 'crisis_vol_trigger_pct': 30.0, 'benchmark_ticker': '60% TQQQ, 40% QQQ', 'rolling_years': 5, 'recurring_cashflow': 0.0, 'recurring_frequency': 'Monthly', 'one_time_cashflows': []}, 'live_account': {'account_value': 25000.0, 'current_regime': 'Calm Bull', 'current_risk_on_pct': 100.0, 'last_rebalance_date': '2026-12-07', 'current_shares': {}}}, 'haa_lab': {'name': 'HAA & Leveraged HAA Lab', 'technical_name': 'Hybrid Asset Allocation (TIP Canary / 13612U / 1x, 1.5x, 2x & Return-Stacked)', 'description': 'Monthly Keller & Keuning Hybrid Asset Allocation evaluated on daily closes for apples-to-apples drawdown and UPI comparison against volatility-gated ladders. Switch between 1x HAA-Balanced, HAA-Simple, Return-Stacked HAA (RSST/RSSB/RSBT), 1.5x/2x synthetic leverage, or 2x ETF swaps.', 'engine_mode': 'Hybrid Asset Allocation (HAA)', 'vol_basis': 'Single Ticker', 'vol_estimator': 'Standard Rolling (Total)', 'signal_ticker': 'TIP', 'secondary_signal_ticker': 'SPY', 'use_total_return': True, 'signals': {'s0_vol_days': 20, 's0_vol_threshold': 19.0, 's0_tolerance_pct': 1.5, 's0_delay_days': 1, 's1_ema_days': 100, 's1_tolerance_pct': 1.0, 's1_delay_days': 1, 's2_vol_days': 20, 's2_vol_threshold': 28.0, 's2_tolerance_pct': 2.0, 's2_delay_days': 1, 's4_vol_days': 20, 's4_vol_threshold': 32.0, 's4_tolerance_pct': 2.0, 's4_delay_days': 1, 'use_s5': False, 's5_vol_days': 5, 's5_vol_threshold': 28.0, 's5_tolerance_pct': 0.0, 's5_delay_days': 1, 'mm_vol_days': 22, 'mm_scaling_formula': '1/RV (Inverse Volatility)', 'mm_target_vol': 20.0, 'mm_deadband_pct': 15.0, 'mm_use_crisis_cutoff': False, 'mm_crisis_vol': 40.0, 'mm_delay_days': 1, 'ewma_span_days': 12, 'dual_fast_days': 10, 'dual_slow_days': 22, 'dual_use_downside': True, 'use_vix_overlay': False, 'vix_inversion_exit': 1.0, 'vix_exit_action': 'Step Down One Tier', 'vix_inversion_cap_pct': 50.0, 'vix_enable_fast_reentry': True, 'vix_contango_reentry': 0.95, 'vix_reentry_max_vol': 45.0, 'vix_delay_days': 1, 'sma_mode': 'Single SMA (Price > SMA)', 'sma_fast_days': 50, 'sma_slow_days': 200, 'sma_tolerance_pct': 1.0, 'sma_delay_days': 1, 'use_ief_shy_router': False, 'ief_shy_sma_days': 126, 'ief_shy_delay_days': 1, 'ief_shy_target_tickers': 'IEF, UST, TYD', 'ief_shy_fallback_spec': 'PULS', 'ief_shy_apply_all_regimes': False}, 'haa': {'canary_ticker': 'TIP', 'canary_tickers': [], 'lookback_months': [1, 3, 6, 12], 'canary_score_method': '13612U', 'selection_score_method': '13612U', 'top_n': 4, 'def_top_n': 1, 'def_cash_filter_ticker': '', 'require_positive_off': True, 'abs_mom_ref_ticker': '', 'weighting_method': 'Equal Weight', 'cov_lookback_days': 60, 'max_asset_weight_pct': 100.0, 'offensive_universe': [{'ticker': 'SPY', 'lev2x_ticker': 'SSO', 'label': 'US Large Cap'}, {'ticker': 'IWM', 'lev2x_ticker': 'UWM', 'label': 'US Small Cap'}, {'ticker': 'EFA', 'lev2x_ticker': 'EFO', 'label': 'Intl Developed'}, {'ticker': 'EEM', 'lev2x_ticker': 'EET', 'label': 'Emerging Markets'}, {'ticker': 'VNQ', 'lev2x_ticker': 'URE', 'label': 'US REITs'}, {'ticker': 'DBC', 'lev2x_ticker': 'DBC', 'label': 'Commodities'}, {'ticker': 'IEF', 'lev2x_ticker': 'UST', 'label': 'Interm Treasuries'}, {'ticker': 'TLT', 'lev2x_ticker': 'UBT', 'label': 'Long Treasuries'}], 'defensive_universe': [{'ticker': 'IEF', 'label': 'Interm Treasuries'}, {'ticker': 'BIL', 'label': 'T-Bills (Cash)'}], 'leverage_mode': '1x Native Tickers (or Return-Stacked ETFs)', 'target_leverage': 1.0, 'apply_leverage_to_defensive': False, 'financing_spread_pct': 0.65, 'swap_er_pct': 0.95, 'rebalance_delay_days': 1, 'cash_floor_pct': 0.0, 'cash_floor_ticker': 'BIL', 'credit_canary_mode': 'Off', 'credit_canary_signal': '13612U Momentum > 0', 'credit_canary_sma_days': 126, 'use_ief_shy_veto': False, 'ief_shy_veto_method': 'Above 126d SMA', 'ief_shy_sma_days': 126, 'ief_shy_veto_scope': 'IEF Only (Standard)', 'ief_shy_veto_fallback': 'PULS', 'use_corr_filter': False, 'corr_keep_n': 3, 'corr_lookback_days': 252}, 'allocations': {'Calm Bull': [{'ticker': 'SPY', 'weight': 100.0}], 'Safe Assets': [{'ticker': 'IEF', 'weight': 50.0}, {'ticker': 'BIL', 'weight': 50.0}]}, 'backtest': {'starting_value': 10000.0, 'start_date': '2001-01-01', 'end_date': '2026-12-07', 'trading_frequency': 'Daily', 'weekly_offset': 4, 'rebalance_policy': 'Switch + 90-Day Quarterly', 'drift_band_pct': 5.0, 'annual_drag_pct': 0.05, 'trading_cost_pct': 0.05, 'use_crisis_slippage': False, 'crisis_slippage_extra_pct': 0.15, 'crisis_vol_trigger_pct': 30.0, 'benchmark_ticker': '70% SPY, 30% IEF', 'rolling_years': 5, 'recurring_cashflow': 0.0, 'recurring_frequency': 'Monthly', 'one_time_cashflows': []}, 'live_account': {'account_value': 50000.0, 'current_regime': 'Calm Bull', 'current_risk_on_pct': 100.0, 'last_rebalance_date': '2026-12-07', 'current_shares': {}}}, 'haa_light': {'name': 'Light Monthly Rotation', 'technical_name': 'Light HAA-Balanced (50% HAA-Balanced / 50% Permanent PULS Ultra-Short Bond Floor)', 'description': 'Lower-drawdown monthly rotation pairing a permanent 50% ultra-short investment-grade bond floor (PULS) with 50% classic HAA-Balanced (TIP canary + top 4 of 8 global asset classes) for gentler dips.', 'engine_mode': 'Hybrid Asset Allocation (HAA)', 'vol_basis': 'Single Ticker', 'vol_estimator': 'Standard Rolling (Total)', 'signal_ticker': 'TIP', 'secondary_signal_ticker': 'SPY', 'use_total_return': True, 'signals': {'s0_vol_days': 20, 's0_vol_threshold': 19.0, 's0_tolerance_pct': 1.5, 's0_delay_days': 1, 's1_ema_days': 100, 's1_tolerance_pct': 1.0, 's1_delay_days': 1, 's2_vol_days': 20, 's2_vol_threshold': 28.0, 's2_tolerance_pct': 2.0, 's2_delay_days': 1, 's4_vol_days': 20, 's4_vol_threshold': 32.0, 's4_tolerance_pct': 2.0, 's4_delay_days': 1, 'use_s5': False, 's5_vol_days': 5, 's5_vol_threshold': 28.0, 's5_tolerance_pct': 0.0, 's5_delay_days': 1, 'mm_vol_days': 22, 'mm_scaling_formula': '1/RV (Inverse Volatility)', 'mm_target_vol': 20.0, 'mm_deadband_pct': 15.0, 'mm_use_crisis_cutoff': False, 'mm_crisis_vol': 40.0, 'mm_delay_days': 1, 'ewma_span_days': 12, 'dual_fast_days': 10, 'dual_slow_days': 22, 'dual_use_downside': True, 'use_vix_overlay': False, 'vix_inversion_exit': 1.0, 'vix_exit_action': 'Step Down One Tier', 'vix_inversion_cap_pct': 50.0, 'vix_enable_fast_reentry': True, 'vix_contango_reentry': 0.95, 'vix_reentry_max_vol': 45.0, 'vix_delay_days': 1, 'sma_mode': 'Single SMA (Price > SMA)', 'sma_fast_days': 50, 'sma_slow_days': 200, 'sma_tolerance_pct': 1.0, 'sma_delay_days': 1, 'use_ief_shy_router': False, 'ief_shy_sma_days': 126, 'ief_shy_delay_days': 1, 'ief_shy_target_tickers': 'IEF, UST, TYD', 'ief_shy_fallback_spec': 'PULS', 'ief_shy_apply_all_regimes': False}, 'haa': {'canary_ticker': 'TIP', 'canary_tickers': [], 'lookback_months': [1, 3, 6, 12], 'canary_score_method': '13612U', 'selection_score_method': '13612U', 'top_n': 4, 'def_top_n': 1, 'def_cash_filter_ticker': '', 'require_positive_off': True, 'abs_mom_ref_ticker': '', 'weighting_method': 'Equal Weight', 'cov_lookback_days': 60, 'max_asset_weight_pct': 100.0, 'offensive_universe': [{'ticker': 'SPY', 'lev2x_ticker': 'SSO', 'label': 'US Large Cap'}, {'ticker': 'IWM', 'lev2x_ticker': 'UWM', 'label': 'US Small Cap'}, {'ticker': 'EFA', 'lev2x_ticker': 'EFO', 'label': 'Intl Developed'}, {'ticker': 'EEM', 'lev2x_ticker': 'EET', 'label': 'Emerging Markets'}, {'ticker': 'VNQ', 'lev2x_ticker': 'URE', 'label': 'US REITs'}, {'ticker': 'DBC', 'lev2x_ticker': 'DBC', 'label': 'Commodities'}, {'ticker': 'IEF', 'lev2x_ticker': 'UST', 'label': 'Interm Treasuries'}, {'ticker': 'TLT', 'lev2x_ticker': 'UBT', 'label': 'Long Treasuries'}], 'defensive_universe': [{'ticker': 'IEF', 'label': 'Interm Treasuries'}, {'ticker': 'BIL', 'label': 'T-Bills (Cash)'}], 'leverage_mode': '1x Native Tickers (or Return-Stacked ETFs)', 'target_leverage': 1.0, 'apply_leverage_to_defensive': False, 'financing_spread_pct': 0.65, 'swap_er_pct': 0.95, 'rebalance_delay_days': 1, 'cash_floor_pct': 50.0, 'cash_floor_ticker': 'PULS', 'credit_canary_mode': 'Off', 'credit_canary_signal': '13612U Momentum > 0', 'credit_canary_sma_days': 126, 'use_ief_shy_veto': False, 'ief_shy_veto_method': 'Above 126d SMA', 'ief_shy_sma_days': 126, 'ief_shy_veto_scope': 'IEF Only (Standard)', 'ief_shy_veto_fallback': 'PULS', 'use_corr_filter': False, 'corr_keep_n': 3, 'corr_lookback_days': 252}, 'allocations': {'Calm Bull': [{'ticker': 'SPY', 'weight': 50.0}, {'ticker': 'PULS', 'weight': 50.0}], 'Safe Assets': [{'ticker': 'IEF', 'weight': 50.0}, {'ticker': 'PULS', 'weight': 50.0}]}, 'backtest': {'starting_value': 10000.0, 'start_date': '2001-01-01', 'end_date': '2026-12-07', 'trading_frequency': 'Daily', 'weekly_offset': 4, 'rebalance_policy': 'Switch + 90-Day Quarterly', 'drift_band_pct': 5.0, 'annual_drag_pct': 0.05, 'trading_cost_pct': 0.05, 'use_crisis_slippage': False, 'crisis_slippage_extra_pct': 0.15, 'crisis_vol_trigger_pct': 30.0, 'benchmark_ticker': '30% SPY, 70% IEF', 'rolling_years': 5, 'recurring_cashflow': 0.0, 'recurring_frequency': 'Monthly', 'one_time_cashflows': []}, 'live_account': {'account_value': 25000.0, 'current_regime': 'Calm Bull', 'current_risk_on_pct': 50.0, 'last_rebalance_date': '2026-12-07', 'current_shares': {}}}, 'factor_real9_1_5x': {'name': 'FactorReal9 1.5x', 'technical_name': 'FactorReal9 Monthly Rotation (TIP & HYG/IEF Strict AND / Top 4 of 9 Avg 1-3-6-12M InvV40 -> TLT/IEF/PULS)', 'description': 'Monthly factor and cross-asset rotation ranking 9 ETFs (SPMO, QUAL, QQQ, IWM, EFA, EEM, GLDM, DBC, TLT) by equal-weighted 1/3/6/12-month momentum and weighting the top 4 by 40-day inverse volatility. Requires both TIP and HYG/IEF 13612U momentum > 0 (Strict AND); otherwise rotates into TLT, IEF, or PULS.', 'engine_mode': 'Hybrid Asset Allocation (HAA)', 'vol_basis': 'Single Ticker', 'vol_estimator': 'Standard Rolling (Total)', 'signal_ticker': 'TIP', 'secondary_signal_ticker': 'SPY', 'use_total_return': True, 'signals': {'s0_vol_days': 20, 's0_vol_threshold': 19.0, 's0_tolerance_pct': 1.5, 's0_delay_days': 1, 's1_ema_days': 100, 's1_tolerance_pct': 1.0, 's1_delay_days': 1, 's2_vol_days': 20, 's2_vol_threshold': 28.0, 's2_tolerance_pct': 2.0, 's2_delay_days': 1, 's4_vol_days': 20, 's4_vol_threshold': 32.0, 's4_tolerance_pct': 2.0, 's4_delay_days': 1, 'use_s5': False, 's5_vol_days': 5, 's5_vol_threshold': 28.0, 's5_tolerance_pct': 0.0, 's5_delay_days': 1, 'mm_vol_days': 22, 'mm_scaling_formula': '1/RV (Inverse Volatility)', 'mm_target_vol': 20.0, 'mm_deadband_pct': 15.0, 'mm_use_crisis_cutoff': False, 'mm_crisis_vol': 40.0, 'mm_delay_days': 1, 'ewma_span_days': 12, 'dual_fast_days': 10, 'dual_slow_days': 22, 'dual_use_downside': True, 'use_vix_overlay': False, 'vix_inversion_exit': 1.0, 'vix_exit_action': 'Step Down One Tier', 'vix_inversion_cap_pct': 50.0, 'vix_enable_fast_reentry': True, 'vix_contango_reentry': 0.95, 'vix_reentry_max_vol': 45.0, 'vix_delay_days': 1, 'sma_mode': 'Single SMA (Price > SMA)', 'sma_fast_days': 50, 'sma_slow_days': 200, 'sma_tolerance_pct': 1.0, 'sma_delay_days': 1, 'use_ief_shy_router': False, 'ief_shy_sma_days': 126, 'ief_shy_delay_days': 1, 'ief_shy_target_tickers': 'IEF, UST, TYD', 'ief_shy_fallback_spec': 'PULS', 'ief_shy_apply_all_regimes': False}, 'haa': {'canary_ticker': 'TIP', 'canary_tickers': ['TIP'], 'lookback_months': [1, 3, 6, 12], 'canary_score_method': '13612U', 'selection_score_method': 'Lookback Avg', 'top_n': 4, 'def_top_n': 1, 'def_cash_filter_ticker': '', 'require_positive_off': True, 'abs_mom_ref_ticker': '', 'weighting_method': 'Inverse Volatility', 'cov_lookback_days': 40, 'max_asset_weight_pct': 100.0, 'offensive_universe': [{'ticker': 'SPMO', 'lev2x_ticker': 'SPMO', 'label': 'US Momentum'}, {'ticker': 'QUAL', 'lev2x_ticker': 'QUAL', 'label': 'US Quality'}, {'ticker': 'QQQ', 'lev2x_ticker': 'QLD', 'label': 'Nasdaq-100'}, {'ticker': 'IWM', 'lev2x_ticker': 'UWM', 'label': 'US Small Cap'}, {'ticker': 'EFA', 'lev2x_ticker': 'EFO', 'label': 'Intl Developed'}, {'ticker': 'EEM', 'lev2x_ticker': 'EET', 'label': 'Emerging Markets'}, {'ticker': 'GLDM', 'lev2x_ticker': 'GLDM', 'label': 'Gold'}, {'ticker': 'DBC', 'lev2x_ticker': 'DBC', 'label': 'Commodities'}, {'ticker': 'TLT', 'lev2x_ticker': 'EDV', 'label': 'Long Treasuries'}], 'defensive_universe': [{'ticker': 'TLT', 'label': 'Long Treasuries'}, {'ticker': 'IEF', 'label': 'Interm Treasuries'}, {'ticker': 'PULS', 'label': 'Ultra-Short IG Bond'}], 'leverage_mode': '2x Leveraged ETF Mapping (Auto-Swap)', 'target_leverage': 1.5, 'apply_leverage_to_defensive': False, 'financing_spread_pct': 0.65, 'swap_er_pct': 0.95, 'rebalance_delay_days': 1, 'cash_floor_pct': 0.0, 'cash_floor_ticker': 'PULS', 'credit_canary_mode': 'Strict AND Gate (Canary & HYG/IEF)', 'credit_canary_signal': '13612U Momentum > 0', 'credit_canary_sma_days': 126, 'use_ief_shy_veto': False, 'ief_shy_veto_method': 'Above 126d SMA', 'ief_shy_sma_days': 126, 'ief_shy_veto_scope': 'IEF Only (Standard)', 'ief_shy_veto_fallback': 'PULS', 'use_corr_filter': False, 'corr_keep_n': 3, 'corr_lookback_days': 252}, 'allocations': {'Calm Bull': [{'ticker': 'SPY', 'weight': 100.0}], 'Safe Assets': [{'ticker': 'PULS', 'weight': 100.0}]}, 'backtest': {'starting_value': 10000.0, 'start_date': '2001-01-01', 'end_date': '2026-12-07', 'trading_frequency': 'Daily', 'weekly_offset': 4, 'rebalance_policy': 'Switch + 90-Day Quarterly', 'drift_band_pct': 5.0, 'annual_drag_pct': 0.05, 'trading_cost_pct': 0.05, 'use_crisis_slippage': False, 'crisis_slippage_extra_pct': 0.15, 'crisis_vol_trigger_pct': 30.0, 'benchmark_ticker': 'SPY', 'rolling_years': 5, 'recurring_cashflow': 0.0, 'recurring_frequency': 'Monthly', 'one_time_cashflows': []}, 'live_account': {'account_value': 25000.0, 'current_regime': 'Calm Bull', 'current_risk_on_pct': 100.0, 'last_rebalance_date': '2026-12-07', 'current_shares': {}}}, 'factor_real9': {'name': 'FactorReal9', 'technical_name': 'FactorReal9 Monthly Rotation (TIP & HYG/IEF Strict AND / Top 4 of 9 Avg 1-3-6-12M InvV40 -> TLT/IEF/PULS)', 'description': 'Monthly factor and cross-asset rotation ranking 9 ETFs (SPMO, QUAL, QQQ, IWM, EFA, EEM, GLDM, DBC, TLT) by equal-weighted 1/3/6/12-month momentum and weighting the top 4 by 40-day inverse volatility. Requires both TIP and HYG/IEF 13612U momentum > 0 (Strict AND); otherwise rotates into TLT, IEF, or PULS.', 'engine_mode': 'Hybrid Asset Allocation (HAA)', 'vol_basis': 'Single Ticker', 'vol_estimator': 'Standard Rolling (Total)', 'signal_ticker': 'TIP', 'secondary_signal_ticker': 'SPY', 'use_total_return': True, 'signals': {'s0_vol_days': 20, 's0_vol_threshold': 19.0, 's0_tolerance_pct': 1.5, 's0_delay_days': 1, 's1_ema_days': 100, 's1_tolerance_pct': 1.0, 's1_delay_days': 1, 's2_vol_days': 20, 's2_vol_threshold': 28.0, 's2_tolerance_pct': 2.0, 's2_delay_days': 1, 's4_vol_days': 20, 's4_vol_threshold': 32.0, 's4_tolerance_pct': 2.0, 's4_delay_days': 1, 'use_s5': False, 's5_vol_days': 5, 's5_vol_threshold': 28.0, 's5_tolerance_pct': 0.0, 's5_delay_days': 1, 'mm_vol_days': 22, 'mm_scaling_formula': '1/RV (Inverse Volatility)', 'mm_target_vol': 20.0, 'mm_deadband_pct': 15.0, 'mm_use_crisis_cutoff': False, 'mm_crisis_vol': 40.0, 'mm_delay_days': 1, 'ewma_span_days': 12, 'dual_fast_days': 10, 'dual_slow_days': 22, 'dual_use_downside': True, 'use_vix_overlay': False, 'vix_inversion_exit': 1.0, 'vix_exit_action': 'Step Down One Tier', 'vix_inversion_cap_pct': 50.0, 'vix_enable_fast_reentry': True, 'vix_contango_reentry': 0.95, 'vix_reentry_max_vol': 45.0, 'vix_delay_days': 1, 'sma_mode': 'Single SMA (Price > SMA)', 'sma_fast_days': 50, 'sma_slow_days': 200, 'sma_tolerance_pct': 1.0, 'sma_delay_days': 1, 'use_ief_shy_router': False, 'ief_shy_sma_days': 126, 'ief_shy_delay_days': 1, 'ief_shy_target_tickers': 'IEF, UST, TYD', 'ief_shy_fallback_spec': 'PULS', 'ief_shy_apply_all_regimes': False}, 'haa': {'canary_ticker': 'TIP', 'canary_tickers': ['TIP'], 'lookback_months': [1, 3, 6, 12], 'canary_score_method': '13612U', 'selection_score_method': 'Lookback Avg', 'top_n': 4, 'def_top_n': 1, 'def_cash_filter_ticker': '', 'require_positive_off': True, 'abs_mom_ref_ticker': '', 'weighting_method': 'Inverse Volatility', 'cov_lookback_days': 40, 'max_asset_weight_pct': 100.0, 'offensive_universe': [{'ticker': 'SPMO', 'lev2x_ticker': 'SPMO', 'label': 'US Momentum'}, {'ticker': 'QUAL', 'lev2x_ticker': 'QUAL', 'label': 'US Quality'}, {'ticker': 'QQQ', 'lev2x_ticker': 'QLD', 'label': 'Nasdaq-100'}, {'ticker': 'IWM', 'lev2x_ticker': 'UWM', 'label': 'US Small Cap'}, {'ticker': 'EFA', 'lev2x_ticker': 'EFO', 'label': 'Intl Developed'}, {'ticker': 'EEM', 'lev2x_ticker': 'EET', 'label': 'Emerging Markets'}, {'ticker': 'GLDM', 'lev2x_ticker': 'GLDM', 'label': 'Gold'}, {'ticker': 'DBC', 'lev2x_ticker': 'DBC', 'label': 'Commodities'}, {'ticker': 'TLT', 'lev2x_ticker': 'EDV', 'label': 'Long Treasuries'}], 'defensive_universe': [{'ticker': 'TLT', 'label': 'Long Treasuries'}, {'ticker': 'IEF', 'label': 'Interm Treasuries'}, {'ticker': 'PULS', 'label': 'Ultra-Short IG Bond'}], 'leverage_mode': '1x Native Tickers (or Return-Stacked ETFs)', 'target_leverage': 1.0, 'apply_leverage_to_defensive': False, 'financing_spread_pct': 0.65, 'swap_er_pct': 0.95, 'rebalance_delay_days': 1, 'cash_floor_pct': 0.0, 'cash_floor_ticker': 'PULS', 'credit_canary_mode': 'Strict AND Gate (Canary & HYG/IEF)', 'credit_canary_signal': '13612U Momentum > 0', 'credit_canary_sma_days': 126, 'use_ief_shy_veto': False, 'ief_shy_veto_method': 'Above 126d SMA', 'ief_shy_sma_days': 126, 'ief_shy_veto_scope': 'IEF Only (Standard)', 'ief_shy_veto_fallback': 'PULS', 'use_corr_filter': False, 'corr_keep_n': 3, 'corr_lookback_days': 252}, 'allocations': {'Calm Bull': [{'ticker': 'SPY', 'weight': 100.0}], 'Safe Assets': [{'ticker': 'PULS', 'weight': 100.0}]}, 'backtest': {'starting_value': 10000.0, 'start_date': '2001-01-01', 'end_date': '2026-12-07', 'trading_frequency': 'Daily', 'weekly_offset': 4, 'rebalance_policy': 'Switch + 90-Day Quarterly', 'drift_band_pct': 5.0, 'annual_drag_pct': 0.05, 'trading_cost_pct': 0.05, 'use_crisis_slippage': False, 'crisis_slippage_extra_pct': 0.15, 'crisis_vol_trigger_pct': 30.0, 'benchmark_ticker': 'SPY', 'rolling_years': 5, 'recurring_cashflow': 0.0, 'recurring_frequency': 'Monthly', 'one_time_cashflows': []}, 'live_account': {'account_value': 25000.0, 'current_regime': 'Calm Bull', 'current_risk_on_pct': 100.0, 'last_rebalance_date': '2026-12-07', 'current_shares': {}}}, 'baa_g12': {'name': 'BAA-G12 (Bold Asset Allocation)', 'technical_name': 'Keller & Keuning BAA-G12 Balanced (4-Canary 13612W / Top 6 Offensive / Top 3 Defensive SMA12)', 'description': 'Multi-canary monthly rotation checking 4 global barometers (SPY, EFA, EEM, AGG) via 13612W momentum. When all 4 are positive, holds Top 6 of 12 offensive assets by 13-month SMA ratio; if any canary turns negative, shifts into Top 3 of 7 defensive assets (replacing any asset trailing BIL with BIL).', 'engine_mode': 'Bold Asset Allocation (BAA-G12)', 'vol_basis': 'Single Ticker', 'vol_estimator': 'Standard Rolling (Total)', 'signal_ticker': 'SPY', 'secondary_signal_ticker': 'AGG', 'use_total_return': True, 'signals': {'s0_vol_days': 20, 's0_vol_threshold': 19.0, 's0_tolerance_pct': 1.5, 's0_delay_days': 1, 's1_ema_days': 100, 's1_tolerance_pct': 1.0, 's1_delay_days': 1, 's2_vol_days': 20, 's2_vol_threshold': 28.0, 's2_tolerance_pct': 2.0, 's2_delay_days': 1, 's4_vol_days': 20, 's4_vol_threshold': 32.0, 's4_tolerance_pct': 2.0, 's4_delay_days': 1, 'use_s5': False, 's5_vol_days': 5, 's5_vol_threshold': 28.0, 's5_tolerance_pct': 0.0, 's5_delay_days': 1, 'mm_vol_days': 22, 'mm_scaling_formula': '1/RV (Inverse Volatility)', 'mm_target_vol': 20.0, 'mm_deadband_pct': 15.0, 'mm_use_crisis_cutoff': False, 'mm_crisis_vol': 40.0, 'mm_delay_days': 1, 'ewma_span_days': 12, 'dual_fast_days': 10, 'dual_slow_days': 22, 'dual_use_downside': True, 'use_vix_overlay': False, 'vix_inversion_exit': 1.0, 'vix_exit_action': 'Step Down One Tier', 'vix_inversion_cap_pct': 50.0, 'vix_enable_fast_reentry': True, 'vix_contango_reentry': 0.95, 'vix_reentry_max_vol': 45.0, 'vix_delay_days': 1, 'sma_mode': 'Single SMA (Price > SMA)', 'sma_fast_days': 50, 'sma_slow_days': 200, 'sma_tolerance_pct': 1.0, 'sma_delay_days': 1, 'use_ief_shy_router': False, 'ief_shy_sma_days': 126, 'ief_shy_delay_days': 1, 'ief_shy_target_tickers': 'IEF, UST, TYD', 'ief_shy_fallback_spec': 'PULS', 'ief_shy_apply_all_regimes': False}, 'haa': {'canary_ticker': 'SPY', 'canary_tickers': ['SPY', 'EFA', 'EEM', 'AGG'], 'lookback_months': [1, 3, 6, 12], 'canary_score_method': '13612W', 'selection_score_method': 'SMA12 Ratio', 'top_n': 6, 'def_top_n': 3, 'def_cash_filter_ticker': 'BIL', 'require_positive_off': False, 'abs_mom_ref_ticker': '', 'weighting_method': 'Equal Weight', 'cov_lookback_days': 60, 'max_asset_weight_pct': 100.0, 'offensive_universe': [{'ticker': 'SPY', 'lev2x_ticker': 'SSO', 'label': 'US Large Cap'}, {'ticker': 'QQQ', 'lev2x_ticker': 'QLD', 'label': 'Nasdaq-100'}, {'ticker': 'IWM', 'lev2x_ticker': 'UWM', 'label': 'US Small Cap'}, {'ticker': 'VGK', 'lev2x_ticker': 'VGK', 'label': 'Europe Equities'}, {'ticker': 'EWJ', 'lev2x_ticker': 'EWJ', 'label': 'Japan Equities'}, {'ticker': 'EEM', 'lev2x_ticker': 'EET', 'label': 'Emerging Markets'}, {'ticker': 'VNQ', 'lev2x_ticker': 'URE', 'label': 'US REITs'}, {'ticker': 'DBC', 'lev2x_ticker': 'DBC', 'label': 'Commodities'}, {'ticker': 'GLDM', 'lev2x_ticker': 'GLDM', 'label': 'Gold'}, {'ticker': 'TLT', 'lev2x_ticker': 'UBT', 'label': 'Long Treasuries'}, {'ticker': 'HYG', 'lev2x_ticker': 'HYG', 'label': 'High-Yield Corp'}, {'ticker': 'LQD', 'lev2x_ticker': 'LQD', 'label': 'IG Corporate'}], 'defensive_universe': [{'ticker': 'TIP', 'label': 'TIPS'}, {'ticker': 'DBC', 'label': 'Commodities'}, {'ticker': 'BIL', 'label': 'T-Bills (Cash)'}, {'ticker': 'IEF', 'label': 'Interm Treasuries'}, {'ticker': 'TLT', 'label': 'Long Treasuries'}, {'ticker': 'LQD', 'label': 'IG Corporate'}, {'ticker': 'AGG', 'label': 'US Aggregate Bond'}], 'leverage_mode': '1x Native Tickers (or Return-Stacked ETFs)', 'target_leverage': 1.0, 'apply_leverage_to_defensive': False, 'financing_spread_pct': 0.65, 'swap_er_pct': 0.95, 'rebalance_delay_days': 1, 'cash_floor_pct': 0.0, 'cash_floor_ticker': 'BIL', 'credit_canary_mode': 'Off', 'credit_canary_signal': '13612U Momentum > 0', 'credit_canary_sma_days': 126, 'use_ief_shy_veto': False, 'ief_shy_veto_method': 'Above 126d SMA', 'ief_shy_sma_days': 126, 'ief_shy_veto_scope': 'IEF Only (Standard)', 'ief_shy_veto_fallback': 'PULS', 'use_corr_filter': False, 'corr_keep_n': 3, 'corr_lookback_days': 252}, 'allocations': {'Calm Bull': [{'ticker': 'SPY', 'weight': 100.0}], 'Safe Assets': [{'ticker': 'BIL', 'weight': 100.0}]}, 'backtest': {'starting_value': 10000.0, 'start_date': '2001-01-01', 'end_date': '2026-12-07', 'trading_frequency': 'Daily', 'weekly_offset': 4, 'rebalance_policy': 'Switch + 90-Day Quarterly', 'drift_band_pct': 5.0, 'annual_drag_pct': 0.05, 'trading_cost_pct': 0.05, 'use_crisis_slippage': False, 'crisis_slippage_extra_pct': 0.15, 'crisis_vol_trigger_pct': 30.0, 'benchmark_ticker': '60% SPY, 40% AGG', 'rolling_years': 5, 'recurring_cashflow': 0.0, 'recurring_frequency': 'Monthly', 'one_time_cashflows': []}, 'live_account': {'account_value': 25000.0, 'current_regime': 'Calm Bull', 'current_risk_on_pct': 100.0, 'last_rebalance_date': '2026-12-07', 'current_shares': {}}}, 'vaa_g4': {'name': 'VAA-G4 (Vigilant Asset Allocation)', 'technical_name': 'Keller & Keuning VAA-G4 (4-Asset 13612W Breadth Filter / Top 1 Offensive or LQD/IEF/SHY)', 'description': 'Fast breadth-protected monthly momentum checking SPY, EFA, EEM, and AGG via front-weighted 13612W momentum. Holds the single strongest offensive ETF when all 4 are positive; if any turns negative, rotates 100% into the strongest defensive bond ETF (LQD, IEF, or SHY).', 'engine_mode': 'Vigilant Asset Allocation (VAA-G4)', 'vol_basis': 'Single Ticker', 'vol_estimator': 'Standard Rolling (Total)', 'signal_ticker': 'SPY', 'secondary_signal_ticker': 'AGG', 'use_total_return': True, 'signals': {'s0_vol_days': 20, 's0_vol_threshold': 19.0, 's0_tolerance_pct': 1.5, 's0_delay_days': 1, 's1_ema_days': 100, 's1_tolerance_pct': 1.0, 's1_delay_days': 1, 's2_vol_days': 20, 's2_vol_threshold': 28.0, 's2_tolerance_pct': 2.0, 's2_delay_days': 1, 's4_vol_days': 20, 's4_vol_threshold': 32.0, 's4_tolerance_pct': 2.0, 's4_delay_days': 1, 'use_s5': False, 's5_vol_days': 5, 's5_vol_threshold': 28.0, 's5_tolerance_pct': 0.0, 's5_delay_days': 1, 'mm_vol_days': 22, 'mm_scaling_formula': '1/RV (Inverse Volatility)', 'mm_target_vol': 20.0, 'mm_deadband_pct': 15.0, 'mm_use_crisis_cutoff': False, 'mm_crisis_vol': 40.0, 'mm_delay_days': 1, 'ewma_span_days': 12, 'dual_fast_days': 10, 'dual_slow_days': 22, 'dual_use_downside': True, 'use_vix_overlay': False, 'vix_inversion_exit': 1.0, 'vix_exit_action': 'Step Down One Tier', 'vix_inversion_cap_pct': 50.0, 'vix_enable_fast_reentry': True, 'vix_contango_reentry': 0.95, 'vix_reentry_max_vol': 45.0, 'vix_delay_days': 1, 'sma_mode': 'Single SMA (Price > SMA)', 'sma_fast_days': 50, 'sma_slow_days': 200, 'sma_tolerance_pct': 1.0, 'sma_delay_days': 1, 'use_ief_shy_router': False, 'ief_shy_sma_days': 126, 'ief_shy_delay_days': 1, 'ief_shy_target_tickers': 'IEF, UST, TYD', 'ief_shy_fallback_spec': 'PULS', 'ief_shy_apply_all_regimes': False}, 'haa': {'canary_ticker': 'SPY', 'canary_tickers': ['SPY', 'EFA', 'EEM', 'AGG'], 'lookback_months': [1, 3, 6, 12], 'canary_score_method': '13612W', 'selection_score_method': '13612W', 'top_n': 1, 'def_top_n': 1, 'def_cash_filter_ticker': '', 'require_positive_off': True, 'abs_mom_ref_ticker': '', 'weighting_method': 'Equal Weight', 'cov_lookback_days': 60, 'max_asset_weight_pct': 100.0, 'offensive_universe': [{'ticker': 'SPY', 'lev2x_ticker': 'SSO', 'label': 'US Large Cap'}, {'ticker': 'EFA', 'lev2x_ticker': 'EFO', 'label': 'Intl Developed'}, {'ticker': 'EEM', 'lev2x_ticker': 'EET', 'label': 'Emerging Markets'}, {'ticker': 'AGG', 'lev2x_ticker': 'AGG', 'label': 'US Aggregate Bond'}], 'defensive_universe': [{'ticker': 'LQD', 'label': 'IG Corporate'}, {'ticker': 'IEF', 'label': 'Interm Treasuries'}, {'ticker': 'SHY', 'label': 'Short Treasuries'}], 'leverage_mode': '1x Native Tickers (or Return-Stacked ETFs)', 'target_leverage': 1.0, 'apply_leverage_to_defensive': False, 'financing_spread_pct': 0.65, 'swap_er_pct': 0.95, 'rebalance_delay_days': 1, 'cash_floor_pct': 0.0, 'cash_floor_ticker': 'BIL', 'credit_canary_mode': 'Off', 'credit_canary_signal': '13612U Momentum > 0', 'credit_canary_sma_days': 126, 'use_ief_shy_veto': False, 'ief_shy_veto_method': 'Above 126d SMA', 'ief_shy_sma_days': 126, 'ief_shy_veto_scope': 'IEF Only (Standard)', 'ief_shy_veto_fallback': 'PULS', 'use_corr_filter': False, 'corr_keep_n': 3, 'corr_lookback_days': 252}, 'allocations': {'Calm Bull': [{'ticker': 'SPY', 'weight': 100.0}], 'Safe Assets': [{'ticker': 'SHY', 'weight': 100.0}]}, 'backtest': {'starting_value': 10000.0, 'start_date': '2001-01-01', 'end_date': '2026-12-07', 'trading_frequency': 'Daily', 'weekly_offset': 4, 'rebalance_policy': 'Switch + 90-Day Quarterly', 'drift_band_pct': 5.0, 'annual_drag_pct': 0.05, 'trading_cost_pct': 0.05, 'use_crisis_slippage': False, 'crisis_slippage_extra_pct': 0.15, 'crisis_vol_trigger_pct': 30.0, 'benchmark_ticker': '60% SPY, 40% AGG', 'rolling_years': 5, 'recurring_cashflow': 0.0, 'recurring_frequency': 'Monthly', 'one_time_cashflows': []}, 'live_account': {'account_value': 25000.0, 'current_regime': 'Calm Bull', 'current_risk_on_pct': 100.0, 'last_rebalance_date': '2026-12-07', 'current_shares': {}}}, 'gem_adm': {'name': 'GEM / ADM (Dual Momentum)', 'technical_name': 'Antonacci Global Dual Momentum (12M SPY vs EFA > BIL, else AGG) & ADM Preset', 'description': 'Ultra-low-turnover dual momentum holding 1 ETF at a time. Compares US (SPY) vs. International (EFA) over 12 months and checks whether the winner beats T-bills (BIL); if not, shelters in AGG. Switch to the Accelerated Dual Momentum (ADM: SPY/SCZ 1-3-6M -> TLT) preset in one click.', 'engine_mode': 'Global / Accelerated Dual Momentum (GEM/ADM)', 'vol_basis': 'Single Ticker', 'vol_estimator': 'Standard Rolling (Total)', 'signal_ticker': 'SPY', 'secondary_signal_ticker': 'EFA', 'use_total_return': True, 'signals': {'s0_vol_days': 20, 's0_vol_threshold': 19.0, 's0_tolerance_pct': 1.5, 's0_delay_days': 1, 's1_ema_days': 100, 's1_tolerance_pct': 1.0, 's1_delay_days': 1, 's2_vol_days': 20, 's2_vol_threshold': 28.0, 's2_tolerance_pct': 2.0, 's2_delay_days': 1, 's4_vol_days': 20, 's4_vol_threshold': 32.0, 's4_tolerance_pct': 2.0, 's4_delay_days': 1, 'use_s5': False, 's5_vol_days': 5, 's5_vol_threshold': 28.0, 's5_tolerance_pct': 0.0, 's5_delay_days': 1, 'mm_vol_days': 22, 'mm_scaling_formula': '1/RV (Inverse Volatility)', 'mm_target_vol': 20.0, 'mm_deadband_pct': 15.0, 'mm_use_crisis_cutoff': False, 'mm_crisis_vol': 40.0, 'mm_delay_days': 1, 'ewma_span_days': 12, 'dual_fast_days': 10, 'dual_slow_days': 22, 'dual_use_downside': True, 'use_vix_overlay': False, 'vix_inversion_exit': 1.0, 'vix_exit_action': 'Step Down One Tier', 'vix_inversion_cap_pct': 50.0, 'vix_enable_fast_reentry': True, 'vix_contango_reentry': 0.95, 'vix_reentry_max_vol': 45.0, 'vix_delay_days': 1, 'sma_mode': 'Single SMA (Price > SMA)', 'sma_fast_days': 50, 'sma_slow_days': 200, 'sma_tolerance_pct': 1.0, 'sma_delay_days': 1, 'use_ief_shy_router': False, 'ief_shy_sma_days': 126, 'ief_shy_delay_days': 1, 'ief_shy_target_tickers': 'IEF, UST, TYD', 'ief_shy_fallback_spec': 'PULS', 'ief_shy_apply_all_regimes': False}, 'haa': {'canary_ticker': '', 'canary_tickers': [], 'lookback_months': [12], 'canary_score_method': 'Lookback Avg', 'selection_score_method': 'Lookback Avg', 'top_n': 1, 'def_top_n': 1, 'def_cash_filter_ticker': '', 'require_positive_off': True, 'abs_mom_ref_ticker': 'BIL', 'weighting_method': 'Equal Weight', 'cov_lookback_days': 60, 'max_asset_weight_pct': 100.0, 'offensive_universe': [{'ticker': 'SPY', 'lev2x_ticker': 'SSO', 'label': 'US Large Cap'}, {'ticker': 'EFA', 'lev2x_ticker': 'EFO', 'label': 'Intl Developed'}], 'defensive_universe': [{'ticker': 'AGG', 'label': 'US Aggregate Bond'}], 'leverage_mode': '1x Native Tickers (or Return-Stacked ETFs)', 'target_leverage': 1.0, 'apply_leverage_to_defensive': False, 'financing_spread_pct': 0.65, 'swap_er_pct': 0.95, 'rebalance_delay_days': 1, 'cash_floor_pct': 0.0, 'cash_floor_ticker': 'BIL', 'credit_canary_mode': 'Off', 'credit_canary_signal': '13612U Momentum > 0', 'credit_canary_sma_days': 126, 'use_ief_shy_veto': False, 'ief_shy_veto_method': 'Above 126d SMA', 'ief_shy_sma_days': 126, 'ief_shy_veto_scope': 'IEF Only (Standard)', 'ief_shy_veto_fallback': 'PULS', 'use_corr_filter': False, 'corr_keep_n': 3, 'corr_lookback_days': 252}, 'allocations': {'Calm Bull': [{'ticker': 'SPY', 'weight': 100.0}], 'Safe Assets': [{'ticker': 'AGG', 'weight': 100.0}]}, 'backtest': {'starting_value': 10000.0, 'start_date': '2001-01-01', 'end_date': '2026-12-07', 'trading_frequency': 'Daily', 'weekly_offset': 4, 'rebalance_policy': 'Switch + 90-Day Quarterly', 'drift_band_pct': 5.0, 'annual_drag_pct': 0.05, 'trading_cost_pct': 0.05, 'use_crisis_slippage': False, 'crisis_slippage_extra_pct': 0.15, 'crisis_vol_trigger_pct': 30.0, 'benchmark_ticker': '70% SPY, 30% EFA', 'rolling_years': 5, 'recurring_cashflow': 0.0, 'recurring_frequency': 'Monthly', 'one_time_cashflows': []}, 'live_account': {'account_value': 25000.0, 'current_regime': 'Calm Bull', 'current_risk_on_pct': 100.0, 'last_rebalance_date': '2026-12-07', 'current_shares': {}}}, 'sma_trend': {'name': '200-Day SMA Trend Switch', 'technical_name': '200-Day SMA / Dual-SMA Trend + Leverage Switch (SPY > 200d SMA -> SSO, else IEF -> PULS via IEF/SHY Router)', 'description': 'Classic long-term trend-following switch holding 2x S&P 500 (SSO) when SPY is above its 200-day SMA (+/- 1% hysteresis, 1-day delay) and rotating to intermediate Treasuries (IEF) below trend, hardened by the IEF/SHY 126-day rate-momentum router that diverts defensive bonds into PULS when rates rise.', 'engine_mode': 'Trend-Only SMA / Dual-SMA Switch', 'vol_basis': 'Single Ticker', 'vol_estimator': 'Standard Rolling (Total)', 'signal_ticker': 'SPY', 'secondary_signal_ticker': 'QQQ', 'use_total_return': True, 'signals': {'s0_vol_days': 20, 's0_vol_threshold': 19.0, 's0_tolerance_pct': 1.5, 's0_delay_days': 1, 's1_ema_days': 100, 's1_tolerance_pct': 1.0, 's1_delay_days': 1, 's2_vol_days': 20, 's2_vol_threshold': 28.0, 's2_tolerance_pct': 2.0, 's2_delay_days': 1, 's4_vol_days': 20, 's4_vol_threshold': 32.0, 's4_tolerance_pct': 2.0, 's4_delay_days': 1, 'use_s5': False, 's5_vol_days': 5, 's5_vol_threshold': 28.0, 's5_tolerance_pct': 0.0, 's5_delay_days': 1, 'mm_vol_days': 22, 'mm_scaling_formula': '1/RV (Inverse Volatility)', 'mm_target_vol': 20.0, 'mm_deadband_pct': 15.0, 'mm_use_crisis_cutoff': False, 'mm_crisis_vol': 40.0, 'mm_delay_days': 1, 'ewma_span_days': 12, 'dual_fast_days': 10, 'dual_slow_days': 22, 'dual_use_downside': True, 'use_vix_overlay': False, 'vix_inversion_exit': 1.0, 'vix_exit_action': 'Step Down One Tier', 'vix_inversion_cap_pct': 50.0, 'vix_enable_fast_reentry': True, 'vix_contango_reentry': 0.95, 'vix_reentry_max_vol': 45.0, 'vix_delay_days': 1, 'sma_mode': 'Single SMA (Price > SMA)', 'sma_fast_days': 50, 'sma_slow_days': 200, 'sma_tolerance_pct': 1.0, 'sma_delay_days': 1, 'use_ief_shy_router': True, 'ief_shy_sma_days': 126, 'ief_shy_delay_days': 1, 'ief_shy_target_tickers': 'IEF, UST, TYD', 'ief_shy_fallback_spec': 'PULS', 'ief_shy_apply_all_regimes': False}, 'haa': {'canary_ticker': 'TIP', 'canary_tickers': [], 'lookback_months': [1, 3, 6, 12], 'canary_score_method': '13612U', 'selection_score_method': '13612U', 'top_n': 4, 'def_top_n': 1, 'def_cash_filter_ticker': '', 'require_positive_off': True, 'abs_mom_ref_ticker': '', 'weighting_method': 'Equal Weight', 'cov_lookback_days': 60, 'max_asset_weight_pct': 100.0, 'offensive_universe': [{'ticker': 'SPY', 'lev2x_ticker': 'SSO', 'label': 'US Large Cap'}, {'ticker': 'IWM', 'lev2x_ticker': 'UWM', 'label': 'US Small Cap'}, {'ticker': 'EFA', 'lev2x_ticker': 'EFO', 'label': 'Intl Developed'}, {'ticker': 'EEM', 'lev2x_ticker': 'EET', 'label': 'Emerging Markets'}, {'ticker': 'VNQ', 'lev2x_ticker': 'URE', 'label': 'US REITs'}, {'ticker': 'DBC', 'lev2x_ticker': 'DBC', 'label': 'Commodities'}, {'ticker': 'IEF', 'lev2x_ticker': 'UST', 'label': 'Interm Treasuries'}, {'ticker': 'TLT', 'lev2x_ticker': 'UBT', 'label': 'Long Treasuries'}], 'defensive_universe': [{'ticker': 'IEF', 'label': 'Interm Treasuries'}, {'ticker': 'BIL', 'label': 'T-Bills (Cash)'}], 'leverage_mode': '1x Native Tickers (or Return-Stacked ETFs)', 'target_leverage': 1.0, 'apply_leverage_to_defensive': False, 'financing_spread_pct': 0.65, 'swap_er_pct': 0.95, 'rebalance_delay_days': 1, 'cash_floor_pct': 0.0, 'cash_floor_ticker': 'BIL', 'credit_canary_mode': 'Off', 'credit_canary_signal': '13612U Momentum > 0', 'credit_canary_sma_days': 126, 'use_ief_shy_veto': False, 'ief_shy_veto_method': 'Above 126d SMA', 'ief_shy_sma_days': 126, 'ief_shy_veto_scope': 'IEF Only (Standard)', 'ief_shy_veto_fallback': 'PULS', 'use_corr_filter': False, 'corr_keep_n': 3, 'corr_lookback_days': 252}, 'allocations': {'Ultra-Calm': [{'ticker': 'SSO', 'weight': 100.0}], 'Calm Bull': [{'ticker': 'SSO', 'weight': 100.0}], 'Volatile Bull': [{'ticker': 'SPY', 'weight': 100.0}], 'Safe Assets': [{'ticker': 'IEF', 'weight': 100.0}]}, 'backtest': {'starting_value': 10000.0, 'start_date': '1988-01-01', 'end_date': '2026-12-07', 'trading_frequency': 'Daily', 'weekly_offset': 4, 'rebalance_policy': 'Switch-Only', 'drift_band_pct': 5.0, 'annual_drag_pct': 0.05, 'trading_cost_pct': 0.1, 'use_crisis_slippage': True, 'crisis_slippage_extra_pct': 0.15, 'crisis_vol_trigger_pct': 30.0, 'benchmark_ticker': 'SPY', 'rolling_years': 5, 'recurring_cashflow': 0.0, 'recurring_frequency': 'Monthly', 'one_time_cashflows': []}, 'live_account': {'account_value': 25000.0, 'current_regime': 'Calm Bull', 'current_risk_on_pct': 100.0, 'last_rebalance_date': '2026-12-07', 'current_shares': {}}}, 'aaa_mv': {'name': 'Adaptive Asset Allocation (AAA)', 'technical_name': 'Butler, Philbrick & Gordillo AAA (Top 5 of 10 by 6M Momentum, 60d Minimum-Variance Weighting)', 'description': 'Global 10-asset monthly momentum + risk-parity hybrid. Ranks 10 asset classes (US/Europe/Japan/EM equities, REITs, Gold, Commodities, Treasuries) by 6-month momentum, selects the Top 5, and optimizes weights via 60-day Minimum Variance (or Inverse Volatility) to dampen noisy sleeves.', 'engine_mode': 'Adaptive Asset Allocation (AAA)', 'vol_basis': 'Single Ticker', 'vol_estimator': 'Standard Rolling (Total)', 'signal_ticker': 'SPY', 'secondary_signal_ticker': 'IEF', 'use_total_return': True, 'signals': {'s0_vol_days': 20, 's0_vol_threshold': 19.0, 's0_tolerance_pct': 1.5, 's0_delay_days': 1, 's1_ema_days': 100, 's1_tolerance_pct': 1.0, 's1_delay_days': 1, 's2_vol_days': 20, 's2_vol_threshold': 28.0, 's2_tolerance_pct': 2.0, 's2_delay_days': 1, 's4_vol_days': 20, 's4_vol_threshold': 32.0, 's4_tolerance_pct': 2.0, 's4_delay_days': 1, 'use_s5': False, 's5_vol_days': 5, 's5_vol_threshold': 28.0, 's5_tolerance_pct': 0.0, 's5_delay_days': 1, 'mm_vol_days': 22, 'mm_scaling_formula': '1/RV (Inverse Volatility)', 'mm_target_vol': 20.0, 'mm_deadband_pct': 15.0, 'mm_use_crisis_cutoff': False, 'mm_crisis_vol': 40.0, 'mm_delay_days': 1, 'ewma_span_days': 12, 'dual_fast_days': 10, 'dual_slow_days': 22, 'dual_use_downside': True, 'use_vix_overlay': False, 'vix_inversion_exit': 1.0, 'vix_exit_action': 'Step Down One Tier', 'vix_inversion_cap_pct': 50.0, 'vix_enable_fast_reentry': True, 'vix_contango_reentry': 0.95, 'vix_reentry_max_vol': 45.0, 'vix_delay_days': 1, 'sma_mode': 'Single SMA (Price > SMA)', 'sma_fast_days': 50, 'sma_slow_days': 200, 'sma_tolerance_pct': 1.0, 'sma_delay_days': 1, 'use_ief_shy_router': False, 'ief_shy_sma_days': 126, 'ief_shy_delay_days': 1, 'ief_shy_target_tickers': 'IEF, UST, TYD', 'ief_shy_fallback_spec': 'PULS', 'ief_shy_apply_all_regimes': False}, 'haa': {'canary_ticker': '', 'canary_tickers': [], 'lookback_months': [6], 'canary_score_method': 'Lookback Avg', 'selection_score_method': 'Lookback Avg', 'top_n': 5, 'def_top_n': 1, 'def_cash_filter_ticker': '', 'require_positive_off': False, 'abs_mom_ref_ticker': '', 'weighting_method': 'Minimum Variance', 'cov_lookback_days': 60, 'max_asset_weight_pct': 100.0, 'offensive_universe': [{'ticker': 'SPY', 'lev2x_ticker': 'SSO', 'label': 'US Large Cap'}, {'ticker': 'VGK', 'lev2x_ticker': 'VGK', 'label': 'Europe Equities'}, {'ticker': 'EWJ', 'lev2x_ticker': 'EWJ', 'label': 'Japan Equities'}, {'ticker': 'EEM', 'lev2x_ticker': 'EET', 'label': 'Emerging Markets'}, {'ticker': 'VNQ', 'lev2x_ticker': 'URE', 'label': 'US REITs'}, {'ticker': 'GLDM', 'lev2x_ticker': 'GLDM', 'label': 'Gold'}, {'ticker': 'DBC', 'lev2x_ticker': 'DBC', 'label': 'Commodities'}, {'ticker': 'TLT', 'lev2x_ticker': 'UBT', 'label': 'Long Treasuries'}, {'ticker': 'IEF', 'lev2x_ticker': 'UST', 'label': 'Interm Treasuries'}, {'ticker': 'SHY', 'lev2x_ticker': 'SHY', 'label': 'Short Treasuries'}], 'defensive_universe': [{'ticker': 'SHY', 'label': 'Short Treasuries'}, {'ticker': 'BIL', 'label': 'T-Bills (Cash)'}], 'leverage_mode': '1x Native Tickers (or Return-Stacked ETFs)', 'target_leverage': 1.0, 'apply_leverage_to_defensive': False, 'financing_spread_pct': 0.65, 'swap_er_pct': 0.95, 'rebalance_delay_days': 1, 'cash_floor_pct': 0.0, 'cash_floor_ticker': 'BIL', 'credit_canary_mode': 'Off', 'credit_canary_signal': '13612U Momentum > 0', 'credit_canary_sma_days': 126, 'use_ief_shy_veto': False, 'ief_shy_veto_method': 'Above 126d SMA', 'ief_shy_sma_days': 126, 'ief_shy_veto_scope': 'IEF Only (Standard)', 'ief_shy_veto_fallback': 'PULS', 'use_corr_filter': False, 'corr_keep_n': 3, 'corr_lookback_days': 252}, 'allocations': {'Calm Bull': [{'ticker': 'SPY', 'weight': 100.0}], 'Safe Assets': [{'ticker': 'SHY', 'weight': 100.0}]}, 'backtest': {'starting_value': 10000.0, 'start_date': '2001-01-01', 'end_date': '2026-12-07', 'trading_frequency': 'Daily', 'weekly_offset': 4, 'rebalance_policy': 'Switch + 90-Day Quarterly', 'drift_band_pct': 5.0, 'annual_drag_pct': 0.05, 'trading_cost_pct': 0.05, 'use_crisis_slippage': False, 'crisis_slippage_extra_pct': 0.15, 'crisis_vol_trigger_pct': 30.0, 'benchmark_ticker': '60% SPY, 40% IEF', 'rolling_years': 5, 'recurring_cashflow': 0.0, 'recurring_frequency': 'Monthly', 'one_time_cashflows': []}, 'live_account': {'account_value': 25000.0, 'current_regime': 'Calm Bull', 'current_risk_on_pct': 100.0, 'last_rebalance_date': '2026-12-07', 'current_shares': {}}}, 'civ_rbe': {'name': 'CIV-RBE (Continuous Vol Risk Budgeter)', 'technical_name': 'CIV-RBE (12% Target Vol | Dual-Speed Max(10d*1.15, 42d) | RSSB/RSST/GDE/KMLM -> PULS)', 'description': 'Ground-up continuous inverse-volatility risk budgeter. Sizes each return-stacked and trend sleeve independently via lagged dual-speed realized volatility, routing unused risk budget into PULS with a 3% drift deadband.', 'engine_mode': 'Continuous Inverse-Vol Risk Budgeter (CIV-RBE)', 'vol_basis': 'Single Ticker', 'vol_estimator': 'Dual-Speed Max(Fast, Slow)', 'signal_ticker': 'RSSB', 'secondary_signal_ticker': 'SPY', 'use_total_return': True, 'signals': {'s0_vol_days': 20, 's0_vol_threshold': 19.0, 's0_tolerance_pct': 1.5, 's0_delay_days': 1, 's1_ema_days': 100, 's1_tolerance_pct': 1.0, 's1_delay_days': 1, 's2_vol_days': 20, 's2_vol_threshold': 28.0, 's2_tolerance_pct': 2.0, 's2_delay_days': 1, 's4_vol_days': 20, 's4_vol_threshold': 32.0, 's4_tolerance_pct': 2.0, 's4_delay_days': 1, 'use_s5': False, 's5_vol_days': 5, 's5_vol_threshold': 28.0, 's5_tolerance_pct': 0.0, 's5_delay_days': 1, 'mm_vol_days': 22, 'mm_scaling_formula': '1/RV (Inverse Volatility)', 'mm_target_vol': 20.0, 'mm_deadband_pct': 15.0, 'mm_use_crisis_cutoff': False, 'mm_crisis_vol': 40.0, 'mm_delay_days': 1, 'ewma_span_days': 12, 'dual_fast_days': 10, 'dual_slow_days': 22, 'dual_use_downside': True, 'use_vix_overlay': False, 'vix_inversion_exit': 1.0, 'vix_exit_action': 'Step Down One Tier', 'vix_inversion_cap_pct': 50.0, 'vix_enable_fast_reentry': True, 'vix_contango_reentry': 0.95, 'vix_reentry_max_vol': 45.0, 'vix_delay_days': 1, 'sma_mode': 'Single SMA (Price > SMA)', 'sma_fast_days': 50, 'sma_slow_days': 200, 'sma_tolerance_pct': 1.0, 'sma_delay_days': 1, 'use_ief_shy_router': False, 'ief_shy_sma_days': 126, 'ief_shy_delay_days': 1, 'ief_shy_target_tickers': 'IEF, UST, TYD', 'ief_shy_fallback_spec': 'PULS', 'ief_shy_apply_all_regimes': False}, 'haa': {'canary_ticker': 'TIP', 'canary_tickers': [], 'lookback_months': [1, 3, 6, 12], 'canary_score_method': '13612U', 'selection_score_method': '13612U', 'top_n': 4, 'def_top_n': 1, 'def_cash_filter_ticker': '', 'require_positive_off': True, 'abs_mom_ref_ticker': '', 'weighting_method': 'Equal Weight', 'cov_lookback_days': 60, 'max_asset_weight_pct': 100.0, 'offensive_universe': [{'ticker': 'SPY', 'lev2x_ticker': 'SSO', 'label': 'US Large Cap'}, {'ticker': 'IWM', 'lev2x_ticker': 'UWM', 'label': 'US Small Cap'}, {'ticker': 'EFA', 'lev2x_ticker': 'EFO', 'label': 'Intl Developed'}, {'ticker': 'EEM', 'lev2x_ticker': 'EET', 'label': 'Emerging Markets'}, {'ticker': 'VNQ', 'lev2x_ticker': 'URE', 'label': 'US REITs'}, {'ticker': 'DBC', 'lev2x_ticker': 'DBC', 'label': 'Commodities'}, {'ticker': 'IEF', 'lev2x_ticker': 'UST', 'label': 'Interm Treasuries'}, {'ticker': 'TLT', 'lev2x_ticker': 'UBT', 'label': 'Long Treasuries'}], 'defensive_universe': [{'ticker': 'IEF', 'label': 'Interm Treasuries'}, {'ticker': 'BIL', 'label': 'T-Bills (Cash)'}], 'leverage_mode': '1x Native Tickers (or Return-Stacked ETFs)', 'target_leverage': 1.0, 'apply_leverage_to_defensive': False, 'financing_spread_pct': 0.65, 'swap_er_pct': 0.95, 'rebalance_delay_days': 1, 'cash_floor_pct': 0.0, 'cash_floor_ticker': 'BIL', 'credit_canary_mode': 'Off', 'credit_canary_signal': '13612U Momentum > 0', 'credit_canary_sma_days': 126, 'use_ief_shy_veto': False, 'ief_shy_veto_method': 'Above 126d SMA', 'ief_shy_sma_days': 126, 'ief_shy_veto_scope': 'IEF Only (Standard)', 'ief_shy_veto_fallback': 'PULS', 'use_corr_filter': False, 'corr_keep_n': 3, 'corr_lookback_days': 252}, 'hgsa': {'use_dual_sleeve_gate': False, 'sleeve1_ticker': 'TQQQ', 'sleeve1_2x_ticker': 'QLD', 'sleeve1_weight': 40.0, 'sleeve1_signal_ticker': 'QQQ', 'sleeve2_ticker': 'UPRO', 'sleeve2_2x_ticker': 'SSO', 'sleeve2_weight': 30.0, 'sleeve2_signal_ticker': 'SPY', 'sleeve2_vol_days': 20, 'sleeve2_vol_threshold': 26.0, 'sleeve2_tolerance_pct': 2.0, 'equity_weight_mode': 'Inverse Vol (QQQ/SPY)', 'inv_vol_days': 40, 'min_sleeve1_share_pct': 25.0, 'max_sleeve1_share_pct': 75.0, 'def_valve_mode': 'Off', 'def_valve_sma_days': 126, 'def_valve_delay_days': 1, 'def_valve_scope': 'Safe Assets & Partial Defense', 'credit_throttle_mode': 'Off', 'risk_on_ballast': [{'ticker': 'GLDM', 'weight': 33.3}, {'ticker': 'RSBT', 'weight': 66.7}], 'safe_primary': [{'ticker': 'GLDM', 'weight': 20.0}, {'ticker': 'RSBT', 'weight': 80.0}], 'safe_rate_shock': [{'ticker': 'GLDM', 'weight': 20.0}, {'ticker': 'RSBT', 'weight': 80.0}]}, 'civ_rbe': {'target_vol': 12.0, 'fast_window': 10, 'slow_window': 42, 'fast_multiplier': 1.15, 'vol_floor': 4.0, 'max_gross_leverage': 1.5, 'min_cash_weight_pct': 5.0, 'drift_band_pct': 3.0, 'defensive_ticker': 'PULS', 'risk_sleeves': [{'ticker': 'RSSB', 'prior_weight': 35.0}, {'ticker': 'RSST', 'prior_weight': 30.0}, {'ticker': 'GDE', 'prior_weight': 20.0}, {'ticker': 'KMLM', 'prior_weight': 15.0}]}, 'allocations': {'Calm Bull': [{'ticker': 'RSSB', 'weight': 35.0}, {'ticker': 'RSST', 'weight': 30.0}, {'ticker': 'GDE', 'weight': 20.0}, {'ticker': 'KMLM', 'weight': 15.0}], 'Safe Assets': [{'ticker': 'PULS', 'weight': 100.0}]}, 'backtest': {'starting_value': 10000.0, 'start_date': '1990-01-01', 'end_date': '2026-12-07', 'trading_frequency': 'Daily', 'weekly_offset': 4, 'rebalance_policy': 'Custom Drift Band', 'drift_band_pct': 5.0, 'annual_drag_pct': 0.05, 'trading_cost_pct': 0.08, 'use_crisis_slippage': True, 'crisis_slippage_extra_pct': 0.15, 'crisis_vol_trigger_pct': 30.0, 'benchmark_ticker': '60% SPY, 40% IEF', 'rolling_years': 5, 'recurring_cashflow': 0.0, 'recurring_frequency': 'Monthly', 'one_time_cashflows': []}, 'live_account': {'account_value': 25000.0, 'current_regime': 'Calm Bull', 'current_risk_on_pct': 100.0, 'last_rebalance_date': '2026-12-07', 'current_shares': {}}}, 'factor_real9_1_5x_minvar_50': {'name': 'FactorReal9 1.5x Swap MinVar 50', 'technical_name': 'FactorReal9 Monthly Rotation (TIP & HYG/IEF Strict AND / Top 4 of 9 Avg 1-3-6-12M InvV40 -> TLT/IEF/PULS)', 'description': 'Monthly factor and cross-asset rotation ranking 9 ETFs (SPMO, QUAL, QQQ, IWM, EFA, EEM, GLDM, DBC, TLT) by equal-weighted 1/3/6/12-month momentum and weighting the top 4 by 40-day inverse volatility. Requires both TIP and HYG/IEF 13612U momentum > 0 (Strict AND); otherwise rotates into TLT, IEF, or PULS.', 'engine_mode': 'Hybrid Asset Allocation (HAA)', 'vol_basis': 'Single Ticker', 'vol_estimator': 'Standard Rolling (Total)', 'signal_ticker': 'TIP', 'secondary_signal_ticker': 'SPY', 'use_total_return': True, 'signals': {'s0_vol_days': 20, 's0_vol_threshold': 19.0, 's0_tolerance_pct': 1.5, 's0_delay_days': 1, 's1_ema_days': 100, 's1_tolerance_pct': 1.0, 's1_delay_days': 1, 's2_vol_days': 20, 's2_vol_threshold': 28.0, 's2_tolerance_pct': 2.0, 's2_delay_days': 1, 's4_vol_days': 20, 's4_vol_threshold': 32.0, 's4_tolerance_pct': 2.0, 's4_delay_days': 1, 'use_s5': False, 's5_vol_days': 5, 's5_vol_threshold': 28.0, 's5_tolerance_pct': 0.0, 's5_delay_days': 1, 'mm_vol_days': 22, 'mm_scaling_formula': '1/RV (Inverse Volatility)', 'mm_target_vol': 20.0, 'mm_deadband_pct': 15.0, 'mm_use_crisis_cutoff': False, 'mm_crisis_vol': 40.0, 'mm_delay_days': 1, 'ewma_span_days': 12, 'dual_fast_days': 10, 'dual_slow_days': 22, 'dual_use_downside': True, 'use_vix_overlay': False, 'vix_inversion_exit': 1.0, 'vix_exit_action': 'Step Down One Tier', 'vix_inversion_cap_pct': 50.0, 'vix_enable_fast_reentry': True, 'vix_contango_reentry': 0.95, 'vix_reentry_max_vol': 45.0, 'vix_delay_days': 1, 'sma_mode': 'Single SMA (Price > SMA)', 'sma_fast_days': 50, 'sma_slow_days': 200, 'sma_tolerance_pct': 1.0, 'sma_delay_days': 1, 'use_ief_shy_router': False, 'ief_shy_sma_days': 126, 'ief_shy_delay_days': 1, 'ief_shy_target_tickers': 'IEF, UST, TYD', 'ief_shy_fallback_spec': 'PULS', 'ief_shy_apply_all_regimes': False}, 'haa': {'canary_ticker': 'TIP', 'canary_tickers': ['TIP'], 'lookback_months': [1, 3, 6, 12], 'canary_score_method': '13612U', 'selection_score_method': 'Lookback Avg', 'top_n': 4, 'def_top_n': 1, 'def_cash_filter_ticker': '', 'require_positive_off': True, 'abs_mom_ref_ticker': '', 'weighting_method': 'Minimum Variance', 'cov_lookback_days': 60, 'max_asset_weight_pct': 50.0, 'offensive_universe': [{'ticker': 'SPMO', 'lev2x_ticker': 'SPMO', 'label': 'US Momentum'}, {'ticker': 'QUAL', 'lev2x_ticker': 'QUAL', 'label': 'US Quality'}, {'ticker': 'QQQ', 'lev2x_ticker': 'QLD', 'label': 'Nasdaq-100'}, {'ticker': 'IWM', 'lev2x_ticker': 'UWM', 'label': 'US Small Cap'}, {'ticker': 'EFA', 'lev2x_ticker': 'EFO', 'label': 'Intl Developed'}, {'ticker': 'EEM', 'lev2x_ticker': 'EET', 'label': 'Emerging Markets'}, {'ticker': 'GLDM', 'lev2x_ticker': 'GLDM', 'label': 'Gold'}, {'ticker': 'DBC', 'lev2x_ticker': 'DBC', 'label': 'Commodities'}, {'ticker': 'TLT', 'lev2x_ticker': 'EDV', 'label': 'Long Treasuries'}], 'defensive_universe': [{'ticker': 'TLT', 'label': 'Long Treasuries'}, {'ticker': 'IEF', 'label': 'Interm Treasuries'}, {'ticker': 'PULS', 'label': 'Ultra-Short IG Bond'}], 'leverage_mode': '2x Leveraged ETF Mapping (Auto-Swap)', 'target_leverage': 1.5, 'apply_leverage_to_defensive': False, 'financing_spread_pct': 0.65, 'swap_er_pct': 0.95, 'rebalance_delay_days': 1, 'cash_floor_pct': 0.0, 'cash_floor_ticker': 'PULS', 'credit_canary_mode': 'Strict AND Gate (Canary & HYG/IEF)', 'credit_canary_signal': '13612U Momentum > 0', 'credit_canary_sma_days': 126, 'use_ief_shy_veto': False, 'ief_shy_veto_method': 'Above 126d SMA', 'ief_shy_sma_days': 126, 'ief_shy_veto_scope': 'IEF Only (Standard)', 'ief_shy_veto_fallback': 'PULS', 'use_corr_filter': False, 'corr_keep_n': 3, 'corr_lookback_days': 252}, 'allocations': {'Calm Bull': [{'ticker': 'SPY', 'weight': 100.0}], 'Safe Assets': [{'ticker': 'PULS', 'weight': 100.0}]}, 'backtest': {'starting_value': 10000.0, 'start_date': '2001-01-01', 'end_date': '2026-12-07', 'trading_frequency': 'Daily', 'weekly_offset': 4, 'rebalance_policy': 'Switch + 90-Day Quarterly', 'drift_band_pct': 5.0, 'annual_drag_pct': 0.05, 'trading_cost_pct': 0.05, 'use_crisis_slippage': False, 'crisis_slippage_extra_pct': 0.15, 'crisis_vol_trigger_pct': 30.0, 'benchmark_ticker': 'SPY', 'rolling_years': 5, 'recurring_cashflow': 0.0, 'recurring_frequency': 'Monthly', 'one_time_cashflows': []}, 'live_account': {'account_value': 25000.0, 'current_regime': 'Calm Bull', 'current_risk_on_pct': 100.0, 'last_rebalance_date': '2026-12-07', 'current_shares': {}}}, 'factor_real9_2_0x_minvar_50': {'name': 'FactorReal9-7A 2.0x Swap MinVar 50 (No-Intl)', 'technical_name': 'FactorReal9 Monthly Rotation (TIP & HYG/IEF Strict AND / Top 4 of 7 No-Intl Avg 1-3-6-12M MinVar 60d (50% cap) -> TLT/IEF/PULS)', 'description': 'Monthly factor and cross-asset rotation ranking 7 liquid ETFs (SPMO, QUAL, QQQ, IWM, GLDM, DBC, TLT; EFO/EET retired) by equal-weighted 1/3/6/12-month momentum and weighting the top 4 by 60-day Minimum Variance (50% max weight cap). Requires both TIP and HYG/IEF 13612U momentum > 0 (Strict AND); otherwise rotates into TLT, IEF, or PULS.', 'engine_mode': 'Hybrid Asset Allocation (HAA)', 'vol_basis': 'Single Ticker', 'vol_estimator': 'Standard Rolling (Total)', 'signal_ticker': 'TIP', 'secondary_signal_ticker': 'SPY', 'use_total_return': True, 'signals': {'s0_vol_days': 20, 's0_vol_threshold': 19.0, 's0_tolerance_pct': 1.5, 's0_delay_days': 1, 's1_ema_days': 100, 's1_tolerance_pct': 1.0, 's1_delay_days': 1, 's2_vol_days': 20, 's2_vol_threshold': 28.0, 's2_tolerance_pct': 2.0, 's2_delay_days': 1, 's4_vol_days': 20, 's4_vol_threshold': 32.0, 's4_tolerance_pct': 2.0, 's4_delay_days': 1, 'use_s5': False, 's5_vol_days': 5, 's5_vol_threshold': 28.0, 's5_tolerance_pct': 0.0, 's5_delay_days': 1, 'mm_vol_days': 22, 'mm_scaling_formula': '1/RV (Inverse Volatility)', 'mm_target_vol': 20.0, 'mm_deadband_pct': 15.0, 'mm_use_crisis_cutoff': False, 'mm_crisis_vol': 40.0, 'mm_delay_days': 1, 'ewma_span_days': 12, 'dual_fast_days': 10, 'dual_slow_days': 22, 'dual_use_downside': True, 'use_vix_overlay': False, 'vix_inversion_exit': 1.0, 'vix_exit_action': 'Step Down One Tier', 'vix_inversion_cap_pct': 50.0, 'vix_enable_fast_reentry': True, 'vix_contango_reentry': 0.95, 'vix_reentry_max_vol': 45.0, 'vix_delay_days': 1, 'sma_mode': 'Single SMA (Price > SMA)', 'sma_fast_days': 50, 'sma_slow_days': 200, 'sma_tolerance_pct': 1.0, 'sma_delay_days': 1, 'use_ief_shy_router': False, 'ief_shy_sma_days': 126, 'ief_shy_delay_days': 1, 'ief_shy_target_tickers': 'IEF, UST, TYD', 'ief_shy_fallback_spec': 'PULS', 'ief_shy_apply_all_regimes': False}, 'haa': {'canary_ticker': 'TIP', 'canary_tickers': ['TIP'], 'lookback_months': [1, 3, 6, 12], 'canary_score_method': '13612U', 'selection_score_method': 'Lookback Avg', 'top_n': 4, 'def_top_n': 1, 'def_cash_filter_ticker': '', 'require_positive_off': True, 'abs_mom_ref_ticker': '', 'weighting_method': 'Minimum Variance', 'cov_lookback_days': 60, 'max_asset_weight_pct': 50.0, 'offensive_universe': [{'ticker': 'SPMO', 'lev2x_ticker': 'SPMO', 'label': 'US Momentum'}, {'ticker': 'QUAL', 'lev2x_ticker': 'QUAL', 'label': 'US Quality'}, {'ticker': 'QQQ', 'lev2x_ticker': 'QLD', 'label': 'Nasdaq-100'}, {'ticker': 'IWM', 'lev2x_ticker': 'UWM', 'label': 'US Small Cap'}, {'ticker': 'GLDM', 'lev2x_ticker': 'GLDM', 'label': 'Gold'}, {'ticker': 'DBC', 'lev2x_ticker': 'DBC', 'label': 'Commodities'}, {'ticker': 'TLT', 'lev2x_ticker': 'EDV', 'label': 'Long Treasuries'}], 'defensive_universe': [{'ticker': 'TLT', 'label': 'Long Treasuries'}, {'ticker': 'IEF', 'label': 'Interm Treasuries'}, {'ticker': 'PULS', 'label': 'Ultra-Short IG Bond'}], 'leverage_mode': '2x Leveraged ETF Mapping (Auto-Swap)', 'target_leverage': 2.0, 'apply_leverage_to_defensive': False, 'financing_spread_pct': 0.65, 'swap_er_pct': 0.95, 'rebalance_delay_days': 1, 'cash_floor_pct': 0.0, 'cash_floor_ticker': 'PULS', 'credit_canary_mode': 'Strict AND Gate (Canary & HYG/IEF)', 'credit_canary_signal': '13612U Momentum > 0', 'credit_canary_sma_days': 126, 'use_ief_shy_veto': False, 'ief_shy_veto_method': 'Above 126d SMA', 'ief_shy_sma_days': 126, 'ief_shy_veto_scope': 'IEF Only (Standard)', 'ief_shy_veto_fallback': 'PULS', 'use_corr_filter': False, 'corr_keep_n': 3, 'corr_lookback_days': 252}, 'allocations': {'Calm Bull': [{'ticker': 'SPY', 'weight': 100.0}], 'Safe Assets': [{'ticker': 'PULS', 'weight': 100.0}]}, 'backtest': {'starting_value': 10000.0, 'start_date': '2001-01-01', 'end_date': '2026-12-07', 'trading_frequency': 'Daily', 'weekly_offset': 4, 'rebalance_policy': 'Switch + 90-Day Quarterly', 'drift_band_pct': 5.0, 'annual_drag_pct': 0.05, 'trading_cost_pct': 0.05, 'use_crisis_slippage': False, 'crisis_slippage_extra_pct': 0.15, 'crisis_vol_trigger_pct': 30.0, 'benchmark_ticker': 'SPY', 'rolling_years': 5, 'recurring_cashflow': 0.0, 'recurring_frequency': 'Monthly', 'one_time_cashflows': []}, 'live_account': {'account_value': 25000.0, 'current_regime': 'Calm Bull', 'current_risk_on_pct': 100.0, 'last_rebalance_date': '2026-12-07', 'current_shares': {}}}}}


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
            strat["haa"] = deep_merge_defaults(_base_haa_defaults(), strat["haa"])
        if "hgsa" not in strat or not isinstance(strat["hgsa"], dict):
            strat["hgsa"] = _base_hgsa_defaults()
        else:
            strat["hgsa"] = deep_merge_defaults(_base_hgsa_defaults(), strat["hgsa"])
        if "disc172" not in strat or not isinstance(strat["disc172"], dict):
            strat["disc172"] = _base_disc172_defaults()
        else:
            strat["disc172"] = deep_merge_defaults(_base_disc172_defaults(), strat["disc172"])
        if "v106" not in strat or not isinstance(strat["v106"], dict):
            strat["v106"] = _base_v106_defaults()
        else:
            strat["v106"] = deep_merge_defaults(_base_v106_defaults(), strat["v106"])
        if is_v106_mode(strat.get("engine_mode", "")) and bt.get("start_date") == "2016-01-01":
            bt["start_date"] = "2000-01-03"
        if "civ_rbe" not in strat or not isinstance(strat["civ_rbe"], dict):
            strat["civ_rbe"] = _base_civ_rbe_defaults()
        else:
            strat["civ_rbe"] = deep_merge_defaults(_base_civ_rbe_defaults(), strat["civ_rbe"])
        if "signals" not in strat or not isinstance(strat["signals"], dict):
            strat["signals"] = _base_signal_defaults()
        else:
            strat["signals"] = deep_merge_defaults(_base_signal_defaults(), strat["signals"])
        la = strat.setdefault("live_account", {})
        la.setdefault("enable_min_trade_filter", False)
        la.setdefault("min_trade_dollars", 250.0)
        la.setdefault("min_trade_pct", 2.0)
    if "meta_portfolio" not in cfg or not isinstance(cfg["meta_portfolio"], dict):
        cfg["meta_portfolio"] = copy.deepcopy(DEFAULT_CONFIG["meta_portfolio"])
    else:
        cfg["meta_portfolio"] = deep_merge_defaults(DEFAULT_CONFIG["meta_portfolio"], cfg["meta_portfolio"])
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
    if "hgsa" in preset:
        strat["hgsa"] = deep_merge_defaults(_base_hgsa_defaults(), preset["hgsa"])
    if "civ_rbe" in preset:
        strat["civ_rbe"] = deep_merge_defaults(_base_civ_rbe_defaults(), preset["civ_rbe"])
    for reg_k, reg_rows in preset.get("allocations", {}).items():
        strat["allocations"][reg_k] = reg_rows
    for bt_k, bt_v in preset.get("backtest", {}).items():
        strat["backtest"][bt_k] = bt_v
    clear_strategy_widget_keys(strat_key)


def reset_strategy_to_default(strat_key: str) -> None:
    if strat_key in DEFAULT_CONFIG["strategies"]:
        st.session_state["config"]["strategies"][strat_key] = copy.deepcopy(
            DEFAULT_CONFIG["strategies"][strat_key]
        )
    else:
        st.session_state["config"]["strategies"].pop(strat_key, None)
        st.session_state.pop("strategy_lab_selected_key", None)
    clear_strategy_widget_keys(strat_key)


def reset_all_to_defaults() -> None:
    existing_keys = list(st.session_state.get("config", {}).get("strategies", {}).keys())
    st.session_state["config"] = copy.deepcopy(DEFAULT_CONFIG)
    for strat_key in set(DEFAULT_CONFIG["strategies"].keys()) | set(existing_keys):
        clear_strategy_widget_keys(strat_key)
    for k in ("sidebar_ui_mode_radio", "main_active_tab", "simple_selected_strat", "strategy_lab_group", "strategy_lab_selected_key"):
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


@_cache_data_if_runtime(ttl=86400, max_entries=96, show_spinner=False)
def load_permanent_ticker_series(
    ticker: str,
    db_path: str = SIM_SQLITE_DB,
    csv_dir: str = SIM_CSV_DIR,
) -> Optional[pd.Series]:
    """Lazily load a single ticker series from SQLite (or bundled CSV) as compact float32."""
    tkr = str(ticker).strip().upper()
    if not tkr:
        return None
    cloud = is_cloud_mode()

    if os.path.exists(db_path):
        try:
            if cloud:
                conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            else:
                conn = sqlite3.connect(db_path)
            cur = conn.execute(
                "SELECT dt, close FROM prices WHERE ticker = ? ORDER BY dt",
                (tkr,),
            )
            rows = cur.fetchall()
            conn.close()
            if rows:
                dts = pd.to_datetime([r[0] for r in rows])
                vals = np.array([r[1] for r in rows], dtype=np.float32)
                s = pd.Series(vals, index=dts, name=tkr, dtype=np.float32)
                s = s[~s.index.duplicated(keep="last")].sort_index()
                return s if not s.empty else None
        except Exception:
            pass

    # Cloud fallback if sim_csvs/ was bundled without sim_database.sqlite
    if os.path.isdir(csv_dir):
        cand_names = [f"{tkr}.csv"]
        if tkr.startswith("^"):
            cand_names.append(f"{tkr[1:]}.csv")
        for root, _, files in os.walk(csv_dir):
            lower_map = {fn.lower(): fn for fn in files}
            for cname in cand_names:
                hit = lower_map.get(cname.lower())
                if hit:
                    try:
                        df_c = pd.read_csv(os.path.join(root, hit))
                        _, s = _parse_single_csv_df(df_c, hit)
                        if s is not None and not s.empty:
                            return s.astype(np.float32)
                    except Exception:
                        continue
    return None


class LazyPermanentPriceStore(Mapping):
    """
    Read-only dict-like proxy over sim_database.sqlite.
    Holds only the ticker list in memory (~1 KB) and queries/caches individual tickers
    as float32 Series strictly on demand to conserve Streamlit Cloud shared RAM.
    """

    def __init__(
        self,
        tickers: List[str],
        db_path: str = SIM_SQLITE_DB,
        csv_dir: str = SIM_CSV_DIR,
    ) -> None:
        self._tickers: Tuple[str, ...] = tuple(sorted(set(str(t).strip().upper() for t in tickers if t)))
        self._ticker_set = set(self._tickers)
        self.db_path = db_path
        self.csv_dir = csv_dir

    def __getitem__(self, key: str) -> pd.Series:
        t = str(key).strip().upper()
        if t not in self._ticker_set:
            raise KeyError(key)
        s = load_permanent_ticker_series(t, db_path=self.db_path, csv_dir=self.csv_dir)
        if s is None or s.empty:
            raise KeyError(key)
        return s

    def __iter__(self) -> Iterator[str]:
        return iter(self._tickers)

    def __len__(self) -> int:
        return len(self._tickers)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return key.strip().upper() in self._ticker_set


class LayeredPriceStore(Mapping):
    """
    Lightweight read-only view combining a lazy permanent database store with
    session-uploaded CSV overrides without eagerly loading all DB tickers into RAM.
    """

    def __init__(
        self,
        permanent_store: Mapping,
        uploaded_map: Dict[str, pd.Series],
    ) -> None:
        self._permanent = permanent_store
        self._uploaded: Dict[str, pd.Series] = {
            str(k).strip().upper(): v.astype(np.float32)
            for k, v in (uploaded_map or {}).items()
            if v is not None and not v.empty
        }
        self._all_keys: Tuple[str, ...] = tuple(
            sorted(set(self._permanent.keys()) | set(self._uploaded.keys()))
        )
        self._all_key_set = set(self._all_keys)

    @property
    def has_session_overrides(self) -> bool:
        return bool(self._uploaded)

    def is_session_override(self, ticker: str) -> bool:
        return str(ticker).strip().upper() in self._uploaded

    def __getitem__(self, key: str) -> pd.Series:
        t = str(key).strip().upper()
        if t in self._uploaded:
            return self._uploaded[t]
        if t in self._permanent:
            return self._permanent[t]
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._all_keys)

    def __len__(self) -> int:
        return len(self._all_keys)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return key.strip().upper() in self._all_key_set


@_cache_data_if_runtime(ttl=86400, max_entries=1, show_spinner=False)
def _load_permanent_db_index(
    csv_dir: str = SIM_CSV_DIR,
    archive_path: str = SIM_ARCHIVE_FILE,
    db_path: str = SIM_SQLITE_DB,
) -> Tuple[Tuple[str, ...], Dict]:
    """Read only ticker inventory and metadata from SQLite without loading price rows into RAM."""
    cloud = is_cloud_mode()
    notes: List[str] = []
    if not cloud:
        notes = _sync_local_sources_into_sqlite(
            csv_dir=csv_dir, archive_path=archive_path, db_path=db_path
        )

    meta_rows: List[Dict] = []
    tickers: List[str] = []

    if not os.path.exists(db_path):
        if cloud and os.path.isdir(csv_dir):
            for root, _, files in os.walk(csv_dir):
                for fn in sorted(files):
                    if not fn.lower().endswith(".csv"):
                        continue
                    tkr_guess = os.path.splitext(fn)[0].strip().upper()
                    if tkr_guess in ("VIX", "VIX3M"):
                        tkr_guess = f"^{tkr_guess}"
                    if tkr_guess:
                        tickers.append(tkr_guess)
                        meta_rows.append(
                            {
                                "ticker": tkr_guess,
                                "source": f"Bundled CSV ({fn})",
                                "start_date": "-",
                                "end_date": "-",
                                "rows": 0,
                            }
                        )
        return tuple(sorted(set(tickers))), {"notes": notes, "meta": meta_rows}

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
        cur = conn.execute("SELECT DISTINCT ticker FROM prices ORDER BY ticker")
        price_tickers = [str(r[0]).strip().upper() for r in cur.fetchall() if r[0]]
        conn.close()

        if not m_df.empty:
            meta_rows = m_df.to_dict(orient="records")
        tickers = price_tickers if price_tickers else [str(r["ticker"]).strip().upper() for r in meta_rows]
    except Exception as exc:
        notes.append(f"SQLite load warning: {exc}")

    return tuple(sorted(set(tickers))), {"notes": notes, "meta": meta_rows}


def load_permanent_database(
    csv_dir: str = SIM_CSV_DIR,
    archive_path: str = SIM_ARCHIVE_FILE,
    db_path: str = SIM_SQLITE_DB,
) -> Tuple[LazyPermanentPriceStore, Dict]:
    """Return a lazy float32 SQLite price store and lightweight metadata inventory."""
    tickers, info = _load_permanent_db_index(
        csv_dir=csv_dir, archive_path=archive_path, db_path=db_path
    )
    return LazyPermanentPriceStore(list(tickers), db_path=db_path, csv_dir=csv_dir), info


def merge_csv_layers(
    permanent_map: Mapping,
    uploaded_map: Dict[str, pd.Series],
) -> LayeredPriceStore:
    """Combine lazy permanent database store with session-uploaded CSV overrides without eager RAM copy."""
    return LayeredPriceStore(permanent_map, uploaded_map)


# =============================================================================
# LIVE MARKET DATA, CSV BACKFILL STITCHING & FINNHUB QUOTES
# =============================================================================
def collect_required_tickers(strat_cfg: Dict) -> List[str]:
    engine_mode = strat_cfg.get("engine_mode", ENGINE_MODES[0])
    bench_raw = strat_cfg["backtest"].get("benchmark_ticker", "SPY")
    bench_weights, _ = parse_benchmark_spec(bench_raw)
    tickers = set(bench_weights.keys())

    if is_monthly_rotation_mode(engine_mode):
        haa_cfg = strat_cfg.get("haa", _base_haa_defaults())
        canary = str(haa_cfg.get("canary_ticker", "")).strip().upper()
        if canary:
            tickers.add(canary)
        for ct in haa_cfg.get("canary_tickers", []):
            ct_u = str(ct).strip().upper()
            if ct_u:
                tickers.add(ct_u)
        for extra_k in ("def_cash_filter_ticker", "abs_mom_ref_ticker"):
            et = str(haa_cfg.get(extra_k, "")).strip().upper()
            if et:
                tickers.add(et)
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
        # Include HYG & IEF when Credit Spread Canary is enabled
        if str(haa_cfg.get("credit_canary_mode", "Off")) != "Off":
            tickers.add("HYG")
            tickers.add("IEF")
        # Include IEF, SHY & fallback when Rate/Duration Veto is enabled
        if bool(haa_cfg.get("use_ief_shy_veto", False)):
            tickers.add("IEF")
            tickers.add("SHY")
            fb_t = str(haa_cfg.get("ief_shy_veto_fallback", "PULS")).strip().upper()
            if fb_t:
                tickers.add(fb_t)
        # Include BIL for financing benchmark when synthetic leverage is enabled
        if haa_cfg.get("leverage_mode") == "Synthetic Target Leverage (Daily Reset - Financing)":
            tickers.add("BIL")
        return sorted(t for t in tickers if t)

    if is_v106_mode(engine_mode):
        from v106_engine import get_v106_required_tickers
        tickers.update(get_v106_required_tickers(strat_cfg.get("v106")))
        return sorted(t for t in tickers if t)

    if is_civ_rbe_mode(engine_mode):
        c_d = deep_merge_defaults(_base_civ_rbe_defaults(), strat_cfg.get("civ_rbe", {}) or {})
        def_t = str(c_d.get("defensive_ticker", "PULS")).strip().upper()
        if def_t:
            tickers.add(def_t)
        for row in c_d.get("risk_sleeves", []):
            t = str(row.get("ticker", "")).strip().upper()
            if t and float(row.get("prior_weight", 0.0)) > 0:
                tickers.add(t)
        return sorted(t for t in tickers if t)

    if is_disc172_mode(engine_mode):
        d = deep_merge_defaults(_base_disc172_defaults(), strat_cfg.get("disc172", {}) or {})
        tickers.update(str(t).strip().upper() for t in d.get("tickers", []) if str(t).strip())
        tickers.add("SPY")
        return sorted(t for t in tickers if t)

    if is_hgsa_mode(engine_mode):
        h = deep_merge_defaults(_base_hgsa_defaults(), strat_cfg.get("hgsa", {}) or {})
        for k in ("sleeve1_ticker", "sleeve2_ticker", "sleeve1_signal_ticker", "sleeve2_signal_ticker"):
            t = str(h.get(k, "")).strip().upper()
            if t:
                tickers.add(t)
        active_grps = ("risk_on_ballast", "safe_primary", "safe_rate_shock") if str(h.get("def_valve_mode", "Off")) != "Off" else ("risk_on_ballast", "safe_primary")
        for grp in active_grps:
            for row in h.get(grp, []):
                t = str(row.get("ticker", "")).strip().upper()
                if t and abs(float(row.get("weight", 0.0))) > 1e-9:
                    tickers.add(t)
        if str(h.get("def_valve_mode", "Off")) != "Off":
            tickers.update({"IEF", "SHY", "BIL"})
        if str(h.get("credit_throttle_mode", "Off")) != "Off":
            tickers.update({"HYG", "IEF"})
            for k in ("sleeve1_2x_ticker", "sleeve2_2x_ticker"):
                t = str(h.get(k, "")).strip().upper()
                if t:
                    tickers.add(t)
        if strat_cfg.get("signals", {}).get("use_vix_overlay", False):
            tickers.update({"^VIX", "^VIX3M"})
        return sorted(t for t in tickers if t)

    tickers.add(strat_cfg["signal_ticker"].strip().upper())
    if strat_cfg.get("vol_basis") == "50/50 Blended (Signal + Secondary)":
        sec = strat_cfg.get("secondary_signal_ticker", "SPY").strip().upper()
        if sec:
            tickers.add(sec)
    sig_d = strat_cfg.get("signals", {})
    if sig_d.get("use_vix_overlay", False):
        tickers.add("^VIX")
        tickers.add("^VIX3M")
    if sig_d.get("use_ief_shy_router", False):
        tickers.add("IEF")
        tickers.add("SHY")
        fb_w, _ = parse_benchmark_spec(str(sig_d.get("ief_shy_fallback_spec", "PULS")))
        tickers.update(fb_w.keys())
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
            if st is not None:
                st.sidebar.warning(f"Could not parse CSV {uf.name}: {exc}")
    return parsed


YAHOO_CACHE_TTL_SEC = 3600
YAHOO_CACHE_MAX_TICKERS = 120


@_cache_resource_if_runtime(show_spinner=False)
def _get_yahoo_ticker_cache() -> Dict:
    """Process-wide bounded per-ticker Yahoo Finance float32 cache shared across sessions."""
    return {
        "lock": threading.Lock(),
        "data": {},
        "volume": {},
        "errors": {},
        "ts": {},
    }


def clear_market_data_caches() -> None:
    """Clear both Streamlit data caches and the shared per-ticker Yahoo Finance cache."""
    if _has_streamlit_runtime() and st is not None:
        st.cache_data.clear()
    try:
        cache = _get_yahoo_ticker_cache()
        with cache["lock"]:
            cache["data"].clear()
            cache.setdefault("volume", {}).clear()
            cache["errors"].clear()
            cache["ts"].clear()
    except Exception:
        pass


def fetch_yahoo_history(
    tickers_tuple: Tuple[str, ...],
    use_total_return: bool = True,
    period: str = "max",
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Fetch daily historical close prices via yfinance using a shared per-ticker float32 cache.
    Eliminates duplicate SPY/QQQ/IEF/GLDM/BIL copies across strategy combinations while
    batching all cache misses into a single Yahoo download request.
    """
    tickers = sorted({str(t).strip().upper() for t in tickers_tuple if str(t).strip()})
    if not tickers:
        return pd.DataFrame(), {}

    cache = _get_yahoo_ticker_cache()
    now_ts = time.time()
    series_map: Dict[str, pd.Series] = {}
    errors: Dict[str, str] = {}
    missing: List[str] = []

    with cache["lock"]:
        for t in tickers:
            ck = (t, bool(use_total_return), str(period))
            ts_v = cache["ts"].get(ck)
            if ts_v is not None and (now_ts - ts_v) < YAHOO_CACHE_TTL_SEC:
                if ck in cache["data"]:
                    series_map[t] = cache["data"][ck]
                elif ck in cache["errors"]:
                    errors[t] = cache["errors"][ck]
                else:
                    missing.append(t)
            else:
                missing.append(t)

    if missing:
        fetched_series: Dict[str, pd.Series] = {}
        fetched_volumes: Dict[str, pd.Series] = {}
        fetched_errors: Dict[str, str] = {}

        def _clean_vol_series(v_raw: Optional[pd.Series], t_name: str) -> Optional[pd.Series]:
            if v_raw is None:
                return None
            v_num = pd.to_numeric(v_raw, errors="coerce").dropna()
            if v_num.empty:
                return None
            v_idx = pd.to_datetime(v_num.index).tz_localize(None).normalize()
            v_arr = np.maximum(v_num.to_numpy(dtype=np.float32), np.float32(0.0))
            v_clean = pd.Series(v_arr, index=v_idx, name=t_name, dtype=np.float32)
            v_clean = v_clean[~v_clean.index.duplicated(keep="last")].sort_index()
            return v_clean

        try:
            raw = yf.download(
                tickers=missing,
                period=period,
                interval="1d",
                auto_adjust=use_total_return,
                progress=False,
                threads=True,
                group_by="ticker",
            )
            if raw is None or raw.empty:
                for t in missing:
                    fetched_errors[t] = "No data returned from Yahoo Finance."
            elif isinstance(raw.columns, pd.MultiIndex):
                lvl0 = set(raw.columns.get_level_values(0))
                lvl1 = set(raw.columns.get_level_values(1))
                for t in missing:
                    s = None
                    v_s = None
                    if t in lvl0:
                        sub = raw[t]
                        col = "Close" if "Close" in sub.columns else ("Adj Close" if "Adj Close" in sub.columns else sub.columns[0])
                        s = sub[col].dropna()
                        if "Volume" in sub.columns:
                            v_s = sub["Volume"]
                    elif t in lvl1:
                        col_key = "Close" if "Close" in lvl0 else ("Adj Close" if "Adj Close" in lvl0 else list(lvl0)[0])
                        s = raw[col_key][t].dropna()
                        if "Volume" in lvl0 and t in raw["Volume"].columns:
                            v_s = raw["Volume"][t]
                    if s is not None and not s.empty:
                        s_idx = pd.to_datetime(s.index).tz_localize(None).normalize()
                        s_clean = pd.Series(s.to_numpy(dtype=np.float32), index=s_idx, name=t, dtype=np.float32)
                        s_clean = s_clean[~s_clean.index.duplicated(keep="last")].sort_index()
                        fetched_series[t] = s_clean
                        vc = _clean_vol_series(v_s, t)
                        if vc is not None:
                            fetched_volumes[t] = vc
                    else:
                        fetched_errors[t] = "Ticker not found or empty series."
            else:
                col = "Close" if "Close" in raw.columns else ("Adj Close" if "Adj Close" in raw.columns else raw.columns[0])
                s = raw[col].dropna()
                v_s = raw["Volume"] if "Volume" in raw.columns else None
                if not s.empty:
                    s_idx = pd.to_datetime(s.index).tz_localize(None).normalize()
                    s_clean = pd.Series(s.to_numpy(dtype=np.float32), index=s_idx, name=missing[0], dtype=np.float32)
                    s_clean = s_clean[~s_clean.index.duplicated(keep="last")].sort_index()
                    fetched_series[missing[0]] = s_clean
                    vc = _clean_vol_series(v_s, missing[0])
                    if vc is not None:
                        fetched_volumes[missing[0]] = vc
                else:
                    fetched_errors[missing[0]] = "Empty price series."
        except Exception as exc:
            for t in missing:
                fetched_errors[t] = f"Yahoo download error: {exc}"

        # Cold-cache retry pass: if a large Yahoo batch silently dropped 1-8 tickers, retry them individually once
        dropped_batch = [t for t in missing if (t not in fetched_series) and (len(missing) > 1)]
        if 0 < len(dropped_batch) <= 8:
            for t_retry in dropped_batch:
                try:
                    raw_1 = yf.download(
                        tickers=t_retry,
                        period=period,
                        interval="1d",
                        auto_adjust=use_total_return,
                        progress=False,
                        threads=False,
                    )
                    if raw_1 is not None and not raw_1.empty:
                        if isinstance(raw_1.columns, pd.MultiIndex):
                            raw_1.columns = raw_1.columns.get_level_values(0)
                        col_1 = "Close" if "Close" in raw_1.columns else ("Adj Close" if "Adj Close" in raw_1.columns else raw_1.columns[0])
                        s_1 = raw_1[col_1].dropna()
                        if not s_1.empty:
                            s_idx_1 = pd.to_datetime(s_1.index).tz_localize(None).normalize()
                            s_clean_1 = pd.Series(s_1.to_numpy(dtype=np.float32), index=s_idx_1, name=t_retry, dtype=np.float32)
                            s_clean_1 = s_clean_1[~s_clean_1.index.duplicated(keep="last")].sort_index()
                            fetched_series[t_retry] = s_clean_1
                            fetched_errors.pop(t_retry, None)
                            if "Volume" in raw_1.columns:
                                vc_1 = _clean_vol_series(raw_1["Volume"], t_retry)
                                if vc_1 is not None:
                                    fetched_volumes[t_retry] = vc_1
                except Exception:
                    continue

        fetch_done_ts = time.time()
        with cache["lock"]:
            vol_cache = cache.setdefault("volume", {})
            for t, s_val in fetched_series.items():
                ck = (t, bool(use_total_return), str(period))
                cache["data"][ck] = s_val
                if t in fetched_volumes:
                    vol_cache[ck] = fetched_volumes[t]
                else:
                    vol_cache.pop(ck, None)
                cache["errors"].pop(ck, None)
                cache["ts"][ck] = fetch_done_ts
                series_map[t] = s_val
            for t, err_msg in fetched_errors.items():
                ck = (t, bool(use_total_return), str(period))
                cache["errors"][ck] = err_msg
                cache["data"].pop(ck, None)
                vol_cache.pop(ck, None)
                cache["ts"][ck] = fetch_done_ts
                errors[t] = err_msg

            # Enforce hard RAM ceiling on cached tickers
            if len(cache["ts"]) > YAHOO_CACHE_MAX_TICKERS:
                oldest = sorted(cache["ts"].items(), key=lambda kv: kv[1])
                drop_n = len(cache["ts"]) - YAHOO_CACHE_MAX_TICKERS
                for old_ck, _ in oldest[:drop_n]:
                    cache["ts"].pop(old_ck, None)
                    cache["data"].pop(old_ck, None)
                    vol_cache.pop(old_ck, None)
                    cache["errors"].pop(old_ck, None)

    if not series_map:
        return pd.DataFrame(), errors

    df = pd.DataFrame(series_map).sort_index()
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

    combined = combined[~combined.index.duplicated(keep="last")].astype(np.float32)
    return combined, f"Stitched (DB < {yf_start.strftime('%Y-%m-%d')} + Yahoo)"


@_cache_data_if_runtime(ttl=60, max_entries=100, show_spinner=False)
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


TIINGO_COOLDOWN_SECONDS: int = 61 * 60


def _get_session_tiingo_key() -> str:
    """Safely read visitor-supplied Tiingo API key from Streamlit session state (never shared across users)."""
    try:
        import streamlit as _st
        cfg_ss = _st.session_state.get("config", {})
        if isinstance(cfg_ss, dict) and cfg_ss.get("tiingo_api_key"):
            return str(cfg_ss.get("tiingo_api_key", "")).strip()
        return str(_st.session_state.get("tiingo_api_key", "")).strip()
    except Exception:
        return ""


def _get_tiingo_session_cache() -> Dict:
    """Return a per-session cache dict isolated to the active browser session."""
    try:
        import streamlit as _st
        if "_tiingo_cache" not in _st.session_state:
            _st.session_state["_tiingo_cache"] = {}
        return _st.session_state["_tiingo_cache"]
    except Exception:
        return {}


def get_tiingo_cooldown_remaining_minutes() -> int:
    """Return minutes remaining in the 61-minute Tiingo cooldown for the active session (0 if ready)."""
    import time
    cache = _get_tiingo_session_cache()
    if not cache:
        return 0
    now = time.time()
    max_rem = 0.0
    for entry in cache.values():
        if isinstance(entry, dict) and isinstance(entry.get("data"), pd.Series):
            age = now - float(entry.get("ts", 0.0))
            rem = TIINGO_COOLDOWN_SECONDS - age
            if rem > max_rem:
                max_rem = rem
    if max_rem <= 0.0:
        return 0
    return int((max_rem + 59.0) // 60.0)


def parse_uploaded_csvs_or_archives(uploaded_files) -> Tuple[Dict[str, pd.Series], List[str]]:
    """
    Parse uploaded .csv, .zip, or .7z files into {TICKER: pd.Series} strictly in memory.
    Enforces safety caps (max 100 CSV files, 50 MB uncompressed) for public cloud hosting.
    """
    import io
    import tempfile
    import zipfile

    MAX_FILES = 100
    MAX_BYTES = 50 * 1024 * 1024

    class _VirtualUpload(io.BytesIO):
        def __init__(self, raw: bytes, name: str):
            super().__init__(raw)
            self.name = name

    csv_uploads = []
    notes: List[str] = []
    total_bytes = 0

    for uf in (uploaded_files or []):
        fname = str(getattr(uf, "name", "") or "")
        low = fname.lower()
        if low.endswith(".csv"):
            csv_uploads.append(uf)
        elif low.endswith(".zip"):
            try:
                raw_zip = uf.getvalue() if hasattr(uf, "getvalue") else uf.read()
                with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        mname = info.filename
                        if "__MACOSX" in mname or os.path.basename(mname).startswith("."):
                            continue
                        if not mname.lower().endswith(".csv"):
                            continue
                        if len(csv_uploads) >= MAX_FILES:
                            notes.append(f"Reached {MAX_FILES}-CSV upload limit; remaining files skipped.")
                            break
                        if total_bytes + info.file_size > MAX_BYTES:
                            notes.append("Reached 50 MB uncompressed upload cap; remaining files skipped.")
                            break
                        data = zf.read(info.filename)
                        total_bytes += len(data)
                        csv_uploads.append(_VirtualUpload(data, os.path.basename(mname)))
            except Exception as exc:
                notes.append(f"Could not read ZIP '{fname}': {exc}")
        elif low.endswith(".7z"):
            try:
                import py7zr
            except ImportError:
                notes.append(f"Cannot extract '{fname}': py7zr is not installed on this server (upload .zip or .csv instead).")
                continue
            try:
                raw_7z = uf.getvalue() if hasattr(uf, "getvalue") else uf.read()
                with tempfile.TemporaryDirectory() as tmpdir:
                    with py7zr.SevenZipFile(io.BytesIO(raw_7z), mode="r") as z7:
                        z7.extractall(path=tmpdir)
                    for root, _, files in os.walk(tmpdir):
                        for fn in sorted(files):
                            if fn.startswith(".") or not fn.lower().endswith(".csv"):
                                continue
                            if len(csv_uploads) >= MAX_FILES:
                                notes.append(f"Reached {MAX_FILES}-CSV upload limit; remaining files skipped.")
                                break
                            fpath = os.path.join(root, fn)
                            fsize = os.path.getsize(fpath)
                            if total_bytes + fsize > MAX_BYTES:
                                notes.append("Reached 50 MB uncompressed upload cap; remaining files skipped.")
                                break
                            with open(fpath, "rb") as f_in:
                                data = f_in.read()
                            total_bytes += len(data)
                            csv_uploads.append(_VirtualUpload(data, fn))
            except Exception as exc:
                notes.append(f"Could not read 7z '{fname}': {exc}")
        else:
            notes.append(f"Unsupported file type skipped: {fname}")

    if not csv_uploads:
        return {}, notes

    parsed, parse_notes = parse_uploaded_csvs(csv_uploads)
    return parsed, (notes + list(parse_notes or []))


def fetch_tiingo_history(
    tickers: Tuple[str, ...],
    api_key: str,
    use_total_return: bool = True,
    start_date: str = "1988-01-01",
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Fetch real daily historical ETF prices using the visitor's own Tiingo API key.
    Enforces a strict 61-minute per-ticker session cooldown so Tiingo's free quota
    (50 req/hr, 1,000/day, 2GB/mo) is never wasted by repeated UI reruns or refreshes.
    """
    import hashlib
    import time
    from concurrent.futures import ThreadPoolExecutor

    key = str(api_key or "").strip()
    req = [str(t).strip().upper() for t in tickers if str(t).strip()]
    if not req or not key:
        return pd.DataFrame(), {t: "Missing Tiingo API key." for t in req}

    key_sig = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    cache = _get_tiingo_session_cache()
    now = time.time()
    price_col = "adjClose" if use_total_return else "close"
    series_map: Dict[str, pd.Series] = {}
    errors: Dict[str, str] = {}
    to_fetch: List[str] = []

    for t in req:
        if t.startswith("^"):
            errors[t] = f"Index ticker {t} is not available on Tiingo free ETF tier."
            continue
        ckey = (t, bool(use_total_return), key_sig)
        entry = cache.get(ckey)
        if isinstance(entry, dict) and (now - float(entry.get("ts", 0.0))) < TIINGO_COOLDOWN_SECONDS:
            cached = entry.get("data")
            if isinstance(cached, pd.Series) and not cached.empty:
                series_map[t] = cached
            else:
                errors[t] = str(cached)
        else:
            to_fetch.append(t)

    vol_col = "adjVolume" if use_total_return else "volume"

    def _fetch_one(tkr: str) -> Tuple[str, Optional[pd.Series], Optional[pd.Series], Optional[str]]:
        url = (
            f"https://api.tiingo.com/tiingo/daily/{tkr}/prices"
            f"?startDate={start_date}&format=json"
        )
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Token {key}",
            "User-Agent": "TacticalPortfolioLab/4.0",
        }
        try:
            resp = requests.get(url, headers=headers, timeout=20)
            if resp.status_code in (401, 403):
                return tkr, None, None, "Tiingo authentication failed (check API key)."
            if resp.status_code == 429:
                return tkr, None, None, "Tiingo free-tier hourly rate limit reached; wait and retry."
            if resp.status_code == 404:
                return tkr, None, None, f"Ticker {tkr} not found on Tiingo."
            if resp.status_code != 200:
                return tkr, None, None, f"Tiingo HTTP {resp.status_code} for {tkr}."
            payload = resp.json()
            if not isinstance(payload, list) or not payload:
                return tkr, None, None, f"No price history returned by Tiingo for {tkr}."
            dates = [row.get("date", "")[:10] for row in payload]
            dt_idx = pd.to_datetime(dates, errors="coerce")
            vals = [row.get(price_col, row.get("close")) for row in payload]
            s = pd.Series(
                pd.to_numeric(vals, errors="coerce"),
                index=dt_idx,
                name=tkr,
            ).dropna()
            s = s[s > 0.0].sort_index()
            s = s[~s.index.duplicated(keep="last")]
            if s.empty:
                return tkr, None, None, f"Empty numeric series from Tiingo for {tkr}."

            v_vals = [row.get(vol_col, row.get("volume")) for row in payload]
            v_raw = pd.Series(
                pd.to_numeric(v_vals, errors="coerce"),
                index=dt_idx,
                name=tkr,
            ).dropna()
            v_ser = None
            if not v_raw.empty:
                v_arr = np.maximum(v_raw.to_numpy(dtype=np.float32), np.float32(0.0))
                v_ser = pd.Series(v_arr, index=v_raw.index, name=tkr, dtype=np.float32)
                v_ser = v_ser[~v_ser.index.duplicated(keep="last")].sort_index()
            return tkr, s, v_ser, None
        except Exception as exc:
            return tkr, None, None, f"Tiingo request error for {tkr}: {exc}"

    if to_fetch:
        fetched_at = time.time()
        with ThreadPoolExecutor(max_workers=4) as pool:
            for tkr, ser, v_ser, err in pool.map(_fetch_one, to_fetch):
                ckey = (tkr, bool(use_total_return), key_sig)
                if ser is not None and not ser.empty:
                    series_map[tkr] = ser
                    cache[ckey] = {"ts": fetched_at, "data": ser, "volume": v_ser}
                else:
                    msg = err or f"Missing Tiingo data for {tkr}."
                    errors[tkr] = msg
                    if "rate limit" not in msg.lower():
                        cache[ckey] = {"ts": fetched_at, "data": msg}

    if not series_map:
        return pd.DataFrame(), errors
    df_out = pd.DataFrame(series_map).sort_index()
    df_out = df_out[~df_out.index.duplicated(keep="last")]
    return df_out, errors


def get_cached_volumes_for_tickers(
    tickers: List[str],
    index: Optional[pd.Index] = None,
    use_total_return: bool = True,
) -> pd.DataFrame:
    """
    Return cached daily share volume (float32) from the active Tiingo session cache
    or shared Yahoo Finance ticker cache with zero extra network calls.
    Dates outside real live volume history remain NaN so downstream engines can
    distinguish synthetic pre-inception backfills from real live market bars.
    """
    req = sorted({str(t).strip().upper() for t in tickers if str(t).strip()})
    if not req:
        return pd.DataFrame(index=index)

    vol_map: Dict[str, pd.Series] = {}

    # 1. Check active Tiingo session cache first (always used in Cloud Mode, or BYOK local)
    t_cache = _get_tiingo_session_cache()
    if isinstance(t_cache, dict) and t_cache:
        for t in req:
            best_v = None
            best_ts = -1.0
            for ckey, entry in t_cache.items():
                if not (isinstance(ckey, tuple) and len(ckey) >= 2 and ckey[0] == t):
                    continue
                if not isinstance(entry, dict):
                    continue
                v_cand = entry.get("volume")
                if not isinstance(v_cand, pd.Series) or v_cand.empty:
                    continue
                ts_v = float(entry.get("ts", 0.0))
                pref = 1.0 if bool(ckey[1]) == bool(use_total_return) else 0.0
                score = pref * 1e12 + ts_v
                if score > best_ts:
                    best_ts = score
                    best_v = v_cand
            if best_v is not None:
                vol_map[t] = best_v

    # 2. Fill remaining tickers from shared Yahoo Finance cache (local mode)
    if not is_cloud_mode():
        remaining = [t for t in req if t not in vol_map]
        if remaining:
            y_cache = _get_yahoo_ticker_cache()
            with y_cache["lock"]:
                y_vols = y_cache.get("volume", {})
                y_ts = y_cache.get("ts", {})
                for t in remaining:
                    pref_ck = (t, bool(use_total_return), "max")
                    if pref_ck in y_vols and isinstance(y_vols[pref_ck], pd.Series) and not y_vols[pref_ck].empty:
                        vol_map[t] = y_vols[pref_ck]
                        continue
                    best_v = None
                    best_score = -1.0
                    for ck, v_cand in y_vols.items():
                        if not (isinstance(ck, tuple) and len(ck) >= 2 and ck[0] == t):
                            continue
                        if not isinstance(v_cand, pd.Series) or v_cand.empty:
                            continue
                        pref = 1.0 if bool(ck[1]) == bool(use_total_return) else 0.0
                        score = pref * 1e12 + float(y_ts.get(ck, 0.0))
                        if score > best_score:
                            best_score = score
                            best_v = v_cand
                    if best_v is not None:
                        vol_map[t] = best_v

    if not vol_map:
        return pd.DataFrame(index=index)

    v_df = pd.DataFrame(vol_map).sort_index()
    v_df = v_df[~v_df.index.duplicated(keep="last")]
    if index is not None:
        v_df = v_df.reindex(index)
    return v_df


def get_merged_prices_for_tickers(
    tickers: List[str],
    use_total_return: bool,
    csv_overrides: Dict[str, pd.Series],
    csv_merge_mode: str = "Stitch (Backfill older CSV + live Yahoo)",
    finnhub_key: str = "",
    include_intraday_preview: bool = False,
    tiingo_key: str = "",
) -> Tuple[pd.DataFrame, Dict[str, str], Dict[str, Dict], pd.DataFrame]:
    """
    Combine live market history (Tiingo BYOK in Cloud Mode; Tiingo or Yahoo locally),
    permanent DB / uploaded CSV stitching, and optional Finnhub intraday quotes.
    """
    req_tickers = sorted(set(t.strip().upper() for t in tickers if t))
    live_fetch = [
        t for t in req_tickers
        if not (t in csv_overrides and csv_merge_mode.startswith("Override"))
    ]
    cloud = is_cloud_mode()
    eff_tiingo_key = (str(tiingo_key or "").strip() or _get_session_tiingo_key())

    if cloud:
        # Compliance guardrail: NEVER scrape Yahoo Finance from hosted cloud servers
        if eff_tiingo_key and live_fetch:
            live_df, live_errors = fetch_tiingo_history(
                tuple(live_fetch), api_key=eff_tiingo_key, use_total_return=use_total_return
            )
            live_source_label = "Tiingo API"
        else:
            live_df = pd.DataFrame()
            live_errors = {
                t: "Cloud mode: connect your free Tiingo API key or upload CSV files to load real prices."
                for t in live_fetch
            }
            live_source_label = "Tiingo API"
    else:
        if eff_tiingo_key and live_fetch:
            live_df, live_errors = fetch_tiingo_history(
                tuple(live_fetch), api_key=eff_tiingo_key, use_total_return=use_total_return
            )
            live_source_label = "Tiingo API"
        else:
            live_df, live_errors = fetch_yahoo_history(
                tuple(live_fetch), use_total_return=use_total_return
            )
            live_source_label = "Yahoo Finance"

    merged_cols: Dict[str, pd.Series] = {}
    sources: Dict[str, str] = {}
    errors: Dict[str, str] = {}

    for t in req_tickers:
        live_s = live_df[t].dropna() if (not live_df.empty and t in live_df.columns) else None
        is_lvl = t.startswith("^")
        if t in csv_overrides:
            s_out, src_label = stitch_csv_with_yahoo(
                csv_overrides[t], live_s, csv_merge_mode, is_level_index=is_lvl
            )
            if live_source_label == "Tiingo API":
                src_label = src_label.replace("Yahoo Finance", "Tiingo API").replace("Yahoo", "Tiingo")
            merged_cols[t] = s_out
            sources[t] = src_label
        elif live_s is not None and not live_s.empty:
            merged_cols[t] = live_s
            sources[t] = live_source_label
        else:
            errors[t] = live_errors.get(t, "Missing data.")

    if not merged_cols:
        return pd.DataFrame(), errors, {}, pd.DataFrame()

    df = pd.DataFrame(merged_cols).sort_index()
    df = df[~df.index.duplicated(keep="last")]

    live_quotes: Dict[str, Dict] = {}
    if finnhub_key:
        from concurrent.futures import ThreadPoolExecutor

        fh_targets = [t for t in req_tickers if not t.startswith("^")]
        if len(fh_targets) <= 4:
            for t in fh_targets:
                q = fetch_finnhub_quote(t, finnhub_key)
                if q:
                    live_quotes[t] = q
        else:
            with ThreadPoolExecutor(max_workers=6) as _fh_pool:
                for t_q, q_res in zip(fh_targets, _fh_pool.map(lambda tk: fetch_finnhub_quote(tk, finnhub_key), fh_targets)):
                    if q_res:
                        live_quotes[t_q] = q_res

    if include_intraday_preview and live_quotes and not df.empty:
        # Use US Eastern date (America/New_York) so UTC cloud servers never append a phantom next-day bar after 7pm ET
        try:
            from zoneinfo import ZoneInfo
            et_now = dt.datetime.now(ZoneInfo("America/New_York"))
            et_today = et_now.date()
        except Exception:
            et_now = dt.datetime.utcnow() - dt.timedelta(hours=5)
            et_today = et_now.date()
        today_ts = pd.Timestamp(et_today)
        non_idx_cols = [c for c in df.columns if not str(c).startswith("^")]
        matched_cnt = sum(1 for c in non_idx_cols if c in live_quotes)
        if (
            today_ts not in df.index
            and et_today.weekday() < 5
            and non_idx_cols
            and (matched_cnt / float(len(non_idx_cols))) >= 0.75
        ):
            new_row = df.iloc[-1].copy()
            for t, q in live_quotes.items():
                if t in new_row.index:
                    new_row[t] = q["price"]
            df.loc[today_ts] = new_row
        elif today_ts not in df.index and et_today.weekday() < 5 and non_idx_cols and matched_cnt < len(non_idx_cols):
            errors["_INTRADAY_SKIPPED"] = (
                f"Intraday signal bar skipped (Finnhub returned {matched_cnt}/{len(non_idx_cols)} quotes; "
                "need >=75% coverage to prevent mixed-timestamp signals). Order ticket still uses available live quotes."
            )

    cov_rows = []
    for t in req_tickers:
        if t in df.columns and not df[t].dropna().empty:
            s = df[t].dropna()
            cov_rows.append(
                {
                    "Ticker": t,
                    "Source": sources.get(t, live_source_label),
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


# =============================================================================
# IN-MEMORY BROKERAGE POSITIONS CSV IMPORTER (UPGRADE 4)
# =============================================================================
BROKER_CASH_SWEEP_TICKERS = {
    "SPAXX", "FDRXX", "FCASH", "FZFXX", "CORE", "CASH", "USD", "CAD",
    "VMFXX", "VUSXX", "VMRXX", "SWVXX", "SNVXX", "SNSXX", "QACDS",
    "USD.CASH", "CAD.CASH", "PENDING", "SETTLEMENT",
}


def _clean_broker_number(raw: object) -> Optional[float]:
    """Parse broker currency/quantity strings like '$12,345.67', '(150.00)', '+45.2', '--'."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s in ("--", "-", "n/a", "N/A", "nan", "NaN", "None"):
        return None
    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg = True
        s = s[1:-1].strip()
    s = re.sub(r"[^0-9.\-+eE]", "", s)
    if not s or s in (".", "-", "+"):
        return None
    try:
        val = float(s)
        if not np.isfinite(val):
            return None
        return -abs(val) if neg else val
    except ValueError:
        return None


def _normalize_broker_symbol(raw_sym: object, desc: str = "") -> Tuple[str, bool]:
    """
    Clean a brokerage symbol string and determine whether it represents cash/money market.
    Returns (clean_symbol, is_cash).
    """
    s = str(raw_sym or "").strip().upper()
    d = str(desc or "").strip().upper()
    if not s or s in ("NAN", "NONE", "--", "-"):
        if any(k in d for k in ("CASH", "MONEY MARKET", "SETTLEMENT", "PENDING ACTIVITY", "BANK DEPOSIT")):
            return "CASH", True
        return "", False

    # Reject obvious summary / footer rows
    if any(
        s.startswith(p)
        for p in (
            "TOTAL", "ACCOUNT TOTAL", "SUBTOTAL", "PENDING ACTIVITY",
            "THE DATA", "BROKERAGE", "DATE DOWNLOADED", "DISCLAIMER",
        )
    ):
        if s.startswith("PENDING ACTIVITY"):
            return "PENDING", True
        return "", False

    had_star = s.endswith("*")
    clean = s.rstrip("*").strip()
    if clean in BROKER_CASH_SWEEP_TICKERS or had_star:
        return clean or "CASH", True
    if any(k in d for k in ("GOVERNMENT MONEY MARKET", "FEDERAL MONEY MARKET", "TREASURY MONEY MARKET", "SETTLEMENT FUND", "CASH BALANCE")):
        return clean, True
    # Reject strings with spaces or overly long non-ticker sentences
    if " " in clean or len(clean) > 12:
        return "", False
    if not re.match(r"^[A-Z0-9^.\-/]+$", clean):
        return "", False
    return clean, False


def _find_col_index(headers_norm: List[str], candidates: List[str]) -> Optional[int]:
    for cand in candidates:
        for idx, h in enumerate(headers_norm):
            if h == cand:
                return idx
    for cand in candidates:
        for idx, h in enumerate(headers_norm):
            if cand in h:
                return idx
    return None


def _parse_ibkr_activity_statement(rows: List[List[str]]) -> Optional[Dict]:
    """Detect and parse Interactive Brokers multi-section Activity Statement CSVs."""
    op_header: Optional[List[str]] = None
    op_data_rows: List[List[str]] = []
    cash_rows: List[List[str]] = []
    cash_header: Optional[List[str]] = None

    for row in rows:
        if len(row) < 3:
            continue
        sec = str(row[0]).strip().lower()
        kind = str(row[1]).strip().lower()
        if sec == "open positions":
            if kind == "header":
                op_header = [str(c).strip().lower() for c in row]
            elif kind == "data":
                op_data_rows.append(row)
        elif sec in ("cash report", "forex balances"):
            if kind == "header" and cash_header is None:
                cash_header = [str(c).strip().lower() for c in row]
            elif kind == "data":
                cash_rows.append(row)

    if op_header is None or not op_data_rows:
        return None

    i_disc = _find_col_index(op_header, ["datadiscriminator"])
    i_cat = _find_col_index(op_header, ["asset category"])
    i_ccy = _find_col_index(op_header, ["currency"])
    i_sym = _find_col_index(op_header, ["symbol"])
    i_qty = _find_col_index(op_header, ["quantity", "position"])
    i_px = _find_col_index(op_header, ["close price", "mark price", "market price"])
    i_val = _find_col_index(op_header, ["value", "market value"])
    i_acct = _find_col_index(op_header, ["account", "account id"])

    if i_sym is None or i_qty is None:
        return None

    positions: List[Dict] = []
    warnings: List[str] = []
    for r in op_data_rows:
        if i_disc is not None and i_disc < len(r):
            disc = str(r[i_disc]).strip().lower()
            if disc and disc not in ("summary",):
                continue
        if i_cat is not None and i_cat < len(r):
            cat = str(r[i_cat]).strip().lower()
            if "total" in cat or "option" in cat:
                continue
        sym_raw = r[i_sym] if i_sym < len(r) else ""
        tkr, is_cash = _normalize_broker_symbol(sym_raw)
        if not tkr:
            continue
        qty = _clean_broker_number(r[i_qty] if i_qty < len(r) else None)
        px = _clean_broker_number(r[i_px] if (i_px is not None and i_px < len(r)) else None)
        val = _clean_broker_number(r[i_val] if (i_val is not None and i_val < len(r)) else None)
        ccy = str(r[i_ccy]).strip().upper() if (i_ccy is not None and i_ccy < len(r)) else "USD"
        acct = str(r[i_acct]).strip() if (i_acct is not None and i_acct < len(r) and str(r[i_acct]).strip()) else "IBKR Account"
        if qty is None or qty <= 0:
            continue
        if val is None and px is not None:
            val = qty * px
        if ccy and ccy not in ("USD", ""):
            warnings.append(f"{tkr} reported in {ccy} (verify currency vs. USD ETFs).")
        positions.append(
            {
                "account": acct,
                "ticker": tkr,
                "shares": float(qty),
                "price": float(px) if px is not None else np.nan,
                "value": float(val) if val is not None else np.nan,
                "is_cash": bool(is_cash),
                "currency": ccy or "USD",
                "description": "",
            }
        )

    # Optional IBKR ending cash extraction
    if cash_header is not None and cash_rows:
        c_desc = _find_col_index(cash_header, ["currency summary", "description"])
        c_ccy = _find_col_index(cash_header, ["currency"])
        c_tot = _find_col_index(cash_header, ["total", "ending cash"])
        if c_tot is not None:
            for cr in cash_rows:
                lbl = str(cr[c_desc]).strip().lower() if (c_desc is not None and c_desc < len(cr)) else ""
                if "ending cash" in lbl:
                    ccy = str(cr[c_ccy]).strip().upper() if (c_ccy is not None and c_ccy < len(cr)) else "USD"
                    c_val = _clean_broker_number(cr[c_tot] if c_tot < len(cr) else None)
                    if c_val is not None and c_val > 0 and ccy in ("USD", "BASE CURRENCY SUMMARY", ""):
                        positions.append(
                            {
                                "account": positions[0]["account"] if positions else "IBKR Account",
                                "ticker": "CASH",
                                "shares": float(c_val),
                                "price": 1.0,
                                "value": float(c_val),
                                "is_cash": True,
                                "currency": "USD",
                                "description": "IBKR Ending Cash",
                            }
                        )
                        break

    accounts = sorted({p["account"] for p in positions}) or ["IBKR Account"]
    return {
        "broker": "Interactive Brokers (Activity Statement)",
        "accounts": accounts,
        "positions": positions,
        "warnings": warnings,
        "error": None if positions else "Found IBKR Open Positions header, but no positive equity/ETF positions.",
    }


def parse_brokerage_positions_csv(raw_bytes: bytes, filename: str = "") -> Dict:
    """
    Parse a brokerage positions CSV strictly in memory (zero disk writes).
    Auto-detects Fidelity, Vanguard, Questrade, Interactive Brokers, Schwab, E*TRADE,
    and generic Symbol/Quantity CSVs.
    """
    if not raw_bytes:
        return {"broker": "Unknown", "accounts": [], "positions": [], "warnings": [], "error": "Uploaded file is empty."}

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1", errors="replace")

    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return {"broker": "Unknown", "accounts": [], "positions": [], "warnings": [], "error": "No CSV rows detected."}

    # 1. Check for IBKR multi-section Activity Statement first
    ibkr_parsed = _parse_ibkr_activity_statement(rows)
    if ibkr_parsed is not None:
        return ibkr_parsed

    # 2. Scan first 45 rows for a standard positions header row
    sym_cands = ["symbol", "ticker", "security", "instrument", "code"]
    qty_cands = ["quantity", "shares", "open qty", "open quantity", "qty", "position", "units"]
    val_cands = ["current value", "current market value", "market value", "total value", "mkt value", "value"]
    px_cands = ["last price", "share price", "current price", "close price", "market price", "price"]
    acct_name_cands = ["account name", "account nickname", "account type"]
    acct_num_cands = ["account number", "account #", "account id", "account"]
    desc_cands = ["description", "investment name", "security description", "name"]
    ccy_cands = ["currency", "curr"]

    header_idx = None
    headers_norm: List[str] = []
    i_sym = i_qty = None
    for idx, r in enumerate(rows[:45]):
        norm_r = [re.sub(r"\s+", " ", str(c).strip().lower()) for c in r]
        if len(norm_r) < 2:
            continue
        cs = _find_col_index(norm_r, sym_cands)
        cq = _find_col_index(norm_r, qty_cands)
        if cs is not None and cq is not None and cs != cq:
            header_idx = idx
            headers_norm = norm_r
            i_sym, i_qty = cs, cq
            break

    if header_idx is None or i_sym is None or i_qty is None:
        return {
            "broker": "Unknown",
            "accounts": [],
            "positions": [],
            "warnings": [],
            "error": (
                "Could not locate Symbol/Ticker and Quantity/Shares columns in this CSV. "
                "Make sure you uploaded a Positions/Holdings export (not a transaction history file)."
            ),
        }

    i_val = _find_col_index(headers_norm, val_cands)
    i_px = _find_col_index(headers_norm, px_cands)
    i_aname = _find_col_index(headers_norm, acct_name_cands)
    i_anum = _find_col_index(headers_norm, acct_num_cands)
    i_desc = _find_col_index(headers_norm, desc_cands)
    i_ccy = _find_col_index(headers_norm, ccy_cands)

    # Identify broker signature for clear user feedback
    hdr_joined = " | ".join(headers_norm)
    fname_l = str(filename or "").lower()
    if "account name" in hdr_joined and "current value" in hdr_joined:
        broker = "Fidelity"
    elif "investment name" in hdr_joined and "share price" in hdr_joined:
        broker = "Vanguard"
    elif "open qty" in hdr_joined or "current market value" in hdr_joined or "questrade" in fname_l:
        broker = "Questrade"
    elif "financial instrument" in hdr_joined or "ibkr" in fname_l:
        broker = "Interactive Brokers"
    elif "market value" in hdr_joined and "quantity" in hdr_joined and "schwab" in fname_l:
        broker = "Charles Schwab"
    else:
        broker = "Standard Brokerage CSV"

    positions: List[Dict] = []
    warnings: List[str] = []
    blank_streak = 0

    for r in rows[header_idx + 1:]:
        if not r or all(not str(c).strip() for c in r):
            blank_streak += 1
            if positions and blank_streak >= 1:
                # Stop before Vanguard secondary transaction tables or Fidelity disclaimers
                break
            continue
        blank_streak = 0

        # Stop if a second unrelated table header starts (e.g. Vanguard Trade Date section)
        first_cell_l = str(r[0]).strip().lower()
        if positions and first_cell_l in ("trade date", "settlement date", "run date", "date downloaded"):
            break
        if first_cell_l.startswith("the data and information") or first_cell_l.startswith("brokerage services"):
            break

        sym_raw = r[i_sym] if i_sym < len(r) else ""
        desc_raw = str(r[i_desc]).strip() if (i_desc is not None and i_desc < len(r)) else ""
        tkr, is_cash = _normalize_broker_symbol(sym_raw, desc_raw)
        if not tkr:
            continue

        qty = _clean_broker_number(r[i_qty] if i_qty < len(r) else None)
        val = _clean_broker_number(r[i_val] if (i_val is not None and i_val < len(r)) else None)
        px = _clean_broker_number(r[i_px] if (i_px is not None and i_px < len(r)) else None)
        ccy = str(r[i_ccy]).strip().upper() if (i_ccy is not None and i_ccy < len(r) and str(r[i_ccy]).strip()) else "USD"

        acct_parts = []
        if i_aname is not None and i_aname < len(r) and str(r[i_aname]).strip():
            acct_parts.append(str(r[i_aname]).strip())
        if i_anum is not None and i_anum < len(r) and str(r[i_anum]).strip():
            anum_s = str(r[i_anum]).strip()
            if not acct_parts or anum_s not in acct_parts[0]:
                acct_parts.append(anum_s)
        acct_label = " - ".join(acct_parts) if acct_parts else "Primary Account"

        if is_cash:
            cash_amt = val if (val is not None and val > 0) else (qty if (qty is not None and qty > 0) else None)
            if cash_amt is None or cash_amt <= 0:
                continue
            positions.append(
                {
                    "account": acct_label,
                    "ticker": tkr,
                    "shares": float(cash_amt),
                    "price": 1.0,
                    "value": float(cash_amt),
                    "is_cash": True,
                    "currency": ccy,
                    "description": desc_raw or "Cash / Money Market",
                }
            )
            continue

        if qty is None or qty <= 0:
            continue
        if val is None and px is not None and px > 0:
            val = qty * px
        if ccy not in ("USD", ""):
            warnings.append(f"{tkr} is reported in {ccy} (check USD conversion before sizing).")

        positions.append(
            {
                "account": acct_label,
                "ticker": tkr,
                "shares": float(qty),
                "price": float(px) if px is not None else np.nan,
                "value": float(val) if val is not None else np.nan,
                "is_cash": False,
                "currency": ccy,
                "description": desc_raw,
            }
        )

    if not positions:
        return {
            "broker": broker,
            "accounts": [],
            "positions": [],
            "warnings": warnings,
            "error": "No valid positive positions were found under the detected header row.",
        }

    accounts = sorted({p["account"] for p in positions})
    return {
        "broker": broker,
        "accounts": accounts,
        "positions": positions,
        "warnings": warnings,
        "error": None,
    }


def summarize_imported_positions(
    parsed: Dict,
    selected_account: str,
    strategy_tickers: List[str],
    prices_df: pd.DataFrame,
    live_quotes: Dict[str, Dict],
) -> Dict:
    """Aggregate parsed brokerage positions for one account (or All Accounts) against active strategy tickers."""
    strat_set = {str(t).strip().upper() for t in strategy_tickers if t}
    all_pos = parsed.get("positions", [])
    if selected_account and selected_account != "All Accounts":
        filt_pos = [p for p in all_pos if p["account"] == selected_account]
    else:
        filt_pos = list(all_pos)

    agg_shares: Dict[str, float] = {}
    agg_values: Dict[str, float] = {}
    cash_total = 0.0
    cash_tickers: List[str] = []

    for p in filt_pos:
        tkr = str(p["ticker"]).strip().upper()
        if p.get("is_cash", False):
            v = float(p["value"]) if pd.notna(p.get("value")) else float(p.get("shares", 0.0))
            cash_total += max(0.0, v)
            if tkr not in cash_tickers:
                cash_tickers.append(tkr)
            continue
        sh = float(p.get("shares", 0.0))
        agg_shares[tkr] = agg_shares.get(tkr, 0.0) + sh
        val = p.get("value", np.nan)
        if pd.isna(val) or float(val) <= 0:
            px, _ = latest_ticker_price(tkr, prices_df, live_quotes)
            if px and px > 0:
                val = sh * px
            elif pd.notna(p.get("price")) and float(p["price"]) > 0:
                val = sh * float(p["price"])
            else:
                val = 0.0
        agg_values[tkr] = agg_values.get(tkr, 0.0) + max(0.0, float(val))

    preview_rows: List[Dict] = []
    matched_shares: Dict[str, float] = {}
    matched_val = 0.0
    unmatched_val = 0.0
    for tkr in sorted(agg_shares.keys()):
        sh = agg_shares[tkr]
        val = agg_values.get(tkr, 0.0)
        in_strat = tkr in strat_set
        if in_strat:
            matched_shares[tkr] = sh
            matched_val += val
        else:
            unmatched_val += val
        preview_rows.append(
            {
                "Ticker": tkr,
                "Shares": round(sh, 4),
                "Est. Value ($)": round(val, 2),
                "Role": "Strategy ETF" if in_strat else "Other Holding (Kept in Account)",
            }
        )
    if cash_total > 0:
        preview_rows.append(
            {
                "Ticker": ", ".join(cash_tickers[:3]) if cash_tickers else "CASH",
                "Shares": np.nan,
                "Est. Value ($)": round(cash_total, 2),
                "Role": "Cash / Money Market",
            }
        )

    return {
        "preview_df": pd.DataFrame(preview_rows),
        "all_shares": agg_shares,
        "matched_shares": matched_shares,
        "matched_value": matched_val,
        "unmatched_value": unmatched_val,
        "cash_value": cash_total,
        "matched_plus_cash_value": matched_val + cash_total,
        "total_account_value": matched_val + unmatched_val + cash_total,
        "matched_count": len(matched_shares),
        "other_count": len(agg_shares) - len(matched_shares),
    }


def _register_disc172_default_strategies() -> None:
    import copy as _cp
    base = DEFAULT_CONFIG["strategies"].get("mid_ladder_adaptive")
    if not isinstance(base, dict):
        return
    specs = [
        (
            "disc172_full",
            "Discovery #172 (Full 4-Member Ensemble)",
            "Neutrino Quant #172 Rebuild (17-ETF Roth Switch | QQQ dSemi >27%/<22.5% | 4-Member Soft-Tilt | 70/30 Month-End Buffer)",
            "Independent TPL rebuild of Neutrino Quant Discovery #172 (1.00x Roth-compatible long-only). Uses 17 liquid ETFs, QQQ 20d downside-semivol hysteresis (>27% SAFE / <22.5% ON), 4-member cross-sectional z-score ensemble (beta >= 0.85), trend-filtered defensive ballast (beta < 0.45 & 13612U > 0, else SPAXX), and 70/30 month-end buffering.",
            "full_ensemble",
            False,
        ),
        (
            "disc172_m2_only",
            "Discovery #172 (M2-Only 4-Factor Clean)",
            "Neutrino Quant #172 Member M2 Only (Same-Sign 4-Factor Trend/Vol-Quality | Dedupe Gold Option)",
            "Simplified 4-factor version of Discovery #172 using only Member M2 (60d Trend ER, 60d Low Vol-of-Vol, 60d TSMOM, 126d Beta-Res Mom) on the exact same QQQ 27%/22.5% hysteresis switch and 70/30 month-end buffered chassis.",
            "m2_only",
            False,
        ),
        (
            "disc172_zero_signal",
            "Discovery #172 (Zero-Signal Chassis Baseline)",
            "Neutrino Quant #172 Zero-Signal Chassis (Pure InvVol Growth + QQQ 27%/22.5% Switch + Defensive Ballast)",
            "Zero-alpha ablation baseline for Discovery #172: holds inverse-vol weighted qualifying offensive ETFs (beta >= 0.85) with zero factor tilting on the exact same QQQ 27%/22.5% hysteresis switch, 70/30 month-end buffer, and defensive ballast.",
            "zero_signal_chassis",
            False,
        ),
    ]
    for skey, sname, tech, desc, var, dgold in specs:
        if skey in DEFAULT_CONFIG["strategies"]:
            continue
        sc = _cp.deepcopy(base)
        sc["name"] = sname
        sc["technical_name"] = tech
        sc["description"] = desc
        sc["engine_mode"] = "Discovery #172 Adaptive Switch"
        sc["signal_ticker"] = "QQQ"
        sc["secondary_signal_ticker"] = "SPY"
        sc["disc172"] = _base_disc172_defaults()
        sc["disc172"]["variant"] = var
        sc["disc172"]["dedupe_gold"] = dgold
        sc["backtest"]["start_date"] = "2016-10-20"
        sc["backtest"]["end_date"] = "2026-12-11"
        sc["backtest"]["trading_cost_pct"] = 0.05
        sc["backtest"]["annual_drag_pct"] = 0.0
        sc["backtest"]["use_crisis_slippage"] = False
        sc["backtest"]["benchmark_ticker"] = "SPY"
        DEFAULT_CONFIG["strategies"][skey] = sc

_register_disc172_default_strategies()


def _register_v106_default_strategies() -> None:
    import copy as _cp
    from v106_engine import V106_MANIFEST_SHA256, base_v106_defaults

    base = DEFAULT_CONFIG["strategies"].get("mid_ladder_adaptive")
    if not isinstance(base, dict):
        return

    specs = [
        (
            "nq_t0",
            "T0",
            "Tier 0, Max Growth Momentum 85/15",
            f"Neutrino Quant v1.0.6 T0 (85/15 Off/Def | T_S1_MOM | Caps 20/25/75/65/35 | Rule 8 | SHA {V106_MANIFEST_SHA256[:8]})",
            "High-growth pure-momentum satellite mandate combining 85% offensive S1/S2 sleeves (T_S1_MOM textbook + 4 evolved ensembles) and 15% S3 defensive macro sleeves under an 8-constraint water-fill cap overlay (3x<=20%, 2x<=25%, Lev<=75%, Tech<=65%, Single<=35%) and Rule 8 cadence. Idle cash sweeps to SGOV (or UBIL.U for CA TFSA).",
            "SPY",
        ),
        (
            "nq_t1",
            "T1",
            "Tier 1, High Growth 70/30",
            f"Neutrino Quant v1.0.6 T1 (70/30 Off/Def | T_S1_RAM | Caps 15/20/50/55/35 | Rule 8 | SHA {V106_MANIFEST_SHA256[:8]})",
            "Core equity-risk tactical growth tier pairing 70% offensive risk-aware momentum sleeves (S1/S2 50/50 evolved/textbook) with 30% S3 defensive macro sleeves under tighter leverage and sector caps (3x<=15%, 2x<=20%, Lev<=50%, Tech<=55%, Single<=35%). Idle cash sweeps to SGOV (or UBIL.U).",
            "SPY",
        ),
        (
            "nq_t2",
            "T2",
            "Tier 2, Growth 50/50",
            f"Neutrino Quant v1.0.6 T2 (50/50 Off/Def | T_S1_RAM | Caps 10/15/40/50/30 | Rule 8 | SHA {V106_MANIFEST_SHA256[:8]})",
            "Balanced 80/20-peer growth core splitting 50% offensive S1/S2 sleeves and 50% S3 defensive macro sleeves with strict pre-trade caps (3x<=10%, 2x<=15%, Lev<=40%, Tech<=50%, Single<=30%) and Rule 8 8% drift banding. Idle cash sweeps to SGOV (or UBIL.U).",
            "80% SPY, 20% AGG",
        ),
        (
            "nq_t3",
            "T3",
            "Tier 3, Moderate 40/60",
            f"Neutrino Quant v1.0.6 T3 (40/60 Off/Def | T_S3_MIN Vol-Targeted | Caps 8/12/30/40/30 | Rule 8 | SHA {V106_MANIFEST_SHA256[:8]})",
            "Flagship moderate 60/40-peer core pairing 40% offensive S1/S2 sleeves with 60% volatility-targeted S3 defensive sleeves (E_7031 + T_S3_MIN) under conservative caps (3x<=8%, 2x<=12%, Lev<=30%, Tech<=40%, Single<=30%). Idle cash sweeps to SGOV (or UBIL.U).",
            "60% SPY, 40% AGG",
        ),
        (
            "nq_t4",
            "T4",
            "Tier 4, Conservative All-Weather",
            f"Neutrino Quant v1.0.6 T4-AllWeather (60% Post-Overlay T3 + 40% 1x IEF/TIP/DBMF/GLDM Ballast | Lev<=18% | SHA {V106_MANIFEST_SHA256[:8]})",
            "Capital-efficient conservative 40/60-peer tier built as 60% post-overlay Tier 3 plus 40% permanent equal-weight 1x All-Weather ballast (10% each IEF, TIP, DBMF, GLDM) with zero static cash drag (~87% invested, Lev<=18%, Tech<=24%). Any remaining idle cash sweeps to SGOV (or UBIL.U).",
            "40% SPY, 60% AGG",
        ),
    ]

    for skey, t_code, sname, tech, desc, bench in specs:
        if skey in DEFAULT_CONFIG["strategies"]:
            continue
        sc = _cp.deepcopy(base)
        sc["name"] = sname
        sc["technical_name"] = tech
        sc["description"] = desc
        sc["engine_mode"] = "Neutrino Quant v1.0.6"
        sc["signal_ticker"] = "QQQ"
        sc["secondary_signal_ticker"] = "SPY"
        sc["v106"] = base_v106_defaults(tier_key=t_code, idle_cash_ticker="SGOV")
        sc["backtest"]["start_date"] = "2000-01-03"
        sc["backtest"]["end_date"] = dt.date.today().isoformat()
        sc["backtest"]["trading_cost_pct"] = 0.05
        sc["backtest"]["annual_drag_pct"] = 0.0
        sc["backtest"]["use_crisis_slippage"] = False
        sc["backtest"]["benchmark_ticker"] = bench
        DEFAULT_CONFIG["strategies"][skey] = sc


_register_v106_default_strategies()
