import copy
import datetime as dt
import hashlib
import json
import math
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components

from config_data import (
    AAA_WEIGHTING_METHODS,
    APP_VERSION,
    CORE_COMPARE_KEYS,
    CREDIT_CANARY_MODES,
    CREDIT_CANARY_SIGNALS,
    DEFAULT_CONFIG,
    ENGINE_MODES,
    HAA_LEVERAGE_MODES,
    HGSA_CREDIT_THROTTLE_MODES,
    HGSA_DEF_VALVE_MODES,
    HGSA_DEF_VALVE_SCOPES,
    HGSA_EQUITY_WEIGHT_MODES,
    IEF_SHY_VETO_METHODS,
    IEF_SHY_VETO_SCOPES,
    MAX_CLOUD_OPT_COMBOS,
    META_REBALANCE_POLICIES,
    META_STATIC_TICKERS,
    MM_SCALING_OPTIONS,
    MONTHLY_SCORE_METHODS,
    SIM_SQLITE_DB,
    SMA_MODE_OPTIONS,
    STRATEGY_LAB_GROUPS,
    STRATEGY_PRESETS,
    VIX_EXIT_ACTIONS,
    VOL_BASIS_OPTIONS,
    VOL_ESTIMATOR_OPTIONS,
    _base_backtest_defaults,
    _base_civ_rbe_defaults,
    _base_disc172_defaults,
    _base_v106_defaults,
    _base_haa_defaults,
    _base_hgsa_defaults,
    _base_signal_defaults,
    apply_preset_to_strategy,
    clear_strategy_widget_keys,
    collect_all_strategy_tickers,
    collect_required_tickers,
    deep_merge_defaults,
    get_active_regimes,
    get_merged_prices,
    get_merged_prices_for_tickers,
    get_regime_display_label,
    get_strategy_group_name,
    is_civ_rbe_mode,
    is_disc172_mode,
    is_v106_mode,
    is_cloud_mode,
    is_haa_mode,
    is_hgsa_mode,
    is_monthly_rotation_mode,
    latest_ticker_price,
    load_permanent_database,
    parse_benchmark_spec,
    parse_brokerage_positions_csv,
    reset_strategy_to_default,
    save_config,
    summarize_imported_positions,
)
from engine import (
    _color_return_cell,
    blend_weights,
    collect_meta_portfolio_tickers,
    compute_performance_stats,
    compute_rolling_returns_tables,
    compute_vol_trigger_and_rolloff,
    evaluate_signals,
    normalize_allocations,
    run_2d_grid_search,
    run_backtest,
    run_meta_portfolio_backtest,
    style_annual_returns,
    style_corr_matrix,
    style_order_ticket,
    style_rolling_returns,
    style_trade_log,
)
from optimizer import (
    HAA_PRESET_NAMES,
    apply_optimizer_spec_to_config,
    build_candidate_specs,
    default_search_space,
    run_exhaustive_analysis,
    run_haa_variant_comparison,
)

REGIME_SHADE_COLORS = {
    "Ultra-Calm": "rgba(16, 185, 129, 0.14)",
    "Calm Bull": "rgba(59, 130, 246, 0.14)",
    "Volatile Bull": "rgba(245, 158, 11, 0.18)",
    "Safe Assets": "rgba(107, 114, 128, 0.22)",
}

WEEKDAY_MAP = {
    "Monday": 0,
    "Tuesday": 1,
    "Wednesday": 2,
    "Thursday": 3,
    "Friday": 4,
}
WEEKDAY_NAMES = list(WEEKDAY_MAP.keys())
VIEW_OPTIONS = [
    "Live Signal Monitor & Trade Alerts",
    "Backtest & Configuration",
    "2D Grid Search (Free Local)",
    "Exhaustive Optimizer / HAA Lab",
]

GRID_PARAM_CATALOG: Dict[str, Tuple[str, str, bool]] = {
    "s4_vol_threshold": ("S4 Crisis / Safe Gate Threshold (%)", "26, 28, 30, 32, 34, 36", False),
    "s2_vol_threshold": ("S2 Calm / Full Risk-On Threshold (%)", "22, 24, 26, 28, 30", False),
    "s0_vol_threshold": ("S0 Ultra-Calm Threshold (%)", "16, 18, 19, 20, 22", False),
    "s4_vol_days": ("S4 Volatility Lookback (Days)", "10, 15, 20, 22, 30", True),
    "s2_vol_days": ("S2 Volatility Lookback (Days)", "10, 15, 20, 22, 30", True),
    "ewma_span_days": ("EWMA Volatility Span (Days)", "8, 10, 12, 16, 20", True),
    "dual_fast_days": ("Dual-Speed Fast Window (Days)", "5, 8, 10, 12, 15", True),
    "dual_slow_days": ("Dual-Speed Slow Window (Days)", "18, 22, 30, 40, 60", True),
    "vix_inversion_exit": ("VIX/VIX3M Inversion Cutoff", "0.95, 0.98, 1.00, 1.03, 1.06", False),
    "vix_contango_reentry": ("VIX/VIX3M Contango Re-Entry", "0.88, 0.92, 0.95, 0.98", False),
    "s4_tolerance_pct": ("S4 Symmetric Tolerance (+/- pts)", "0, 1, 2, 3, 4", False),
    "s2_tolerance_pct": ("S2 Symmetric Tolerance (+/- pts)", "0, 1, 2, 3, 4", False),
    "s1_ema_days": ("S1 Trend EMA Window (Days)", "70, 85, 100, 115, 130", True),
    "s1_tolerance_pct": ("S1 Trend Tolerance (+/- %)", "0, 0.5, 1.0, 1.5, 2.0", False),
    "mm_target_vol": ("M&M Continuous Target Volatility (%)", "14, 16, 18, 20, 22, 25", False),
    "mm_deadband_pct": ("M&M Continuous Trade Deadband (%)", "5, 10, 15, 20, 25", False),
    "mm_vol_days": ("M&M Continuous Vol Window (Days)", "10, 15, 20, 22, 30", True),
    "mm_crisis_vol": ("M&M Crisis Cutoff Volatility (%)", "30, 35, 40, 45, 50", False),
    "drift_band_pct": ("Intra-Regime Drift Band (%)", "3, 5, 7.5, 10, 15", False),
    "s4_delay_days": ("Execution Delay Across Signals (Days)", "0, 1, 2", True),
    "sma_slow_days": ("SMA Slow Trend Window (Days)", "120, 150, 175, 200, 225, 250", True),
    "sma_fast_days": ("Dual-SMA Fast Window (Days)", "20, 35, 50, 75, 100", True),
    "sma_tolerance_pct": ("SMA Hysteresis Tolerance (+/- %)", "0.0, 0.5, 1.0, 1.5, 2.0", False),
    "ief_shy_sma_days": ("IEF/SHY Rate Router SMA (Days)", "63, 100, 126, 150, 200", True),
    "hgsa_sleeve2_vol_threshold": ("HGS-A Sleeve 2 (SPY) Vol Threshold (%)", "22, 24, 26, 28, 30", False),
    "hgsa_inv_vol_days": ("HGS-A Equity Inv-Vol Lookback (Days)", "20, 30, 40, 60, 90", True),
    "hgsa_def_valve_sma_days": ("HGS-A IEF/SHY Valve SMA (Days)", "63, 90, 126, 160, 200", True),
    "haa_target_leverage": ("Monthly Rotation Synthetic Leverage (x)", "1.0, 1.25, 1.5, 1.75, 2.0, 2.5", False),
    "haa_top_n": ("Top-N Offensive Slots", "1, 2, 3, 4, 5, 6", True),
    "haa_def_top_n": ("Top-K Defensive Slots (BAA)", "1, 2, 3, 4", True),
    "haa_cov_lookback_days": ("AAA Covariance / Vol Lookback (Days)", "20, 40, 60, 90, 126", True),
    "haa_credit_canary_sma_days": ("HYG/IEF Credit Ratio SMA (Days)", "63, 100, 126, 150, 200", True),
    "haa_ief_shy_sma_days": ("IEF/SHY Defensive Veto SMA (Days)", "63, 100, 126, 150, 200", True),
    "haa_rebalance_delay_days": ("Monthly Rebalance Delay (Days)", "0, 1, 2", True),
    "haa_financing_spread_pct": ("Synthetic Borrowing Spread (%)", "0.0, 0.5, 0.65, 1.0, 1.5", False),
    "haa_swap_er_pct": ("Leveraged Swap ER (%)", "0.0, 0.5, 0.95, 1.25", False),
    "trading_cost_pct": ("Base One-Way Slippage (%)", "0.0, 0.05, 0.10, 0.20", False),
}

HAA_GRID_KEYS = [
    "haa_top_n",
    "haa_target_leverage",
    "haa_def_top_n",
    "haa_cov_lookback_days",
    "haa_credit_canary_sma_days",
    "haa_ief_shy_sma_days",
    "haa_rebalance_delay_days",
    "haa_financing_spread_pct",
    "haa_swap_er_pct",
    "trading_cost_pct",
]

APP_PUBLIC_URL = "https://tactical-portfolio-lab.streamlit.app/"


# =============================================================================
# STATE SYNC & CLICKABLE NAVIGATION CALLBACKS
# =============================================================================
def sync_live_account_state(
    strat_key: str, strat_cfg: Dict
) -> Tuple[str, float, dt.date, float]:
    """Read the currently applied live account state without auto-mutating on unsubmitted edits."""
    live_acct = strat_cfg["live_account"]
    engine_mode = strat_cfg.get("engine_mode", ENGINE_MODES[0])
    active_regs = get_active_regimes(engine_mode)

    held_regime = str(live_acct.get("current_regime", active_regs[0]))
    if held_regime not in active_regs:
        held_regime = active_regs[0]
        live_acct["current_regime"] = held_regime

    held_pct = float(live_acct.get("current_risk_on_pct", 100.0))
    try:
        last_reb_dt = dt.date.fromisoformat(
            str(live_acct.get("last_rebalance_date", dt.date.today().isoformat()))
        )
    except Exception:
        last_reb_dt = dt.date.today()
    acct_val = float(live_acct.get("account_value", 50000.0))

    return held_regime, held_pct, last_reb_dt, acct_val


def _render_floating_apply_submit(label: str = "Apply New Settings") -> bool:
    """Render a form submit button pinned to the top-left of the screen (mirroring Deploy)."""
    st.markdown('<span class="apply-settings-marker"></span>', unsafe_allow_html=True)
    return st.form_submit_button(label, type="primary")


def _cb_mark_trade_executed(
    strat_key: str,
    target_regime: str,
    target_risk_on_pct: float,
    is_continuous: bool,
) -> None:
    live_acct = st.session_state["config"]["strategies"][strat_key]["live_account"]
    today_dt = dt.date.today()
    live_acct["current_regime"] = target_regime
    live_acct["current_risk_on_pct"] = round(float(target_risk_on_pct), 1)
    live_acct["last_rebalance_date"] = today_dt.isoformat()
    st.session_state[f"{strat_key}_held_regime"] = target_regime
    st.session_state[f"{strat_key}_held_risk_on_pct"] = round(float(target_risk_on_pct), 1)
    st.session_state[f"{strat_key}_last_reb_dt"] = today_dt
    ok, msg = save_config(st.session_state["config"])
    label = f"{target_risk_on_pct:.1f}% Risk-On" if is_continuous else target_regime
    if is_cloud_mode():
        st.session_state[f"{strat_key}_exec_feedback"] = (
            "success",
            f"Logged execution to {label} for this session. Use Download My Settings (.json) in the sidebar to keep it locally.",
        )
    else:
        st.session_state[f"{strat_key}_exec_feedback"] = (
            ("success", f"Logged execution to {label} and saved config.")
            if ok
            else ("error", msg)
        )


def _cb_jump_to_allocations(strat_key: str, regime_name: str) -> None:
    st.session_state[f"{strat_key}_active_view"] = VIEW_OPTIONS[1]
    st.session_state[f"{strat_key}_expand_alloc"] = True
    st.session_state[f"{strat_key}_collapse_other_cfg"] = True
    st.session_state[f"{strat_key}_highlight_regime"] = regime_name
    st.session_state[f"{strat_key}_scroll_to_alloc"] = True


def _cb_back_to_live_monitor(strat_key: str) -> None:
    st.session_state[f"{strat_key}_active_view"] = VIEW_OPTIONS[0]
    st.session_state[f"{strat_key}_highlight_regime"] = None


def _cb_open_canadian_tfsa_guide() -> None:
    """Jump directly to the Canadian TFSA Brokerage Guide tab in Expert Mode."""
    if "config" in st.session_state:
        st.session_state["config"]["ui_mode"] = "Expert"
    st.session_state["sidebar_ui_mode_radio"] = "Expert"
    st.session_state["main_active_tab"] = "Canadian TFSA Brokerage Guide"


def _build_shareable_url(
    mode: str,
    strat_key: str,
    acct_val: float,
    whole_shares_only: bool = False,
) -> str:
    """Build a bookmarkable / shareable URL encoding mode, strategy, amount, and whole-share flag."""
    params = {
        "mode": "simple" if mode == "Simplified" else "expert",
        "strategy": str(strat_key),
        "amount": str(int(round(float(acct_val)))),
    }
    if whole_shares_only:
        params["whole"] = "1"
    return f"{APP_PUBLIC_URL}?{urlencode(params)}"


def _sync_browser_query_params(
    mode: str,
    strat_key: str,
    acct_val: float,
    whole_shares_only: bool = False,
) -> None:
    """Write the current setup into Streamlit's live browser URL query parameters."""
    try:
        st.query_params["mode"] = "simple" if mode == "Simplified" else "expert"
        st.query_params["strategy"] = str(strat_key)
        st.query_params["amount"] = str(int(round(float(acct_val))))
        if whole_shares_only:
            st.query_params["whole"] = "1"
        elif "whole" in st.query_params:
            del st.query_params["whole"]
    except Exception:
        pass


def _build_check_reminder_ics(
    strat_name: str,
    strat_key: str,
    is_monthly: bool,
    share_url: str,
) -> bytes:
    """Generate a standards-compliant RFC 5545 .ics calendar reminder for market-close checks."""
    today = dt.date.today()
    if is_monthly:
        # Next business month-end on or after today
        bme = (pd.Timestamp(today) + pd.offsets.BMonthEnd(0)).date()
        if bme < today:
            bme = (pd.Timestamp(today) + pd.offsets.BMonthEnd(1)).date()
        start_d = bme
        rrule = "FREQ=MONTHLY;BYDAY=MO,TU,WE,TH,FR;BYSETPOS=-1"
        summary = f"Tactical Portfolio Lab: Month-End Check ({strat_name})"
        desc = (
            f"Check {strat_name} after the 4:00 PM ET month-end market close. "
            f"If target funds change, place Midpoint Limit Orders on the next trading day between "
            f"10:00 AM and 3:45 PM ET. Open your setup: {share_url}"
        )
    else:
        start_d = today
        while start_d.weekday() >= 5:
            start_d += dt.timedelta(days=1)
        rrule = "FREQ=WEEKLY;BYDAY=MO,TU,WE,TH,FR"
        summary = f"Tactical Portfolio Lab: Market-Close Check ({strat_name})"
        desc = (
            f"Quick 1-minute check on {strat_name} after the 4:00 PM ET close. "
            f"If a switch is pending, place Midpoint Limit Orders next session between "
            f"10:00 AM and 3:45 PM ET. Open your setup: {share_url}"
        )

    dtstamp = dt.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    dtstart = f"{start_d.strftime('%Y%m%d')}T161500"
    dtend = f"{start_d.strftime('%Y%m%d')}T162500"
    uid = f"tpl-{strat_key}-{'monthly' if is_monthly else 'daily'}@tactical-portfolio-lab"

    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        f"PRODID:-//Tactical Portfolio Lab//v{APP_VERSION}//EN",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH",
        "BEGIN:VEVENT",
        f"UID:{uid}",
        f"DTSTAMP:{dtstamp}",
        f"DTSTART;TZID=America/New_York:{dtstart}",
        f"DTEND;TZID=America/New_York:{dtend}",
        f"RRULE:{rrule}",
        f"SUMMARY:{summary}",
        f"DESCRIPTION:{desc}",
        f"URL:{share_url}",
        "BEGIN:VALARM",
        "TRIGGER:-PT0M",
        "ACTION:DISPLAY",
        f"DESCRIPTION:{summary}",
        "END:VALARM",
        "END:VEVENT",
        "END:VCALENDAR",
    ]
    return ("\r\n".join(lines) + "\r\n").encode("utf-8")


def _compute_worst_drop_summary(bt_res: Dict, acct_val: float) -> Optional[Dict]:
    """Compute plain-English historical average yearly growth, worst drop in %, $, and recovery span."""
    if not bt_res or bt_res.get("error"):
        return None
    eq_df = bt_res.get("equity_df")
    stats = bt_res.get("strategy_stats") or {}
    if eq_df is None or eq_df.empty or "Unit NAV" not in eq_df.columns or not stats:
        return None

    nav = eq_df["Unit NAV"].dropna().astype(float)
    if len(nav) < 20:
        return None

    running_max = nav.cummax()
    dd = (nav / running_max) - 1.0
    trough_dt = dd.idxmin()
    max_dd = float(dd.loc[trough_dt])
    pre_slice = nav.loc[:trough_dt]
    peak_dt = pre_slice.idxmax()
    peak_val = float(pre_slice.loc[peak_dt])

    post_slice = nav.loc[trough_dt:]
    rec_mask = post_slice >= peak_val * 0.9999
    if bool(rec_mask.any()):
        rec_dt = post_slice[rec_mask].index[0]
        rec_days = int((rec_dt - peak_dt).days)
        recovered = True
    else:
        rec_dt = nav.index[-1]
        rec_days = int((rec_dt - peak_dt).days)
        recovered = False

    longest_dd_yrs = float(stats.get("longest_dd_years", rec_days / 365.25))
    longest_months = max(1, int(round(longest_dd_yrs * 12.0)))
    if longest_months >= 24:
        wait_str = f"{longest_dd_yrs:.1f} years"
    else:
        wait_str = f"{longest_months} month{'s' if longest_months != 1 else ''}"

    worst_dollars = float(acct_val) * abs(max_dd)
    cagr_pct = float(stats.get("cagr", 0.0)) * 100.0
    return {
        "start_year": int(nav.index[0].year),
        "end_year": int(nav.index[-1].year),
        "cagr_pct": cagr_pct,
        "max_dd_pct": max_dd * 100.0,
        "worst_dollars": worst_dollars,
        "peak_str": peak_dt.strftime("%b %Y"),
        "trough_str": trough_dt.strftime("%b %Y"),
        "wait_str": wait_str,
        "recovered": recovered,
    }


def _render_share_and_calendar_bar(
    mode: str,
    strat_key: str,
    strat_name: str,
    acct_val: float,
    whole_shares_only: bool,
    is_monthly: bool,
    key_prefix: str,
) -> None:
    """Render 1-Click Shareable Bookmark Link + Check-on-Market-Close (.ics) Reminder buttons."""
    share_url = _build_shareable_url(mode, strat_key, acct_val, whole_shares_only)
    ics_bytes = _build_check_reminder_ics(strat_name, strat_key, is_monthly, share_url)
    sched_lbl = "Monthly Check-In (.ics)" if is_monthly else "Daily Close Check-In (.ics)"

    b_c1, b_c2 = st.columns(2)
    with b_c1:
        if st.button(
            "1-Click Shareable / Bookmark Link",
            key=f"{key_prefix}_share_btn",
            width="stretch",
            help="Updates your browser address bar and shows a copyable link with your current strategy, amount, and whole-share setting.",
        ):
            _sync_browser_query_params(mode, strat_key, acct_val, whole_shares_only)
            st.session_state[f"{key_prefix}_show_share_url"] = share_url
    with b_c2:
        st.download_button(
            label=f"Download {sched_lbl}",
            data=ics_bytes,
            file_name=f"tpl_{strat_key}_{'monthly' if is_monthly else 'daily'}_reminder.ics",
            mime="text/calendar",
            key=f"{key_prefix}_ics_dl",
            width="stretch",
            help="Imports a recurring 4:15 PM ET market-close check reminder into Google Calendar, Apple Calendar, or Outlook.",
        )

    shown_url = st.session_state.get(f"{key_prefix}_show_share_url")
    if shown_url:
        st.caption("Your browser URL is updated. Copy or bookmark this private link (no data is stored on the server):")
        st.code(share_url, language=None)


# =============================================================================
# PLOTLY CHARTS
# =============================================================================
def _extract_regime_spans(
    regime_series: pd.Series,
) -> List[Tuple[pd.Timestamp, pd.Timestamp, str]]:
    spans: List[Tuple[pd.Timestamp, pd.Timestamp, str]] = []
    clean = regime_series.dropna()
    if clean.empty:
        return spans

    start_ts = clean.index[0]
    curr_reg = str(clean.iloc[0])
    prev_ts = start_ts

    for ts, reg in clean.iloc[1:].items():
        reg_str = str(reg)
        if reg_str != curr_reg:
            spans.append((start_ts, prev_ts, curr_reg))
            start_ts = ts
            curr_reg = reg_str
        prev_ts = ts

    spans.append((start_ts, prev_ts, curr_reg))
    return spans


def _decimate_xy_minmax(
    index: pd.Index,
    values: pd.Series,
    max_points: int = 1200,
) -> Tuple[List, List[float]]:
    """
    Min-max envelope decimation for multi-decade daily Plotly traces.
    Keeps 100% of local peaks, troughs, and max drawdown spikes in exact chronological
    order while cutting serialized Plotly JSON and server RAM by ~6-8x.
    """
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n <= max_points or max_points < 8:
        return index.tolist(), arr.tolist()

    n_buckets = max(2, (max_points - 2) // 2)
    edges = np.linspace(1, n - 1, n_buckets + 1, dtype=np.int64)
    keep_idx: List[int] = [0]
    for b in range(n_buckets):
        lo = int(edges[b])
        hi = int(edges[b + 1])
        if hi <= lo:
            continue
        seg = arr[lo:hi]
        finite_mask = np.isfinite(seg)
        if not np.any(finite_mask):
            continue
        # Find local min & max ignoring NaNs
        seg_clean_min = np.where(finite_mask, seg, np.inf)
        seg_clean_max = np.where(finite_mask, seg, -np.inf)
        i_min = lo + int(np.argmin(seg_clean_min))
        i_max = lo + int(np.argmax(seg_clean_max))
        if i_min == i_max:
            keep_idx.append(i_min)
        elif i_min < i_max:
            keep_idx.extend([i_min, i_max])
        else:
            keep_idx.extend([i_max, i_min])
    if keep_idx[-1] != n - 1:
        keep_idx.append(n - 1)

    sel = np.asarray(keep_idx, dtype=np.int64)
    return index[sel].tolist(), arr[sel].tolist()


def build_equity_and_drawdown_chart(
    bt_res: Dict,
    engine_mode: str,
    log_scale: bool = True,
    show_sleeves: bool = True,
    show_contributed: bool = False,
) -> go.Figure:
    eq_df = bt_res["equity_df"]
    bench_ticker = bt_res.get("benchmark_ticker", "SPY")
    bench_col = f"Benchmark ({bench_ticker})"
    is_continuous = engine_mode == "Continuous Inverse-Vol (Moreira & Muir)"
    is_haa = is_haa_mode(engine_mode)
    show_risk_on_panel = is_continuous or is_haa
    eq_idx = eq_df.index

    if show_risk_on_panel:
        panel_title = (
            "Active HAA Offensive Allocation (% Risk-On vs. Defensive Fallback)"
            if is_haa
            else "Active Risk-On Weight (% Allocated to Calm Bull vs. Safe Assets)"
        )
        top_title = (
            "HAA Portfolio Growth (Daily Closes, Regime Shaded)"
            if is_haa
            else "Portfolio Growth (Continuous Vol-Managed)"
        )
        fig = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.055,
            row_heights=[0.56, 0.24, 0.20],
            subplot_titles=(top_title, "Strategy Drawdown (%)", panel_title),
        )
    else:
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.06,
            row_heights=[0.68, 0.32],
            subplot_titles=("Portfolio Growth (Regime Shaded)", "Strategy Drawdown (%)"),
        )

    for x0, x1, reg in _extract_regime_spans(eq_df["Regime"]):
        fill = REGIME_SHADE_COLORS.get(reg, "rgba(156, 163, 175, 0.12)")
        fig.add_vrect(
            x0=x0, x1=x1, fillcolor=fill, layer="below", line_width=0, row=1, col=1
        )

    px_x, px_y = _decimate_xy_minmax(eq_idx, eq_df["Portfolio Value"])
    fig.add_trace(
        go.Scatter(
            x=px_x,
            y=px_y,
            name="Strategy Portfolio",
            line=dict(color="#38bdf8", width=2.6),
            hovertemplate="%{x|%Y-%m-%d}<br>Strategy: $%{y:,.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    if show_contributed:
        cx, cy = _decimate_xy_minmax(eq_idx, eq_df["Total Contributed"])
        fig.add_trace(
            go.Scatter(
                x=cx,
                y=cy,
                name="Total Contributed",
                line=dict(color="#cbd5e1", width=1.6, dash="dot"),
                hovertemplate="%{x|%Y-%m-%d}<br>Contributed: $%{y:,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    if bench_col in eq_df.columns:
        bx, by = _decimate_xy_minmax(eq_idx, eq_df[bench_col])
        fig.add_trace(
            go.Scatter(
                x=bx,
                y=by,
                name=bench_col,
                line=dict(color="#f59e0b", width=1.9, dash="dash"),
                hovertemplate=f"%{{x|%Y-%m-%d}}<br>{bench_col}: $%{{y:,.2f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    if show_sleeves:
        sleeve_styles = {
            "Ultra-Calm": ("#34d399", 1.4),
            "Calm Bull": ("#60a5fa", 1.4),
            "Volatile Bull": ("#fbbf24", 1.4),
            "Safe Assets": ("#cbd5e1", 1.4),
        }
        for s_name, (s_color, s_width) in sleeve_styles.items():
            if s_name in eq_df.columns:
                disp = (
                    "Equal-Weight Offensive Universe"
                    if (is_haa and s_name == "Calm Bull")
                    else ("Equal-Weight Defensive Universe" if (is_haa and s_name == "Safe Assets") else f"Static {get_regime_display_label(s_name, engine_mode)}")
                )
                sx, sy = _decimate_xy_minmax(eq_idx, eq_df[s_name])
                fig.add_trace(
                    go.Scatter(
                        x=sx,
                        y=sy,
                        name=disp,
                        line=dict(color=s_color, width=s_width),
                        opacity=0.68,
                        hovertemplate=f"%{{x|%Y-%m-%d}}<br>{disp}: $%{{y:,.2f}}<extra></extra>",
                    ),
                    row=1,
                    col=1,
                )

    dx, dy = _decimate_xy_minmax(eq_idx, eq_df["Drawdown (%)"])
    fig.add_trace(
        go.Scatter(
            x=dx,
            y=dy,
            name="Drawdown (%)",
            fill="tozeroy",
            fillcolor="rgba(248, 113, 113, 0.24)",
            line=dict(color="#f87171", width=1.6),
            hovertemplate="%{x|%Y-%m-%d}<br>Drawdown: %{y:.2f}%<extra></extra>",
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    if show_risk_on_panel:
        rx, ry = _decimate_xy_minmax(eq_idx, eq_df["Risk-On Weight (%)"])
        fig.add_trace(
            go.Scatter(
                x=rx,
                y=ry,
                name="Risk-On Weight (%)",
                fill="tozeroy",
                fillcolor="rgba(56, 189, 248, 0.22)",
                line=dict(color="#38bdf8", width=1.8),
                hovertemplate="%{x|%Y-%m-%d}<br>Risk-On Weight: %{y:.1f}%<extra></extra>",
                showlegend=False,
            ),
            row=3,
            col=1,
        )
        fig.update_yaxes(title_text="Risk-On (%)", ticksuffix="%", range=[0, 105], row=3, col=1)

    fig.update_yaxes(
        title_text="Value ($)",
        type="log" if log_scale else "linear",
        tickprefix="$",
        row=1,
        col=1,
    )
    fig.update_yaxes(title_text="Drawdown (%)", ticksuffix="%", row=2, col=1)
    fig.update_layout(
        height=720 if show_risk_on_panel else 620,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=20, r=20, t=55, b=20),
        template="plotly_white",
    )
    return fig


def build_haa_signal_chart(
    sig_df: pd.DataFrame,
    canary_ticker: str,
    lookback_days: int = 504,
) -> go.Figure:
    recent = sig_df.dropna(subset=["canary_score"]).tail(lookback_days)
    x_dates = recent.index.tolist()
    show_cc = "credit_ratio" in recent.columns and recent["credit_ratio"].dropna().shape[0] > 5
    show_dur = "ief_shy_ratio" in recent.columns and recent["ief_shy_ratio"].dropna().shape[0] > 5
    extra_rows = (1 if show_cc else 0) + (1 if show_dur else 0)
    n_rows = 3 + extra_rows
    if extra_rows == 0:
        row_h = [0.36, 0.36, 0.28]
    elif extra_rows == 1:
        row_h = [0.27, 0.27, 0.22, 0.24]
    else:
        row_h = [0.22, 0.22, 0.18, 0.19, 0.19]

    titles = [
        f"Primary Canary / Leader Price ({canary_ticker}, Total Return)",
        f"{canary_ticker} Momentum Score (% > 0 = Risk-On)",
        "Active Offensive Risk-On Allocation (%)",
    ]
    if show_cc:
        titles.append("HYG / IEF Credit Spread Ratio vs. SMA (Credit Canary)")
    if show_dur:
        titles.append("IEF / SHY Duration Ratio vs. SMA (Rate Trend Veto)")

    fig = make_subplots(
        rows=n_rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=row_h,
        subplot_titles=tuple(titles),
    )
    fig.add_trace(
        go.Scatter(
            x=x_dates,
            y=recent["price"].astype(float).tolist(),
            name=canary_ticker,
            line=dict(color="#38bdf8", width=2.3),
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x_dates,
            y=recent["canary_score"].astype(float).tolist(),
            name="13612U Score (%)",
            line=dict(color="#2563eb", width=2.0),
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.14)",
        ),
        row=2, col=1,
    )
    fig.add_hline(y=0.0, line_dash="dash", line_color="#dc2626", annotation_text="0% Canary Line", row=2, col=1)

    fig.add_trace(
        go.Scatter(
            x=x_dates,
            y=recent["risk_on_pct"].ffill().fillna(0.0).astype(float).tolist(),
            name="Offensive Allocation (%)",
            line=dict(color="#059669", width=1.8),
            fill="tozeroy",
            fillcolor="rgba(5, 150, 105, 0.16)",
        ),
        row=3, col=1,
    )
    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Score (%)", ticksuffix="%", row=2, col=1)
    fig.update_yaxes(title_text="Risk-On (%)", ticksuffix="%", range=[0, 105], row=3, col=1)
    cur_r = 4
    if show_cc:
        fig.add_trace(go.Scatter(x=x_dates, y=recent["credit_ratio"].astype(float).tolist(), name="HYG / IEF Ratio", line=dict(color="#7c3aed", width=1.9)), row=cur_r, col=1)
        if "credit_sma" in recent.columns and recent["credit_sma"].dropna().shape[0] > 2:
            fig.add_trace(go.Scatter(x=x_dates, y=recent["credit_sma"].astype(float).tolist(), name="HYG/IEF SMA", line=dict(color="#d97706", width=1.4, dash="dash")), row=cur_r, col=1)
        fig.update_yaxes(title_text="HYG/IEF", row=cur_r, col=1)
        cur_r += 1
    if show_dur:
        fig.add_trace(go.Scatter(x=x_dates, y=recent["ief_shy_ratio"].astype(float).tolist(), name="IEF / SHY Ratio", line=dict(color="#0891b2", width=1.9)), row=cur_r, col=1)
        if "ief_shy_sma" in recent.columns and recent["ief_shy_sma"].dropna().shape[0] > 2:
            fig.add_trace(go.Scatter(x=x_dates, y=recent["ief_shy_sma"].astype(float).tolist(), name="IEF/SHY SMA", line=dict(color="#dc2626", width=1.4, dash="dash")), row=cur_r, col=1)
        fig.update_yaxes(title_text="IEF/SHY", row=cur_r, col=1)
    fig.update_layout(
        height=610 + 165 * extra_rows,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=20, r=20, t=55, b=20),
        template="plotly_white",
    )
    return fig


def build_signal_history_chart(
    sig_df: pd.DataFrame,
    strat_cfg: Dict,
    basis_label: str,
    lookback_days: int = 252,
) -> go.Figure:
    sig_cfg = strat_cfg["signals"]
    engine_mode = strat_cfg.get("engine_mode", ENGINE_MODES[0])
    vol_est = strat_cfg.get("vol_estimator", VOL_ESTIMATOR_OPTIONS[0])
    is_continuous = engine_mode == "Continuous Inverse-Vol (Moreira & Muir)"
    is_classic = engine_mode == "Classic 3-Regime Ladder (EMA + Vol)"
    is_sma = engine_mode == "Trend-Only SMA / Dual-SMA Switch"
    is_hgsa = is_hgsa_mode(engine_mode)
    hgsa_cfg = deep_merge_defaults(_base_hgsa_defaults(), strat_cfg.get("hgsa", {}) or {}) if is_hgsa else {}
    show_vix = bool(sig_cfg.get("use_vix_overlay", False)) and (
        "vix_ratio" in sig_df.columns and sig_df["vix_ratio"].dropna().shape[0] > 5
    )
    show_dur = (
        bool(sig_cfg.get("use_ief_shy_router", False))
        or (is_hgsa and str(hgsa_cfg.get("def_valve_mode", "Off")) == "IEF / SHY > SMA (Daily)")
    ) and (
        "ief_shy_ratio" in sig_df.columns and sig_df["ief_shy_ratio"].dropna().shape[0] > 5
    )

    req_col = "sma_slow" if is_sma else ("vol_mm" if is_continuous else ("ema" if is_classic else "vol_s4"))
    recent = sig_df.dropna(subset=[req_col]).tail(lookback_days)
    x_dates = recent.index.tolist()

    extra_rows = (1 if show_vix else 0) + (1 if show_dur else 0)
    n_rows = 2 + extra_rows
    if extra_rows == 0:
        row_h = [0.52, 0.48]
    elif extra_rows == 1:
        row_h = [0.38, 0.34, 0.28]
    else:
        row_h = [0.30, 0.26, 0.22, 0.22]

    if is_continuous:
        titles = [
            f"{basis_label}: {vol_est} vs. Target Vol",
            f"Moreira & Muir Risk-On Weight (%) ({sig_cfg['mm_scaling_formula']}, Deadband {sig_cfg['mm_deadband_pct']:.0f}%)",
        ]
        if show_vix:
            titles.append("^VIX / ^VIX3M Term Structure Ratio (> 1.0 = Inversion, < 0.95 = Contango)")
        if show_dur:
            titles.append(f"IEF / SHY Rate Router Ratio vs. {int(sig_cfg.get('ief_shy_sma_days', 126))}d SMA")
        fig = make_subplots(
            rows=n_rows, cols=1, shared_xaxes=True, vertical_spacing=0.075,
            row_heights=row_h, subplot_titles=tuple(titles),
        )
        fig.add_trace(
            go.Scatter(x=x_dates, y=recent["vol_mm"].astype(float).tolist(), name=vol_est, line=dict(color="#d97706", width=2.0)),
            row=1, col=1,
        )
        fig.add_hline(y=float(sig_cfg["mm_target_vol"]), line_dash="dash", line_color="#2563eb", annotation_text=f"Target Vol ({sig_cfg['mm_target_vol']:.0f}%)", row=1, col=1)
        if sig_cfg.get("mm_use_crisis_cutoff", False):
            fig.add_hline(y=float(sig_cfg["mm_crisis_vol"]), line_dash="dash", line_color="#dc2626", annotation_text=f"Crisis Cutoff ({sig_cfg['mm_crisis_vol']:.0f}%)", row=1, col=1)
        fig.add_trace(
            go.Scatter(x=x_dates, y=(recent["mm_unfiltered_w"] * 100.0).astype(float).tolist(), name="Raw Formula Weight (%)", line=dict(color="#9ca3af", width=1.2, dash="dot")),
            row=2, col=1,
        )
        fig.add_trace(
            go.Scatter(x=x_dates, y=(recent["mm_raw_w"] * 100.0).astype(float).tolist(), name="Deadband-Filtered Weight (%)", line=dict(color="#1d4ed8", width=2.2)),
            row=2, col=1,
        )
        fig.update_yaxes(title_text="Vol (%)", ticksuffix="%", row=1, col=1)
        fig.update_yaxes(title_text="Risk-On (%)", ticksuffix="%", range=[0, 105], row=2, col=1)
    elif is_sma:
        sma_mode = str(sig_cfg.get("sma_mode", SMA_MODE_OPTIONS[0]))
        slow_d = int(sig_cfg.get("sma_slow_days", 200))
        fast_d = int(sig_cfg.get("sma_fast_days", 50))
        tol_p = float(sig_cfg.get("sma_tolerance_pct", 1.0))
        top_title = (
            f"{basis_label}: {fast_d}d SMA vs. {slow_d}d SMA (+/-{tol_p:.1f}% Band)"
            if sma_mode.startswith("Dual SMA")
            else f"{basis_label} Price vs. {slow_d}-Day SMA (+/-{tol_p:.1f}% Band)"
        )
        titles = [top_title, f"Trend Spread vs. {slow_d}d SMA (%)"]
        if show_vix:
            titles.append("^VIX / ^VIX3M Term Structure Ratio")
        if show_dur:
            titles.append(f"IEF / SHY Rate Router Ratio vs. {int(sig_cfg.get('ief_shy_sma_days', 126))}d SMA")
        fig = make_subplots(
            rows=n_rows, cols=1, shared_xaxes=True, vertical_spacing=0.07,
            row_heights=row_h, subplot_titles=tuple(titles),
        )
        tol = tol_p / 100.0
        fig.add_trace(go.Scatter(x=x_dates, y=(recent["sma_slow"] * (1.0 + tol)).astype(float).tolist(), line=dict(width=0), showlegend=False, hoverinfo="skip"), row=1, col=1)
        fig.add_trace(go.Scatter(x=x_dates, y=(recent["sma_slow"] * (1.0 - tol)).astype(float).tolist(), fill="tonexty", fillcolor="rgba(59, 130, 246, 0.14)", line=dict(width=0), name="SMA Hysteresis Band", hoverinfo="skip"), row=1, col=1)
        fig.add_trace(go.Scatter(x=x_dates, y=recent["sma_slow"].astype(float).tolist(), name=f"{slow_d}d SMA", line=dict(color="#2563eb", width=1.8, dash="dash")), row=1, col=1)
        if sma_mode.startswith("Dual SMA"):
            fig.add_trace(go.Scatter(x=x_dates, y=recent["sma_fast"].astype(float).tolist(), name=f"{fast_d}d Fast SMA", line=dict(color="#059669", width=1.8)), row=1, col=1)
        fig.add_trace(go.Scatter(x=x_dates, y=recent["price"].astype(float).tolist(), name=basis_label, line=dict(color="#38bdf8", width=2.3)), row=1, col=1)

        lhs_s = recent["sma_fast"] if sma_mode.startswith("Dual SMA") else recent["price"]
        spread_pct = ((lhs_s / recent["sma_slow"].replace(0.0, np.nan)) - 1.0) * 100.0
        fig.add_trace(go.Scatter(x=x_dates, y=spread_pct.astype(float).tolist(), name="Trend Spread (%)", line=dict(color="#059669", width=1.9), fill="tozeroy", fillcolor="rgba(5, 150, 105, 0.14)"), row=2, col=1)
        fig.add_hline(y=0.0, line_dash="dash", line_color="#dc2626", annotation_text="0% Crossover", row=2, col=1)
        fig.update_yaxes(title_text="Price ($)", row=1, col=1)
        fig.update_yaxes(title_text="Spread (%)", ticksuffix="%", row=2, col=1)
    else:
        top_title = (
            f"{basis_label} Price vs. {int(sig_cfg['s1_ema_days'])}-Day EMA (+/-{sig_cfg['s1_tolerance_pct']:.1f}% Band)"
            if is_classic
            else f"{basis_label} Price Index (Total Return)"
        )
        titles = [top_title, f"{vol_est} (%) vs. Active Gates"]
        if show_vix:
            titles.append("^VIX / ^VIX3M Term Structure Ratio")
        if show_dur:
            titles.append(f"IEF / SHY Rate Router Ratio vs. {int(sig_cfg.get('ief_shy_sma_days', 126))}d SMA")
        fig = make_subplots(
            rows=n_rows, cols=1, shared_xaxes=True, vertical_spacing=0.075,
            row_heights=row_h, subplot_titles=tuple(titles),
        )
        if is_classic:
            tol = float(sig_cfg["s1_tolerance_pct"]) / 100.0
            fig.add_trace(go.Scatter(x=x_dates, y=(recent["ema"] * (1.0 + tol)).astype(float).tolist(), line=dict(width=0), showlegend=False, hoverinfo="skip"), row=1, col=1)
            fig.add_trace(go.Scatter(x=x_dates, y=(recent["ema"] * (1.0 - tol)).astype(float).tolist(), fill="tonexty", fillcolor="rgba(59, 130, 246, 0.14)", line=dict(width=0), name="EMA Hysteresis Band", hoverinfo="skip"), row=1, col=1)
            fig.add_trace(go.Scatter(x=x_dates, y=recent["ema"].astype(float).tolist(), name=f"{int(sig_cfg['s1_ema_days'])}d EMA", line=dict(color="#2563eb", width=1.6, dash="dash")), row=1, col=1)

        fig.add_trace(go.Scatter(x=x_dates, y=recent["price"].astype(float).tolist(), name=basis_label, line=dict(color="#38bdf8", width=2.3)), row=1, col=1)
        if is_hgsa:
            s1_lbl = hgsa_cfg.get("sleeve1_signal_ticker", "QQQ")
            s2_lbl = hgsa_cfg.get("sleeve2_signal_ticker", "SPY")
            fig.add_trace(go.Scatter(x=x_dates, y=recent["vol_s4"].astype(float).tolist(), name=f"{s1_lbl} {vol_est}", line=dict(color="#d97706", width=2.0)), row=2, col=1)
            fig.add_hline(y=float(sig_cfg["s4_vol_threshold"]), line_dash="dash", line_color="#dc2626", annotation_text=f"{s1_lbl} Gate ({sig_cfg['s4_vol_threshold']:.0f}%)", row=2, col=1)
            if bool(hgsa_cfg.get("use_dual_sleeve_gate", True)) and "vol_s2" in recent.columns:
                fig.add_trace(go.Scatter(x=x_dates, y=recent["vol_s2"].astype(float).tolist(), name=f"{s2_lbl} {vol_est}", line=dict(color="#2563eb", width=1.8)), row=2, col=1)
                fig.add_hline(y=float(hgsa_cfg.get("sleeve2_vol_threshold", 26.0)), line_dash="dash", line_color="#2563eb", annotation_text=f"{s2_lbl} Gate ({float(hgsa_cfg.get('sleeve2_vol_threshold', 26.0)):.0f}%)", row=2, col=1)
        else:
            fig.add_trace(go.Scatter(x=x_dates, y=recent["vol_s4"].astype(float).tolist(), name=vol_est, line=dict(color="#d97706", width=2.0)), row=2, col=1)
            if engine_mode == "4-Tier Unified Volatility (M&M Quintiles)":
                fig.add_hline(y=float(sig_cfg["s0_vol_threshold"]), line_dash="dash", line_color="#059669", annotation_text=f"S0 ({sig_cfg['s0_vol_threshold']:.0f}%)", row=2, col=1)
            if engine_mode != "Binary S4 (Single Vol Gate)":
                fig.add_hline(y=float(sig_cfg["s2_vol_threshold"]), line_dash="dash", line_color="#2563eb", annotation_text=f"S2 ({sig_cfg['s2_vol_threshold']:.0f}%)", row=2, col=1)
            fig.add_hline(y=float(sig_cfg["s4_vol_threshold"]), line_dash="dash", line_color="#dc2626", annotation_text=f"S4 ({sig_cfg['s4_vol_threshold']:.0f}%)", row=2, col=1)

        if is_classic and sig_cfg.get("use_s5", False) and "vol_s5" in recent.columns:
            fig.add_trace(go.Scatter(x=x_dates, y=recent["vol_s5"].astype(float).tolist(), name=f"{int(sig_cfg['s5_vol_days'])}d Shock Vol (S5)", line=dict(color="#9333ea", width=1.4, dash="dot")), row=2, col=1)
            fig.add_hline(y=float(sig_cfg["s5_vol_threshold"]), line_dash="dot", line_color="#9333ea", annotation_text=f"S5 ({sig_cfg['s5_vol_threshold']:.0f}%)", row=2, col=1)

        fig.update_yaxes(title_text="Price / Index", row=1, col=1)
        fig.update_yaxes(title_text="Vol (%)", ticksuffix="%", row=2, col=1)

    extra_row_i = 3
    if show_vix:
        fig.add_trace(go.Scatter(x=x_dates, y=recent["vix_ratio"].astype(float).tolist(), name="^VIX / ^VIX3M", line=dict(color="#7c3aed", width=1.9)), row=extra_row_i, col=1)
        fig.add_hline(y=float(sig_cfg.get("vix_inversion_exit", 1.00)), line_dash="dash", line_color="#dc2626", annotation_text=f"Inversion ({sig_cfg.get('vix_inversion_exit', 1.00):.2f})", row=extra_row_i, col=1)
        if sig_cfg.get("vix_enable_fast_reentry", True):
            fig.add_hline(y=float(sig_cfg.get("vix_contango_reentry", 0.95)), line_dash="dot", line_color="#059669", annotation_text=f"Contango ({sig_cfg.get('vix_contango_reentry', 0.95):.2f})", row=extra_row_i, col=1)
        fig.update_yaxes(title_text="VIX/VIX3M", row=extra_row_i, col=1)
        extra_row_i += 1

    if show_dur:
        fig.add_trace(go.Scatter(x=x_dates, y=recent["ief_shy_ratio"].astype(float).tolist(), name="IEF / SHY Ratio", line=dict(color="#0891b2", width=1.9)), row=extra_row_i, col=1)
        dur_sma_lbl = int(hgsa_cfg.get("def_valve_sma_days", 126)) if is_hgsa else int(sig_cfg.get("ief_shy_sma_days", 126))
        fig.add_trace(go.Scatter(x=x_dates, y=recent["ief_shy_sma"].astype(float).tolist(), name=f"IEF/SHY {dur_sma_lbl}d SMA", line=dict(color="#dc2626", width=1.4, dash="dash")), row=extra_row_i, col=1)
        fig.update_yaxes(title_text="IEF/SHY", row=extra_row_i, col=1)

    fig.update_layout(
        height=510 + 150 * extra_rows,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=20, r=20, t=55, b=20),
        template="plotly_white",
    )
    return fig


def build_grid_heatmap(
    grid_df: pd.DataFrame,
    title: str,
    x_label: str,
    y_label: str,
    colorscale: str = "RdYlGn",
    suffix: str = "",
) -> go.Figure:
    z_vals = grid_df.values.astype(float).tolist()
    x_labels = [str(c) for c in grid_df.columns]
    y_labels = [str(r) for r in grid_df.index]
    text_matrix = [
        [f"{v:.2f}{suffix}" if not np.isnan(v) else "-" for v in row] for row in z_vals
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=x_labels,
            y=y_labels,
            text=text_matrix,
            texttemplate="%{text}",
            textfont={"size": 12},
            colorscale=colorscale,
            hovertemplate=f"{x_label}: %{{x}}<br>{y_label}: %{{y}}<br>{title}: %{{text}}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title=x_label,
        yaxis_title=y_label,
        height=390,
        margin=dict(l=20, r=20, t=45, b=20),
        template="plotly_white",
    )
    return fig


# =============================================================================
# INSTRUCTIONS TAB (FIRST TAB)
# =============================================================================
def render_instructions_tab(cfg: Dict, perm_db: Dict) -> None:
    st.markdown("### Welcome to Tactical Portfolio Lab")
    st.write(
        "Tactical Portfolio Lab monitors live volatility-gated and Hybrid Asset Allocation (HAA) strategies, "
        "runs multi-decade daily-close backtests with custom single or multi-ticker benchmarks, and generates "
        "ready-to-execute brokerage order tickets."
    )

    has_key = bool(cfg.get("finnhub_api_key", "").strip())
    db_count = len(perm_db) if perm_db else 0
    s1, s2, s3 = st.columns(3)
    s1.metric("Finnhub Live Quotes", "Configured" if has_key else "Not Set (Optional)")
    s2.metric("Permanent Local DB Tickers", f"{db_count} Loaded")
    s3.metric("Display Mode", cfg.get("ui_mode", "Simplified"))

    st.divider()
    st.markdown("### 1. How to Register for a Free Finnhub API Key and Enter It")
    st.markdown(
        """
Finnhub provides free real-time US stock and ETF quotes (up to 60 API calls per minute on the free tier).
You do not need a Finnhub key to run historical backtests (which use your local database and Yahoo Finance),
but adding a free key powers live intraday quote previews and live order-ticket share pricing.

1. Open [https://finnhub.io/register](https://finnhub.io/register) in your browser and create a free account using your email address and a password.
2. Check your email inbox for the confirmation message from Finnhub and click the verification link.
3. Sign in and open your Finnhub **Dashboard** at [https://finnhub.io/dashboard](https://finnhub.io/dashboard).
4. Locate your personal **API Key** shown near the top of the dashboard and copy it to your clipboard.
5. In **Tactical Portfolio Lab**, open the **Control Panel** sidebar on the left side of the screen (click the `>` icon at the top-left if the sidebar is collapsed).
6. Paste your key into the **Finnhub API Key** box.
7. Optional: check **Include Live Intraday Quote in Signal** if you want today's live intraday price appended as a provisional bar when evaluating signals during market hours.
8. Click **Apply Control Panel Settings** inside the sidebar to activate the key immediately.
9. **Save Your Settings:** If running **locally on your computer**, click **Save All** in the sidebar to write `ladder_config.json`. If using the **hosted Streamlit web app**, click **Download My Settings (.json)** to save your settings and API key privately on your own computer, then upload that `.json` file under **Load Settings (.json)** next time you visit.

*Note: Index symbols starting with `^` (such as `^VIX` and `^VIX3M`) automatically use Yahoo Finance because Finnhub's free `/quote` endpoint covers stocks and ETFs.*
        """
    )

    st.divider()
    st.markdown("### 2. Editing Settings Without Auto-Refresh (Apply New Settings Button)")
    st.markdown(
        """
To stop the screen from refreshing while you are still typing numbers, editing allocation tables, or changing multiple parameters:

* **Strategy & Comparison Settings:** All configuration controls inside **Backtest & Configuration**, **Live Signal Monitor** (account value, held regime, and current share counts), and **Compare All Strategies** are buffered until you submit them. Edit as many fields and table cells as you want without interruption.
* **Top-Left Floating Button:** Click the pinned **Apply New Settings** button at the top-left of the screen (or the matching apply button at the bottom of the form) whenever you are ready to commit your edits and recalculate charts, stats, and order tickets in a single clean refresh.
* **Sidebar Controls:** Switching **Display Mode** (`Simplified` / `Expert`) updates immediately on click. Changes to Finnhub API Key, Intraday Preview, and Database Merge Mode apply when you click **Apply Control Panel Settings**.
* **Saving Permanently:** **Apply New Settings** updates your current session right away. Locally, click **Save Settings** or **Save All** to write `ladder_config.json`. On the hosted web app, each visitor's session is completely private and nothing is saved on the server; click **Download My Settings (.json)** to save a backup file locally and **Load Settings (.json)** to restore it later.
* **Simplified vs. Expert Mode:** Use the **Display Mode** toggle in the left sidebar. **Simplified** shows a single bare-minimum screen with your live regime, plain-English reason, and exact ETF weights. **Expert** unlocks all backtesting, configuration, 2D Grid Search, and Optimizer tools.
        """
    )

    st.divider()
    st.markdown("### 3. Using Multi-Ticker Custom Benchmarks")
    st.markdown(
        """
In **Backtest & Configuration -> Section 3 (Backtest Window, Benchmark, Slippage, Rebalancing & Cash Flows)**,
the **Benchmark Ticker(s)** box accepts either a single ticker or a weighted multi-ticker blend (quarterly rebalanced with zero extra drag):

* **Single ticker:** `SPY`, `QQQ`, `VT`, `VWELX`, `^GSPC`
* **Weighted multi-ticker blend:** `57% QQQ, 43% S&P 500` or `57% QQQ, 43% SPY`
* **Global taxable blend:** `63% ITOT, 37% VXUS` or `60% VTI, 40% VXUS`
* **Three-asset custom benchmark:** `50% QQQ, 30% S&P 500, 20% Gold`
* **Equal-weight shorthand:** `QQQ, SPY` (automatically splits `50% QQQ / 50% SPY`)

Common aliases are resolved automatically so you can type natural names: `S&P 500` / `SP500` -> `SPY` (total return), `NASDAQ 100` / `NDX` -> `QQQ`, `Gold` -> `GLDM`, `Cash` / `T-Bill` -> `BIL`, `Total US` -> `VTI`, and `Total World` -> `VT`. Weights are automatically normalized to 100%.
        """
    )

    st.divider()
    st.markdown("### 4. Program Layout & Strategy Tabs")
    tabs_guide = pd.DataFrame(
        [
            {"Tab": "1. Instructions", "Purpose": "Setup guide, Finnhub API key registration steps, benchmark syntax, and workflow tips."},
            {"Tab": "2. Strategy Lab", "Purpose": "Unified workspace housing all strategies via a grouped selector: Neutrino Quant v1.0.6 (Tiers 0 through 4), Volatility Switches (High Growth, High Growth Switch Adaptive HGS-A, Balanced Growth & Safety, Aggressive Tech), Monthly Rotations (HAA, Light Monthly Rotation, FactorReal9, BAA-G12, VAA-G4, GEM/ADM), Trend & Risk-Parity (200-Day SMA Trend Switch, Adaptive Asset Allocation, CIV-RBE), and Disc #172 Challengers."},
            {"Tab": "3. Meta-Portfolio Blender", "Purpose": "Combine custom weights across any strategies and static ETF sleeves (with realistic Quarterly/Monthly/Drift rebalancing), inspect All-Days vs. Stress-Days correlation matrices, and generate a single netted brokerage order ticket."},
            {"Tab": "4. Compare All Strategies", "Purpose": "Normalized $10,000 side-by-side comparison on the exact overlapping daily window (defaults to the 5 core strategies with optional opt-in for experimentation models and extra HAA overlays)."},
            {"Tab": "5. Methodology & Audit", "Purpose": "Open documentation of all proxy backfills, signal formulas, cited academic papers, and a live underlying data audit viewer with CSV exports."},
            {"Tab": "6. Canadian TFSA Brokerage Guide", "Purpose": "Fee comparison (Questrade vs. IBKR Canada vs. Wealthsimple), USD currency conversion warnings, and TSX ETF pitfalls for Canadian investors."},
        ]
    )
    st.dataframe(tabs_guide, width="stretch", hide_index=True)

    st.markdown(
        """
Inside each strategy tab, switch between four workspace views:
1. **Live Signal Monitor & Trade Alerts:** Shows today's HOLD / PENDING / TRADE alert banner, a Next-Day Trigger & Roll-Off Calculator (plus custom X-day downside semivariance heat check), an in-memory brokerage positions CSV importer (Fidelity, Vanguard, Questrade, IBKR), and a brokerage share-delta order calculator with an optional Minimum-Trade Filter. Click **Mark Trade Executed Today** after placing fills to reset the rebalance clock.
2. **Backtest & Configuration:** Edit regime allocations, engine mode, volatility estimator, thresholds, multi-ticker benchmark, slippage, and cash flows, then click **Apply New Settings**. Inspect full statistics, Calendar-Year Returns, and customizable **Rolling X-Year Returns** (default 5 years).
3. **2D Grid Search (Free Local):** Sweep any two parameters locally to inspect UPI and CAGR heatmaps for flat plateaus.
4. **Exhaustive Optimizer / HAA Lab:** Run Train vs. Out-of-Sample (OOS) sweeps across modes and estimators, or compare all built-in HAA and Leveraged HAA variants side by side.
        """
    )

    st.divider()
    st.markdown("### 5. Local Historical Database (`sim_database.sqlite` & `sim_csvs.7z`)")
    st.markdown(
        """
* Place `sim_csvs.7z` or individual ticker CSVs in the `sim_csvs/` folder and the app automatically ingests them into `sim_database.sqlite`, stitching pre-inception histories seamlessly onto live Yahoo Finance quotes.
* To generate extended 2000+ backfills for HAA, Return-Stacked (`RSST`, `RSSB`), and 2x ETF swaps while keeping your existing core CSVs intact, run this command once in your terminal:
        """
    )
    st.code(
        "python build_sim_csvs.py --haa-only --keep-existing\n"
        "python build_sim_csvs.py --hgsa-only --keep-existing",
        language="bash",
    )
    st.markdown(
        "* **Local-Only Robustness Auditor & HGS-Adaptive Search (`optimizer.py`):** On your desktop, run the 4-gate anti-overfitting research auditor or the 5-gate HGS-Adaptive permutation search:"
    )
    st.code(
        "python optimizer.py --mode hgsa-search --ablation-only --all-gates --export hgsa_ablation.csv\n"
        "python optimizer.py --mode hgsa-search --budget 250 --require-meta-lift --export hgsa_search_audit.csv --save-winners hgsa_winners.json\n"
        "python optimizer.py --mode discover --budget 300 --export discovery_audit.csv --save-winners discovery_winners.json\n"
        "python optimizer.py --mode meta-audit --anchor mid_ladder_adaptive --save-meta meta_winners.json --export meta_audit.csv",
        language="bash",
    )

    st.divider()
    st.markdown("### 6. Note for Canadian Investors (Wealthsimple Currency Conversion Warning)")
    st.warning(
        "**Canadian TFSA / RRSP Investors: Avoid Standard Wealthsimple (Core) for These Strategies.** "
        "All strategies in this app trade US-listed (USD) ETFs. Without a USD account (which costs CA$10/month + tax "
        "on Wealthsimple Core unless you qualify for free Premium status), Wealthsimple converts your proceeds back to CAD "
        "and back to USD at 1.5% on every switch, creating heavy currency conversion drag on every regime change. "
        "A free dual-currency TFSA (such as Questrade, or IBKR Canada for larger annual CAD deposits) avoids repeat FX fees."
    )
    st.button(
        "Open Canadian TFSA Brokerage Guide ->",
        key="inst_open_ca_guide_btn",
        on_click=_cb_open_canadian_tfsa_guide,
        width="content",
    )

    st.divider()
    st.markdown("### 7. Educational Use & Risk Notice")
    st.info(
        "Built for portfolio research and education. Past performance (including simulated and backtested results) "
        "does not indicate future results. Nothing in this application is financial, investment, legal, or tax advice. "
        "No guarantees are made regarding data or computation accuracy. Consult a qualified financial professional "
        "before making investment decisions."
    )




# =============================================================================
# BARE-MINIMUM SIMPLIFIED MODE (JARGON-FREE 4-TIER LIVE SIGNAL & FUND WEIGHTS)
# =============================================================================
SIMPLE_ETF_DESCRIPTIONS: Dict[str, str] = {
    "TQQQ": "3x Leveraged Tech Stocks (High Risk - Moves 3x Daily)",
    "UPRO": "3x Leveraged US Stock Market (High Risk - Moves 3x Daily)",
    "QLD": "2x Leveraged Tech Stocks (High Risk - Moves 2x Daily)",
    "SSO": "2x Leveraged US Stock Market (High Risk - Moves 2x Daily)",
    "UWM": "2x Leveraged Small US Stocks (High Risk - Moves 2x Daily)",
    "EFO": "2x Leveraged International Stocks (High Risk - Moves 2x Daily)",
    "EET": "2x Leveraged Emerging Market Stocks (High Risk - Moves 2x Daily)",
    "URE": "2x Leveraged US Real Estate (High Risk - Moves 2x Daily)",
    "UST": "2x Leveraged US Treasury Bonds (Moderate-High Risk)",
    "UBT": "2x Leveraged Long-Term US Treasury Bonds (High Risk)",
    "CURE": "3x Leveraged US Healthcare Stocks (High Risk - Moves 3x Daily)",
    "EDC": "3x Leveraged Emerging Market Stocks (High Risk - Moves 3x Daily)",
    "ERX": "2x Leveraged US Energy Stocks (High Risk - Moves 2x Daily)",
    "FAS": "3x Leveraged US Financial Stocks (High Risk - Moves 3x Daily)",
    "SOXL": "3x Leveraged Semiconductor Stocks (High Risk - Moves 3x Daily)",
    "TECL": "3x Leveraged US Tech Stocks (High Risk - Moves 3x Daily)",
    "TMF": "3x Leveraged Long-Term US Treasury Bonds (High Risk - Moves 3x Daily)",
    "TNA": "3x Leveraged US Small-Cap Stocks (High Risk - Moves 3x Daily)",
    "UDOW": "3x Leveraged Dow Jones Industrial Stocks (High Risk - Moves 3x Daily)",
    "ROM": "2x Leveraged US Tech Stocks (High Risk - Moves 2x Daily)",
    "AGQ": "2x Leveraged Silver (High Risk - Moves 2x Daily)",
    "UGL": "2x Leveraged Gold (High Risk - Moves 2x Daily)",
    "CPER": "Copper Futures Commodity Fund (No Leverage)",
    "DBA": "Agriculture Commodities Fund (No Leverage)",
    "DBO": "Crude Oil Futures Commodity Fund (No Leverage)",
    "SLV": "Physical Silver Bullion (No Leverage)",
    "SMH": "Semiconductor Stocks (No Leverage)",
    "XLK": "US Technology Sector Stocks (No Leverage)",
    "UUP": "US Dollar Index Bullish Fund (Currency Defense)",
    "UBIL.U": "Canadian-Listed US T-Bill ETF in USD (Idle Cash Sweep for CA TFSA)",
    "EDV": "Extended Duration US Treasury Bonds (Zero-Coupon STRIPS, ~1.5x TLT Sensitivity)",
    "SPMO": "Top-Trending Large US Stocks (No Leverage)",
    "QUAL": "High-Quality Large US Stocks (No Leverage)",
    "GLDM": "Physical Gold",
    "GLD": "Physical Gold",
    "RSBT": "US Treasury Bonds + Trend-Following Fund (Defense / 2x Exposure)",
    "RSST": "US Stock Market + Trend-Following Fund (2x Exposure)",
    "RSSB": "Global Stocks + US Treasury Bonds (2x Exposure)",
    "RSIT": "International Stocks + Trend-Following Fund (2x Exposure)",
    "GDE": "US Stock Market + Gold (1.8x Exposure)",
    "KMLM": "Managed Futures Trend-Following Fund (Non-Equity Futures + T-Bills)",
    "DBMF": "Managed Futures CTA Trend Replication Fund (Diversified Futures)",
    "CTA": "Managed Futures Rates & Commodities Trend Fund (Non-Equity Futures)",
    "SPY": "500 Largest US Companies (No Leverage)",
    "QQQ": "100 Largest Tech & Growth Companies (No Leverage)",
    "IWM": "Small US Companies (No Leverage)",
    "EFA": "International Developed Stocks (No Leverage)",
    "EEM": "Emerging Market Stocks (No Leverage)",
    "VNQ": "US Real Estate Funds (No Leverage)",
    "DBC": "Raw Materials & Commodities (No Leverage)",
    "IEF": "Medium-Term US Government Bonds (No Leverage)",
    "TLT": "Long-Term US Government Bonds (No Leverage)",
    "TIP": "Inflation-Protected US Government Bonds (No Leverage)",
    "BIL": "Short-Term US Treasury Bills (Like Cash)",
    "SGOV": "Short-Term US Treasury Bills (Like Cash)",
    "PULS": "Ultra-Short Investment-Grade Bonds & Floating-Rate Debt (Low Duration)",
    "MINT": "PIMCO Ultra-Short Active Investment-Grade Bonds (Low Duration)",
    "ICSH": "Ultra-Short Investment-Grade Corporate Bonds (Low Duration)",
    "JPST": "JPMorgan Ultra-Short Investment-Grade Bonds (Low Duration)",
    "VFSTX": "Vanguard Short-Term Investment-Grade Corporate Bonds (No Leverage)",
    "HYG": "US High-Yield Corporate Bonds (Credit Risk)",
    "SHY": "Short-Term 1-3 Year US Treasury Bonds (Low Volatility)",
    "AGG": "Broad US Investment-Grade Bond Market (No Leverage)",
    "LQD": "Investment-Grade US Corporate Bonds (No Leverage)",
    "VGK": "European Developed Stock Market (No Leverage)",
    "EWJ": "Japanese Stock Market (No Leverage)",
    "SCZ": "International Small-Cap Developed Stocks (No Leverage)",
    "TYD": "3x Leveraged Intermediate US Treasury Bonds (High Risk)",
    "VTI": "Total US Stock Market (No Leverage)",
    "ITOT": "Total US Stock Market (No Leverage)",
    "VXUS": "Total International Stock Market (No Leverage)",
    "VT": "Total World Stock Market (No Leverage)",
}

# Simplified Mode strategy order: Neutrino Quant v1.0.6 Tiers T0-T4 first,
# followed by Light Monthly Rotation and Monthly Asset Rotation at the bottom.
SIMPLE_BLEND_KEY = "adaptive_blend_60_40"
SIMPLE_STRATEGY_ORDER = [
    "nq_t0",
    "nq_t1",
    "nq_t2",
    "nq_t3",
    "nq_t4",
    "haa_light",
    "haa_lab",
]

SIMPLE_STRATEGY_META: Dict[str, Dict[str, str]] = {
    "nq_t0": {
        "simple_name": "Tier 0, Max Growth Momentum 85/15",
        "dropdown": "Tier 0, Max Growth Momentum 85/15 (High Risk, 15+ Years)",
        "risk_tier": "Tier 0 (Max Growth)",
        "horizon": "15+ years",
        "typical_dip": "30% to 40%",
        "uses_leverage": "Yes (Up to 75% 2x/3x Cap)",
        "best_for": "Maximum long-term growth satellite, steepest swings (15+ yrs)",
        "summary": (
            "Tier 0, Max Growth Momentum 85/15 (15+ Years): Dedicated high-growth pure-momentum satellite "
            "pairing 85% offensive multi-sleeve rotation with 15% defensive macro sleeves under strict pre-trade "
            "caps (single 3x <= 20%, single 2x <= 25%, combined leveraged <= 75%, tech <= 65%). Idle cash sweeps "
            "automatically to SGOV (US Roth/IRA) or UBIL.U (Canadian TFSA)."
        ),
    },
    "nq_t1": {
        "simple_name": "Tier 1, High Growth 70/30",
        "dropdown": "Tier 1, High Growth 70/30 (Moderate-High Risk, 10+ Years)",
        "risk_tier": "Tier 1 (High Growth)",
        "horizon": "10+ years",
        "typical_dip": "20% to 30%",
        "uses_leverage": "Yes (Up to 50% 2x/3x Cap)",
        "best_for": "Core equity-risk tactical growth with 50% leverage ceiling (10+ yrs)",
        "summary": (
            "Tier 1, High Growth 70/30 (10+ Years): Core equity-risk tactical growth tier blending 70% offensive "
            "risk-aware momentum sleeves with 30% defensive macro sleeves and tighter risk caps (single 3x <= 15%, "
            "single 2x <= 20%, combined leveraged <= 50%, tech <= 55%). Idle cash sweeps to SGOV or UBIL.U."
        ),
    },
    "nq_t2": {
        "simple_name": "Tier 2, Growth 50/50",
        "dropdown": "Tier 2, Growth 50/50 (Balanced Growth, 7+ Years)",
        "risk_tier": "Tier 2 (Growth)",
        "horizon": "7+ years",
        "typical_dip": "15% to 22%",
        "uses_leverage": "Yes (Up to 40% 2x/3x Cap)",
        "best_for": "Balanced 80/20-peer growth with moderate drawdowns (7+ yrs)",
        "summary": (
            "Tier 2, Growth 50/50 (7+ Years): Balanced growth core splitting 50% offensive sleeves and 50% defensive "
            "macro sleeves with hard risk caps (single 3x <= 10%, single 2x <= 15%, combined leveraged <= 40%, "
            "single asset <= 30%). Idle cash sweeps to SGOV or UBIL.U."
        ),
    },
    "nq_t3": {
        "simple_name": "Tier 3, Moderate 40/60",
        "dropdown": "Tier 3, Moderate 40/60 (Moderate Risk, 5+ Years)",
        "risk_tier": "Tier 3 (Moderate)",
        "horizon": "5+ years",
        "typical_dip": "10% to 16%",
        "uses_leverage": "Limited (Up to 30% 2x/3x Cap)",
        "best_for": "Flagship moderate 60/40-peer core with smoother ride (5+ yrs)",
        "summary": (
            "Tier 3, Moderate 40/60 (5+ Years): Flagship moderate core pairing 40% offensive sleeves with 60% "
            "volatility-targeted defensive sleeves under conservative caps (single 3x <= 8%, single 2x <= 12%, "
            "combined leveraged <= 30%, tech <= 40%). Idle cash sweeps to SGOV or UBIL.U."
        ),
    },
    "nq_t4": {
        "simple_name": "Tier 4, Conservative All-Weather",
        "dropdown": "Tier 4, Conservative All-Weather (Low-Moderate Risk, 3 to 5+ Years)",
        "risk_tier": "Tier 4 (Conservative)",
        "horizon": "3 to 5+ years",
        "typical_dip": "8% to 12%",
        "uses_leverage": "Minimal (Up to 18% Cap)",
        "best_for": "Capital-efficient conservative All-Weather ballast (3-5+ yrs)",
        "summary": (
            "Tier 4, Conservative All-Weather (3 to 5+ Years): Built as 60% Tier 3 plus 40% permanent equal-weight "
            "1x All-Weather ballast (10% each IEF, TIP, DBMF, GLDM) for high capital efficiency (~87% invested, "
            "combined leveraged <= 18%, single 3x <= 5%). Any remaining idle cash sweeps to SGOV or UBIL.U."
        ),
    },
    "haa_light": {
        "simple_name": "Light Monthly Rotation",
        "dropdown": "Light Monthly Rotation (Light Risk, 2 to 4+ Years)",
        "risk_tier": "Light Risk",
        "horizon": "Flexible 2 to 4+ years",
        "typical_dip": "5% to 10%",
        "uses_leverage": "No",
        "best_for": "Smallest dips, slowest long-term growth, zero leverage (2-4+ yrs)",
        "summary": (
            "Light Monthly Rotation (Flexible 2 to 4+ Years): Keeps half your money parked in ultra-short "
            "investment-grade bonds (PULS) at all times and rotates the other half once a month into rising funds "
            "or safer bonds. Expect smaller temporary drops of about 5% to 10%."
        ),
    },
    "haa_lab": {
        "simple_name": "Monthly Asset Rotation",
        "dropdown": "Monthly Asset Rotation (Moderate Risk, 5+ Years)",
        "risk_tier": "Moderate Risk",
        "horizon": "5+ years",
        "typical_dip": "10% to 20%",
        "uses_leverage": "No",
        "best_for": "Simple once-a-month global rotation, zero leverage (5+ yrs)",
        "summary": (
            "Monthly Asset Rotation (5+ Years): Uses no leverage and checks once a month to hold the strongest "
            "rising stock, bond, or commodity funds, or move to safe Treasury bonds and cash when inflation-protected "
            "bonds weaken. Expect occasional temporary drops of about 10% to 20%."
        ),
    },
}

# Audited Neutrino Quant v1.0.6 post-haircut & operational guardrail reference (v106_summary_metrics.csv, M=10,240)
V106_POST_HAIRCUT_META: Dict[str, Dict[str, object]] = {
    "T0": {
        "bt_27y_cagr": 23.2,
        "sd40_27y_cagr": 21.1,
        "emp_5020_cagr": 12.8,
        "cons_hl_cagr": 9.2,
        "stress_dd_135x": -46.6,
        "ann_to": 11.4,
        "role": "Satellite Only (Cap at 5%-10% of liquid portfolio)",
    },
    "T1": {
        "bt_27y_cagr": 17.9,
        "sd40_27y_cagr": 16.5,
        "emp_5020_cagr": 10.8,
        "cons_hl_cagr": 7.4,
        "stress_dd_135x": -32.7,
        "ann_to": 10.4,
        "role": "Aggressive Equity-Risk Growth Core",
    },
    "T2": {
        "bt_27y_cagr": 14.8,
        "sd40_27y_cagr": 13.8,
        "emp_5020_cagr": 9.3,
        "cons_hl_cagr": 6.1,
        "stress_dd_135x": -24.6,
        "ann_to": 9.1,
        "role": "Balanced 80/20-Peer Growth Core",
    },
    "T3": {
        "bt_27y_cagr": 12.3,
        "sd40_27y_cagr": 11.5,
        "emp_5020_cagr": 8.2,
        "cons_hl_cagr": 5.8,
        "stress_dd_135x": -18.9,
        "ann_to": 7.9,
        "role": "Moderate 60/40-Peer Core",
    },
    "T4": {
        "bt_27y_cagr": 9.3,
        "sd40_27y_cagr": 8.8,
        "emp_5020_cagr": 6.9,
        "cons_hl_cagr": 5.1,
        "stress_dd_135x": -13.5,
        "ann_to": 4.7,
        "role": "Conservative 40/60-Peer All-Weather Core",
    },
}


def _describe_etf_plain(ticker: str) -> str:
    t = str(ticker).strip().upper()
    return SIMPLE_ETF_DESCRIPTIONS.get(t, "Custom Investment Fund")


def _stress_level_label(score: float) -> str:
    if score < 20.0:
        return "Low (Calm)"
    if score < 30.0:
        return "Moderate (Normal Chop)"
    if score < 36.0:
        return "Elevated (Bumpy)"
    return "High (Storm Territory)"


def _build_simple_mode_and_why(strat_cfg: Dict, diag: Dict) -> Tuple[str, str, Optional[float], Optional[float]]:
    """
    Return (today_mode_title, plain_english_why, stress_score, storm_threshold)
    in simple, jargon-free language.
    """
    engine_mode = strat_cfg.get("engine_mode", ENGINE_MODES[0])
    sig_cfg = strat_cfg.get("signals", {})

    if is_v106_mode(engine_mode):
        tk = diag.get("v106_tier_key", "T2")
        inv_pct = float(diag.get("v106_invested_pct", 100.0))
        idle_pct = float(diag.get("v106_idle_pct", 0.0))
        idle_tkr = str(diag.get("v106_idle_cash_ticker", "SGOV"))
        lev_pct = float(diag.get("v106_lev_pct", 0.0))
        eff_lev = float(diag.get("v106_eff_lev", 1.0))
        vol_now = float(diag.get("latest_vol_s4", np.nan))
        last_reb_str = diag["v106_last_rebal_date"].strftime("%Y-%m-%d") if "v106_last_rebal_date" in diag else "-"
        if inv_pct < 55.0:
            mode_lbl = f"Defensive Posture ({inv_pct:.0f}% Invested / {idle_pct:.0f}% {idle_tkr})"
        elif lev_pct >= 25.0:
            mode_lbl = f"Active Growth Posture ({inv_pct:.0f}% Invested, {eff_lev:.2f}x Gross)"
        else:
            mode_lbl = f"Balanced / Cautious Posture ({inv_pct:.0f}% Invested / {idle_pct:.0f}% {idle_tkr})"
        n_inv = int(diag.get("v106_active_tickers_count", 0))
        n_tot = int(diag.get("v106_total_rows_count", n_inv))
        cash_phrase = (
            f"with {idle_pct:.1f}% parked in {idle_tkr} ({n_tot} holdings total)"
            if idle_pct >= 0.25
            else f"with 0.0% idle cash ({n_tot} holdings total)"
        )
        why = (
            f"Neutrino Quant v1.0.6 {tk} combines 11 tactical sleeves under an 8-constraint risk cap overlay "
            f"(last Rule 8 rebalance: {last_reb_str}). Right now {inv_pct:.1f}% is invested across "
            f"{n_inv} active ETFs (leveraged weight {lev_pct:.1f}%, effective exposure {eff_lev:.2f}x) "
            f"{cash_phrase}. QQQ 20d downside stress: {vol_now:.1f}%."
        )
        return mode_lbl, why, vol_now, 27.0

    if is_haa_mode(engine_mode):
        me_str = diag["last_month_end_date"].strftime("%Y-%m-%d")
        sc = float(diag.get("canary_score_month_end", 0.0))
        floor_pct = float(diag.get("cash_floor_pct", 0.0))
        floor_tkr = str(diag.get("cash_floor_ticker", "BIL"))
        if floor_pct > 0.0:
            if floor_tkr in ("BIL", "SGOV"):
                floor_desc = f"short-term US Treasury bills ({floor_tkr})"
            elif floor_tkr in ("PULS", "MINT", "ICSH", "JPST"):
                floor_desc = f"ultra-short investment-grade bonds ({floor_tkr})"
            else:
                floor_desc = f"your defensive cash/bond anchor ({floor_tkr})"
            if diag.get("canary_risk_on_month_end", False):
                return (
                    "Play Light Offense (Half Safety Floor, Half Growth)",
                    f"{floor_pct:.0f}% of your money stays parked in {floor_desc} at all times. "
                    f"At the latest month-end check ({me_str}), inflation-protected bonds looked healthy ({sc:+.1f}), "
                    f"so the other {100.0 - floor_pct:.0f}% holds the strongest rising funds below.",
                    None,
                    None,
                )
            return (
                "Play Defense (Safety Shelter)",
                f"{floor_pct:.0f}% of your money stays parked in {floor_desc} at all times. "
                f"At the latest month-end check ({me_str}), inflation-protected bonds showed warning signs ({sc:+.1f}), "
                f"so the remaining {100.0 - floor_pct:.0f}% shelters in safe government bonds or cash below.",
                None,
                None,
            )

        if diag.get("canary_risk_on_month_end", False):
            return (
                "Play Offense (Growth Rotation)",
                f"At the latest month-end check ({me_str}), inflation-protected government bonds looked healthy ({sc:+.1f}), "
                "which signals steady market conditions. The strategy holds the strongest rising funds below.",
                None,
                None,
            )
        return (
            "Play Defense (Safety Shelter)",
            f"At the latest month-end check ({me_str}), inflation-protected government bonds showed warning signs ({sc:+.1f}), "
            "which signals market or inflation stress. The strategy shelters in safe Treasury bonds or cash below.",
            None,
            None,
        )

    if engine_mode == "Continuous Inverse-Vol (Moreira & Muir)":
        vol_now = float(diag.get("latest_vol_mm", np.nan))
        tgt_vol = float(sig_cfg.get("mm_target_vol", 20.0))
        w_pct = float(diag.get("mm_delayed_w_latest", 1.0)) * 100.0
        mode_lbl = (
            "Play Full Offense (100% Growth)"
            if w_pct >= 99.5
            else (
                "Play Defense (Safety Mode)"
                if w_pct <= 0.5
                else f"Balanced Mix ({w_pct:.0f}% Growth / {100.0 - w_pct:.0f}% Safety)"
            )
        )
        why = (
            f"Market Stress Score: {vol_now:.0f} ({_stress_level_label(vol_now)}; calm target is {tgt_vol:.0f}). "
            "When daily stock swings heat up, the strategy automatically trims growth funds and adds safety funds; "
            f"right now it holds {w_pct:.0f}% growth and {100.0 - w_pct:.0f}% safety."
        )
        return mode_lbl, why, vol_now, tgt_vol

    target_today = diag.get("delayed_regime_latest", "Calm Bull")
    vol_s4 = float(diag.get("latest_vol_s4", np.nan))
    s4_th = float(sig_cfg.get("s4_vol_threshold", 34.0))
    s4_flip = float(diag.get("s4_flip_vol", s4_th))

    if engine_mode == "Binary S4 (Single Vol Gate)":
        if target_today == "Calm Bull":
            return (
                "Play Offense (Growth Mode)",
                f"Market Stress Score: {vol_s4:.0f} ({_stress_level_label(vol_s4)}). "
                f"Daily tech stock drops have been mild and below the storm alarm ({s4_th:.0f}; "
                f"stress would need to rise above {s4_flip:.0f} to trigger a switch). "
                "Conditions are calm enough to hold the growth funds below.",
                vol_s4,
                s4_th,
            )
        return (
            "Play Defense (Safety Mode)",
            f"Market Stress Score: {vol_s4:.0f} (High - Storm Territory). "
            "Tech stock drops have been unusually sharp lately. "
            f"Wait until the stress score cools below {s4_flip:.0f} before moving back to growth funds.",
            vol_s4,
            s4_th,
        )

    if engine_mode == "2-Tier Pure Volatility (Full / Half / Safe)":
        vol_s2 = float(diag.get("latest_vol_s2", vol_s4))
        s2_flip = float(diag.get("s2_flip_vol", sig_cfg.get("s2_vol_threshold", 28.0)))
        if target_today == "Calm Bull":
            return (
                "Play Full Offense (Growth Mode)",
                f"Market Stress Score: {vol_s2:.0f} ({_stress_level_label(vol_s2)}). "
                f"Stock swings are quiet (below {s2_flip:.0f}), so the strategy holds its full growth lineup.",
                vol_s2,
                s4_th,
            )
        if target_today == "Volatile Bull":
            return (
                "Play Cautious Offense (Half-Speed Mode)",
                f"Market Stress Score: {vol_s4:.0f} ({_stress_level_label(vol_s4)}). "
                f"Market chop has picked up without reaching a full storm ({s4_flip:.0f}), "
                "so the strategy cuts stock risk in half and adds extra bond protection.",
                vol_s4,
                s4_th,
            )
        return (
            "Play Defense (Safety Mode)",
            f"Market Stress Score: {vol_s4:.0f} (High - Storm Territory). "
            f"Stock drops have been too sharp, so the strategy stays in bonds and gold until stress cools below {s4_flip:.0f}.",
            vol_s4,
            s4_th,
        )

    if engine_mode == "4-Tier Unified Volatility (M&M Quintiles)":
        s0_flip = float(diag.get("s0_flip_vol", sig_cfg.get("s0_vol_threshold", 19.0)))
        s2_flip = float(diag.get("s2_flip_vol", sig_cfg.get("s2_vol_threshold", 28.0)))
        if target_today == "Ultra-Calm":
            return (
                "Play Peak Offense (Very Calm Mode)",
                f"Market Stress Score: {vol_s4:.0f} (Very Calm, below {s0_flip:.0f}). "
                "Stock swings are unusually quiet, so the strategy uses its highest growth setting.",
                vol_s4,
                s4_th,
            )
        if target_today == "Calm Bull":
            return (
                "Play Offense (Balanced Growth Mode)",
                f"Market Stress Score: {vol_s4:.0f} ({_stress_level_label(vol_s4)}, below {s2_flip:.0f}). "
                "Market conditions are steady, so the strategy holds its standard growth mix.",
                vol_s4,
                s4_th,
            )
        if target_today == "Volatile Bull":
            return (
                "Play Cautious Offense (Half-Speed Mode)",
                f"Market Stress Score: {vol_s4:.0f} ({_stress_level_label(vol_s4)}). "
                f"Market chop is elevated without reaching a full storm ({s4_flip:.0f}), so stock exposure is dialed back.",
                vol_s4,
                s4_th,
            )
        return (
            "Play Defense (Safety Mode)",
            f"Market Stress Score: {vol_s4:.0f} (High - Storm Territory). "
            f"The strategy stays protected in bonds and gold until stress cools below {s4_flip:.0f}.",
            vol_s4,
            s4_th,
        )

    # Classic 3-Regime Ladder (EMA + Vol)
    trend_ok = bool(diag.get("s1_state", True))
    trend_phrase = "trending upward" if trend_ok else "below its long-term trend"
    if target_today == "Calm Bull":
        return (
            "Play Offense (Growth Mode)",
            f"Market Stress Score: {vol_s4:.0f} ({_stress_level_label(vol_s4)}) and stocks are {trend_phrase}. "
            "Conditions are healthy enough to hold the growth funds below.",
            vol_s4,
            s4_th,
        )
    if target_today == "Volatile Bull":
        return (
            "Play Cautious Offense (Defensive Growth)",
            f"Market Stress Score: {vol_s4:.0f} ({_stress_level_label(vol_s4)}) while stocks are {trend_phrase}. "
            f"Stress is still below the storm alarm ({s4_flip:.0f}), so the strategy uses a middle-gear mix.",
            vol_s4,
            s4_th,
        )
    return (
        "Play Defense (Safety Mode)",
        f"Market Stress Score: {vol_s4:.0f} (High - Storm Territory). "
        f"The strategy stays in bonds and gold until stress cools below {s4_flip:.0f}.",
        vol_s4,
        s4_th,
    )


def _simple_display_name(strat_key: str, cfg: Dict) -> str:
    if strat_key in SIMPLE_STRATEGY_META and "simple_name" in SIMPLE_STRATEGY_META[strat_key]:
        return SIMPLE_STRATEGY_META[strat_key]["simple_name"]
    return cfg["strategies"][strat_key]["name"]


def _format_vs_spy_label(ending_val: float, spy_ending_val: float, is_spy_row: bool) -> str:
    if is_spy_row:
        return "Baseline (1.0x SPY)"
    if spy_ending_val <= 0:
        return "-"
    mult = ending_val / spy_ending_val
    pct_diff = (mult - 1.0) * 100.0
    if mult >= 1.5:
        return f"{mult:.1f}x SPY (+{pct_diff:,.0f}%)"
    if pct_diff >= 0:
        return f"+{pct_diff:.0f}% vs SPY ({mult:.2f}x)"
    return f"{pct_diff:.0f}% vs SPY ({mult:.2f}x)"


def _format_simple_strip_df(
    raw_rows: List[Dict],
    span_yrs: float,
    acct_val: float,
) -> pd.DataFrame:
    """Format cached numeric comparison stats with live dollar worst-drop on the user's entered amount."""
    grew_col = f"$10k Grew To ({span_yrs:.1f} Yrs)"
    drop_col = f"Worst Drop (on ${acct_val:,.0f})"
    formatted: List[Dict] = []
    for r in raw_rows:
        dd_frac = float(r["max_dd"])
        dd_dollars = float(acct_val) * abs(dd_frac)
        formatted.append(
            {
                "_key": r["key"],
                "Strategy": r["strategy"],
                grew_col: f"${r['end_val']:,.0f}",
                drop_col: f"{dd_frac * 100.0:.1f}% (-${dd_dollars:,.0f})",
                "vs. S&P 500": r["vs_spy"],
                "Yearly Growth": f"{r['cagr_pct']:.1f}% / yr",
                "Best For": r["best_for"],
            }
        )
    return pd.DataFrame(formatted)


def _run_simple_comparison_core(
    cfg_strategies: Dict,
    available_keys: List[str],
    csv_overrides,
    merge_mode: str,
) -> Tuple[List[Dict], float, Optional[Tuple[pd.Timestamp, pd.Timestamp]]]:
    """Compute raw numeric stats for the Simple Mode comparison strip on the shared daily window."""
    if not available_keys:
        return [], 0.0, None

    req_tickers = {"SPY"}
    use_tr = True
    for k in available_keys:
        sub_keys = ("mid_ladder_adaptive", "factor_real9_2_0x_minvar_50") if k == SIMPLE_BLEND_KEY else (k,)
        for sk in sub_keys:
            if sk not in cfg_strategies:
                continue
            sc = cfg_strategies[sk]
            sc_for_req = sc
            if is_v106_mode(sc.get("engine_mode", "")):
                sc_for_req = dict(sc)
                sc_for_req["backtest"] = dict(sc.get("backtest", {}), benchmark_ticker="SPY")
            req_tickers.update(collect_required_tickers(sc_for_req))
            if not bool(sc.get("use_total_return", True)):
                use_tr = False

    cmp_prices_df, _, _, _ = get_merged_prices_for_tickers(
        tickers=sorted(req_tickers),
        use_total_return=use_tr,
        csv_overrides=csv_overrides,
        csv_merge_mode=merge_mode,
        finnhub_key="",
        include_intraday_preview=False,
    )
    if cmp_prices_df.empty:
        return [], 0.0, None

    nav_by_key: Dict[str, pd.Series] = {}
    for k in available_keys:
        if k == SIMPLE_BLEND_KEY:
            if "mid_ladder_adaptive" not in cfg_strategies or "factor_real9_2_0x_minvar_50" not in cfg_strategies:
                continue
            blend_meta_cfg = {
                "sleeves": [
                    {"source": "mid_ladder_adaptive", "weight": 60.0},
                    {"source": "factor_real9_2_0x_minvar_50", "weight": 40.0},
                ],
                "rebalance_policy": "Monthly (Month-End, 5% Drift Band)",
                "start_date": "1988-01-01",
                "end_date": cmp_prices_df.index.max().strftime("%Y-%m-%d"),
                "starting_value": 10000.0,
                "benchmark_ticker": "SPY",
                "trading_cost_pct": 0.05,
            }
            res = run_meta_portfolio_backtest(
                cmp_prices_df,
                {"strategies": copy.deepcopy(cfg_strategies)},
                blend_meta_cfg,
                rf_annual=0.03,
            )
            if not res.get("error"):
                eq_df = res.get("equity_df")
                if eq_df is not None and not eq_df.empty and "Blended Meta-Portfolio" in eq_df.columns:
                    s_nav = eq_df["Blended Meta-Portfolio"].dropna().astype(float)
                    if len(s_nav) >= 20:
                        nav_by_key[k] = s_nav
            continue
        sc = copy.deepcopy(cfg_strategies[k])
        sc["backtest"]["starting_value"] = 10000.0
        sc["backtest"]["recurring_cashflow"] = 0.0
        sc["backtest"]["one_time_cashflows"] = []
        if is_v106_mode(sc.get("engine_mode", "")):
            sc["backtest"]["benchmark_ticker"] = "SPY"
        res = run_backtest(cmp_prices_df, sc, include_sleeves=False)
        if not res.get("error"):
            eq_df = res.get("equity_df")
            if eq_df is not None and not eq_df.empty and "Unit NAV" in eq_df.columns:
                s_nav = eq_df["Unit NAV"].dropna().astype(float)
                if len(s_nav) >= 20:
                    nav_by_key[k] = s_nav

    if not nav_by_key:
        return [], 0.0, None

    common_idx = None
    for s_nav in nav_by_key.values():
        common_idx = s_nav.index if common_idx is None else common_idx.intersection(s_nav.index)

    spy_series = None
    if "SPY" in cmp_prices_df.columns:
        s_spy = cmp_prices_df["SPY"].dropna().astype(float)
        if common_idx is not None and len(common_idx.intersection(s_spy.index)) >= 20:
            common_idx = common_idx.intersection(s_spy.index)
            spy_series = s_spy

    if common_idx is None or len(common_idx) < 20:
        return [], 0.0, None

    span_yrs = max((common_idx[-1] - common_idx[0]).days / 365.25, 1.0 / 252.0)

    spy_end_val = 0.0
    if spy_series is not None:
        sub_spy = spy_series.loc[common_idx]
        norm_spy = (sub_spy / float(sub_spy.iloc[0])) * 10000.0
        spy_end_val = float(norm_spy.iloc[-1])

    raw_rows: List[Dict] = []
    for k in available_keys:
        if k not in nav_by_key:
            continue
        sub = nav_by_key[k].loc[common_idx]
        norm = (sub / float(sub.iloc[0])) * 10000.0
        stats = compute_performance_stats(norm, bench_nav=None, rf_annual=0.03)
        if not stats:
            continue
        end_v = float(norm.iloc[-1])
        disp_name = (
            SIMPLE_STRATEGY_META[k]["simple_name"]
            if (k in SIMPLE_STRATEGY_META and "simple_name" in SIMPLE_STRATEGY_META[k])
            else cfg_strategies[k]["name"]
        )
        best_for = (
            SIMPLE_STRATEGY_META[k]["best_for"]
            if (k in SIMPLE_STRATEGY_META and "best_for" in SIMPLE_STRATEGY_META[k])
            else "Custom tactical strategy"
        )
        raw_rows.append(
            {
                "key": k,
                "strategy": disp_name,
                "end_val": end_v,
                "max_dd": float(stats["max_drawdown"]),
                "vs_spy": _format_vs_spy_label(end_v, spy_end_val, is_spy_row=False),
                "cagr_pct": float(stats["cagr"]) * 100.0,
                "best_for": best_for,
            }
        )

    if spy_series is not None:
        sub_spy = spy_series.loc[common_idx]
        norm_spy = (sub_spy / float(sub_spy.iloc[0])) * 10000.0
        spy_stats = compute_performance_stats(norm_spy, bench_nav=None, rf_annual=0.03)
        if spy_stats:
            raw_rows.append(
                {
                    "key": "__spy_bench__",
                    "strategy": "S&P 500 Index (SPY, Buy & Hold)",
                    "end_val": spy_end_val,
                    "max_dd": float(spy_stats["max_drawdown"]),
                    "vs_spy": _format_vs_spy_label(spy_end_val, spy_end_val, is_spy_row=True),
                    "cagr_pct": float(spy_stats["cagr"]) * 100.0,
                    "best_for": "Hands-off market baseline, sits through full crashes",
                }
            )

    return raw_rows, span_yrs, (common_idx[0], common_idx[-1])


@st.cache_data(ttl=3600, max_entries=4, show_spinner=False)
def _compute_simple_strip_shared(
    fingerprint: str,
    strats_json: str,
    available_keys_tuple: Tuple[str, ...],
    merge_mode: str,
) -> Tuple[List[Dict], float, Optional[Tuple[pd.Timestamp, pd.Timestamp]]]:
    """
    Process-wide shared cache for Simple Mode comparison stats across concurrent Cloud visitors.
    Only invoked when no private session CSV overrides are active; stores just ~2 KB of numeric rows.
    """
    _ = fingerprint
    perm_store, _ = load_permanent_database()
    strats_dict = json.loads(strats_json)
    return _run_simple_comparison_core(
        cfg_strategies=strats_dict,
        available_keys=list(available_keys_tuple),
        csv_overrides=perm_store,
        merge_mode=merge_mode,
    )


def _compute_simple_comparison_strip(
    cfg: Dict,
    available_keys: List[str],
    csv_overrides,
    acct_val: float = 25000.0,
) -> Tuple[pd.DataFrame, Optional[Tuple[pd.Timestamp, pd.Timestamp]]]:
    """
    Build a beginner-focused Simple Mode comparison strip across all Simple Mode
    strategies plus a plain S&P 500 (SPY) reference row on their exact shared daily window.
    Uses process-wide @st.cache_data when no private session CSV uploads exist so concurrent
    Streamlit Community Cloud visitors share a single tiny cached summary.
    """
    if not available_keys:
        return pd.DataFrame(), None

    merge_mode = cfg.get("csv_merge_mode", "Stitch (Backfill older CSV + live Yahoo)")
    needed_strat_keys = []
    for k in available_keys:
        if k == SIMPLE_BLEND_KEY:
            for sk in ("mid_ladder_adaptive", "factor_real9_2_0x_minvar_50"):
                if sk in cfg["strategies"] and sk not in needed_strat_keys:
                    needed_strat_keys.append(sk)
        elif k in cfg["strategies"] and k not in needed_strat_keys:
            needed_strat_keys.append(k)

    strats_subset = {
        k: {
            "name": cfg["strategies"][k].get("name"),
            "engine_mode": cfg["strategies"][k].get("engine_mode"),
            "vol_basis": cfg["strategies"][k].get("vol_basis"),
            "vol_estimator": cfg["strategies"][k].get("vol_estimator"),
            "signal_ticker": cfg["strategies"][k].get("signal_ticker"),
            "secondary_signal_ticker": cfg["strategies"][k].get("secondary_signal_ticker"),
            "use_total_return": cfg["strategies"][k].get("use_total_return", True),
            "signals": cfg["strategies"][k].get("signals"),
            "haa": cfg["strategies"][k].get("haa"),
            "v106": cfg["strategies"][k].get("v106"),
            "allocations": cfg["strategies"][k].get("allocations"),
            "backtest": {
                bk: bv
                for bk, bv in cfg["strategies"][k].get("backtest", {}).items()
                if bk not in ("starting_value", "recurring_cashflow", "recurring_frequency", "one_time_cashflows")
            },
        }
        for k in needed_strat_keys
    }
    strats_json = json.dumps(strats_subset, sort_keys=True, default=str)
    tg_key_sig = hashlib.sha256(str(cfg.get("tiingo_api_key", "")).strip().encode("utf-8")).hexdigest()[:8]
    fingerprint = hashlib.sha256(
        f"simple_strip_v7|{merge_mode}|{','.join(available_keys)}|{tg_key_sig}|{strats_json}".encode("utf-8")
    ).hexdigest()

    from config_data import is_cloud_mode as _is_cloud_mode
    # Keep Cloud Mode strictly per-session so visitor Tiingo keys/uploads never share cache
    has_private_csvs = (
        bool(getattr(csv_overrides, "has_session_overrides", False))
        or isinstance(csv_overrides, dict)
        or _is_cloud_mode()
    )

    if not has_private_csvs:
        raw_rows, span_yrs, window = _compute_simple_strip_shared(
            fingerprint=fingerprint,
            strats_json=strats_json,
            available_keys_tuple=tuple(available_keys),
            merge_mode=merge_mode,
        )
    else:
        cached = st.session_state.get("_simple_cmp_strip_cache")
        sess_key = f"{fingerprint}|{len(csv_overrides)}"
        if isinstance(cached, dict) and cached.get("key") == sess_key:
            raw_rows = cached["raw_rows"]
            span_yrs = cached["span_yrs"]
            window = cached["window"]
        else:
            raw_rows, span_yrs, window = _run_simple_comparison_core(
                cfg_strategies=cfg["strategies"],
                available_keys=available_keys,
                csv_overrides=csv_overrides,
                merge_mode=merge_mode,
            )
            if raw_rows and window is not None:
                st.session_state["_simple_cmp_strip_cache"] = {
                    "key": sess_key,
                    "raw_rows": raw_rows,
                    "span_yrs": span_yrs,
                    "window": window,
                }

    if not raw_rows or window is None:
        return pd.DataFrame(), None
    return _format_simple_strip_df(raw_rows, span_yrs, acct_val), window


def _style_simple_comparison_strip(strip_df: pd.DataFrame, selected_key: str):
    """Highlight the currently selected strategy row and softly separate the S&P 500 reference row."""
    keys_col = strip_df["_key"].tolist()
    disp_df = strip_df.drop(columns=["_key"]).copy()

    def _row_style(row):
        k = keys_col[row.name]
        if k == selected_key:
            return ["background-color: rgba(56, 189, 248, 0.24); font-weight: 700;"] * len(row)
        if k == "__spy_bench__":
            return ["background-color: rgba(128, 128, 128, 0.10); font-style: italic;"] * len(row)
        return [""] * len(row)

    return disp_df.style.apply(_row_style, axis=1)


def _render_simple_blend_live_section(
    cfg: Dict,
    csv_overrides: Dict[str, pd.Series],
    finnhub_key: str,
    include_intraday: bool,
    acct_val: float,
) -> None:
    """Render live regime card, combined 60/40 targets, and history for Adaptive Growth & Rotation Blend."""
    from config_data import is_cloud_mode as _is_cloud_mode

    hgs_cfg = cfg["strategies"]["mid_ladder_adaptive"]
    fr9_cfg = cfg["strategies"]["factor_real9_2_0x_minvar_50"]
    req_tickers = sorted(
        set(collect_required_tickers(hgs_cfg))
        | set(collect_required_tickers(fr9_cfg))
        | {"SPY"}
    )
    with st.spinner("Checking latest market prices for both engines..."):
        prices_df, errors, live_quotes, _ = get_merged_prices_for_tickers(
            tickers=req_tickers,
            use_total_return=True,
            csv_overrides=csv_overrides,
            csv_merge_mode=cfg.get("csv_merge_mode", "Stitch (Backfill older CSV + live Yahoo)"),
            finnhub_key=finnhub_key,
            include_intraday_preview=include_intraday,
        )

    if prices_df.empty:
        st.error("Unable to load market prices right now. Click Refresh Market Data in the left sidebar and try again.")
        return
    if errors:
        st.warning("Price data notice: " + "; ".join(f"{t}: {m}" for t, m in errors.items()))

    _, diag_h = evaluate_signals(prices_df, hgs_cfg)
    _, diag_f = evaluate_signals(prices_df, fr9_cfg)
    if diag_h.get("error"):
        st.error(f"HGS-A engine notice: {diag_h['error']}")
        return
    if diag_f.get("error"):
        st.error(f"FR9 2.0x engine notice: {diag_f['error']}")
        return
    if "latest_date" not in diag_h or "latest_date" not in diag_f:
        st.warning("Not enough price history to calculate today's blended signal yet.")
        return

    latest_dt = min(diag_h["latest_date"], diag_f["latest_date"])
    latest_date_str = latest_dt.strftime("%Y-%m-%d")

    h_today = diag_h["delayed_regime_latest"]
    h_next = diag_h["raw_regime_latest"]
    f_today = diag_f["delayed_regime_latest"]
    f_pending_me = bool(diag_f.get("pending_month_end_execution", False))

    _, why_h, stress_score, storm_th = _build_simple_mode_and_why(hgs_cfg, diag_h)
    h_def = (h_today == "Safe Assets")
    f_def = (f_today == "Safe Assets")

    if (not h_def) and (not f_def):
        mode_title = "Full Offense (Both Engines Active)"
        card_cls = "alert-hold"
    elif h_def and f_def:
        mode_title = "Full Defense (Both Engines in Safety)"
        card_cls = "alert-pending"
    else:
        mode_title = "Split Mode (One Engine Offense, One Defense)"
        card_cls = "alert-pending" if h_def else "alert-hold"

    h_lbl = "Defense (Safety)" if h_def else "Offense (Growth)"
    f_lbl = "Defense (Safety)" if f_def else "Offense (Multi-Asset)"
    why_text = (
        f"<strong>60% HGS-A (Daily):</strong> {h_lbl}. {why_h}<br>"
        f"<strong>40% FR9 2.0x (Monthly):</strong> {f_lbl} (month-end dual inflation/credit canary &amp; 60-day MinVar)."
    )

    gauge_html = ""
    if stress_score is not None and np.isfinite(stress_score) and storm_th is not None and storm_th > 0:
        scale_max = max(60.0, float(storm_th) * 1.75, float(stress_score) * 1.1)
        fill_pct = min(100.0, max(3.0, (float(stress_score) / scale_max) * 100.0))
        mark_pct = min(96.0, max(4.0, (float(storm_th) / scale_max) * 100.0))
        bar_color = "#f59e0b" if h_def else "#22c55e"
        gauge_html = (
            '<div style="margin-top:12px;">'
            '<div style="display:flex; justify-content:space-between; font-size:0.80rem; opacity:0.9; margin-bottom:4px;">'
            f'<span>Calm (0)</span><span>HGS-A Storm Alarm ({storm_th:.0f})</span><span>Extreme ({scale_max:.0f})</span>'
            '</div>'
            '<div style="position:relative; height:10px; background:rgba(255,255,255,0.22); border-radius:999px;">'
            f'<div style="width:{fill_pct:.1f}%; height:100%; background:{bar_color}; border-radius:999px;"></div>'
            f'<div style="position:absolute; left:{mark_pct:.1f}%; top:-3px; bottom:-3px; width:2px; background:#ffffff;" title="Storm Alarm"></div>'
            '</div>'
            '</div>'
        )

    st.markdown(
        f"""
        <div class="{card_cls}">
            <div style="font-size:0.84rem; opacity:0.9; margin-bottom:4px;">
                UPDATED MARKET CHECK | {latest_date_str}
            </div>
            <h3 style="margin:0 0 8px 0;">Today's Mode: {mode_title}</h3>
            <p style="margin:0; font-size:1.00rem; line-height:1.50;">{why_text}</p>
            {gauge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    if h_next != h_today:
        nxt_h = "Defense (Safety Mode)" if h_next == "Safe Assets" else "Offense (Growth Mode)"
        st.warning(
            f"Heads up (60% HGS-A Sleeve): If today's market conditions hold through the 4:00 PM ET close, "
            f"tomorrow's HGS-A sleeve switches to **{nxt_h}**."
        )
    if f_pending_me:
        st.warning(
            f"Heads up (40% FR9 2.0x Sleeve): Month-end scores just finalized. Tomorrow's FR9 sleeve shifts to: "
            f"**{diag_f.get('provisional_holdings_str', '')}**."
        )

    w_h = diag_h.get("target_weights_today") or normalize_allocations(hgs_cfg["allocations"]).get(h_today, {})
    w_f = diag_f.get("target_weights_today") or {}
    target_weights: Dict[str, float] = {}
    for tkr, w in w_h.items():
        if abs(w) > 1e-6:
            target_weights[tkr] = target_weights.get(tkr, 0.0) + 0.60 * float(w)
    for tkr, w in w_f.items():
        if abs(w) > 1e-6:
            target_weights[tkr] = target_weights.get(tkr, 0.0) + 0.40 * float(w)

    hdr_w1, hdr_w2 = st.columns([1.8, 1.4])
    with hdr_w1:
        st.subheader("What to Own Today (Combined 60/40 Target)")
    with hdr_w2:
        whole_shares_only = st.checkbox(
            "Whole Shares Only (No Fractional ETFs / Show Leftover Cash)",
            value=bool(st.session_state.get("whole_shares_only", False)),
            key="simple_whole_shares_toggle_blend",
            help="Turn on if your brokerage does not support fractional ETF shares. Rounds shares down so your orders stay within your balance.",
        )
        st.session_state["whole_shares_only"] = bool(whole_shares_only)

    etf_rows = []
    used_finnhub = False
    total_actual_cost = 0.0
    all_prices_ok = True
    for tkr, w in sorted(target_weights.items(), key=lambda kv: (-kv[1], kv[0])):
        if abs(w) <= 1e-6:
            continue
        px, px_src = latest_ticker_price(tkr, prices_df, live_quotes)
        if px_src == "Finnhub Live":
            used_finnhub = True
        tgt_dlr = acct_val * w
        if px and px > 0:
            if whole_shares_only:
                sh_int = int(math.floor(tgt_dlr / px))
                act_cost = float(sh_int) * px
                total_actual_cost += act_cost
                etf_rows.append(
                    {
                        "Ticker": tkr,
                        "What It Is": _describe_etf_plain(tkr),
                        "Split (%)": f"{w * 100.0:.1f}%",
                        "Whole Shares": f"{sh_int:,d}",
                        "Est. Order Cost ($)": f"${act_cost:,.2f}",
                        "Latest Price ($)": f"${px:,.2f}",
                    }
                )
            else:
                tgt_sh = tgt_dlr / px
                total_actual_cost += tgt_dlr
                etf_rows.append(
                    {
                        "Ticker": tkr,
                        "What It Is": _describe_etf_plain(tkr),
                        "Split (%)": f"{w * 100.0:.1f}%",
                        "Target Amount ($)": f"${tgt_dlr:,.2f}",
                        "Est. Shares": f"{tgt_sh:,.2f}",
                        "Latest Price ($)": f"${px:,.2f}",
                    }
                )
        else:
            all_prices_ok = False
            etf_rows.append(
                {
                    "Ticker": tkr,
                    "What It Is": _describe_etf_plain(tkr),
                    "Split (%)": f"{w * 100.0:.1f}%",
                    ("Whole Shares" if whole_shares_only else "Target Amount ($)"): "-",
                    ("Est. Order Cost ($)" if whole_shares_only else "Est. Shares"): "-",
                    "Latest Price ($)": "-",
                }
            )

    if etf_rows:
        st.dataframe(pd.DataFrame(etf_rows), width="stretch", hide_index=True)
        if whole_shares_only and all_prices_ok:
            leftover_cash = max(0.0, acct_val - total_actual_cost)
            leftover_pct = (leftover_cash / acct_val * 100.0) if acct_val > 0 else 0.0
            st.info(
                f"**Whole-Share Cash Buffer:** Estimated order total is **${total_actual_cost:,.2f}**, "
                f"leaving **${leftover_cash:,.2f} ({leftover_pct:.1f}%)** safely uninvested in cash so limit orders clear cleanly."
            )

    default_src = "Tiingo API / Uploaded CSV" if _is_cloud_mode() else "Yahoo Finance / Local DB"
    src_note = (
        f"Prices combine live intraday quotes (Finnhub) and daily market closes through {latest_date_str}."
        if used_finnhub
        else f"Prices reflect latest daily market closes through {latest_date_str} ({default_src})."
    )
    st.caption(
        src_note
        + " Rebalance sleeve totals back to 60/40 at month-end only when sleeve drift reaches 5%. "
        "Use limit orders between 3:45 PM and 3:55 PM ET (if spreads exceed 60 bps on EFO/EET, substitute 1x EFA/EEM at the same dollar weight)."
    )

    # Historical Reality Check for the 60/40 Meta-Portfolio
    blend_meta_cfg = {
        "sleeves": [
            {"source": "mid_ladder_adaptive", "weight": 60.0},
            {"source": "factor_real9_2_0x_minvar_50", "weight": 40.0},
        ],
        "rebalance_policy": "Monthly (Month-End, 5% Drift Band)",
        "start_date": "1988-01-01",
        "end_date": prices_df.index.max().strftime("%Y-%m-%d"),
        "starting_value": 10000.0,
        "benchmark_ticker": "SPY",
        "trading_cost_pct": 0.05,
    }
    bt_meta = run_meta_portfolio_backtest(prices_df, cfg, blend_meta_cfg, rf_annual=0.03)
    if not bt_meta.get("error"):
        eq_df = bt_meta.get("equity_df")
        if eq_df is not None and not eq_df.empty and "Blended Meta-Portfolio" in eq_df.columns:
            s_nav = eq_df["Blended Meta-Portfolio"].dropna().astype(float)
            if len(s_nav) >= 20:
                stats = compute_performance_stats(s_nav, bench_nav=None, rf_annual=0.03)
                peak = s_nav.cummax()
                dd = (s_nav / peak) - 1.0
                trough_dt = dd.idxmin()
                peak_dt = s_nav.loc[:trough_dt].idxmax()
                max_dd_pct = float(dd.loc[trough_dt]) * 100.0
                worst_dollars = abs(float(dd.loc[trough_dt])) * acct_val
                # Longest recovery wait
                max_wait_days = 0
                cur_peak_dt = s_nav.index[0]
                cur_peak_val = float(s_nav.iloc[0])
                for dt_i, val_i in s_nav.items():
                    if val_i >= cur_peak_val:
                        max_wait_days = max(max_wait_days, int((dt_i - cur_peak_dt).days))
                        cur_peak_val = float(val_i)
                        cur_peak_dt = dt_i
                max_wait_days = max(max_wait_days, int((s_nav.index[-1] - cur_peak_dt).days))
                wait_str = (
                    f"{max_wait_days / 365.25:.1f} years"
                    if max_wait_days >= 365
                    else f"{max(1, int(round(max_wait_days / 30.4)))} months"
                )
                st_yr = s_nav.index[0].year
                en_yr = s_nav.index[-1].year
                st.markdown("#### Historical Reality Check (What Growth and Rough Patches Looked Like)")
                hm1, hm2, hm3 = st.columns(3)
                hm1.metric(
                    "Average Yearly Growth",
                    f"{float(stats['cagr']) * 100.0:.1f}% / yr",
                    delta=f"Simulated {st_yr} to {en_yr}",
                    delta_color="off",
                )
                hm2.metric(
                    "Worst Historical Drop",
                    f"{max_dd_pct:.1f}%",
                    delta=f"-${worst_dollars:,.0f} on ${acct_val:,.0f} ({peak_dt.strftime('%b %Y')} to {trough_dt.strftime('%b %Y')})",
                    delta_color="off",
                )
                hm3.metric(
                    "Longest Wait to Recover",
                    wait_str,
                    delta="From prior high back to even",
                    delta_color="off",
                )
                st.caption(
                    f"Based on daily-close historical simulation ({st_yr}-{en_yr}, including estimated fees and trading costs). "
                    "Past results do not guarantee future performance, and future drops can be deeper or longer."
                )

    st.markdown("#### Save Bookmark Link or Add Check-In Reminder")
    _render_share_and_calendar_bar(
        mode="Simplified",
        strat_key=SIMPLE_BLEND_KEY,
        strat_name="Adaptive Growth & Rotation Blend (60/40)",
        acct_val=acct_val,
        whole_shares_only=whole_shares_only,
        is_monthly=False,
        key_prefix=f"simple_{SIMPLE_BLEND_KEY}",
    )


def render_simple_dashboard(
    cfg: Dict,
    csv_overrides: Dict[str, pd.Series],
    finnhub_key: str,
    include_intraday: bool,
) -> None:
    """
    Jargon-free 4-tier Simplified Mode (Light -> Moderate -> Moderate-High -> High):
    - Excludes Very High Risk 100% 3x Tech (reserved for Expert Mode)
    - Explains time horizon and expected temporary drops plainly
    - Shows Today's Mode, Market Stress Score, and What to Own Today with dollar/share math
    """
    st.caption(
        "Pick a risk level below to see whether markets look calm or stormy today, and which funds to hold."
    )

    available_keys = [
        k for k in SIMPLE_STRATEGY_ORDER
        if (k in cfg["strategies"])
        or (k == SIMPLE_BLEND_KEY and "mid_ladder_adaptive" in cfg["strategies"] and "factor_real9_2_0x_minvar_50" in cfg["strategies"])
    ]
    if not available_keys:
        available_keys = [k for k in cfg["strategies"].keys() if k != "aggressive_ladder"]

    if (
        "simple_selected_strat" not in st.session_state
        or st.session_state["simple_selected_strat"] not in available_keys
    ):
        st.session_state["simple_selected_strat"] = (
            "nq_t2" if "nq_t2" in available_keys else available_keys[0]
        )

    def _simple_strat_label(k: str) -> str:
        if k in SIMPLE_STRATEGY_META:
            return SIMPLE_STRATEGY_META[k]["dropdown"]
        return cfg["strategies"][k]["name"]

    sel_c1, sel_c2 = st.columns([2.2, 1.0])
    with sel_c1:
        sel_key = st.selectbox(
            "Choose Your Risk Level & Strategy",
            options=available_keys,
            format_func=_simple_strat_label,
            key="simple_selected_strat",
        )
    is_blend_sel = (sel_key == SIMPLE_BLEND_KEY)
    strat_cfg = None if is_blend_sel else cfg["strategies"][sel_key]
    if is_blend_sel:
        saved_val = float(cfg.setdefault("meta_portfolio", {}).get("account_value", 25000.0))
    else:
        saved_val = float(strat_cfg.get("live_account", {}).get("account_value", 25000.0))
    if saved_val < 100.0:
        saved_val = 25000.0

    with sel_c2:
        acct_val = float(
            st.number_input(
                "Amount to Invest ($)",
                min_value=100.0,
                max_value=100000000.0,
                value=saved_val,
                step=1000.0,
                key=f"simple_invest_amt_{sel_key}",
                help="Enter your dollar amount to see exact dollar and share targets below.",
            )
        )
    if is_blend_sel:
        cfg.setdefault("meta_portfolio", {})["account_value"] = acct_val
    else:
        strat_cfg["live_account"]["account_value"] = acct_val

    if sel_key in SIMPLE_STRATEGY_META:
        st.caption(SIMPLE_STRATEGY_META[sel_key]["summary"])
    else:
        st.caption(strat_cfg.get("description", ""))

    if (not is_blend_sel) and is_v106_mode(strat_cfg.get("engine_mode", "")):
        v106_d = strat_cfg.setdefault("v106", _base_v106_defaults())
        ic_opts = ["SGOV", "UBIL.U"]
        cur_ic = str(v106_d.get("idle_cash_ticker", "SGOV")).strip().upper()
        if cur_ic not in ic_opts:
            cur_ic = "SGOV"
        ic_c1, ic_c2 = st.columns([1.4, 2.2])
        with ic_c1:
            chosen_ic = st.radio(
                "Idle Cash Sweep ETF",
                options=ic_opts,
                index=ic_opts.index(cur_ic),
                horizontal=True,
                format_func=lambda t: "SGOV (US Roth / IRA)" if t == "SGOV" else "UBIL.U (CA TFSA USD)",
                key=f"simple_v106_idle_{sel_key}",
                help="Per Neutrino Quant v1.0.6 manifest: US accounts sweep uninvested cash to SGOV; Canadian TFSA accounts sweep to UBIL.U.",
            )
            v106_d["idle_cash_ticker"] = chosen_ic
            for tk_sync in ("nq_t0", "nq_t1", "nq_t2", "nq_t3", "nq_t4"):
                if tk_sync in cfg["strategies"] and isinstance(cfg["strategies"][tk_sync].get("v106"), dict):
                    cfg["strategies"][tk_sync]["v106"]["idle_cash_ticker"] = chosen_ic
        with ic_c2:
            st.caption(
                "Recommended execution window: 3:45-3:58 PM ET using staged midpoint limit orders "
                "(especially on 2x/3x and leveraged-commodity legs)."
            )

    # Default Simplified Mode comparison strip to Neutrino Quant v1.0.6 T0-T4 (full 2000-2026 window,
    # keeping cold-cloud Tiingo fetches at 42 tickers well below the 50/hr Starter limit).
    # HAA / Light HAA remain selectable in the dropdown and opt-in for side-by-side comparison.
    has_haa_in_simple = any(k in ("haa_light", "haa_lab") for k in available_keys)
    sel_is_haa_simple = sel_key in ("haa_light", "haa_lab")
    include_haa_strip = sel_is_haa_simple
    if has_haa_in_simple and not sel_is_haa_simple:
        include_haa_strip = st.checkbox(
            "Include Monthly Rotation (Light HAA & HAA) in comparison table (shortens shared window & uses 3 extra API tickers)",
            value=False,
            key="simple_include_haa_in_strip",
            help="Unchecked by default so T0-T4 display their full 2000-2026 window and cold-cloud Tiingo sessions stay further below the 50/hr free ceiling.",
        )

    strip_keys = (
        list(available_keys)
        if include_haa_strip
        else [k for k in available_keys if k not in ("haa_light", "haa_lab")]
    )
    if not strip_keys:
        strip_keys = list(available_keys)

    # Apples-to-apples Simple Mode Comparison Strip across active tiers + S&P 500 on the same shared window
    with st.spinner("Loading side-by-side strategy comparison..."):
        strip_df, strip_window = _compute_simple_comparison_strip(
            cfg=cfg,
            available_keys=strip_keys,
            csv_overrides=csv_overrides,
            acct_val=acct_val,
        )

    if not strip_df.empty and strip_window is not None:
        w_start, w_end = strip_window
        span_yrs = (w_end - w_start).days / 365.25
        st.markdown(
            f"#### Hypothetical Simulated Backtest Comparison ({w_start.strftime('%b %Y')} to {w_end.strftime('%b %Y')}, {span_yrs:.1f} Years)"
        )
        st.dataframe(
            _style_simple_comparison_strip(strip_df, sel_key),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            f"**Hypothetical Simulated Backtest Notice:** All rows cover the exact same {span_yrs:.1f}-year simulated window "
            "(2000-2015 uses audited pre-live proxies; 2016-present uses live ETF daily closes; never mixed with live trading). "
            "Neutrino Quant v1.0.6 tiers reflect 5 bps base one-way slippage (audited up to SD-40 bps on 3x/panic days) and an "
            "evolutionary search budget of M = 10,240 candidates. Historical CAGR is NOT a forward return forecast; see the "
            "post-haircut expectation below. For educational and informational purposes only, not personalized investment advice."
        )

    if (not is_blend_sel) and is_v106_mode(strat_cfg.get("engine_mode", "")):
        tk_g = strat_cfg.get("v106", {}).get("tier_key", "T2")
        ph_g = V106_POST_HAIRCUT_META.get(tk_g, {})
        to_str = f"{ph_g.get('ann_to', 9.0):.1f}x/yr" if ph_g else "4.7x-11.4x/yr"
        t0_extra = (
            " **T0 Satellite Cap:** Keep T0 capped at **5% to 10%** of your liquid portfolio; do not use T0 as a 100% core retirement allocation."
            if tk_g == "T0"
            else " **Tier 0 Cap Note:** If you also inspect T0, keep T0 capped at **5% to 10%** as a satellite sleeve (T2-T4 are core tiers)."
        )
        st.warning(
            "**Hard Operational Guardrails (Neutrino Quant v1.0.6):** "
            f"1) **Tax-sheltered accounts only (IRA / Roth IRA / TFSA):** {tk_g} averages ~{to_str} annual turnover (~19-22 trade days/yr; T0-T4 range 4.7x-11.4x), creating severe short-term tax drag in taxable accounts. "
            f"2){t0_extra} "
            "3) **Limit orders only on leveraged ETFs:** Use staged midpoint limit orders between 3:45 PM and 3:58 PM ET on all 13 leveraged/3x ETFs (`TQQQ`, `UPRO`, `SOXL`, `TECL`, `FAS`, `TNA`, `UDOW`, `CURE`, `EDC`, `ERX`, `TMF`, `UGL`, `AGQ`) and 2x legs; **never submit market orders, especially when |SPY| > 2%**."
        )

    with st.expander("Time Horizon & Leveraged Fund Guide (Not sure which fits you?)", expanded=False):
        guide_rows = []
        for k in available_keys:
            if k in SIMPLE_STRATEGY_META:
                m = SIMPLE_STRATEGY_META[k]
                guide_rows.append(
                    {
                        "Risk Level": m["risk_tier"],
                        "How Long to Leave Money Invested": m["horizon"],
                        "Typical Temporary Drop": m["typical_dip"],
                        "Uses Leveraged Funds?": m["uses_leverage"],
                        "Strategy": (m["simple_name"] if k == SIMPLE_BLEND_KEY else cfg["strategies"][k]["name"]),
                    }
                )
        st.dataframe(pd.DataFrame(guide_rows), width="stretch", hide_index=True)
        st.caption(
            "Higher risk does not guarantee higher profits; it means wider swings in both directions. "
            "Money needed for a fixed bill within 2 years belongs in plain cash or Treasury bills. "
            "An advanced Very High Risk (100% 3x Tech) option is available in Expert Mode."
        )

    if is_blend_sel:
        _render_simple_blend_live_section(
            cfg=cfg,
            csv_overrides=csv_overrides,
            finnhub_key=finnhub_key,
            include_intraday=include_intraday,
            acct_val=acct_val,
        )
        st.warning(
            "**Canadian Investors:** Avoid standard **Wealthsimple (Core)** for these strategies. "
            "Because these funds trade in US dollars, standard Wealthsimple charges repeated 1.5% currency conversion fees "
            "every time you switch funds (or CA$10/month + tax for a USD account unless you have Premium status), which quickly "
            "drains returns. Use a brokerage with free USD cash holding (such as Questrade or IBKR Canada) instead."
        )
        st.button(
            "Read the Canadian TFSA Brokerage Guide (Opens Expert Tab) ->",
            key="simple_open_ca_guide_btn_blend",
            on_click=_cb_open_canadian_tfsa_guide,
            width="content",
        )
        return

    fetch_strat_cfg = strat_cfg
    if is_v106_mode(strat_cfg.get("engine_mode", "")):
        fetch_strat_cfg = dict(strat_cfg)
        fetch_strat_cfg["backtest"] = dict(strat_cfg.get("backtest", {}), benchmark_ticker="SPY")

    with st.spinner("Checking latest market prices..."):
        prices_df, errors, live_quotes, _ = get_merged_prices(
            strat_cfg=fetch_strat_cfg,
            csv_overrides=csv_overrides,
            csv_merge_mode=cfg.get("csv_merge_mode", "Stitch (Backfill older CSV + live Yahoo)"),
            finnhub_key=finnhub_key,
            include_intraday_preview=include_intraday,
        )

    if prices_df.empty:
        st.error("Unable to load market prices right now. Click Refresh Market Data in the left sidebar and try again.")
        return

    if errors:
        st.warning("Price data notice: " + "; ".join(f"{t}: {m}" for t, m in errors.items()))

    _, diag = evaluate_signals(prices_df, strat_cfg)
    if diag.get("error"):
        st.error(diag["error"])
        return
    if "latest_date" not in diag:
        st.warning("Not enough price history to calculate today's signal yet.")
        return

    engine_mode = strat_cfg.get("engine_mode", ENGINE_MODES[0])
    is_haa = is_haa_mode(engine_mode)
    is_continuous = engine_mode == "Continuous Inverse-Vol (Moreira & Muir)"
    latest_date_str = diag["latest_date"].strftime("%Y-%m-%d")

    target_today = diag["delayed_regime_latest"]
    pending_next = diag["raw_regime_latest"]
    target_w_today = float(diag.get("mm_delayed_w_latest", 1.0))
    pending_w_next = float(diag.get("mm_raw_w_latest", target_w_today))

    mode_title, why_text, stress_score, storm_th = _build_simple_mode_and_why(strat_cfg, diag)
    is_defensive = (target_today == "Safe Assets") or (is_continuous and target_w_today < 0.40)
    card_cls = "alert-pending" if is_defensive else "alert-hold"

    gauge_html = ""
    if stress_score is not None and np.isfinite(stress_score) and storm_th is not None and storm_th > 0:
        scale_max = max(60.0, float(storm_th) * 1.75, float(stress_score) * 1.1)
        fill_pct = min(100.0, max(3.0, (float(stress_score) / scale_max) * 100.0))
        mark_pct = min(96.0, max(4.0, (float(storm_th) / scale_max) * 100.0))
        bar_color = "#f59e0b" if is_defensive else "#22c55e"
        gauge_html = (
            '<div style="margin-top:12px;">'
            '<div style="display:flex; justify-content:space-between; font-size:0.80rem; opacity:0.9; margin-bottom:4px;">'
            f'<span>Calm (0)</span><span>Storm Alarm ({storm_th:.0f})</span><span>Extreme ({scale_max:.0f})</span>'
            '</div>'
            '<div style="position:relative; height:10px; background:rgba(255,255,255,0.22); border-radius:999px;">'
            f'<div style="width:{fill_pct:.1f}%; height:100%; background:{bar_color}; border-radius:999px;"></div>'
            f'<div style="position:absolute; left:{mark_pct:.1f}%; top:-3px; bottom:-3px; width:2px; background:#ffffff;" title="Storm Alarm"></div>'
            '</div>'
            '</div>'
        )

    if is_v106_mode(engine_mode) and diag.get("v106_feed_halt", False):
        st.error(
            "**FEED INTEGRITY HALT: DO NOT REBALANCE OR EXECUTE TRADES.** "
            "A missing ticker, stale price feed (>2 trading days behind SPY), or unadjusted split spike (|1D return| > 40%) "
            "was detected in the v1.0.6 universe. Verify corporate actions or refresh market data before acting:\n\n- "
            + "\n- ".join(diag.get("v106_feed_alerts", []))
        )

    st.markdown(
        f"""
        <div class="{card_cls}">
            <div style="font-size:0.84rem; opacity:0.9; margin-bottom:4px;">
                UPDATED MARKET CHECK | {latest_date_str}
            </div>
            <h3 style="margin:0 0 8px 0;">Today's Mode: {mode_title}</h3>
            <p style="margin:0; font-size:1.02rem; line-height:1.45;">{why_text}</p>
            {gauge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Clear heads-up if a shift is pending after today's market close
    if is_v106_mode(engine_mode):
        if diag.get("v106_pending_rebal", False):
            st.warning(
                f"Rule 8 Rebalance Triggered on {latest_date_str} (L1 shift {diag.get('v106_l1_pending_pct', 0.0):.1f}% >= 8.0% band). "
                "Execute staged midpoint limit orders between 3:45 PM and 3:58 PM ET on the next market session."
            )
    elif is_haa and diag.get("pending_month_end_execution", False):
        st.warning(
            f"Heads up: Month-end scores just finalized. Tomorrow's target funds shift to: "
            f"**{diag.get('provisional_holdings_str', '')}**."
        )
    elif is_continuous and abs(pending_w_next - target_w_today) >= 0.005:
        st.warning(
            f"Heads up: If today's market conditions hold through the 4:00 PM ET close, tomorrow's mix shifts to "
            f"**{pending_w_next * 100.0:.0f}% Growth / {(1.0 - pending_w_next) * 100.0:.0f}% Safety**."
        )
    elif (not is_haa) and (not is_continuous) and pending_next != target_today:
        next_lbl = "Play Defense (Safety Mode)" if pending_next == "Safe Assets" else "Play Offense (Growth Mode)"
        st.warning(
            f"Heads up: If today's market conditions hold through the 4:00 PM ET close, tomorrow's mode will switch to **{next_lbl}**."
        )

    # Determine target ETFs and weights for today (honoring any active IEF/SHY routing)
    if "target_weights_today" in diag and diag["target_weights_today"]:
        target_weights = diag["target_weights_today"]
    elif is_haa:
        target_weights = diag["target_weights_today"]
    else:
        alloc_map = normalize_allocations(strat_cfg["allocations"])
        if is_continuous:
            target_weights = blend_weights(
                alloc_map.get("Calm Bull", {}),
                alloc_map.get("Safe Assets", {}),
                target_w_today,
            )
        else:
            target_weights = alloc_map.get(target_today, {})

    hdr_w1, hdr_w2 = st.columns([1.8, 1.4])
    with hdr_w1:
        st.subheader("What to Own Today")
    with hdr_w2:
        whole_shares_only = st.checkbox(
            "Whole Shares Only (No Fractional ETFs / Show Leftover Cash)",
            value=bool(st.session_state.get("whole_shares_only", False)),
            key="simple_whole_shares_toggle",
            help="Turn on if your brokerage does not support fractional ETF shares. Rounds shares down so your orders stay within your balance.",
        )
        st.session_state["whole_shares_only"] = bool(whole_shares_only)

    etf_rows = []
    used_finnhub = False
    total_actual_cost = 0.0
    all_prices_ok = True
    for tkr, w in sorted(target_weights.items(), key=lambda kv: (-kv[1], kv[0])):
        if abs(w) <= 1e-6:
            continue
        px, px_src = latest_ticker_price(tkr, prices_df, live_quotes)
        if px_src == "Finnhub Live":
            used_finnhub = True
        tgt_dlr = acct_val * w
        if px and px > 0:
            if whole_shares_only:
                sh_int = int(math.floor(tgt_dlr / px))
                act_cost = float(sh_int) * px
                total_actual_cost += act_cost
                etf_rows.append(
                    {
                        "Ticker": tkr,
                        "What It Is": _describe_etf_plain(tkr),
                        "Split (%)": f"{w * 100.0:.1f}%",
                        "Whole Shares": f"{sh_int:,d}",
                        "Est. Order Cost ($)": f"${act_cost:,.2f}",
                        "Latest Price ($)": f"${px:,.2f}",
                    }
                )
            else:
                tgt_sh = tgt_dlr / px
                total_actual_cost += tgt_dlr
                etf_rows.append(
                    {
                        "Ticker": tkr,
                        "What It Is": _describe_etf_plain(tkr),
                        "Split (%)": f"{w * 100.0:.1f}%",
                        "Target Amount ($)": f"${tgt_dlr:,.2f}",
                        "Est. Shares": f"{tgt_sh:,.2f}",
                        "Latest Price ($)": f"${px:,.2f}",
                    }
                )
        else:
            all_prices_ok = False
            etf_rows.append(
                {
                    "Ticker": tkr,
                    "What It Is": _describe_etf_plain(tkr),
                    "Split (%)": f"{w * 100.0:.1f}%",
                    ("Whole Shares" if whole_shares_only else "Target Amount ($)"): "-",
                    ("Est. Order Cost ($)" if whole_shares_only else "Est. Shares"): "-",
                    "Latest Price ($)": "-",
                }
            )

    if etf_rows:
        st.dataframe(pd.DataFrame(etf_rows), width="stretch", hide_index=True)
        if whole_shares_only and all_prices_ok:
            leftover_cash = max(0.0, acct_val - total_actual_cost)
            leftover_pct = (leftover_cash / acct_val * 100.0) if acct_val > 0 else 0.0
            st.info(
                f"**Whole-Share Cash Buffer:** Estimated order total is **${total_actual_cost:,.2f}**, "
                f"leaving **${leftover_cash:,.2f} ({leftover_pct:.1f}%)** safely uninvested in cash so limit orders clear cleanly."
            )
    else:
        st.info("No target funds configured for today's mode.")

    if used_finnhub and include_intraday:
        src_note = (
            f"Intraday Preview ON: Finnhub live quotes are appended as today's provisional bar (latest signal bar: {latest_date_str}) "
            "and feed both the live signal / Rule 8 trigger and the share-count divider."
        )
    elif used_finnhub:
        src_note = (
            f"Intraday Signal OFF: Target weights come strictly from official daily market closes through {latest_date_str}; "
            "Finnhub live quotes are used only to divide dollars into current share counts."
        )
    else:
        src_note = (
            f"Prices reflect official daily market closes through {latest_date_str} "
            + ("(Tiingo API / Uploaded CSV)." if __import__("config_data").is_cloud_mode() else "(Yahoo Finance / Local DB).")
        )
    st.caption(src_note)

    # Plain-English Historical Track Record: Average Yearly Growth + Worst Historical Drop Card
    bt_simple = run_backtest(prices_df, fetch_strat_cfg, include_sleeves=False)
    drop_summary = _compute_worst_drop_summary(bt_simple, acct_val)
    if drop_summary:
        st.markdown("#### Hypothetical Backtest Reality Check (Simulated Growth & Rough Patches)")
        v_tk_ph = diag.get("v106_tier_key") if is_v106_mode(engine_mode) else None
        ph_info = V106_POST_HAIRCUT_META.get(v_tk_ph) if v_tk_ph else None
        if ph_info:
            hm1, hm2, hm3, hm4 = st.columns(4)
        else:
            hm1, hm2, hm3 = st.columns(3)
        hm1.metric(
            "Simulated Backtest CAGR",
            f"{drop_summary['cagr_pct']:.1f}% / yr",
            delta=f"Hypothetical {drop_summary['start_year']}-{drop_summary['end_year']} (5 bps)",
            delta_color="off",
        )
        if ph_info:
            hm2.metric(
                "Realistic Post-Haircut Est.",
                f"{ph_info['emp_5020_cagr']:.1f}% / yr",
                delta=f"Conservative: {ph_info['cons_hl_cagr']:.1f}% | SD-40: {ph_info['sd40_27y_cagr']:.1f}%",
                delta_color="off",
            )
            c_dd, c_rec = hm3, hm4
        else:
            c_dd, c_rec = hm2, hm3
        c_dd.metric(
            "Worst Simulated Drop",
            f"{drop_summary['max_dd_pct']:.1f}%",
            delta=(
                f"-${drop_summary['worst_dollars']:,.0f} (1.35x stress DD: {ph_info['stress_dd_135x']:.1f}%)"
                if ph_info
                else f"-${drop_summary['worst_dollars']:,.0f} on ${acct_val:,.0f} ({drop_summary['peak_str']} to {drop_summary['trough_str']})"
            ),
            delta_color="off",
        )
        c_rec.metric(
            "Longest Wait to Recover",
            drop_summary["wait_str"],
            delta="From prior high back to even",
            delta_color="off",
        )
        if ph_info:
            st.caption(
                f"Hypothetical simulated backtest ({drop_summary['start_year']}-{drop_summary['end_year']}: 2000-2015 audited pre-live proxies + "
                "2016-present live ETF closes; never mixed with live trading). Post-Haircut Est. applies the v1.0.6 empirical 50/20 "
                "live-decay haircut (and Conservative Harvey-Liu multiple-testing deflation for M = 10,240 candidates) plus 1.35x drawdown stress. "
                "For educational and informational purposes only; not personalized investment advice."
            )
        else:
            st.caption(
                f"Hypothetical daily-close backtest ({drop_summary['start_year']}-{drop_summary['end_year']}, "
                "including estimated fees and trading costs; never mixed with live trading). "
                "Past simulated results do not guarantee future performance. For educational and informational purposes only."
            )

    # 1-Click Shareable Link & Market-Close Calendar Reminder (.ics)
    st.markdown("#### Save Bookmark Link or Add Check-In Reminder")
    _render_share_and_calendar_bar(
        mode="Simplified",
        strat_key=sel_key,
        strat_name=strat_cfg["name"],
        acct_val=acct_val,
        whole_shares_only=whole_shares_only,
        is_monthly=is_haa,
        key_prefix=f"simple_{sel_key}",
    )

    st.warning(
        "**Canadian Investors:** Avoid standard **Wealthsimple (Core)** for these strategies. "
        "Because these funds trade in US dollars, standard Wealthsimple charges repeated 1.5% currency conversion fees "
        "every time you switch funds (or CA$10/month + tax for a USD account unless you have Premium status), which quickly "
        "drains returns. Use a brokerage with free USD cash holding (such as Questrade or IBKR Canada) instead."
    )
    st.button(
        "Read the Canadian TFSA Brokerage Guide (Opens Expert Tab) ->",
        key="simple_open_ca_guide_btn",
        on_click=_cb_open_canadian_tfsa_guide,
        width="content",
    )


# =============================================================================
# SHARED LIVE ACCOUNT FORM & ORDER TICKET RENDERER
# =============================================================================
def _render_brokerage_csv_importer(
    strat_key: str,
    strat_cfg: Dict,
    all_tickers: List[str],
    prices_df: pd.DataFrame,
    live_quotes: Dict[str, Dict],
) -> None:
    """
    In-memory brokerage positions CSV importer (Upgrade 4).
    Lives outside st.form so upload, multi-account filtering, preview confirmation,
    and 1-click apply work smoothly with zero server-disk persistence.
    """
    with st.expander(
        "Import Current Positions from Brokerage CSV (Fidelity, Vanguard, Questrade, IBKR)",
        expanded=False,
    ):
        st.caption(
            "Upload a Positions / Holdings CSV export to auto-fill your current share counts and account balance "
            "in one click. Parsed strictly in session RAM; never written to disk or sent to any server."
        )
        up_file = st.file_uploader(
            "Upload Brokerage Positions CSV",
            type=["csv"],
            key=f"{strat_key}_broker_pos_csv",
            label_visibility="collapsed",
        )
        if up_file is None:
            return

        raw_bytes = up_file.getvalue()
        parsed = parse_brokerage_positions_csv(raw_bytes, filename=up_file.name)
        if parsed.get("error"):
            st.error(parsed["error"])
            return

        broker_lbl = parsed.get("broker", "Brokerage CSV")
        accounts = parsed.get("accounts", [])
        acct_options = (["All Accounts"] + accounts) if len(accounts) > 1 else (accounts or ["All Accounts"])

        c_a1, c_a2 = st.columns([1.4, 1.6])
        with c_a1:
            sel_acct = st.selectbox(
                "Account in CSV",
                options=acct_options,
                index=0,
                key=f"{strat_key}_csv_imp_acct",
                help="If your brokerage exported multiple accounts in one file, pick the specific IRA / TFSA sleeve here.",
            )
        summary = summarize_imported_positions(
            parsed=parsed,
            selected_account=sel_acct,
            strategy_tickers=all_tickers,
            prices_df=prices_df,
            live_quotes=live_quotes,
        )

        val_modes = [
            f"All Holdings + Cash (${summary['total_account_value']:,.2f})",
            f"Strategy ETFs + Cash (${summary['matched_plus_cash_value']:,.2f})",
            "Keep Current Sleeve Value",
        ]
        with c_a2:
            val_choice = st.selectbox(
                "Update Sleeve Account Value ($)?",
                options=val_modes,
                index=0 if summary["total_account_value"] >= 100.0 else 2,
                key=f"{strat_key}_csv_imp_val_mode",
            )

        st.success(
            f"Detected **{broker_lbl}** | {summary['matched_count']} strategy ETF(s) matched"
            + (f", {summary['other_count']} other holding(s)" if summary["other_count"] > 0 else "")
            + (f", ${summary['cash_value']:,.2f} cash/money market" if summary["cash_value"] > 0 else "")
            + "."
        )
        for w_msg in parsed.get("warnings", [])[:5]:
            st.warning(w_msg)

        if not summary["preview_df"].empty:
            st.dataframe(summary["preview_df"], width="stretch", hide_index=True)

        include_other = st.checkbox(
            "Also import non-strategy holdings into Current Shares (shows SELL deltas to rotate them out)",
            value=False,
            key=f"{strat_key}_csv_imp_inc_other",
        )

        if st.button(
            "Apply Imported Positions to Order Ticket",
            type="primary",
            width="stretch",
            key=f"{strat_key}_csv_imp_apply_btn",
        ):
            live_acct = st.session_state["config"]["strategies"][strat_key]["live_account"]
            new_shares_map = dict(summary["all_shares"] if include_other else summary["matched_shares"])
            # Explicitly zero out strategy tickers not present in the imported account
            for t in all_tickers:
                new_shares_map.setdefault(t, 0.0)
            live_acct["current_shares"] = new_shares_map
            for t, sh_val in new_shares_map.items():
                st.session_state[f"{strat_key}_sh_{t}"] = float(sh_val)

            applied_val_note = ""
            if val_choice == val_modes[0] and summary["total_account_value"] >= 100.0:
                live_acct["account_value"] = round(float(summary["total_account_value"]), 2)
                st.session_state[f"{strat_key}_acct_val"] = live_acct["account_value"]
                applied_val_note = f" and set Sleeve Account Value to ${live_acct['account_value']:,.2f}"
            elif val_choice == val_modes[1] and summary["matched_plus_cash_value"] >= 100.0:
                live_acct["account_value"] = round(float(summary["matched_plus_cash_value"]), 2)
                st.session_state[f"{strat_key}_acct_val"] = live_acct["account_value"]
                applied_val_note = f" and set Sleeve Account Value to ${live_acct['account_value']:,.2f}"

            st.session_state[f"{strat_key}_exec_feedback"] = (
                "success",
                f"Imported positions from {broker_lbl} ({sel_acct}) in session RAM{applied_val_note}.",
            )
            st.rerun()


def _render_live_account_form(
    strat_key: str,
    strat_cfg: Dict,
    all_tickers: List[str],
    is_continuous: bool,
    is_haa: bool,
    target_today: str,
    target_pct_today: float,
) -> None:
    """
    Buffered live account & share-count editor inside st.form with a sticky top-left
    Apply New Settings button so typing multiple share counts never triggers auto-refresh.
    """
    engine_mode = strat_cfg.get("engine_mode", ENGINE_MODES[0])
    active_regs = get_active_regimes(engine_mode)
    held_regime, held_pct, last_reb_dt, acct_val = sync_live_account_state(strat_key, strat_cfg)
    saved_shares = dict(strat_cfg["live_account"].get("current_shares", {}))

    hdr_l, hdr_r = st.columns([3.0, 1.3])
    with hdr_l:
        st.caption(
            "Edit account value, held regime, or share counts below without auto-refresh, "
            "then click Apply New Settings (top-left) to update the alert banner and order ticket."
        )
    with hdr_r:
        exec_lbl = "Mark Rebalance Executed" if is_haa else "Mark Trade Executed Today"
        st.button(
            exec_lbl,
            key=f"{strat_key}_mark_exec_btn",
            on_click=_cb_mark_trade_executed,
            args=(strat_key, target_today, target_pct_today, is_continuous),
            width="stretch",
            help="Updates your held position to today's target, resets the rebalance clock, and saves config.",
        )

    with st.form(key=f"{strat_key}_live_acct_form"):
        top_submit = _render_floating_apply_submit("Apply New Settings")

        c1, c2, c3 = st.columns(3)
        with c1:
            if is_continuous:
                new_held_pct = float(
                    st.number_input(
                        "Risk-On % Currently Held in IRA",
                        min_value=0.0,
                        max_value=100.0,
                        value=float(held_pct),
                        step=5.0,
                        format="%.1f",
                        key=f"{strat_key}_held_risk_on_pct",
                    )
                )
                new_held_regime = held_regime
            else:
                reg_idx = active_regs.index(held_regime) if held_regime in active_regs else 0
                new_held_regime = st.selectbox(
                    "Regime Currently Held in IRA",
                    options=active_regs,
                    index=reg_idx,
                    format_func=lambda r: get_regime_display_label(r, engine_mode),
                    key=f"{strat_key}_held_regime",
                )
                new_held_pct = held_pct
        with c2:
            reb_label = "Last Monthly Rebalance Date" if is_haa else "Last Rebalance / Trade Date"
            new_reb_dt = st.date_input(
                reb_label,
                value=last_reb_dt,
                key=f"{strat_key}_last_reb_dt",
            )
        with c3:
            new_acct_val = float(
                st.number_input(
                    "Sleeve Account Value ($)",
                    min_value=100.0,
                    max_value=100000000.0,
                    value=float(acct_val),
                    step=1000.0,
                    key=f"{strat_key}_acct_val",
                )
            )

        new_shares: Dict[str, float] = dict(saved_shares)
        with st.expander("Optional: Enter Current Share Counts for Exact Buy/Sell Deltas", expanded=False):
            share_cols = st.columns(min(4, max(1, len(all_tickers))))
            for idx, tkr in enumerate(all_tickers):
                with share_cols[idx % len(share_cols)]:
                    val = st.number_input(
                        f"{tkr} Shares Held",
                        min_value=0.0,
                        value=float(saved_shares.get(tkr, 0.0)),
                        step=1.0,
                        format="%.4f",
                        key=f"{strat_key}_sh_{tkr}",
                    )
                    new_shares[tkr] = float(val)

        bot_submit = st.form_submit_button(
            "Apply Account & Share Changes",
            type="primary",
            width="stretch",
        )

    if top_submit or bot_submit:
        live_acct = st.session_state["config"]["strategies"][strat_key]["live_account"]
        live_acct["current_regime"] = str(new_held_regime)
        live_acct["current_risk_on_pct"] = round(float(new_held_pct), 1)
        if isinstance(new_reb_dt, dt.datetime):
            new_reb_dt = new_reb_dt.date()
        live_acct["last_rebalance_date"] = new_reb_dt.isoformat()
        live_acct["account_value"] = float(new_acct_val)
        live_acct["current_shares"] = new_shares
        st.session_state[f"{strat_key}_exec_feedback"] = (
            "success",
            "Applied updated account balance, held position, and share counts.",
        )
        st.rerun()


def _render_order_ticket_table(
    strat_key: str,
    strat_cfg: Dict,
    target_weights: Dict[str, float],
    all_tickers: List[str],
    acct_val: float,
    prices_df: pd.DataFrame,
    live_quotes: Dict[str, Dict],
) -> None:
    live_acct = strat_cfg["live_account"]
    limit_order_tickers = {"RSBT", "GDE", "KMLM", "DBMF", "CTA", "RSST", "RSIT", "RSSB", "EFO", "EET", "URE", "UST", "UBT", "TYD", "CURE", "EDC", "ERX", "FAS", "SOXL", "TECL", "TMF", "TNA", "UDOW", "AGQ", "UGL", "ROM", "UWM", "EDV"}
    ticket_rows = []
    saved_shares = live_acct.get("current_shares", {})

    ws_c1, ws_c2, ws_c3 = st.columns([1.4, 1.0, 1.3])
    with ws_c1:
        whole_only = st.checkbox(
            "Whole Shares Only (No Fractional ETFs)",
            value=bool(st.session_state.get("whole_shares_only", False)),
            key=f"{strat_key}_ticket_whole_shares",
            help="Floors every ETF target to whole integer shares and reports the leftover cash buffer.",
        )
        st.session_state["whole_shares_only"] = bool(whole_only)
    with ws_c2:
        cash_buf_pct = (
            float(
                st.number_input(
                    "Optional Cash Buffer (%)",
                    min_value=0.0,
                    max_value=5.0,
                    value=0.0,
                    step=0.25,
                    format="%.2f",
                    key=f"{strat_key}_ticket_cash_buf",
                    help="Extra cash reserve held back for limit-order fill headroom.",
                )
            )
            if whole_only
            else 0.0
        )
    with ws_c3:
        enable_min_filter = st.checkbox(
            "Minimum-Trade Filter (Ignore Minor Drift)",
            value=bool(live_acct.get("enable_min_trade_filter", False)),
            key=f"{strat_key}_ticket_min_filt_en",
            help="Suppresses small partial drift trims/adds while always allowing full regime exits and brand-new entries.",
        )
        live_acct["enable_min_trade_filter"] = bool(enable_min_filter)

    min_trade_dollars = float(live_acct.get("min_trade_dollars", 250.0))
    min_trade_pct = float(live_acct.get("min_trade_pct", 2.0))
    effective_min_dollars = 0.0
    if enable_min_filter:
        mf1, mf2, mf3 = st.columns([1.0, 1.0, 1.8])
        with mf1:
            min_trade_dollars = float(
                st.number_input(
                    "Min Trade Floor ($)",
                    min_value=0.0,
                    max_value=1000000.0,
                    value=min_trade_dollars,
                    step=50.0,
                    format="%.0f",
                    key=f"{strat_key}_ticket_min_dlr",
                )
            )
            live_acct["min_trade_dollars"] = min_trade_dollars
        with mf2:
            min_trade_pct = float(
                st.number_input(
                    "Min Trade Floor (% of Sleeve)",
                    min_value=0.0,
                    max_value=25.0,
                    value=min_trade_pct,
                    step=0.5,
                    format="%.1f",
                    key=f"{strat_key}_ticket_min_pct",
                )
            )
            live_acct["min_trade_pct"] = min_trade_pct
        effective_min_dollars = max(min_trade_dollars, acct_val * (min_trade_pct / 100.0))
        with mf3:
            st.write("")
            st.caption(
                f"Active cutoff: **${effective_min_dollars:,.0f}** (max of ${min_trade_dollars:,.0f} or "
                f"{min_trade_pct:.1f}% of ${acct_val:,.0f}). Full exits and brand-new entries are never filtered."
            )

    investable_val = acct_val * (1.0 - cash_buf_pct / 100.0)
    total_allocated_val = 0.0
    all_px_ok = True
    filtered_count = 0

    for tkr in all_tickers:
        tgt_w = target_weights.get(tkr, 0.0)
        curr_sh = float(saved_shares.get(tkr, 0.0))
        if tgt_w == 0.0 and curr_sh == 0.0:
            continue

        px, px_src = latest_ticker_price(tkr, prices_df, live_quotes)
        raw_tgt_dollars = investable_val * tgt_w
        if px and px > 0:
            if whole_only:
                tgt_shares = float(math.floor(raw_tgt_dollars / px))
                tgt_dollars = tgt_shares * px
                delta_shares = float(round(tgt_shares - curr_sh)) if abs(curr_sh - round(curr_sh)) < 1e-6 else (tgt_shares - curr_sh)
            else:
                tgt_shares = raw_tgt_dollars / px
                tgt_dollars = raw_tgt_dollars
                delta_shares = tgt_shares - curr_sh
            total_allocated_val += tgt_dollars
            delta_dollars = delta_shares * px
        else:
            all_px_ok = False
            tgt_shares = np.nan
            tgt_dollars = raw_tgt_dollars
            delta_shares = np.nan
            delta_dollars = np.nan

        order_guidance = (
            "Midpoint Limit (10:00 AM - 3:45 PM ET)"
            if tkr in limit_order_tickers
            else "Limit at Midpoint or Marketable Limit"
        )

        thresh = 0.5 if whole_only else 0.01
        is_full_exit = (tgt_w <= 1e-9) and (curr_sh > thresh)
        is_new_entry = (curr_sh <= 1e-9) and (tgt_w > 1e-9)

        if pd.isna(delta_shares):
            action = "CHECK QUOTE"
        elif delta_shares > thresh:
            action = "BUY"
        elif delta_shares < -thresh:
            action = "SELL"
        else:
            action = "HOLD"

        if (
            enable_min_filter
            and action in ("BUY", "SELL")
            and (not is_full_exit)
            and (not is_new_entry)
            and pd.notna(delta_dollars)
            and abs(delta_dollars) < effective_min_dollars
        ):
            filtered_count += 1
            action = "SKIP (< MIN)"
            order_guidance = f"Filtered minor drift (${abs(delta_dollars):,.0f} < ${effective_min_dollars:,.0f} min)"
        elif is_full_exit and enable_min_filter:
            order_guidance = f"Full exit (exempt from filter) | {order_guidance}"
        elif is_new_entry and enable_min_filter:
            order_guidance = f"New entry (exempt from filter) | {order_guidance}"

        ticket_rows.append(
            {
                "Ticker": tkr,
                "Target Weight (%)": round(tgt_w * 100.0, 2),
                "Ref Price ($)": round(px, 2) if px else np.nan,
                "Price Source": px_src,
                "Target Value ($)": round(tgt_dollars, 2),
                "Target Shares": round(tgt_shares, 0 if whole_only else 3) if pd.notna(tgt_shares) else np.nan,
                "Current Shares": round(curr_sh, 3),
                "Trade Action": action,
                "Share Delta": round(delta_shares, 0 if whole_only else 3) if pd.notna(delta_shares) else np.nan,
                "Est. Trade ($)": round(delta_dollars, 2) if pd.notna(delta_dollars) else np.nan,
                "Execution Note": order_guidance,
            }
        )

    if ticket_rows:
        ticket_df = pd.DataFrame(ticket_rows)
        st.dataframe(style_order_ticket(ticket_df), width="stretch", hide_index=True)
        if enable_min_filter and filtered_count > 0:
            st.info(
                f"Minimum-Trade Filter suppressed **{filtered_count}** minor partial drift trade(s) under "
                f"**${effective_min_dollars:,.0f}** (marked `SKIP (< MIN)`). Full exits and new entries remain active."
            )
        if whole_only and all_px_ok:
            rem_cash = max(0.0, acct_val - total_allocated_val)
            rem_pct = (rem_cash / acct_val * 100.0) if acct_val > 0 else 0.0
            st.info(
                f"Whole-Share Ticket Total: **${total_allocated_val:,.2f}** | "
                f"Leftover Cash Buffer Kept in Account: **${rem_cash:,.2f} ({rem_pct:.2f}%)**"
            )
        st.download_button(
            label="Download Order Ticket (CSV)",
            data=ticket_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{strat_key}_order_ticket_{dt.date.today().isoformat()}.csv",
            mime="text/csv",
            key=f"{strat_key}_dl_ticket",
        )
    else:
        st.info("No active target holdings configured for this regime.")

    st.divider()
    _render_share_and_calendar_bar(
        mode="Expert",
        strat_key=strat_key,
        strat_name=strat_cfg["name"],
        acct_val=acct_val,
        whole_shares_only=whole_only,
        is_monthly=is_monthly_rotation_mode(strat_cfg.get("engine_mode", ENGINE_MODES[0])),
        key_prefix=f"exp_{strat_key}",
    )


# =============================================================================
# LIVE MONITOR VIEW (VOLATILITY LADDERS + HAA)
# =============================================================================
def _regime_badge_html(regime: str, engine_mode: str = "") -> str:
    cls_map = {
        "Ultra-Calm": "badge-ultra",
        "Calm Bull": "badge-calm",
        "Volatile Bull": "badge-volatile",
        "Safe Assets": "badge-safe",
    }
    disp = get_regime_display_label(regime, engine_mode) if engine_mode else regime
    return f'<span class="regime-badge {cls_map.get(regime, "badge-safe")}">{disp}</span>'


def _simplified_explainer(regime: str, engine_mode: str, risk_on_pct: float) -> str:
    if engine_mode == "Continuous Inverse-Vol (Moreira & Muir)":
        return (
            f"Continuous Volatility Scaling blends your growth sleeve ({risk_on_pct:.0f}%) with "
            f"Safe Assets ({100.0 - risk_on_pct:.0f}%). When daily swings quiet down, exposure scales up smoothly; "
            "when swings heat up, exposure steps down without relying on one rigid cliff."
        )
    if regime == "Ultra-Calm":
        return (
            "Daily market swings are unusually quiet (the lowest volatility quintile). "
            "The strategy shifts into its highest growth gear."
        )
    if regime == "Calm Bull":
        return (
            "Market swings are calm and well below crisis levels. "
            "The strategy holds its primary growth allocation."
        )
    if regime == "Volatile Bull":
        return (
            "Daily swings have heated up into bumpy territory without reaching full panic. "
            "The strategy steps down to half risk-on positioning."
        )
    return (
        "Market swings have crossed into storm territory. "
        "The strategy steps out of stocks and shifts into Safe Assets."
    )


def _render_haa_live_monitor(
    strat_key: str,
    strat_cfg: Dict,
    prices_df: pd.DataFrame,
    live_quotes: Dict[str, Dict],
    ui_mode: str,
    sig_df: pd.DataFrame,
    diag: Dict,
) -> None:
    engine_mode = strat_cfg["engine_mode"]
    held_regime, _, last_reb_dt, acct_val = sync_live_account_state(strat_key, strat_cfg)
    last_me_dt = diag["last_month_end_date"].date()
    latest_date_str = diag["latest_date"].strftime("%Y-%m-%d")
    target_today = diag["delayed_regime_latest"]
    active_str = diag["active_holdings_str"]
    prov_str = diag["provisional_holdings_str"]
    pending_me = bool(diag.get("pending_month_end_execution", False))
    rebalance_due = (last_reb_dt < last_me_dt) or (held_regime != target_today)

    feedback = st.session_state.pop(f"{strat_key}_exec_feedback", None)
    if feedback:
        level, text = feedback
        st.success(text) if level == "success" else st.error(text)

    if pending_me:
        st.markdown(
            f"""
            <div class="alert-pending">
                <h3 style="margin:0 0 6px 0;">MONTH-END REBALANCE PENDING NEXT TRADING DAY ({last_me_dt.isoformat()})</h3>
                <p style="margin:0; font-size:1.02rem;">
                    Month-end 13612U scores are finalized. Next-session target allocation: <strong>{prov_str}</strong>.
                    Execute midpoint limit orders between 10:00 AM and 3:45 PM ET on the next market day.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif rebalance_due:
        st.markdown(
            f"""
            <div class="alert-trade">
                <h3 style="margin:0 0 6px 0;">MONTHLY HAA REBALANCE DUE (Month-End Signal: {last_me_dt.isoformat()})</h3>
                <p style="margin:0; font-size:1.02rem;">
                    Your last logged rebalance ({last_reb_dt.isoformat()}) predates the completed {last_me_dt.isoformat()} signal.
                    Active target portfolio: <strong>{active_str}</strong> ({_regime_badge_html(target_today, engine_mode)}).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="alert-hold">
                <h3 style="margin:0 0 6px 0;">HOLD CURRENT MONTH'S HAA ALLOCATION (NO TRADE TODAY)</h3>
                <p style="margin:0; font-size:1.02rem;">
                    Active holdings through next month-end: <strong>{active_str}</strong>.
                    Last completed month-end signal: {last_me_dt.isoformat()} | Latest data: {latest_date_str}.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.button(
        "Configure HAA Universe, Leverage Mode & Backtest ->",
        key=f"{strat_key}_haa_jump_cfg",
        on_click=_cb_jump_to_allocations,
        args=(strat_key, target_today),
        width="stretch",
    )

    st.subheader(f"{engine_mode} Live Dashboard ({diag['leverage_mode']})")
    st.caption(
        f"Canary: {diag['canary_ticker']} | Score: {diag['vol_estimator']} | "
        f"Effective Gross Exposure: {diag['effective_gross_exposure']:.2f}x | Latest Bar: {latest_date_str}"
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        f"Month-End Canary ({diag['canary_ticker']})",
        "RISK-ON" if diag["canary_risk_on_month_end"] else "RISK-OFF",
        delta=f"Score: {diag['canary_score_month_end']:+.2f}% ({last_me_dt.isoformat()})",
        delta_color="off",
    )
    k2.metric(
        "Mid-Month Provisional Canary",
        "RISK-ON" if diag["canary_risk_on_latest"] else "RISK-OFF",
        delta=f"Live Score: {diag['canary_score_latest']:+.2f}% ({latest_date_str})",
        delta_color="off",
    )
    k3.metric(
        "Active Risk-On Weight",
        f"{diag['mm_delayed_w_latest'] * 100.0:.0f}%",
        delta=f"Best Defensive: {diag['best_defensive_month_end']}",
        delta_color="off",
    )
    k4.metric(
        "Gross Exposure",
        f"{diag['effective_gross_exposure']:.2f}x",
        delta=f"Streak: {diag['days_in_regime']}d in {get_regime_display_label(target_today, engine_mode)}",
        delta_color="off",
    )

    cc_m = diag.get("credit_canary_mode", "Off")
    use_v = bool(diag.get("use_ief_shy_veto", False))
    if cc_m != "Off" or use_v:
        mf_cols = st.columns(2)
        if cc_m != "Off":
            cc_sc = diag.get("credit_canary_score_latest", np.nan)
            cc_ok = diag.get("credit_canary_pass_latest", True)
            mf_cols[0].metric(
                f"HYG/IEF Credit Canary ({cc_m.split(' ')[0]})",
                "PASS (Risk-On OK)" if cc_ok else "TRIPPED (Risk-Off)",
                delta=f"Score: {cc_sc:+.2f}%" if pd.notna(cc_sc) else "Active",
                delta_color="off",
            )
        if use_v:
            dv_sc = diag.get("ief_shy_score_latest", np.nan)
            dv_ok = diag.get("ief_shy_pass_latest", True)
            mf_cols[1 if cc_m != "Off" else 0].metric(
                "IEF/SHY Rate Trend Veto",
                "BONDS ALLOWED" if dv_ok else "DURATION VETOED",
                delta=f"Spread vs SMA/6M: {dv_sc:+.2f}%" if pd.notna(dv_sc) else "Active",
                delta_color="off",
            )

    if diag.get("is_provisional_mid_month") and prov_str != active_str:
        st.info(
            f"Mid-Month Preview (not actionable until month-end close): If the month ended on {latest_date_str}, "
            f"HAA would rotate from [{active_str}] to [{prov_str}]."
        )

    tab_prov, tab_me = st.tabs(
        [
            f"Live Mid-Month 13612U Scores ({latest_date_str})",
            f"Last Completed Month-End Scores ({last_me_dt.isoformat()})",
        ]
    )
    with tab_prov:
        st.dataframe(diag["haa_scores_latest_df"], width="stretch", hide_index=True)
    with tab_me:
        st.dataframe(diag["haa_scores_month_end_df"], width="stretch", hide_index=True)

    if ui_mode == "Expert":
        with st.expander("HAA Canary Momentum & Risk-On History Chart", expanded=True):
            lb_days = st.slider(
                "Chart Lookback (Trading Days)",
                min_value=126,
                max_value=1260,
                value=504,
                step=63,
                key=f"{strat_key}_haa_chart_lb",
            )
            st.plotly_chart(
                build_haa_signal_chart(sig_df, diag["canary_ticker"], lb_days),
                width="stretch",
            )

    st.divider()
    st.subheader("Live Portfolio Tracker & Brokerage Order Calculator")

    if diag["leverage_mode"] == "Synthetic Target Leverage (Daily Reset - Financing)" and diag["target_leverage"] != 1.0:
        st.warning(
            f"Note: Synthetic Target Leverage ({diag['target_leverage']:.2f}x) models daily-reset leverage with borrowing drag "
            "for backtesting. The order ticket below prints 100% notional weights on the underlying 1x ETFs; for live IRA "
            "execution with leverage, switch Leverage Mode to '2x Leveraged ETF Mapping (Auto-Swap)' or use Return-Stacked presets (RSST/RSSB/RSBT)."
        )

    haa_cfg = diag["_haa_cfg"]
    target_weights = diag["target_weights_today"]
    all_haa_tickers = sorted(
        set(target_weights.keys())
        | set(diag.get("pending_weights_next", {}).keys())
        | {r["ticker"] for r in haa_cfg["offensive_universe"]}
        | ({r["lev2x_ticker"] for r in haa_cfg["offensive_universe"]} if haa_cfg["leverage_mode"] == "2x Leveraged ETF Mapping (Auto-Swap)" else set())
        | {r["ticker"] for r in haa_cfg["defensive_universe"]}
        | ({haa_cfg["cash_floor_ticker"]} if haa_cfg.get("cash_floor_pct", 0.0) > 0 else set())
        | ({haa_cfg["ief_shy_veto_fallback"]} if haa_cfg.get("use_ief_shy_veto", False) else set())
        | set(strat_cfg["live_account"].get("current_shares", {}).keys())
    )
    _render_brokerage_csv_importer(
        strat_key=strat_key,
        strat_cfg=strat_cfg,
        all_tickers=all_haa_tickers,
        prices_df=prices_df,
        live_quotes=live_quotes,
    )
    _render_live_account_form(
        strat_key=strat_key,
        strat_cfg=strat_cfg,
        all_tickers=all_haa_tickers,
        is_continuous=False,
        is_haa=True,
        target_today=target_today,
        target_pct_today=diag["mm_delayed_w_latest"] * 100.0,
    )
    _render_order_ticket_table(
        strat_key=strat_key,
        strat_cfg=strat_cfg,
        target_weights=target_weights,
        all_tickers=all_haa_tickers,
        acct_val=acct_val,
        prices_df=prices_df,
        live_quotes=live_quotes,
    )


def _render_vol_trigger_and_rolloff_panel(
    strat_key: str,
    strat_cfg: Dict,
    sig_df: pd.DataFrame,
    diag: Dict,
) -> None:
    """
    Expert-mode Next-Day Trigger & Roll-Off Calculator + Custom X-Day Downside Semivariance Heat Check (Upgrade 2).
    """
    engine_mode = strat_cfg.get("engine_mode", ENGINE_MODES[0])
    if is_haa_mode(engine_mode) or is_v106_mode(engine_mode) or engine_mode == "Trend-Only SMA / Dual-SMA Switch":
        return

    sig_cfg = strat_cfg.get("signals", {})
    default_win = (
        int(sig_cfg.get("mm_vol_days", 22))
        if engine_mode == "Continuous Inverse-Vol (Moreira & Muir)"
        else int(sig_cfg.get("s4_vol_days", 20))
    )
    default_x = max(2, default_win - 1)

    with st.expander(
        "Next-Day Trigger, Calm Roll-Off Countdown & Custom X-Day Downside Semivariance",
        expanded=True,
    ):
        top_l, top_r = st.columns([2.2, 1.0])
        with top_l:
            st.caption(
                "Computes the exact single-day return drop needed tomorrow to trip the active gate, projects "
                "how volatility cools as old selloff days roll out of the window, and lets you inspect any "
                "trailing X-day Downside Semivariance heat check."
            )
        with top_r:
            custom_x = int(
                st.number_input(
                    "Custom Heat-Check Window X (Days)",
                    min_value=2,
                    max_value=60,
                    value=default_x,
                    step=1,
                    key=f"{strat_key}_custom_down_x",
                    help=(
                        f"X = {default_win - 1} shows the exact remaining {default_win - 1}-day base entering tomorrow's "
                        f"{default_win}-day calculation. Shorter windows (5-15d) are a short-term heat check, not the live gate."
                    ),
                )
            )

        trig = compute_vol_trigger_and_rolloff(
            sig_df=sig_df,
            diag=diag,
            strat_cfg=strat_cfg,
            custom_lookback_days=custom_x,
            projection_days=5,
        )
        if not trig.get("supported"):
            st.caption("Insufficient history to compute trigger proximity diagnostics.")
            return

        pg = trig["primary_gate"]
        cur_v = pg["current_vol"]
        flat_v = pg["vol_if_flat"]
        drop_req = pg["drop_to_flip_pct"]
        flip_v = pg["flip_vol"]
        p_win = int(pg["window"])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            f"{pg['name']} ({'EWMA' if trig['is_ewma'] else f'{p_win}d'})",
            f"{cur_v:.2f}%" if np.isfinite(cur_v) else "-",
            delta=f"Flip line: {flip_v:.1f}%",
            delta_color="off",
        )
        flat_delta = (flat_v - cur_v) if (np.isfinite(flat_v) and np.isfinite(cur_v)) else np.nan
        m2.metric(
            "Tomorrow If Flat / Up (0%+)",
            f"{flat_v:.2f}%" if np.isfinite(flat_v) else "-",
            delta=f"{flat_delta:+.2f} pts from roll-off" if np.isfinite(flat_delta) else "",
            delta_color="off",
        )
        if pg["is_calm"]:
            if drop_req is None:
                drop_disp = "> -50%"
                drop_note = "Far from breaching gate"
            elif abs(drop_req) < 1e-6:
                drop_disp = "0.00%"
                drop_note = "Breaches even on flat day"
            else:
                drop_disp = f"{drop_req:.2f}%"
                drop_note = f"{diag['basis_label']} 1-day drop to flip"
            m3.metric("Tomorrow's Drop to Trip", drop_disp, delta=drop_note, delta_color="off")
        else:
            re_day = trig.get("first_reentry_day")
            if re_day is not None:
                m3.metric(
                    "Earliest Calm Re-Entry",
                    f"Day +{re_day}",
                    delta=f"If flat/up (< {flip_v:.1f}%)",
                    delta_color="off",
                )
            else:
                m3.metric(
                    "Earliest Calm Re-Entry",
                    f"> Day +{len(trig['rolloff_df'])}",
                    delta="Needs deeper roll-off",
                    delta_color="off",
                )

        m4.metric(
            f"Trailing {trig['custom_x_days']}d Downside Semivar",
            f"{trig['custom_x_downside_vol']:.2f}%",
            delta=f"{trig['custom_x_red_days']} red days (worst {trig['custom_x_worst_ret_pct']:.2f}% on {trig['custom_x_worst_date']})",
            delta_color="off",
        )

        if trig["custom_x_days"] == p_win - 1 and (not trig["is_ewma"]):
            st.caption(
                f"Trailing {trig['custom_x_days']}d Downside Semivariance isolates the exact {p_win - 1} sessions "
                f"that remain inside tomorrow's {p_win}-day window after today's oldest bar rolls off."
            )
        else:
            st.caption(
                f"Heat-check note: Trailing {trig['custom_x_days']}d Downside Semivariance ({trig['custom_x_downside_vol']:.2f}%) "
                f"is a short-term / custom horizon heat check; your live switch is governed by the {p_win}-day {trig['vol_estimator']} gate."
            )

        t_ro, t_red, t_gates = st.tabs(
            [
                "Calm Roll-Off Countdown",
                f"Red Days Inside Active {p_win}d Window ({len(trig['window_red_days_df'])})",
                f"All Active Gates ({len(trig['gates_df'])})",
            ]
        )
        with t_ro:
            st.dataframe(trig["rolloff_df"], width="stretch", hide_index=True)
        with t_red:
            if not trig["window_red_days_df"].empty:
                st.dataframe(trig["window_red_days_df"], width="stretch", hide_index=True)
            else:
                st.info(f"Zero negative return days in the trailing {p_win} trading sessions.")
        with t_gates:
            st.dataframe(trig["gates_df"], width="stretch", hide_index=True)


def render_live_monitor_section(
    strat_key: str,
    strat_cfg: Dict,
    prices_df: pd.DataFrame,
    live_quotes: Dict[str, Dict],
    ui_mode: str,
) -> None:
    sig_df, diag = evaluate_signals(prices_df, strat_cfg)
    if diag.get("error"):
        st.error(diag["error"])
        return
    if "latest_date" not in diag:
        st.warning("Not enough price history to calculate signals yet.")
        return

    engine_mode = strat_cfg.get("engine_mode", ENGINE_MODES[0])
    if is_haa_mode(engine_mode):
        _render_haa_live_monitor(
            strat_key=strat_key,
            strat_cfg=strat_cfg,
            prices_df=prices_df,
            live_quotes=live_quotes,
            ui_mode=ui_mode,
            sig_df=sig_df,
            diag=diag,
        )
        return

    is_continuous = engine_mode in ("Continuous Inverse-Vol (Moreira & Muir)", "Continuous Inverse-Vol Risk Budgeter (CIV-RBE)")
    active_regs = get_active_regimes(engine_mode)

    held_regime, held_pct, last_reb_dt, acct_val = sync_live_account_state(strat_key, strat_cfg)

    target_today = diag["delayed_regime_latest"]
    pending_next = diag["raw_regime_latest"]
    latest_date_str = diag["latest_date"].strftime("%Y-%m-%d")
    target_w_today = float(diag["mm_delayed_w_latest"])
    pending_w_next = float(diag["mm_raw_w_latest"])
    target_pct_today = round(target_w_today * 100.0, 1)
    pending_pct_next = round(pending_w_next * 100.0, 1)
    deadband_pct = float(strat_cfg["signals"].get("mm_deadband_pct", 15.0))

    if is_v106_mode(engine_mode) and diag.get("v106_feed_halt", False):
        st.error(
            "**FEED INTEGRITY HALT: DO NOT REBALANCE OR EXECUTE TRADES.** "
            "One or more v1.0.6 ETFs failed the missing/stale/split-spike (>40% 1D) check:\n\n- "
            + "\n- ".join(diag.get("v106_feed_alerts", []))
        )

    feedback = st.session_state.pop(f"{strat_key}_exec_feedback", None)
    if feedback:
        level, text = feedback
        st.success(text) if level == "success" else st.error(text)

    if is_continuous:
        needs_trade_today = (
            abs(held_pct - target_pct_today) >= deadband_pct
            or (target_pct_today == 0.0 and held_pct > 0.5)
            or (target_pct_today == 100.0 and held_pct < 99.5 and (100.0 - held_pct) >= deadband_pct * 0.5)
        )
        pending_tomorrow = abs(pending_pct_next - target_pct_today) >= 0.5

        if needs_trade_today:
            st.markdown(
                f"""
                <div class="alert-trade">
                    <h3 style="margin:0 0 6px 0;">TRADE REQUIRED TODAY ({latest_date_str})</h3>
                    <p style="margin:0; font-size:1.03rem;">
                        Adjust Risk-On weight from <strong>{held_pct:.0f}%</strong> to
                        <strong>{target_pct_today:.0f}%</strong> (Safe Assets: <strong>{100.0 - target_pct_today:.0f}%</strong>).
                        Confirmed after execution delay. Place midpoint limit orders between 10:00 AM and 3:45 PM ET.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.button(
                "Inspect Calm Bull & Safe Assets Component ETFs ->",
                key=f"{strat_key}_jump_mm_trade_btn",
                on_click=_cb_jump_to_allocations,
                args=(strat_key, "Calm Bull"),
                type="primary",
                width="stretch",
            )
        elif pending_tomorrow:
            st.markdown(
                f"""
                <div class="alert-pending">
                    <h3 style="margin:0 0 6px 0;">HEADS UP: WEIGHT ADJUSTMENT PENDING NEXT TRADING DAY</h3>
                    <p style="margin:0; font-size:1.03rem;">
                        Hold <strong>{held_pct:.0f}% Risk-On</strong> today. Based on {latest_date_str},
                        target weight crossed its deadband to <strong>{pending_pct_next:.0f}% Risk-On</strong>.
                        If this holds at close, rebalance tomorrow.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.button(
                "View Risk-On & Safe Assets ETFs ->",
                key=f"{strat_key}_jump_mm_pend_btn",
                on_click=_cb_jump_to_allocations,
                args=(strat_key, "Calm Bull"),
                width="stretch",
            )
        else:
            st.markdown(
                f"""
                <div class="alert-hold">
                    <h3 style="margin:0 0 6px 0;">HOLD CURRENT ALLOCATION (NO TRADE TODAY)</h3>
                    <p style="margin:0; font-size:1.03rem;">
                        Stay at <strong>{held_pct:.0f}% Risk-On</strong> / <strong>{100.0 - held_pct:.0f}% Safe Assets</strong>.
                        Target today: <strong>{target_pct_today:.0f}%</strong> (within {deadband_pct:.0f}% deadband as of {latest_date_str}).
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.button(
                "View Component ETFs in Regime Allocations ->",
                key=f"{strat_key}_jump_mm_hold_btn",
                on_click=_cb_jump_to_allocations,
                args=(strat_key, "Calm Bull"),
                width="stretch",
            )
    else:
        if held_regime != target_today:
            st.markdown(
                f"""
                <div class="alert-trade">
                    <h3 style="margin:0 0 6px 0;">TRADE REQUIRED TODAY ({latest_date_str})</h3>
                    <p style="margin:0; font-size:1.03rem;">
                        Switch your portfolio from {_regime_badge_html(held_regime, engine_mode)}
                        to {_regime_badge_html(target_today, engine_mode)}.
                        Signals confirmed after execution delay. Place midpoint limit orders between 10:00 AM and 3:45 PM ET.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            b1, b2 = st.columns(2)
            with b1:
                st.button(
                    f"Switch to {get_regime_display_label(target_today, engine_mode)}: View Target ETFs ->",
                    key=f"{strat_key}_jump_target_btn",
                    on_click=_cb_jump_to_allocations,
                    args=(strat_key, target_today),
                    type="primary",
                    width="stretch",
                )
            with b2:
                st.button(
                    f"Compare Held {get_regime_display_label(held_regime, engine_mode)} ETFs ->",
                    key=f"{strat_key}_jump_held_btn",
                    on_click=_cb_jump_to_allocations,
                    args=(strat_key, held_regime),
                    width="stretch",
                )
        elif pending_next != target_today:
            st.markdown(
                f"""
                <div class="alert-pending">
                    <h3 style="margin:0 0 6px 0;">HEADS UP: REGIME SHIFT PENDING NEXT TRADING DAY</h3>
                    <p style="margin:0; font-size:1.03rem;">
                        Stay in {_regime_badge_html(held_regime, engine_mode)} today. As of {latest_date_str},
                        signals crossed into {_regime_badge_html(pending_next, engine_mode)}.
                        Prepare to trade on the next market day if this holds through close.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            b1, b2 = st.columns(2)
            with b1:
                st.button(
                    f"Stay in {get_regime_display_label(held_regime, engine_mode)}: View ETFs ->",
                    key=f"{strat_key}_jump_stay_pend_btn",
                    on_click=_cb_jump_to_allocations,
                    args=(strat_key, held_regime),
                    width="stretch",
                )
            with b2:
                st.button(
                    f"Preview {get_regime_display_label(pending_next, engine_mode)} ETFs ->",
                    key=f"{strat_key}_jump_prev_btn",
                    on_click=_cb_jump_to_allocations,
                    args=(strat_key, pending_next),
                    type="primary",
                    width="stretch",
                )
        else:
            st.markdown(
                f"""
                <div class="alert-hold">
                    <h3 style="margin:0 0 6px 0;">HOLD CURRENT POSITION (NO TRADE TODAY)</h3>
                    <p style="margin:0; font-size:1.03rem;">
                        Stay in {_regime_badge_html(held_regime, engine_mode)}. Latest data evaluated: {latest_date_str}.
                        Your held regime matches today's target.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.button(
                f"Stay in {get_regime_display_label(held_regime, engine_mode)}: View ETFs in Regime Allocations ->",
                key=f"{strat_key}_jump_hold_btn",
                on_click=_cb_jump_to_allocations,
                args=(strat_key, held_regime),
                width="stretch",
            )

    days_since_reb = (dt.date.today() - last_reb_dt).days
    if days_since_reb >= 90 and (is_continuous or held_regime == target_today):
        st.warning(
            f"Quarterly Fallback Rebalance Due: {days_since_reb} calendar days have passed since "
            f"your last rebalance on {last_reb_dt.isoformat()}. Reset holdings back to target weights."
        )

    st.subheader(f"Live Market Signal Dashboard ({engine_mode})")
    vix_tag = " | VIX/VIX3M Assist: ON" if diag.get("use_vix_overlay") else ""
    st.caption(
        f"Signal Basis: {diag['basis_label']} | Estimator: {diag['vol_estimator']}{vix_tag} | Latest: {latest_date_str}"
    )

    if ui_mode == "Simplified":
        st.info(_simplified_explainer(target_today, engine_mode, target_pct_today))
        c1, c2, c3 = st.columns(3)
        vol_now = diag["latest_vol_mm"] if is_continuous else diag["latest_vol_s4"]
        with c1:
            if is_continuous:
                chop_label = "Calm Seas" if target_pct_today >= 80 else ("Moderate Chop" if target_pct_today >= 45 else "Storm Mode")
            elif target_today == "Ultra-Calm":
                chop_label = "Ultra-Calm Seas"
            elif target_today == "Calm Bull":
                chop_label = "Calm Seas"
            elif target_today == "Volatile Bull":
                chop_label = "Bumpy Water"
            else:
                chop_label = "Storm Warning"
            st.metric("1. Market Chop Level", chop_label, delta=f"Swing speed: {vol_now:.1f}%", delta_color="off")
            st.caption(f"Measured on {diag['basis_label']} ({diag['vol_estimator']}).")
        with c2:
            if is_continuous:
                st.metric("2. Target Risk-On Mix", f"{target_pct_today:.0f}% Growth", delta=f"{100.0 - target_pct_today:.0f}% Safe Assets", delta_color="off")
            else:
                st.metric("2. Target Mode Today", get_regime_display_label(target_today, engine_mode), delta=f"{diag['days_in_regime']} days active", delta_color="off")
        with c3:
            if diag.get("use_vix_overlay") and pd.notna(diag.get("latest_vix_ratio", np.nan)):
                vr = diag["latest_vix_ratio"]
                inv_th = float(strat_cfg["signals"].get("vix_inversion_exit", 1.00))
                cnt_th = float(strat_cfg["signals"].get("vix_contango_reentry", 0.95))
                curve_lbl = "Inverted (Stress)" if vr > inv_th else ("Contango (Calm)" if vr < cnt_th else "Flat / Neutral")
                st.metric("3. Options Fear Curve", curve_lbl, delta=f"VIX/VIX3M: {vr:.2f}", delta_color="off")
            else:
                st.metric("3. Rebalance Clock", f"{days_since_reb} days", delta="90-day quarterly check", delta_color="off")
    else:
        sig_cfg = strat_cfg["signals"]
        if is_continuous:
            cols = st.columns(4)
            cols[0].metric(f"Volatility ({diag['vol_estimator'][:18]})", f"{diag['latest_vol_mm']:.2f}%", delta=f"Target Vol: {sig_cfg['mm_target_vol']:.1f}%", delta_color="off")
            cols[1].metric("Raw Formula Weight", f"{diag['mm_unfiltered_w_latest'] * 100.0:.1f}%", delta=sig_cfg["mm_scaling_formula"], delta_color="off")
            cols[2].metric("Delayed Target Weight", f"{target_pct_today:.1f}%", delta=f"Raw latest: {pending_pct_next:.1f}%", delta_color="off")
            cols[3].metric("Days at Current Weight", f"{diag['days_in_regime']}d", delta=f"Deadband: +/-{deadband_pct:.0f}%", delta_color="off")
        elif engine_mode == "Trend-Only SMA / Dual-SMA Switch":
            cols = st.columns(3)
            sma_m = str(sig_cfg.get("sma_mode", SMA_MODE_OPTIONS[0]))
            sma_lbl = (
                f"Dual SMA ({int(sig_cfg.get('sma_fast_days', 50))}d > {int(sig_cfg.get('sma_slow_days', 200))}d)"
                if sma_m.startswith("Dual SMA")
                else f"Trend Gate (Price > {int(sig_cfg.get('sma_slow_days', 200))}d SMA)"
            )
            cols[0].metric(
                sma_lbl,
                "TRUE (Above Trend)" if diag.get("sma_state", True) else "FALSE (Below Trend)",
                delta=f"{diag.get('sma_dist_pct', 0.0):+.2f}% to flip (SMA: ${diag.get('sma_slow_latest', 0.0):,.2f})",
                delta_color="off",
            )
            cols[1].metric("Delayed vs. Raw Regime", get_regime_display_label(target_today, engine_mode), delta=f"Raw latest: {get_regime_display_label(pending_next, engine_mode)}", delta_color="off")
            cols[2].metric("Active Streak", f"{diag['days_in_regime']} days", delta=f"Since {diag['regime_start_date'].strftime('%Y-%m-%d')}", delta_color="off")
        elif engine_mode == "Binary S4 (Single Vol Gate)":
            cols = st.columns(3)
            cols[0].metric("S4 Safe Gate", "TRUE (Calm)" if diag["s4_state"] else "FALSE (Safe)", delta=f"{diag['latest_vol_s4']:.2f}% (flip @ {diag['s4_flip_vol']:.1f}%)", delta_color="off")
            cols[0].caption(f"Buffer to flip: {diag['s4_buffer']:+.2f} pts")
            cols[1].metric("Delayed vs. Raw Regime", target_today, delta=f"Raw latest: {pending_next}", delta_color="off")
            cols[2].metric("Active Streak", f"{diag['days_in_regime']} days", delta=f"Since {diag['regime_start_date'].strftime('%Y-%m-%d')}", delta_color="off")
        elif is_v106_mode(engine_mode):
            cols = st.columns(4)
            cols[0].metric(
                f"Invested / Idle ({diag.get('v106_idle_cash_ticker', 'SGOV')})",
                f"{diag.get('v106_invested_pct', 0.0):.1f}% / {diag.get('v106_idle_pct', 0.0):.1f}%",
                delta=f"{diag.get('v106_active_tickers_count', 0)} active ETFs",
                delta_color="off",
            )
            cols[1].metric(
                "Leveraged / Tech Weight",
                f"{diag.get('v106_lev_pct', 0.0):.1f}% / {diag.get('v106_tech_pct', 0.0):.1f}%",
                delta=f"Commodities/Metals: {diag.get('v106_comm_pct', 0.0):.1f}%",
                delta_color="off",
            )
            cols[2].metric(
                "Effective Gross Exposure",
                f"{diag.get('v106_eff_lev', 1.0):.2f}x",
                delta=f"QQQ 20d dSemi: {diag.get('latest_vol_s4', 0.0):.1f}%",
                delta_color="off",
            )
            last_rb = diag["v106_last_rebal_date"].strftime("%Y-%m-%d") if "v106_last_rebal_date" in diag else "-"
            cols[3].metric(
                "Rule 8 Status",
                "REBALANCE DUE" if diag.get("v106_pending_rebal") else "HOLD (IN BAND)",
                delta=f"Last rebal: {last_rb} (L1 {diag.get('v106_l1_pending_pct', 0.0):.1f}%)",
                delta_color="off",
            )
        elif is_disc172_mode(engine_mode):
            cols = st.columns(4)
            cols[0].metric(
                "QQQ 20d Downside SemiVol",
                f"{diag['latest_vol_s4']:.2f}%",
                delta=f"Flip @ {diag['s4_flip_vol']:.1f}% ({diag['s4_buffer']:+.2f}%)",
                delta_color="off",
            )
            cols[1].metric("Regime Switch", "RISK_ON (70/30)" if diag["s4_state"] else "SAFE (0/100)")
            cols[2].metric("Delayed Regime", get_regime_display_label(diag["delayed_regime_latest"], engine_mode))
            cols[3].metric("Model / Mask", diag["basis_label"].replace("Disc #172 (", "").rstrip(")"))
        elif is_hgsa_mode(engine_mode):
            h_d = diag.get("_hgsa_cfg", {})
            cols = st.columns(4)
            cols[0].metric(
                f"Sleeve 1 ({h_d.get('sleeve1_signal_ticker', 'QQQ')} -> {h_d.get('sleeve1_ticker', 'TQQQ')})",
                "CALM" if diag["s4_state"] else "STRESSED",
                delta=f"{diag['latest_vol_s4']:.2f}% (flip @ {diag['s4_flip_vol']:.1f}%)",
                delta_color="off",
            )
            cols[1].metric(
                f"Sleeve 2 ({h_d.get('sleeve2_signal_ticker', 'SPY')} -> {h_d.get('sleeve2_ticker', 'UPRO')})",
                "CALM" if diag["s2_state"] else "STRESSED",
                delta=f"{diag['latest_vol_s2']:.2f}% (flip @ {diag['s2_flip_vol']:.1f}%)",
                delta_color="off",
            )
            s1_sh = float(diag.get("hgsa_s1_share_pct", 57.1))
            cols[2].metric(
                f"Equity Split ({str(h_d.get('equity_weight_mode', 'Static')).split(' ')[0]})",
                f"{s1_sh:.1f}% / {100.0 - s1_sh:.1f}%",
                delta=f"{h_d.get('sleeve1_ticker', 'TQQQ')} vs {h_d.get('sleeve2_ticker', 'UPRO')} ({diag['days_in_regime']}d streak)",
                delta_color="off",
            )
            dv_ok = bool(diag.get("hgsa_def_valve_ok", True))
            cols[3].metric(
                "Defensive Rate Valve",
                "BONDS OK (RSBT)" if dv_ok else "RATE SHOCK (ESCAPE)",
                delta=str(diag.get("hgsa_def_valve_mode", "Off")),
                delta_color="off",
            )
        elif engine_mode == "2-Tier Pure Volatility (Full / Half / Safe)":
            cols = st.columns(3)
            cols[0].metric("S2 Full Risk-On", "TRUE" if diag["s2_state"] else "FALSE", delta=f"{diag['latest_vol_s2']:.2f}% (flip @ {diag['s2_flip_vol']:.1f}%)", delta_color="off")
            cols[0].caption(f"Buffer to flip: {diag['s2_buffer']:+.2f} pts")
            cols[1].metric("S4 Safe Gate", "TRUE" if diag["s4_state"] else "FALSE", delta=f"{diag['latest_vol_s4']:.2f}% (flip @ {diag['s4_flip_vol']:.1f}%)", delta_color="off")
            cols[1].caption(f"Buffer to flip: {diag['s4_buffer']:+.2f} pts")
            cols[2].metric("Delayed vs. Raw Regime", get_regime_display_label(target_today, engine_mode), delta=f"Raw: {get_regime_display_label(pending_next, engine_mode)} ({diag['days_in_regime']}d)", delta_color="off")
        elif engine_mode == "4-Tier Unified Volatility (M&M Quintiles)":
            cols = st.columns(4)
            cols[0].metric("S0 Ultra-Calm", "TRUE" if diag["s0_state"] else "FALSE", delta=f"{diag['latest_vol_s0']:.2f}% (flip @ {diag['s0_flip_vol']:.1f}%)", delta_color="off")
            cols[1].metric("S2 Balanced", "TRUE" if diag["s2_state"] else "FALSE", delta=f"{diag['latest_vol_s2']:.2f}% (flip @ {diag['s2_flip_vol']:.1f}%)", delta_color="off")
            cols[2].metric("S4 Safe Gate", "TRUE" if diag["s4_state"] else "FALSE", delta=f"{diag['latest_vol_s4']:.2f}% (flip @ {diag['s4_flip_vol']:.1f}%)", delta_color="off")
            cols[3].metric("Delayed vs. Raw Tier", get_regime_display_label(target_today, engine_mode), delta=f"Raw: {get_regime_display_label(pending_next, engine_mode)}", delta_color="off")
        else:
            cols = st.columns(5 if diag["use_s5"] else 4)
            cols[0].metric(f"S1 Trend (>{int(sig_cfg['s1_ema_days'])} EMA)", "TRUE" if diag["s1_state"] else "FALSE", delta=f"{diag['s1_dist_pct']:+.2f}% to flip")
            cols[1].metric("S2 Calm Gate", "TRUE" if diag["s2_state"] else "FALSE", delta=f"{diag['latest_vol_s2']:.2f}% (flip @ {diag['s2_flip_vol']:.1f}%)", delta_color="off")
            cols[2].metric("S4 Crisis Gate", "TRUE" if diag["s4_state"] else "FALSE", delta=f"{diag['latest_vol_s4']:.2f}% (flip @ {diag['s4_flip_vol']:.1f}%)", delta_color="off")
            if diag["use_s5"]:
                cols[3].metric(f"S5 Shock ({int(sig_cfg['s5_vol_days'])}d)", "TRUE" if diag["s5_state"] else "FALSE", delta=f"{diag['latest_vol_s5']:.2f}% (flip @ {diag['s5_flip_vol']:.1f}%)", delta_color="off")
            cols[-1].metric("Delayed vs. Raw Regime", target_today, delta=f"Raw: {pending_next} ({diag['days_in_regime']}d)", delta_color="off")

        if diag.get("use_vix_overlay"):
            vc1, vc2, vc3 = st.columns(3)
            vr = diag.get("latest_vix_ratio", np.nan)
            vix_v = diag.get("latest_vix", np.nan)
            vix3_v = diag.get("latest_vix3m", np.nan)
            inv_th = float(sig_cfg.get("vix_inversion_exit", 1.00))
            cnt_th = float(sig_cfg.get("vix_contango_reentry", 0.95))
            if pd.notna(vr):
                status_txt = "INVERTED (Step-Down Active)" if vr > inv_th else ("CONTANGO (Fast Re-Entry Eligible)" if vr < cnt_th else "NEUTRAL (Realized Vol Governs)")
                vc1.metric("^VIX / ^VIX3M Ratio", f"{vr:.3f}", delta=status_txt, delta_color="off")
                vc2.metric("^VIX (30-Day Implied)", f"{vix_v:.2f}")
                vc3.metric("^VIX3M (3-Month Implied)", f"{vix3_v:.2f}")
            else:
                st.caption("VIX Term Structure Overlay enabled, but ^VIX / ^VIX3M data was unavailable for the latest bar.")

        if diag.get("use_ief_shy_router"):
            rc1, rc2, rc3 = st.columns(3)
            r_val = diag.get("latest_ief_shy_ratio", np.nan)
            r_sma = diag.get("latest_ief_shy_sma", np.nan)
            r_ok = diag.get("ief_shy_pass_delayed")
            if is_hgsa_mode(engine_mode):
                h_d = diag.get("_hgsa_cfg", {})
                shock_lbl = ", ".join(f"{r['ticker']} {float(r['weight']):.0f}%" for r in h_d.get("safe_rate_shock", []))
                prim_lbl = ", ".join(f"{r['ticker']} {float(r['weight']):.0f}%" for r in h_d.get("safe_primary", []))
                if pd.notna(r_val) and pd.notna(r_sma):
                    r_stat = "BONDS HEALTHY (Primary Safe)" if r_ok else "RATE SHOCK (Escape Valve Active)"
                    rc1.metric("HGS-A IEF/SHY Valve", r_stat, delta=f"Ratio {r_val:.4f} vs SMA {r_sma:.4f}", delta_color="off")
                    rc2.metric("Primary Safe Mix", prim_lbl or "-")
                    rc3.metric("Rate-Shock Escape Mix", shock_lbl or "-")
                else:
                    st.caption("HGS-A IEF/SHY Valve enabled, but IEF or SHY price history was unavailable.")
            else:
                fb_lbl = str(sig_cfg.get("ief_shy_fallback_spec", "PULS"))
                if pd.notna(r_val) and pd.notna(r_sma):
                    r_stat = "BONDS ALLOWED (IEF/SHY > SMA)" if r_ok else f"ROUTED TO {fb_lbl} (Rates Rising)"
                    rc1.metric("IEF / SHY Duration Router", r_stat, delta=f"Ratio {r_val:.4f} vs SMA {r_sma:.4f}", delta_color="off")
                    rc2.metric("Target Bond Tickers", str(sig_cfg.get("ief_shy_target_tickers", "IEF, UST, TYD")))
                    rc3.metric("Defensive Fallback", fb_lbl)
                else:
                    st.caption("IEF/SHY Duration Router enabled, but IEF or SHY price history was unavailable.")

        _render_vol_trigger_and_rolloff_panel(
            strat_key=strat_key,
            strat_cfg=strat_cfg,
            sig_df=sig_df,
            diag=diag,
        )

        with st.expander("Signal History Chart (Last 12 Months)", expanded=True):
            lb_days = st.slider(
                "Chart Lookback (Trading Days)",
                min_value=60,
                max_value=756,
                value=252,
                step=21,
                key=f"{strat_key}_sig_chart_lb",
            )
            st.plotly_chart(
                build_signal_history_chart(sig_df, strat_cfg, diag["basis_label"], lb_days),
                width="stretch",
            )

    st.divider()
    st.subheader("Live Portfolio Tracker & Brokerage Order Calculator")

    alloc_map = normalize_allocations(strat_cfg["allocations"])
    if diag.get("target_weights_today"):
        target_weights = dict(diag["target_weights_today"])
    elif is_continuous:
        target_weights = blend_weights(
            alloc_map.get("Calm Bull", {}),
            alloc_map.get("Safe Assets", {}),
            target_w_today,
        )
    else:
        target_weights = alloc_map.get(target_today, {})

    hgsa_extra_t: set = set()
    if is_hgsa_mode(engine_mode):
        h_d = diag.get("_hgsa_cfg") or deep_merge_defaults(_base_hgsa_defaults(), strat_cfg.get("hgsa", {}) or {})
        hgsa_extra_t.update({h_d.get("sleeve1_ticker", "TQQQ"), h_d.get("sleeve2_ticker", "UPRO")})
        if str(h_d.get("credit_throttle_mode", "Off")) != "Off":
            hgsa_extra_t.update({h_d.get("sleeve1_2x_ticker", "QLD"), h_d.get("sleeve2_2x_ticker", "SSO")})
        for grp in ("risk_on_ballast", "safe_primary", "safe_rate_shock"):
            for r in h_d.get(grp, []):
                if r.get("ticker"):
                    hgsa_extra_t.add(str(r["ticker"]).strip().upper())
    civ_extra_t: set = set()
    if is_civ_rbe_mode(engine_mode):
        c_d = deep_merge_defaults(_base_civ_rbe_defaults(), strat_cfg.get("civ_rbe", {}) or {})
        if c_d.get("defensive_ticker"):
            civ_extra_t.add(str(c_d["defensive_ticker"]).strip().upper())
        for r in c_d.get("risk_sleeves", []):
            if r.get("ticker"):
                civ_extra_t.add(str(r["ticker"]).strip().upper())
    d172_extra_t: set = set()
    if is_disc172_mode(engine_mode):
        d172_d = deep_merge_defaults(_base_disc172_defaults(), strat_cfg.get("disc172", {}) or {})
        d172_extra_t.update(str(t).strip().upper() for t in d172_d.get("tickers", []) if str(t).strip())
    if is_v106_mode(engine_mode):
        from v106_engine import V106_ALL_39_TICKERS
        d172_extra_t.update(V106_ALL_39_TICKERS)
        d172_extra_t.add(str(diag.get("v106_idle_cash_ticker", "SGOV")).strip().upper())
    all_sleeve_tickers = sorted(
        {t for reg in active_regs for t in alloc_map.get(reg, {}).keys()}
        | hgsa_extra_t
        | civ_extra_t
        | d172_extra_t
        | set(target_weights.keys())
        | set(strat_cfg["live_account"].get("current_shares", {}).keys())
    )
    _render_brokerage_csv_importer(
        strat_key=strat_key,
        strat_cfg=strat_cfg,
        all_tickers=all_sleeve_tickers,
        prices_df=prices_df,
        live_quotes=live_quotes,
    )
    _render_live_account_form(
        strat_key=strat_key,
        strat_cfg=strat_cfg,
        all_tickers=all_sleeve_tickers,
        is_continuous=is_continuous,
        is_haa=False,
        target_today=target_today,
        target_pct_today=target_pct_today,
    )
    _render_order_ticket_table(
        strat_key=strat_key,
        strat_cfg=strat_cfg,
        target_weights=target_weights,
        all_tickers=all_sleeve_tickers,
        acct_val=acct_val,
        prices_df=prices_df,
        live_quotes=live_quotes,
    )


# =============================================================================
# BACKTEST & CONFIGURATION VIEW
# =============================================================================
def _parse_number_list(raw_str: str, is_int: bool = False) -> List[float]:
    cleaned = raw_str.replace(",", " ").split()
    out: List[float] = []
    for tok in cleaned:
        try:
            v = float(tok)
            out.append(int(round(v)) if is_int else v)
        except ValueError:
            continue
    return out


def _format_stats_table(bt_res: Dict, strat_name: str, engine_mode: str) -> pd.DataFrame:
    rows = []

    def add_row(label: str, stats: Dict, ending_val: Optional[float] = None) -> None:
        if not stats:
            return
        rows.append(
            {
                "Portfolio": label,
                "Ending Value ($)": f"${ending_val:,.2f}" if ending_val is not None else "-",
                "Cum. Return": f"{stats['cumulative_return'] * 100.0:,.2f}%",
                "CAGR": f"{stats['cagr'] * 100.0:.2f}%",
                "Max Drawdown": f"{stats['max_drawdown'] * 100.0:.2f}%",
                "Avg Drawdown": f"{stats['avg_drawdown'] * 100.0:.2f}%",
                "Longest DD": f"{stats['longest_dd_years']:.2f}y",
                "Volatility": f"{stats['volatility'] * 100.0:.2f}%",
                "Sharpe": f"{stats['sharpe']:.2f}",
                "Sortino": f"{stats['sortino']:.2f}",
                "Calmar": f"{stats['calmar']:.2f}",
                "Ulcer Index": f"{stats['ulcer_index']:.2f}",
                "UPI": f"{stats['upi']:.2f}",
                "Beta": f"{stats['beta']:.2f}" if pd.notna(stats.get("beta", np.nan)) else "-",
            }
        )

    eq_df = bt_res["equity_df"]
    add_row(strat_name, bt_res["strategy_stats"], bt_res["ending_value"])

    bench_ticker = bt_res.get("benchmark_ticker", "SPY")
    bench_col = f"Benchmark ({bench_ticker})"
    if bt_res.get("benchmark_stats") and bench_col in eq_df.columns:
        add_row(bench_col, bt_res["benchmark_stats"], float(eq_df[bench_col].iloc[-1]))

    is_haa = is_haa_mode(engine_mode)
    for reg_name in get_active_regimes(engine_mode):
        s_stats = bt_res["sleeve_stats"].get(reg_name)
        s_end = float(eq_df[reg_name].iloc[-1]) if reg_name in eq_df.columns else None
        if is_haa:
            disp = "Equal-Weight Offensive" if reg_name == "Calm Bull" else "Equal-Weight Defensive"
        else:
            disp = f"Static {get_regime_display_label(reg_name, engine_mode)}"
        add_row(disp, s_stats, s_end)

    return pd.DataFrame(rows)


def render_haa_universe_editor(strat_key: str, strat_cfg: Dict) -> bool:
    """Editable offensive and defensive universes for Hybrid Asset Allocation."""
    haa = strat_cfg["haa"]


    c_off, c_def = st.columns([1.7, 1.1])
    with c_off:
        st.markdown("**Offensive Universe (Ranked Monthly by 13612U Momentum)**")
        off_df = pd.DataFrame(haa.get("offensive_universe", []))
        if off_df.empty:
            off_df = pd.DataFrame(columns=["ticker", "lev2x_ticker", "label"])
        off_df = off_df.rename(
            columns={"ticker": "Signal / 1x Ticker", "lev2x_ticker": "2x Swap Ticker", "label": "Asset Class"}
        )
        edited_off = st.data_editor(
            off_df,
            num_rows="dynamic",
            width="stretch",
            hide_index=True,
            column_config={
                "Signal / 1x Ticker": st.column_config.TextColumn("Signal / 1x Ticker", required=True),
                "2x Swap Ticker": st.column_config.TextColumn("2x Swap Ticker"),
                "Asset Class": st.column_config.TextColumn("Asset Class"),
            },
            key=f"{strat_key}_haa_off_ed",
        )
        cleaned_off = []
        for _, r in edited_off.iterrows():
            t = str(r.get("Signal / 1x Ticker", "")).strip().upper()
            if not t or t == "NAN":
                continue
            t2 = str(r.get("2x Swap Ticker", "")).strip().upper()
            if not t2 or t2 == "NAN":
                t2 = t
            lbl = str(r.get("Asset Class", "")).strip()
            if not lbl or lbl.lower() == "nan":
                lbl = t
            cleaned_off.append({"ticker": t, "lev2x_ticker": t2, "label": lbl})
        haa["offensive_universe"] = cleaned_off

    with c_def:
        st.markdown("**Defensive Fallback Universe (Best Positive/Relative Holds Cash Slots)**")
        def_df = pd.DataFrame(haa.get("defensive_universe", []))
        if def_df.empty:
            def_df = pd.DataFrame(columns=["ticker", "label"])
        def_df = def_df.rename(columns={"ticker": "Ticker", "label": "Asset Class"})
        edited_def = st.data_editor(
            def_df,
            num_rows="dynamic",
            width="stretch",
            hide_index=True,
            column_config={
                "Ticker": st.column_config.TextColumn("Ticker", required=True),
                "Asset Class": st.column_config.TextColumn("Asset Class"),
            },
            key=f"{strat_key}_haa_def_ed",
        )
        cleaned_def = []
        for _, r in edited_def.iterrows():
            t = str(r.get("Ticker", "")).strip().upper()
            if not t or t == "NAN":
                continue
            lbl = str(r.get("Asset Class", "")).strip()
            if not lbl or lbl.lower() == "nan":
                lbl = t
            cleaned_def.append({"ticker": t, "label": lbl})
        haa["defensive_universe"] = cleaned_def

    valid = bool(cleaned_off) and bool(cleaned_def)
    if not valid:
        st.error("Both Offensive and Defensive HAA universes must contain at least one valid ticker.")
    else:
        st.caption(
            f"Active HAA Universe: {len(cleaned_off)} offensive assets, {len(cleaned_def)} defensive fallback assets."
        )
    return valid


def render_haa_signal_config_editor(strat_key: str, strat_cfg: Dict) -> None:
    haa = strat_cfg["haa"]

    r1_c1, r1_c2, r1_c3, r1_c4 = st.columns(4)
    with r1_c1:
        cur_em = strat_cfg.get("engine_mode", ENGINE_MODES[0])
        strat_cfg["engine_mode"] = st.selectbox(
            "Strategy Engine Mode",
            options=ENGINE_MODES,
            index=ENGINE_MODES.index(cur_em) if cur_em in ENGINE_MODES else 0,
            key=f"{strat_key}_engine_mode_sel",
        )
    with r1_c2:
        existing_c_list = haa.get("canary_tickers") or ([haa["canary_ticker"]] if haa.get("canary_ticker") else [])
        c_raw = st.text_input(
            "Canary Ticker(s) (comma-sep; blank = none)",
            value=", ".join(existing_c_list),
            key=f"{strat_key}_haa_canary",
            help="HAA uses TIP; BAA-G12 & VAA-G4 use SPY, EFA, EEM, AGG; leave blank for GEM/ADM/AAA.",
        ).strip().upper()
        parsed_canaries = [tok.strip() for tok in c_raw.replace(";", ",").split(",") if tok.strip()]
        haa["canary_tickers"] = parsed_canaries
        haa["canary_ticker"] = parsed_canaries[0] if parsed_canaries else ""
        if parsed_canaries:
            strat_cfg["signal_ticker"] = parsed_canaries[0]
    with r1_c3:
        max_n = max(1, len(haa.get("offensive_universe", [])) or 1)
        cur_n = min(max_n, max(1, int(haa.get("top_n", 4))))
        haa["top_n"] = int(
            st.number_input(
                "Top-N Offensive Assets Held",
                min_value=1,
                max_value=max_n,
                value=cur_n,
                step=1,
                key=f"{strat_key}_haa_top_n",
            )
        )
    with r1_c4:
        haa["rebalance_delay_days"] = int(
            st.number_input(
                "Month-End Execution Delay (Days)",
                min_value=0,
                max_value=5,
                value=int(haa.get("rebalance_delay_days", 1)),
                step=1,
                key=f"{strat_key}_haa_delay",
                help="1 trading day executes at the first close of the new month (eliminates lookahead bias).",
            )
        )

    r2_c1, r2_c2, r2_c3, r2_c4 = st.columns(4)
    with r2_c1:
        lb_default = ", ".join(str(m) for m in haa.get("lookback_months", [1, 3, 6, 12]))
        lb_raw = st.text_input(
            "Momentum Lookbacks (Months)",
            value=lb_default,
            key=f"{strat_key}_haa_lbs",
            help="HAA/BAA/VAA: 1, 3, 6, 12 | GEM: 12 | ADM: 1, 3, 6 | AAA: 6.",
        )
        parsed_lb = [int(x) for x in _parse_number_list(lb_raw, is_int=True) if int(x) >= 1]
        haa["lookback_months"] = sorted(set(parsed_lb)) if parsed_lb else [1, 3, 6, 12]
    with r2_c2:
        cur_csm = haa.get("canary_score_method", "13612U")
        haa["canary_score_method"] = st.selectbox(
            "Canary Score Formula",
            options=MONTHLY_SCORE_METHODS,
            index=MONTHLY_SCORE_METHODS.index(cur_csm) if cur_csm in MONTHLY_SCORE_METHODS else 0,
            key=f"{strat_key}_haa_csm",
        )
    with r2_c3:
        cur_ssm = haa.get("selection_score_method", "13612U")
        haa["selection_score_method"] = st.selectbox(
            "Asset Selection Formula",
            options=MONTHLY_SCORE_METHODS,
            index=MONTHLY_SCORE_METHODS.index(cur_ssm) if cur_ssm in MONTHLY_SCORE_METHODS else 0,
            key=f"{strat_key}_haa_ssm",
        )
    with r2_c4:
        cur_lm = haa.get("leverage_mode", HAA_LEVERAGE_MODES[0])
        haa["leverage_mode"] = st.selectbox(
            "Leverage / Stacking Mode",
            options=HAA_LEVERAGE_MODES,
            index=HAA_LEVERAGE_MODES.index(cur_lm) if cur_lm in HAA_LEVERAGE_MODES else 0,
            key=f"{strat_key}_haa_lev_mode",
        )

    r3_c1, r3_c2, r3_c3, r3_c4 = st.columns(4)
    with r3_c1:
        max_def = max(1, len(haa.get("defensive_universe", [])) or 1)
        cur_dn = min(max_def, max(1, int(haa.get("def_top_n", 1))))
        haa["def_top_n"] = int(
            st.number_input(
                "Top-K Defensive Slots",
                min_value=1,
                max_value=max_def,
                value=cur_dn,
                step=1,
                key=f"{strat_key}_haa_def_top_n",
                help="HAA/VAA/GEM use 1; BAA-G12 uses 3.",
            )
        )
    with r3_c2:
        haa["def_cash_filter_ticker"] = st.text_input(
            "Defensive Cash Hurdle (BAA)",
            value=str(haa.get("def_cash_filter_ticker", "")),
            key=f"{strat_key}_haa_def_cf",
            help="Optional (e.g. BIL for BAA-G12): any defensive pick scoring below this ticker is replaced by it.",
        ).strip().upper()
    with r3_c3:
        haa["abs_mom_ref_ticker"] = st.text_input(
            "Absolute Momentum Ref (GEM)",
            value=str(haa.get("abs_mom_ref_ticker", "")),
            key=f"{strat_key}_haa_abs_ref",
            help="Optional (e.g. BIL for GEM): offensive winner must beat this ticker's return (blank = > 0%).",
        ).strip().upper()
    with r3_c4:
        haa["require_positive_off"] = st.checkbox(
            "Require Offensive > Hurdle",
            value=bool(haa.get("require_positive_off", True)),
            key=f"{strat_key}_haa_req_pos",
            help="Uncheck for BAA-G12 / AAA (where Top-N offensive are held unconditionally when risk-on).",
        )
        strat_cfg["use_total_return"] = st.checkbox(
            "Total Return (Adj)",
            value=bool(strat_cfg.get("use_total_return", True)),
            key=f"{strat_key}_use_tr",
        )

    st.markdown("**Portfolio Weighting (AAA Risk-Parity / Minimum Variance) & Cash Floor**")
    w_c1, w_c2, w_c3, w_c4, w_c5 = st.columns([1.2, 0.9, 0.9, 1.0, 0.9])
    with w_c1:
        cur_wm = haa.get("weighting_method", "Equal Weight")
        haa["weighting_method"] = st.selectbox(
            "Offensive Weighting Method",
            options=AAA_WEIGHTING_METHODS,
            index=AAA_WEIGHTING_METHODS.index(cur_wm) if cur_wm in AAA_WEIGHTING_METHODS else 0,
            key=f"{strat_key}_haa_wt_m",
        )
    with w_c2:
        haa["cov_lookback_days"] = int(
            st.number_input(
                "Cov / Vol Days",
                min_value=15,
                max_value=252,
                value=int(haa.get("cov_lookback_days", 60)),
                step=5,
                key=f"{strat_key}_haa_cov_lb",
            )
        )
    with w_c3:
        haa["max_asset_weight_pct"] = float(
            st.number_input(
                "Max Weight (%)",
                min_value=20.0,
                max_value=100.0,
                value=float(haa.get("max_asset_weight_pct", 100.0)),
                step=5.0,
                format="%.0f",
                key=f"{strat_key}_haa_max_w",
            )
        )
    with w_c4:
        haa["cash_floor_pct"] = float(
            st.number_input(
                "Permanent Floor (%)",
                min_value=0.0,
                max_value=90.0,
                value=float(haa.get("cash_floor_pct", 0.0)),
                step=5.0,
                format="%.1f",
                key=f"{strat_key}_haa_cash_floor_pct",
            )
        )
    with w_c5:
        cf_t = st.text_input(
            "Floor Ticker",
            value=str(haa.get("cash_floor_ticker", "BIL")),
            key=f"{strat_key}_haa_cash_floor_tkr",
        ).strip().upper()
        if cf_t:
            haa["cash_floor_ticker"] = cf_t

    st.divider()
    st.markdown("**Macro Credit Spread Canary (`HYG / IEF`) & Rate/Duration Defensive Veto (`IEF / SHY`)**")
    mc1, mc2, mc3 = st.columns([1.6, 1.3, 0.9])
    with mc1:
        cur_ccm = haa.get("credit_canary_mode", "Off")
        haa["credit_canary_mode"] = st.selectbox(
            "HYG / IEF Credit Spread Canary Mode",
            options=CREDIT_CANARY_MODES,
            index=CREDIT_CANARY_MODES.index(cur_ccm) if cur_ccm in CREDIT_CANARY_MODES else 0,
            key=f"{strat_key}_haa_cc_mode",
            help="Strict AND catches slow credit bears (2001-02, 2008); 50/50 Split halves whipsaw when one canary trips.",
        )
    with mc2:
        cur_ccs = haa.get("credit_canary_signal", CREDIT_CANARY_SIGNALS[0])
        haa["credit_canary_signal"] = st.selectbox(
            "HYG / IEF Signal Rule",
            options=CREDIT_CANARY_SIGNALS,
            index=CREDIT_CANARY_SIGNALS.index(cur_ccs) if cur_ccs in CREDIT_CANARY_SIGNALS else 0,
            key=f"{strat_key}_haa_cc_sig",
        )
    with mc3:
        haa["credit_canary_sma_days"] = int(
            st.number_input(
                "HYG/IEF SMA (d)",
                min_value=20,
                max_value=252,
                value=int(haa.get("credit_canary_sma_days", 126)),
                step=10,
                key=f"{strat_key}_haa_cc_sma",
            )
        )

    vc1, vc2, vc3, vc4, vc5 = st.columns([1.1, 1.2, 0.8, 1.3, 0.8])
    with vc1:
        haa["use_ief_shy_veto"] = st.checkbox(
            "Enable IEF / SHY Veto",
            value=bool(haa.get("use_ief_shy_veto", False)),
            key=f"{strat_key}_haa_use_veto",
            help="Disqualifies duration bonds from defensive selection when IEF/SHY breaks below trend (prevents 2022 bond dead-cat traps).",
        )
    with vc2:
        cur_vm = haa.get("ief_shy_veto_method", IEF_SHY_VETO_METHODS[0])
        haa["ief_shy_veto_method"] = st.selectbox(
            "Veto Condition",
            options=IEF_SHY_VETO_METHODS,
            index=IEF_SHY_VETO_METHODS.index(cur_vm) if cur_vm in IEF_SHY_VETO_METHODS else 0,
            key=f"{strat_key}_haa_veto_m",
        )
    with vc3:
        haa["ief_shy_sma_days"] = int(
            st.number_input(
                "SMA (d)",
                min_value=20,
                max_value=252,
                value=int(haa.get("ief_shy_sma_days", 126)),
                step=10,
                key=f"{strat_key}_haa_veto_sma",
            )
        )
    with vc4:
        cur_vs = haa.get("ief_shy_veto_scope", IEF_SHY_VETO_SCOPES[0])
        haa["ief_shy_veto_scope"] = st.selectbox(
            "Veto Scope",
            options=IEF_SHY_VETO_SCOPES,
            index=IEF_SHY_VETO_SCOPES.index(cur_vs) if cur_vs in IEF_SHY_VETO_SCOPES else 0,
            key=f"{strat_key}_haa_veto_scope",
        )
    with vc5:
        fb_t = st.text_input(
            "Fallback",
            value=str(haa.get("ief_shy_veto_fallback", "PULS")),
            key=f"{strat_key}_haa_veto_fb",
            help="Used if all defensive assets are vetoed.",
        ).strip().upper()
        if fb_t:
            haa["ief_shy_veto_fallback"] = fb_t

    if haa["leverage_mode"] == "Synthetic Target Leverage (Daily Reset - Financing)":
        st.markdown("**Synthetic Daily-Reset Leverage & Financing Parameters**")
        lc1, lc2, lc3, lc4 = st.columns(4)
        with lc1:
            haa["target_leverage"] = float(
                st.number_input(
                    "Target Leverage Multiplier (x)",
                    min_value=0.5,
                    max_value=3.0,
                    value=float(haa.get("target_leverage", 1.5)),
                    step=0.25,
                    format="%.2f",
                    key=f"{strat_key}_haa_tgt_lev",
                )
            )
        with lc2:
            haa["financing_spread_pct"] = float(
                st.number_input(
                    "Borrowing Spread Over T-Bills (%)",
                    min_value=0.0,
                    max_value=3.0,
                    value=float(haa.get("financing_spread_pct", 0.65)),
                    step=0.05,
                    format="%.2f",
                    key=f"{strat_key}_haa_fin_sp",
                )
            )
        with lc3:
            haa["swap_er_pct"] = float(
                st.number_input(
                    "Leveraged ETF / Swap ER (%)",
                    min_value=0.0,
                    max_value=3.0,
                    value=float(haa.get("swap_er_pct", 0.95)),
                    step=0.05,
                    format="%.2f",
                    key=f"{strat_key}_haa_swap_er",
                )
            )
        with lc4:
            haa["apply_leverage_to_defensive"] = st.checkbox(
                "Also Leverage Non-Cash Defensive (e.g. IEF)",
                value=bool(haa.get("apply_leverage_to_defensive", False)),
                key=f"{strat_key}_haa_lev_def",
            )
    elif haa["leverage_mode"] == "2x Leveraged ETF Mapping (Auto-Swap)":
        haa["apply_leverage_to_defensive"] = st.checkbox(
            "Also Swap Non-Cash Defensive Slots (e.g. IEF -> UST)",
            value=bool(haa.get("apply_leverage_to_defensive", False)),
            key=f"{strat_key}_haa_lev_def_swap",
        )
        st.caption(
            "Signals and rankings are computed on clean 1x tickers, then executed using the '2x Swap Ticker' column "
            "(e.g., SPY -> SSO, IWM -> UWM, EFA -> EFO, EEM -> EET, VNQ -> URE, IEF -> UST, TLT -> UBT)."
        )


def render_signal_config_editor(strat_key: str, strat_cfg: Dict, ui_mode: str) -> None:
    if is_haa_mode(strat_cfg.get("engine_mode", ENGINE_MODES[0])):
        render_haa_signal_config_editor(strat_key, strat_cfg)
        return

    sig = strat_cfg["signals"]

    em_c1, em_c2, em_c3 = st.columns(3)
    with em_c1:
        cur_em = strat_cfg.get("engine_mode", ENGINE_MODES[0])
        strat_cfg["engine_mode"] = st.selectbox(
            "Strategy Engine Mode",
            options=ENGINE_MODES,
            index=ENGINE_MODES.index(cur_em) if cur_em in ENGINE_MODES else 0,
            key=f"{strat_key}_engine_mode_sel",
        )
    with em_c2:
        cur_vb = strat_cfg.get("vol_basis", VOL_BASIS_OPTIONS[0])
        strat_cfg["vol_basis"] = st.selectbox(
            "Volatility Signal Basis",
            options=VOL_BASIS_OPTIONS,
            index=VOL_BASIS_OPTIONS.index(cur_vb) if cur_vb in VOL_BASIS_OPTIONS else 0,
            key=f"{strat_key}_vol_basis_sel",
        )
    with em_c3:
        cur_ve = strat_cfg.get("vol_estimator", VOL_ESTIMATOR_OPTIONS[0])
        strat_cfg["vol_estimator"] = st.selectbox(
            "Volatility Estimator (Downside / EWMA / Dual-Speed)",
            options=VOL_ESTIMATOR_OPTIONS,
            index=VOL_ESTIMATOR_OPTIONS.index(cur_ve) if cur_ve in VOL_ESTIMATOR_OPTIONS else 0,
            key=f"{strat_key}_vol_est_sel",
            help="Downside estimators scale semivariance by sqrt(2) so thresholds stay directly comparable to total volatility.",
        )

    engine_mode = strat_cfg["engine_mode"]
    st.caption(
        "Tip: If you switch Engine Mode or Volatility Estimator, click Apply New Settings (top-left) "
        "to display mode-specific controls and recalculate."
    )

    vol_est = strat_cfg["vol_estimator"]

    if vol_est in ("Downside EWMA (Fast Decay)", "Total EWMA"):
        ew_c1, ew_c2 = st.columns([1.2, 2.8])
        with ew_c1:
            sig["ewma_span_days"] = int(
                st.number_input(
                    "EWMA Span (Days, lower = faster decay)",
                    min_value=4,
                    max_value=60,
                    value=int(sig.get("ewma_span_days", 12)),
                    step=1,
                    key=f"{strat_key}_ewma_span",
                )
            )
        with ew_c2:
            st.caption(
                "EWMA replaces equal-weighted 20-day cliffs so crashes trigger quicker exits and "
                "re-entries do not get stuck waiting 20 trading days for old shock prints to roll off."
            )
    elif vol_est == "Dual-Speed Max(Fast, Slow)":
        ds_c1, ds_c2, ds_c3 = st.columns(3)
        with ds_c1:
            sig["dual_fast_days"] = int(st.number_input("Fast Window (Days)", 3, 30, int(sig.get("dual_fast_days", 10)), 1, key=f"{strat_key}_dual_fast"))
        with ds_c2:
            sig["dual_slow_days"] = int(st.number_input("Slow Window (Days)", 10, 120, int(sig.get("dual_slow_days", 22)), 1, key=f"{strat_key}_dual_slow"))
        with ds_c3:
            sig["dual_use_downside"] = st.checkbox("Downside-Only Returns in Dual-Speed", value=bool(sig.get("dual_use_downside", True)), key=f"{strat_key}_dual_down")

    t_c1, t_c2, t_c3 = st.columns([1.2, 1.2, 1.4])
    with t_c1:
        sig_tkr = st.text_input("Primary Signal Ticker", value=strat_cfg["signal_ticker"], key=f"{strat_key}_sig_tkr").strip().upper()
        if sig_tkr:
            strat_cfg["signal_ticker"] = sig_tkr
    with t_c2:
        sec_tkr = st.text_input(
            "Secondary Signal Ticker (50/50 Blend)",
            value=strat_cfg.get("secondary_signal_ticker", "SPY"),
            key=f"{strat_key}_sec_sig_tkr",
        ).strip().upper()
        if sec_tkr:
            strat_cfg["secondary_signal_ticker"] = sec_tkr
    with t_c3:
        strat_cfg["use_total_return"] = st.checkbox("Use Total Return (Dividend Adjusted)", value=bool(strat_cfg.get("use_total_return", True)), key=f"{strat_key}_use_tr")

    if engine_mode == "Continuous Inverse-Vol (Moreira & Muir)":
        st.markdown("**Moreira & Muir Continuous Scaling Rules**")
        mc1, mc2, mc3, mc4 = st.columns(4)
        with mc1:
            cur_sf = sig.get("mm_scaling_formula", MM_SCALING_OPTIONS[0])
            sig["mm_scaling_formula"] = st.selectbox("Scaling Formula", options=MM_SCALING_OPTIONS, index=MM_SCALING_OPTIONS.index(cur_sf) if cur_sf in MM_SCALING_OPTIONS else 0, key=f"{strat_key}_mm_formula")
            sig["mm_vol_days"] = int(st.number_input("Vol Window (Days, Rolling)", 5, 120, int(sig.get("mm_vol_days", 22)), 1, key=f"{strat_key}_mm_vdays"))
        with mc2:
            sig["mm_target_vol"] = float(st.number_input("Target Volatility (%)", 5.0, 50.0, float(sig.get("mm_target_vol", 20.0)), 1.0, key=f"{strat_key}_mm_tgt"))
            sig["mm_deadband_pct"] = float(st.number_input("Trade Deadband (%)", 0.0, 50.0, float(sig.get("mm_deadband_pct", 15.0)), 2.5, key=f"{strat_key}_mm_db"))
        with mc3:
            sig["mm_use_crisis_cutoff"] = st.checkbox("Hard 0% Crisis Cutoff", value=bool(sig.get("mm_use_crisis_cutoff", False)), key=f"{strat_key}_mm_use_cut")
            sig["mm_crisis_vol"] = float(st.number_input("Crisis Cutoff Vol (%)", 20.0, 100.0, float(sig.get("mm_crisis_vol", 40.0)), 2.0, key=f"{strat_key}_mm_cut_v"))
        with mc4:
            sig["mm_delay_days"] = int(st.number_input("Execution Delay (Days)", 0, 5, int(sig.get("mm_delay_days", 1)), 1, key=f"{strat_key}_mm_del"))

    elif engine_mode == "Trend-Only SMA / Dual-SMA Switch":
        st.markdown("**SMA / Dual-SMA Trend Gate (Above Trend = Calm Bull, Else Safe Assets)**")
        sc1, sc2, sc3, sc4, sc5 = st.columns([1.6, 0.9, 0.9, 1.0, 0.9])
        with sc1:
            cur_sm = sig.get("sma_mode", SMA_MODE_OPTIONS[0])
            sig["sma_mode"] = st.selectbox(
                "Trend Crossover Rule",
                options=SMA_MODE_OPTIONS,
                index=SMA_MODE_OPTIONS.index(cur_sm) if cur_sm in SMA_MODE_OPTIONS else 0,
                key=f"{strat_key}_sma_mode_sel",
            )
        with sc2:
            sig["sma_fast_days"] = int(st.number_input("Fast SMA (d)", 5, 200, int(sig.get("sma_fast_days", 50)), 5, key=f"{strat_key}_sma_fast_d"))
        with sc3:
            sig["sma_slow_days"] = int(st.number_input("Slow SMA (d)", 20, 400, int(sig.get("sma_slow_days", 200)), 10, key=f"{strat_key}_sma_slow_d"))
        with sc4:
            sig["sma_tolerance_pct"] = float(st.number_input("Hysteresis (+/- %)", 0.0, 10.0, float(sig.get("sma_tolerance_pct", 1.0)), 0.25, key=f"{strat_key}_sma_tol"))
        with sc5:
            sig["sma_delay_days"] = int(st.number_input("Delay (d)", 0, 5, int(sig.get("sma_delay_days", 1)), 1, key=f"{strat_key}_sma_del"))

    elif engine_mode == "Binary S4 (Single Vol Gate)":
        st.markdown("**S4: Single Volatility Crisis Gate (< Threshold = Calm Bull, Else Safe Assets)**")
        bc1, bc2, bc3, bc4 = st.columns(4)
        with bc1:
            sig["s4_vol_days"] = int(st.number_input("Rolling Window (Days)", 5, 120, int(sig["s4_vol_days"]), 1, key=f"{strat_key}_bin_s4_days"))
        with bc2:
            sig["s4_vol_threshold"] = float(st.number_input("S4 Threshold (%)", 10.0, 100.0, float(sig["s4_vol_threshold"]), 0.5, key=f"{strat_key}_bin_s4_th"))
        with bc3:
            sig["s4_tolerance_pct"] = float(st.number_input("Symmetric Tolerance (+/- pts)", 0.0, 15.0, float(sig["s4_tolerance_pct"]), 0.5, key=f"{strat_key}_bin_s4_tol"))
        with bc4:
            sig["s4_delay_days"] = int(st.number_input("Execution Delay (Days)", 0, 5, int(sig["s4_delay_days"]), 1, key=f"{strat_key}_bin_s4_del"))

    elif is_v106_mode(engine_mode):
        from v106_engine import V106_IDLE_CASH_OPTIONS, V106_MANIFEST_SHA256, V106_PROFILES, V106_SLIPPAGE_MODES
        v = deep_merge_defaults(_base_v106_defaults(), strat_cfg.get("v106", {}) or {})
        strat_cfg["v106"] = v
        st.markdown(f"**Neutrino Quant v1.0.6 Frozen Manifest Parameters (SHA-256: `{V106_MANIFEST_SHA256}`)**")
        tier_opts = ["T0", "T1", "T2", "T3", "T4"]
        cur_t = v.get("tier_key", "T2")
        cur_ic = v.get("idle_cash_ticker", "SGOV")
        cur_sl = v.get("slippage_mode", V106_SLIPPAGE_MODES[0])
        vc1, vc2, vc3 = st.columns([1.2, 1.1, 1.7])
        with vc1:
            v["tier_key"] = st.selectbox(
                "Frozen v1.0.6 Tier Profile",
                options=tier_opts,
                index=tier_opts.index(cur_t) if cur_t in tier_opts else 2,
                format_func=lambda k: V106_PROFILES[k]["name"],
                key=f"{strat_key}_v106_tier_sel",
            )
        with vc2:
            v["idle_cash_ticker"] = st.selectbox(
                "Idle Cash Sweep ETF",
                options=V106_IDLE_CASH_OPTIONS,
                index=V106_IDLE_CASH_OPTIONS.index(cur_ic) if cur_ic in V106_IDLE_CASH_OPTIONS else 0,
                key=f"{strat_key}_v106_idle_sel",
                help="SGOV for US Roth/IRA; UBIL.U for Canadian TFSA (USD-listed on TSX).",
            )
        with vc3:
            v["slippage_mode"] = st.selectbox(
                "Execution Slippage Stress Model",
                options=V106_SLIPPAGE_MODES,
                index=V106_SLIPPAGE_MODES.index(cur_sl) if cur_sl in V106_SLIPPAGE_MODES else 0,
                key=f"{strat_key}_v106_slip_sel",
                help="SD-25 / SD-40 apply 25 or 40 bps/side on |SPY|>2% panic days and all 13 active 3x/lev-comm ETFs.",
            )
    elif is_disc172_mode(engine_mode):
        d = deep_merge_defaults(_base_disc172_defaults(), strat_cfg.get("disc172", {}) or {})
        strat_cfg["disc172"] = d
        st.markdown("**Discovery #172 Adaptive Switch Parameters (Neutrino Quant v6.4.6 Independent Rebuild)**")
        var_opts = ["full_ensemble", "m2_only", "zero_signal_chassis"]
        cur_var = d.get("variant", "full_ensemble")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            d["variant"] = st.selectbox("Ensemble Variant", var_opts, index=var_opts.index(cur_var) if cur_var in var_opts else 0, key=f"{strat_key}_d172_var")
            d["dedupe_gold"] = st.checkbox("Dedupe Gold (Drop GLD, Keep GLDM)", value=bool(d.get("dedupe_gold", False)), key=f"{strat_key}_d172_dg")
        with c2:
            d["vol_hi_pct"] = float(st.number_input("QQQ Trip SAFE dSemi (%)", 16.0, 45.0, float(d.get("vol_hi_pct", 27.0)), 0.5, key=f"{strat_key}_d172_vhi"))
            d["vol_lo_pct"] = float(st.number_input("QQQ Return ON dSemi (%)", 12.0, 40.0, float(d.get("vol_lo_pct", 22.5)), 0.5, key=f"{strat_key}_d172_vlo"))
        with c3:
            d["bull_off_budget_pct"] = float(st.number_input("RISK_ON Offensive Budget (%)", 50.0, 100.0, float(d.get("bull_off_budget_pct", 70.0)), 5.0, key=f"{strat_key}_d172_boff"))
            d["max_pos_weight_pct"] = float(st.number_input("Single-ETF Cap (%)", 20.0, 60.0, float(d.get("max_pos_weight_pct", 45.0)), 5.0, key=f"{strat_key}_d172_cap"))
        with c4:
            d["spaxx_carry_pct"] = float(st.number_input("Idle SPAXX Carry (%/yr)", 0.0, 8.0, float(d.get("spaxx_carry_pct", 4.0)), 0.25, key=f"{strat_key}_d172_rf"))
            d["prefer_live_cache"] = st.checkbox("Use Live Yahoo Cache (Zero Backfills)", value=bool(d.get("prefer_live_cache", True)), key=f"{strat_key}_d172_lc")

    elif is_civ_rbe_mode(engine_mode):
        c = deep_merge_defaults(_base_civ_rbe_defaults(), strat_cfg.get("civ_rbe", {}) or {})
        strat_cfg["civ_rbe"] = c
        st.markdown("**CIV-RBE Dual-Speed Volatility Scaling & Risk Budget Guardrails**")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            c["target_vol"] = float(st.number_input("Target Vol (%)", 4.0, 35.0, float(c.get("target_vol", 12.0)), 0.5, key=f"{strat_key}_civ_tgt_vol"))
            c["fast_window"] = int(st.number_input("Fast Vol Window (d)", 3, 30, int(c.get("fast_window", 10)), 1, key=f"{strat_key}_civ_fast_w"))
        with c2:
            c["slow_window"] = int(st.number_input("Slow Vol Window (d)", 15, 126, int(c.get("slow_window", 42)), 1, key=f"{strat_key}_civ_slow_w"))
            c["fast_multiplier"] = float(st.number_input("Fast Shock Multiplier", 1.0, 2.0, float(c.get("fast_multiplier", 1.15)), 0.05, key=f"{strat_key}_civ_fast_m"))
        with c3:
            c["max_gross_leverage"] = float(st.number_input("Max Gross Exposure (x)", 0.5, 2.5, float(c.get("max_gross_leverage", 1.50)), 0.05, key=f"{strat_key}_civ_max_lev"))
            c["vol_floor"] = float(st.number_input("Vol Floor (%)", 1.0, 15.0, float(c.get("vol_floor", 4.0)), 0.5, key=f"{strat_key}_civ_vfloor"))
        with c4:
            c["drift_band_pct"] = float(st.number_input("Rebalance Drift Band (%)", 0.0, 15.0, float(c.get("drift_band_pct", 3.0)), 0.5, key=f"{strat_key}_civ_drift"))
            c["min_cash_weight_pct"] = float(st.number_input("Min Defensive Floor (%)", 0.0, 50.0, float(c.get("min_cash_weight_pct", 5.0)), 1.0, key=f"{strat_key}_civ_min_cash"))
            def_t = st.text_input("Defensive Yield Anchor", value=str(c.get("defensive_ticker", "PULS")), key=f"{strat_key}_civ_def_tkr").strip().upper()
            if def_t:
                c["defensive_ticker"] = def_t

    elif is_hgsa_mode(engine_mode):
        h = strat_cfg.setdefault("hgsa", _base_hgsa_defaults())
        h = deep_merge_defaults(_base_hgsa_defaults(), h)
        strat_cfg["hgsa"] = h

        st.markdown("**1. Independent Dual-Sleeve Volatility Gating (QQQ -> TQQQ | SPY -> UPRO)**")
        h["use_dual_sleeve_gate"] = st.checkbox(
            "Enable Independent Dual-Sleeve Gate (Unchecked = Single Monolithic Sleeve-1 Gate)",
            value=bool(h.get("use_dual_sleeve_gate", True)),
            key=f"{strat_key}_hgsa_dual_en",
        )
        g1, g2 = st.columns(2)
        with g1:
            st.markdown("*Sleeve 1 (Primary Leveraged Sleeve)*")
            s1a, s1b, s1c = st.columns(3)
            with s1a:
                h["sleeve1_ticker"] = st.text_input("Sleeve 1 ETF", value=str(h["sleeve1_ticker"]), key=f"{strat_key}_hgsa_s1_etf").strip().upper() or "TQQQ"
            with s1b:
                h["sleeve1_signal_ticker"] = st.text_input("Signal Ticker", value=str(h["sleeve1_signal_ticker"]), key=f"{strat_key}_hgsa_s1_sig").strip().upper() or "QQQ"
                strat_cfg["signal_ticker"] = h["sleeve1_signal_ticker"]
            with s1c:
                h["sleeve1_weight"] = float(st.number_input("Base Weight (%)", 0.0, 100.0, float(h["sleeve1_weight"]), 5.0, key=f"{strat_key}_hgsa_s1_w"))
            s1d, s1e, s1f, s1g = st.columns(4)
            with s1d:
                sig["s4_vol_days"] = int(st.number_input("Window (d)", 5, 120, int(sig.get("s4_vol_days", 20)), 1, key=f"{strat_key}_hgsa_s1_days"))
            with s1e:
                sig["s4_vol_threshold"] = float(st.number_input("Gate (%)", 10.0, 100.0, float(sig.get("s4_vol_threshold", 34.0)), 0.5, key=f"{strat_key}_hgsa_s1_th"))
            with s1f:
                sig["s4_tolerance_pct"] = float(st.number_input("Tol (+/-)", 0.0, 15.0, float(sig.get("s4_tolerance_pct", 2.0)), 0.5, key=f"{strat_key}_hgsa_s1_tol"))
            with s1g:
                sig["s4_delay_days"] = int(st.number_input("Delay (d)", 0, 5, int(sig.get("s4_delay_days", 1)), 1, key=f"{strat_key}_hgsa_s1_del"))
        with g2:
            st.markdown("*Sleeve 2 (Secondary Leveraged Sleeve)*")
            s2a, s2b, s2c = st.columns(3)
            with s2a:
                h["sleeve2_ticker"] = st.text_input("Sleeve 2 ETF", value=str(h["sleeve2_ticker"]), key=f"{strat_key}_hgsa_s2_etf").strip().upper() or "UPRO"
            with s2b:
                h["sleeve2_signal_ticker"] = st.text_input("Signal Ticker", value=str(h["sleeve2_signal_ticker"]), key=f"{strat_key}_hgsa_s2_sig").strip().upper() or "SPY"
                strat_cfg["secondary_signal_ticker"] = h["sleeve2_signal_ticker"]
            with s2c:
                h["sleeve2_weight"] = float(st.number_input("Base Weight (%)", 0.0, 100.0, float(h["sleeve2_weight"]), 5.0, key=f"{strat_key}_hgsa_s2_w"))
            s2d, s2e, s2f = st.columns(3)
            with s2d:
                h["sleeve2_vol_days"] = int(st.number_input("Window (d)", 5, 120, int(h.get("sleeve2_vol_days", 20)), 1, key=f"{strat_key}_hgsa_s2_days"))
            with s2e:
                h["sleeve2_vol_threshold"] = float(st.number_input("Gate (%)", 10.0, 100.0, float(h.get("sleeve2_vol_threshold", 26.0)), 0.5, key=f"{strat_key}_hgsa_s2_th"))
            with s2f:
                h["sleeve2_tolerance_pct"] = float(st.number_input("Tol (+/-)", 0.0, 15.0, float(h.get("sleeve2_tolerance_pct", 2.0)), 0.5, key=f"{strat_key}_hgsa_s2_tol"))

        st.markdown("**2. Risk-On Equity Weighting (40d Inverse-Vol Inside Combined Equity Bucket)**")
        eq1, eq2, eq3, eq4 = st.columns([1.6, 0.9, 0.9, 0.9])
        with eq1:
            cur_eqm = h.get("equity_weight_mode", HGSA_EQUITY_WEIGHT_MODES[1])
            h["equity_weight_mode"] = st.selectbox(
                "Equity Split Rule",
                options=HGSA_EQUITY_WEIGHT_MODES,
                index=HGSA_EQUITY_WEIGHT_MODES.index(cur_eqm) if cur_eqm in HGSA_EQUITY_WEIGHT_MODES else 1,
                key=f"{strat_key}_hgsa_eq_mode",
            )
        with eq2:
            h["inv_vol_days"] = int(st.number_input("Inv-Vol Days", 10, 120, int(h.get("inv_vol_days", 40)), 5, key=f"{strat_key}_hgsa_iv_days"))
        with eq3:
            h["min_sleeve1_share_pct"] = float(st.number_input("Min S1 Share (%)", 0.0, 80.0, float(h.get("min_sleeve1_share_pct", 25.0)), 5.0, key=f"{strat_key}_hgsa_min_s1"))
        with eq4:
            h["max_sleeve1_share_pct"] = float(st.number_input("Max S1 Share (%)", 20.0, 100.0, float(h.get("max_sleeve1_share_pct", 75.0)), 5.0, key=f"{strat_key}_hgsa_max_s1"))

        st.markdown("**3. Defensive Bond-Trend Escape Valve & Optional Credit Leverage Throttle**")
        dv1, dv2, dv3, dv4 = st.columns([1.5, 0.8, 0.8, 1.4])
        with dv1:
            cur_vm = h.get("def_valve_mode", HGSA_DEF_VALVE_MODES[1])
            h["def_valve_mode"] = st.selectbox(
                "Bond-Trend Escape Valve",
                options=HGSA_DEF_VALVE_MODES,
                index=HGSA_DEF_VALVE_MODES.index(cur_vm) if cur_vm in HGSA_DEF_VALVE_MODES else 1,
                key=f"{strat_key}_hgsa_valve_m",
            )
        with dv2:
            h["def_valve_sma_days"] = int(st.number_input("SMA (d)", 20, 252, int(h.get("def_valve_sma_days", 126)), 10, key=f"{strat_key}_hgsa_valve_sma"))
        with dv3:
            h["def_valve_delay_days"] = int(st.number_input("Delay (d)", 0, 5, int(h.get("def_valve_delay_days", 1)), 1, key=f"{strat_key}_hgsa_valve_del"))
        with dv4:
            cur_vs = h.get("def_valve_scope", HGSA_DEF_VALVE_SCOPES[0])
            h["def_valve_scope"] = st.selectbox(
                "Valve Scope",
                options=HGSA_DEF_VALVE_SCOPES,
                index=HGSA_DEF_VALVE_SCOPES.index(cur_vs) if cur_vs in HGSA_DEF_VALVE_SCOPES else 0,
                key=f"{strat_key}_hgsa_valve_sc",
            )

        ct1, ct2, ct3 = st.columns([2.0, 1.0, 1.0])
        with ct1:
            cur_ct = h.get("credit_throttle_mode", HGSA_CREDIT_THROTTLE_MODES[0])
            h["credit_throttle_mode"] = st.selectbox(
                "Optional HYG/IEF Credit Throttle (Defaults Off to Preserve 1988 History & Low Blend Corr)",
                options=HGSA_CREDIT_THROTTLE_MODES,
                index=HGSA_CREDIT_THROTTLE_MODES.index(cur_ct) if cur_ct in HGSA_CREDIT_THROTTLE_MODES else 0,
                key=f"{strat_key}_hgsa_ct_mode",
            )
        with ct2:
            h["sleeve1_2x_ticker"] = st.text_input("Sleeve 1 2x Swap", value=str(h.get("sleeve1_2x_ticker", "QLD")), key=f"{strat_key}_hgsa_s1_2x").strip().upper() or "QLD"
        with ct3:
            h["sleeve2_2x_ticker"] = st.text_input("Sleeve 2 2x Swap", value=str(h.get("sleeve2_2x_ticker", "SSO")), key=f"{strat_key}_hgsa_s2_2x").strip().upper() or "SSO"

    elif engine_mode in (
        "2-Tier Pure Volatility (Full / Half / Safe)",
        "4-Tier Unified Volatility (M&M Quintiles)",
    ):
        is_4tier = engine_mode == "4-Tier Unified Volatility (M&M Quintiles)"
        cols = st.columns(3 if is_4tier else 2)
        col_idx = 0
        if is_4tier:
            with cols[col_idx]:
                st.markdown("**S0: Ultra-Calm Peak Gear (< Threshold)**")
                sig["s0_vol_days"] = int(st.number_input("S0 Window (Days)", 5, 120, int(sig.get("s0_vol_days", 20)), 1, key=f"{strat_key}_t4_s0_days"))
                sig["s0_vol_threshold"] = float(st.number_input("S0 Threshold (%)", 5.0, 50.0, float(sig.get("s0_vol_threshold", 19.0)), 0.5, key=f"{strat_key}_t4_s0_th"))
                sig["s0_tolerance_pct"] = float(st.number_input("S0 Tolerance (+/- pts)", 0.0, 10.0, float(sig.get("s0_tolerance_pct", 1.5)), 0.5, key=f"{strat_key}_t4_s0_tol"))
                sig["s0_delay_days"] = int(st.number_input("S0 Delay (Days)", 0, 5, int(sig.get("s0_delay_days", 1)), 1, key=f"{strat_key}_t4_s0_del"))
            col_idx += 1

        with cols[col_idx]:
            st.markdown("**S2: Full Risk-On / Balanced Gate (< Threshold)**")
            sig["s2_vol_days"] = int(st.number_input("S2 Window (Days)", 5, 120, int(sig["s2_vol_days"]), 1, key=f"{strat_key}_t2_s2_days"))
            sig["s2_vol_threshold"] = float(st.number_input("S2 Threshold (%)", 5.0, 80.0, float(sig["s2_vol_threshold"]), 0.5, key=f"{strat_key}_t2_s2_th"))
            sig["s2_tolerance_pct"] = float(st.number_input("S2 Tolerance (+/- pts)", 0.0, 15.0, float(sig["s2_tolerance_pct"]), 0.5, key=f"{strat_key}_t2_s2_tol"))
            sig["s2_delay_days"] = int(st.number_input("S2 Delay (Days)", 0, 5, int(sig["s2_delay_days"]), 1, key=f"{strat_key}_t2_s2_del"))
        col_idx += 1

        with cols[col_idx]:
            st.markdown("**S4: Half Risk-On / Safe Assets Gate (< Threshold)**")
            sig["s4_vol_days"] = int(st.number_input("S4 Window (Days)", 5, 120, int(sig["s4_vol_days"]), 1, key=f"{strat_key}_t2_s4_days"))
            sig["s4_vol_threshold"] = float(st.number_input("S4 Threshold (%)", 10.0, 100.0, float(sig["s4_vol_threshold"]), 0.5, key=f"{strat_key}_t2_s4_th"))
            sig["s4_tolerance_pct"] = float(st.number_input("S4 Tolerance (+/- pts)", 0.0, 15.0, float(sig["s4_tolerance_pct"]), 0.5, key=f"{strat_key}_t2_s4_tol"))
            sig["s4_delay_days"] = int(st.number_input("S4 Delay (Days)", 0, 5, int(sig["s4_delay_days"]), 1, key=f"{strat_key}_t2_s4_del"))

    else:
        sig["use_s5"] = st.checkbox("Enable Fast Shock Filter (S5)", value=bool(sig.get("use_s5", False)), key=f"{strat_key}_use_s5")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**S1: Primary Trend (Price > EMA)**")
            sig["s1_ema_days"] = int(st.number_input("EMA Window (Days)", 10, 400, int(sig["s1_ema_days"]), 5, key=f"{strat_key}_exp_s1_days"))
            sig["s1_tolerance_pct"] = float(st.number_input("Symmetric Tolerance (+/- %)", 0.0, 10.0, float(sig["s1_tolerance_pct"]), 0.25, key=f"{strat_key}_exp_s1_tol"))
            sig["s1_delay_days"] = int(st.number_input("Execution Delay (Days)", 0, 5, int(sig["s1_delay_days"]), 1, key=f"{strat_key}_exp_s1_del"))
        with c2:
            st.markdown("**S2: Calm Bull Volatility Gate (< Threshold)**")
            sig["s2_vol_days"] = int(st.number_input("S2 Window (Days)", 5, 120, int(sig["s2_vol_days"]), 1, key=f"{strat_key}_exp_s2_days"))
            sig["s2_vol_threshold"] = float(st.number_input("S2 Threshold (%)", 5.0, 80.0, float(sig["s2_vol_threshold"]), 0.5, key=f"{strat_key}_exp_s2_th"))
            sig["s2_tolerance_pct"] = float(st.number_input("S2 Tolerance (+/- pts)", 0.0, 15.0, float(sig["s2_tolerance_pct"]), 0.5, key=f"{strat_key}_exp_s2_tol"))
            sig["s2_delay_days"] = int(st.number_input("S2 Delay (Days)", 0, 5, int(sig["s2_delay_days"]), 1, key=f"{strat_key}_exp_s2_del"))
        with c3:
            st.markdown("**S4: Volatile Bull / Crisis Gate (< Threshold)**")
            sig["s4_vol_days"] = int(st.number_input("S4 Window (Days)", 5, 120, int(sig["s4_vol_days"]), 1, key=f"{strat_key}_exp_s4_days"))
            sig["s4_vol_threshold"] = float(st.number_input("S4 Threshold (%)", 10.0, 100.0, float(sig["s4_vol_threshold"]), 0.5, key=f"{strat_key}_exp_s4_th"))
            sig["s4_tolerance_pct"] = float(st.number_input("S4 Tolerance (+/- pts)", 0.0, 15.0, float(sig["s4_tolerance_pct"]), 0.5, key=f"{strat_key}_exp_s4_tol"))
            sig["s4_delay_days"] = int(st.number_input("S4 Delay (Days)", 0, 5, int(sig["s4_delay_days"]), 1, key=f"{strat_key}_exp_s4_del"))
        if sig["use_s5"]:
            st.markdown("**S5: Short-Term Volatility Shock Gate**")
            s5c1, s5c2, s5c3, s5c4 = st.columns(4)
            with s5c1:
                sig["s5_vol_days"] = int(st.number_input("S5 Window (Days)", 2, 30, int(sig["s5_vol_days"]), 1, key=f"{strat_key}_exp_s5_days"))
            with s5c2:
                sig["s5_vol_threshold"] = float(st.number_input("S5 Threshold (%)", 10.0, 100.0, float(sig["s5_vol_threshold"]), 0.5, key=f"{strat_key}_exp_s5_th"))
            with s5c3:
                sig["s5_tolerance_pct"] = float(st.number_input("S5 Tolerance (+/- pts)", 0.0, 15.0, float(sig["s5_tolerance_pct"]), 0.5, key=f"{strat_key}_exp_s5_tol"))
            with s5c4:
                sig["s5_delay_days"] = int(st.number_input("S5 Delay (Days)", 0, 5, int(sig["s5_delay_days"]), 1, key=f"{strat_key}_exp_s5_del"))

    st.divider()
    sig["use_vix_overlay"] = st.checkbox(
        "Enable Forward-Looking ^VIX / ^VIX3M Term Structure Assist (Starts Jul 2006; Graceful Pre-2006 Fallback)",
        value=bool(sig.get("use_vix_overlay", False)),
        key=f"{strat_key}_use_vix_ov",
        help="Steps down risk early when VIX inverts above VIX3M (> 1.00) and allows partial re-entry when contango returns (< 0.95).",
    )
    with st.container():
        vc1, vc2, vc3, vc4 = st.columns(4)
        with vc1:
            sig["vix_inversion_exit"] = float(st.number_input("Inversion Trigger (VIX/VIX3M >)", 0.85, 1.30, float(sig.get("vix_inversion_exit", 1.00)), 0.02, format="%.2f", key=f"{strat_key}_vix_inv"))
            sig["vix_delay_days"] = int(st.number_input("VIX Signal Delay (Days)", 0, 5, int(sig.get("vix_delay_days", 1)), 1, key=f"{strat_key}_vix_del"))
        with vc2:
            if engine_mode == "Continuous Inverse-Vol (Moreira & Muir)":
                sig["vix_inversion_cap_pct"] = float(st.number_input("Inversion Risk-On Cap (%)", 0.0, 90.0, float(sig.get("vix_inversion_cap_pct", 50.0)), 10.0, key=f"{strat_key}_vix_cap"))
            else:
                cur_va = sig.get("vix_exit_action", VIX_EXIT_ACTIONS[0])
                sig["vix_exit_action"] = st.selectbox("Inversion Action", options=VIX_EXIT_ACTIONS, index=VIX_EXIT_ACTIONS.index(cur_va) if cur_va in VIX_EXIT_ACTIONS else 0, key=f"{strat_key}_vix_act")
        with vc3:
            sig["vix_enable_fast_reentry"] = st.checkbox("Allow Contango Fast Re-Entry", value=bool(sig.get("vix_enable_fast_reentry", True)), key=f"{strat_key}_vix_re_en")
            sig["vix_contango_reentry"] = float(st.number_input("Contango Trigger (VIX/VIX3M <)", 0.75, 1.05, float(sig.get("vix_contango_reentry", 0.95)), 0.01, format="%.2f", key=f"{strat_key}_vix_cnt"))
        with vc4:
            sig["vix_reentry_max_vol"] = float(st.number_input("Re-Entry Max Vol Guardrail (%)", 25.0, 100.0, float(sig.get("vix_reentry_max_vol", 45.0)), 2.5, key=f"{strat_key}_vix_maxv"))

    if not is_hgsa_mode(engine_mode):
        st.divider()
        sig["use_ief_shy_router"] = st.checkbox(
            "Enable IEF / SHY Defensive-Sleeve Rate Momentum Router (Diverts IEF/UST/TYD to PULS/BIL When Rates Rise)",
            value=bool(sig.get("use_ief_shy_router", False)),
            key=f"{strat_key}_use_ief_shy_rt",
            help="Whenever total-return IEF/SHY <= SMA_N on a defensive tier, routes specified Treasury tickers into the fallback ETF/blend.",
        )
        with st.container():
            rc1, rc2, rc3, rc4, rc5 = st.columns([0.9, 0.8, 1.3, 1.3, 1.0])
            with rc1:
                sig["ief_shy_sma_days"] = int(st.number_input("IEF/SHY SMA (d)", 20, 252, int(sig.get("ief_shy_sma_days", 126)), 10, key=f"{strat_key}_rt_sma"))
            with rc2:
                sig["ief_shy_delay_days"] = int(st.number_input("Delay (d)", 0, 5, int(sig.get("ief_shy_delay_days", 1)), 1, key=f"{strat_key}_rt_del"))
            with rc3:
                sig["ief_shy_target_tickers"] = st.text_input(
                    "Target Bond Tickers",
                    value=str(sig.get("ief_shy_target_tickers", "IEF, UST, TYD")),
                    key=f"{strat_key}_rt_tgts",
                ).strip().upper()
            with rc4:
                sig["ief_shy_fallback_spec"] = st.text_input(
                    "Fallback ETF or Blend",
                    value=str(sig.get("ief_shy_fallback_spec", "PULS")),
                    key=f"{strat_key}_rt_fb",
                    help="Single ticker (PULS or BIL) or weighted blend (50% PULS, 50% GLDM).",
                ).strip()
            with rc5:
                sig["ief_shy_apply_all_regimes"] = st.checkbox(
                    "All Regimes",
                    value=bool(sig.get("ief_shy_apply_all_regimes", False)),
                    key=f"{strat_key}_rt_all",
                    help="Unchecked (default): only routes defensive tiers (Safe Assets / Volatile Bull).",
                )

def render_hgsa_allocations_editor(strat_key: str, strat_cfg: Dict) -> bool:
    """Editable ballast and primary/rate-shock defensive mixes for HGS-Adaptive."""
    h = deep_merge_defaults(_base_hgsa_defaults(), strat_cfg.get("hgsa", {}) or {})
    strat_cfg["hgsa"] = h
    eq_tot = float(h.get("sleeve1_weight", 40.0)) + float(h.get("sleeve2_weight", 30.0))
    bal_pct = max(0.0, 100.0 - eq_tot)
    st.caption(
        f"Equity bucket ({eq_tot:.0f}% total: {h.get('sleeve1_ticker', 'TQQQ')} + {h.get('sleeve2_ticker', 'UPRO')}) is sized in Section 2. "
        f"Configure the remaining {bal_pct:.0f}% Risk-On Ballast plus your Primary Safe and Rate-Shock Safe mixes below (each table sums to 100%)."
    )
    sections = [
        ("risk_on_ballast", f"Risk-On Ballast (Scales to {bal_pct:.0f}% in Full Risk-On)"),
        ("safe_primary", "Primary Safe Mix (Bonds Healthy)"),
        ("safe_rate_shock", "Rate-Shock Safe Mix (Bond Valve Triggered)"),
    ]
    all_valid = True
    cols = st.columns(3)
    for col, (field_k, title_lbl) in zip(cols, sections):
        with col:
            st.markdown(f"**{title_lbl}**")
            rows = h.get(field_k, [])
            df_in = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["ticker", "weight"])
            df_in = df_in.rename(columns={"ticker": "Ticker", "weight": "Weight (%)"})
            edited = st.data_editor(
                df_in,
                num_rows="dynamic",
                width="stretch",
                hide_index=True,
                column_config={
                    "Ticker": st.column_config.TextColumn("Ticker", required=True),
                    "Weight (%)": st.column_config.NumberColumn("Weight (%)", min_value=0.0, max_value=100.0, step=5.0, format="%.1f", required=True),
                },
                key=f"{strat_key}_hgsa_ed_{field_k}",
            )
            cleaned = []
            tot_w = 0.0
            for _, r in edited.iterrows():
                t = str(r.get("Ticker", "")).strip().upper()
                w_raw = r.get("Weight (%)", 0.0)
                if not t or t == "NAN" or pd.isna(w_raw):
                    continue
                w = float(w_raw)
                cleaned.append({"ticker": t, "weight": w})
                tot_w += w
            h[field_k] = cleaned
            if abs(tot_w - 100.0) <= 0.15:
                st.caption(f"Total weight: {tot_w:.1f}% (Valid)")
            else:
                st.error(f"Total weight: {tot_w:.1f}% (Must equal 100%)")
                all_valid = False
    return all_valid


def render_civ_rbe_allocations_editor(strat_key: str, strat_cfg: Dict) -> bool:
    """Editable prior risk-budget sleeves for CIV-RBE."""
    c = deep_merge_defaults(_base_civ_rbe_defaults(), strat_cfg.get("civ_rbe", {}) or {})
    strat_cfg["civ_rbe"] = c
    st.caption(
        "Prior risk weights set each sleeve's baseline share of the target volatility budget before continuous "
        "inverse-volatility scaling. Surplus budget routes automatically into your Defensive Yield Anchor "
        f"({c.get('defensive_ticker', 'PULS')})."
    )
    rows = c.get("risk_sleeves", [])
    df_in = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["ticker", "prior_weight"])
    df_in = df_in.rename(columns={"ticker": "Ticker", "prior_weight": "Prior Risk Weight (%)"})
    edited = st.data_editor(
        df_in,
        num_rows="dynamic",
        width="stretch",
        hide_index=True,
        column_config={
            "Ticker": st.column_config.TextColumn("Ticker", required=True),
            "Prior Risk Weight (%)": st.column_config.NumberColumn("Prior Risk Weight (%)", min_value=0.0, max_value=100.0, step=5.0, format="%.1f", required=True),
        },
        key=f"{strat_key}_civ_sleeves_ed",
    )
    cleaned = []
    tot_w = 0.0
    for _, r in edited.iterrows():
        t = str(r.get("Ticker", "")).strip().upper()
        w_raw = r.get("Prior Risk Weight (%)", 0.0)
        if not t or t == "NAN" or pd.isna(w_raw):
            continue
        w = float(w_raw)
        cleaned.append({"ticker": t, "prior_weight": w})
        tot_w += w
    c["risk_sleeves"] = cleaned
    if abs(tot_w - 100.0) <= 0.15 and cleaned:
        st.caption(f"Total prior risk budget: {tot_w:.1f}% (Valid)")
        return True
    st.error(f"Total prior risk budget: {tot_w:.1f}% (Must equal 100%)")
    return False


def render_allocations_editor(strat_key: str, strat_cfg: Dict) -> bool:
    engine_mode = strat_cfg.get("engine_mode", ENGINE_MODES[0])
    if is_haa_mode(engine_mode):
        return render_haa_universe_editor(strat_key, strat_cfg)
    if is_hgsa_mode(engine_mode):
        return render_hgsa_allocations_editor(strat_key, strat_cfg)
    if is_civ_rbe_mode(engine_mode):
        return render_civ_rbe_allocations_editor(strat_key, strat_cfg)
    if is_v106_mode(engine_mode):
        from v106_engine import V106_PROFILES
        v = deep_merge_defaults(_base_v106_defaults(), strat_cfg.get("v106", {}) or {})
        prof = V106_PROFILES.get(v["tier_key"], V106_PROFILES["T2"])
        ov = prof["risk_overlay"]
        st.info(
            f"**{prof['name']}** | Peer: `{prof['benchmark_peer']}` | "
            f"Caps: 3x <= {ov['max_single_3x_equity_bond']*100:.0f}%, 2x <= {ov['max_single_2x_equity']*100:.1f}%, "
            f"Lev <= {ov['max_combined_leveraged_all']*100:.0f}%, Tech <= {ov['max_combined_tech_semi']*100:.0f}%, "
            f"Comm <= {ov['max_combined_commodity_metals']*100:.0f}%, Single <= {ov['max_single_asset']*100:.0f}%, "
            f"Dust Floor: {ov['dust_pruning_floor']*100:.1f}% | Idle Cash -> `{v['idle_cash_ticker']}`."
        )
        return True
    if is_disc172_mode(engine_mode):
        d = deep_merge_defaults(_base_disc172_defaults(), strat_cfg.get("disc172", {}) or {})
        t_list = [t for t in d.get("tickers", []) if not (d.get("dedupe_gold") and t == "GLD")]
        st.info(
            f"Discovery #172 dynamically allocates across {len(t_list)} Roth-compatible ETFs ({', '.join(t_list)}): "
            f"Offensive Growth (60d beta >= 0.85) + Trend-Filtered Defensive Ballast (60d beta < 0.45 & 13612U > 0, else SPAXX) "
            "with 70/30 month-end buffering and daily QQQ downside-semivol switching."
        )
        return True

    active_regs = get_active_regimes(engine_mode)
    highlight_reg = st.session_state.get(f"{strat_key}_highlight_regime")



    all_valid = True
    cols = st.columns(len(active_regs))

    for col, reg_name in zip(cols, active_regs):
        disp = get_regime_display_label(reg_name, engine_mode)
        with col:
            if highlight_reg == reg_name:
                st.markdown(f'<div class="regime-highlight-hdr">{disp} (Selected Target)</div>', unsafe_allow_html=True)
            else:
                st.markdown(f"**{disp}**")

            rows = strat_cfg["allocations"].get(reg_name, [])
            df_in = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["ticker", "weight"])
            df_in = df_in.rename(columns={"ticker": "Ticker", "weight": "Weight (%)"})

            edited = st.data_editor(
                df_in,
                num_rows="dynamic",
                width="stretch",
                hide_index=True,
                column_config={
                    "Ticker": st.column_config.TextColumn("Ticker", required=True),
                    "Weight (%)": st.column_config.NumberColumn("Weight (%)", min_value=-100.0, max_value=200.0, step=1.0, format="%.1f", required=True),
                },
                key=f"{strat_key}_alloc_ed_{reg_name}",
            )

            cleaned_rows = []
            total_w = 0.0
            for _, r in edited.iterrows():
                t = str(r.get("Ticker", "")).strip().upper()
                w_raw = r.get("Weight (%)", 0.0)
                if not t or t == "NAN" or pd.isna(w_raw):
                    continue
                w = float(w_raw)
                cleaned_rows.append({"ticker": t, "weight": w})
                total_w += w

            strat_cfg["allocations"][reg_name] = cleaned_rows
            if abs(total_w - 100.0) <= 0.05:
                st.caption(f"Total weight: {total_w:.1f}% (Valid)")
            else:
                st.error(f"Total weight: {total_w:.1f}% (Must equal 100%)")
                all_valid = False

    return all_valid


def _check_allocations_valid(strat_cfg: Dict) -> bool:
    engine_mode = strat_cfg.get("engine_mode", ENGINE_MODES[0])
    if is_haa_mode(engine_mode):
        haa = strat_cfg.get("haa", {})
        return bool(haa.get("offensive_universe")) and bool(haa.get("defensive_universe"))
    if is_v106_mode(engine_mode) or is_disc172_mode(engine_mode):
        return True
    if is_civ_rbe_mode(engine_mode):
        c = deep_merge_defaults(_base_civ_rbe_defaults(), strat_cfg.get("civ_rbe", {}) or {})
        rows = c.get("risk_sleeves", [])
        tot = sum(float(r.get("prior_weight", 0.0)) for r in rows if str(r.get("ticker", "")).strip())
        return abs(tot - 100.0) <= 0.15
    if is_hgsa_mode(engine_mode):
        h = deep_merge_defaults(_base_hgsa_defaults(), strat_cfg.get("hgsa", {}) or {})
        for field_k in ("risk_on_ballast", "safe_primary", "safe_rate_shock"):
            rows = h.get(field_k, [])
            tot = sum(float(r.get("weight", 0.0)) for r in rows if str(r.get("ticker", "")).strip())
            if abs(tot - 100.0) > 0.15:
                return False
        return True
    for reg_name in get_active_regimes(engine_mode):
        rows = strat_cfg.get("allocations", {}).get(reg_name, [])
        tot = sum(float(r.get("weight", 0.0)) for r in rows if str(r.get("ticker", "")).strip())
        if abs(tot - 100.0) > 0.05:
            return False
    return True


def render_backtest_section(
    strat_key: str,
    strat_cfg: Dict,
    prices_df: pd.DataFrame,
    ui_mode: str,
) -> None:
    engine_mode = strat_cfg.get("engine_mode", ENGINE_MODES[0])
    is_haa = is_haa_mode(engine_mode)
    collapse_others = st.session_state.pop(f"{strat_key}_collapse_other_cfg", False)
    expand_alloc = st.session_state.pop(f"{strat_key}_expand_alloc", False)
    should_scroll = st.session_state.pop(f"{strat_key}_scroll_to_alloc", False)
    highlight_reg = st.session_state.get(f"{strat_key}_highlight_regime")

    applied_msg = st.session_state.pop(f"{strat_key}_applied_msg", None)
    if applied_msg:
        st.success(applied_msg)

    if highlight_reg:
        nav_c1, nav_c2 = st.columns([3.0, 1.2])
        with nav_c1:
            info_txt = (
                "Configure HAA offensive/defensive assets, 2x swap mappings, and leverage mode below."
                if is_haa
                else f"Viewing ETFs for selected regime: {get_regime_display_label(highlight_reg, engine_mode)}"
            )
            st.info(info_txt)
        with nav_c2:
            st.button(
                "<- Back to Live Signal Monitor",
                key=f"{strat_key}_back_to_live_btn",
                on_click=_cb_back_to_live_monitor,
                args=(strat_key,),
                width="stretch",
            )

    p_c1, p_c2, p_c3 = st.columns([2.6, 1.1, 1.1])
    preset_names = list(STRATEGY_PRESETS.keys())
    if strat_key == "haa_light" and "Light HAA-Balanced (50% HAA / 50% PULS Ultra-Short Bond)" in preset_names:
        default_p_idx = preset_names.index("Light HAA-Balanced (50% HAA / 50% PULS Ultra-Short Bond)")
    elif strat_key == "factor_real9" and "FactorReal9 (TIP + HYG/IEF Strict AND / Top 4 InvV40 -> TLT/IEF/PULS)" in preset_names:
        default_p_idx = preset_names.index("FactorReal9 (TIP + HYG/IEF Strict AND / Top 4 InvV40 -> TLT/IEF/PULS)")
    elif strat_key == "baa_g12" and "BAA-G12 Balanced (Keller & Keuning 2022)" in preset_names:
        default_p_idx = preset_names.index("BAA-G12 Balanced (Keller & Keuning 2022)")
    elif strat_key == "vaa_g4" and "VAA-G4 (Vigilant Asset Allocation, Keller & Keuning 2017)" in preset_names:
        default_p_idx = preset_names.index("VAA-G4 (Vigilant Asset Allocation, Keller & Keuning 2017)")
    elif strat_key == "gem_adm" and "Global Dual Momentum (GEM, Antonacci 2014)" in preset_names:
        default_p_idx = preset_names.index("Global Dual Momentum (GEM, Antonacci 2014)")
    elif strat_key == "sma_trend" and "200-Day SMA Trend + 2x Leverage (SSO / IEF->PULS Router)" in preset_names:
        default_p_idx = preset_names.index("200-Day SMA Trend + 2x Leverage (SSO / IEF->PULS Router)")
    elif strat_key == "aaa_mv" and "Adaptive Asset Allocation (Min-Variance Top 5 of 10)" in preset_names:
        default_p_idx = preset_names.index("Adaptive Asset Allocation (Min-Variance Top 5 of 10)")
    elif is_haa and "HAA-Balanced (1x Classic Keller & Keuning)" in preset_names:
        default_p_idx = preset_names.index("HAA-Balanced (1x Classic Keller & Keuning)")
    elif strat_key == "mid_ladder_adaptive" and "HGS-Adaptive (Dual-Sleeve QQQ/SPY + InvVol40 + IEF/SHY -> KMLM/PULS)" in preset_names:
        default_p_idx = preset_names.index("HGS-Adaptive (Dual-Sleeve QQQ/SPY + InvVol40 + IEF/SHY -> KMLM/PULS)")
    elif strat_key == "mid_ladder" and "High Growth Switch 40/30 Binary S4 (20d Downside Semivariance)" in preset_names:
        default_p_idx = preset_names.index("High Growth Switch 40/30 Binary S4 (20d Downside Semivariance)")
    elif strat_key == "lv_ladder" and "Balanced Factor Core Binary S4 (20d Downside Semivariance)" in preset_names:
        default_p_idx = preset_names.index("Balanced Factor Core Binary S4 (20d Downside Semivariance)")
    elif strat_key == "aggressive_ladder" and "Aggressive Tech Binary S4 (20d Downside Semivariance)" in preset_names:
        default_p_idx = preset_names.index("Aggressive Tech Binary S4 (20d Downside Semivariance)")
    else:
        default_p_idx = 0
    with p_c1:
        sel_preset = st.selectbox(
            "Quick-Load Strategy Preset (HAA / Return-Stacked HAA / Leveraged HAA / Vol Ladders)",
            options=preset_names,
            index=default_p_idx,
            key=f"{strat_key}_preset_sel",
        )
    with p_c2:
        st.write("")
        st.write("")
        if st.button("Apply Preset to Tab", key=f"{strat_key}_apply_preset_btn", width="stretch"):
            apply_preset_to_strategy(strat_key, sel_preset)
            st.session_state[f"{strat_key}_applied_msg"] = f"Loaded preset: {sel_preset}"
            st.rerun()
    with p_c3:
        st.write("")
        st.write("")
        if st.button("Snap to Max History", key=f"{strat_key}_snap_max_hist", width="stretch"):
            earliest = prices_df.index.min().date()
            st.session_state["config"]["strategies"][strat_key]["backtest"]["start_date"] = earliest.isoformat()
            st.session_state.pop(f"{strat_key}_bt_start_dt", None)
            st.session_state[f"{strat_key}_applied_msg"] = f"Snapped Start Date to {earliest.isoformat()}."
            st.rerun()

    anchor_id = f"regime-allocations-{strat_key}"
    st.markdown(f'<div id="{anchor_id}"></div>', unsafe_allow_html=True)

    # All configuration inputs live inside st.form so edits NEVER auto-refresh until Apply New Settings is clicked
    draft_cfg = copy.deepcopy(strat_cfg)
    draft_bt = draft_cfg["backtest"]

    with st.form(key=f"{strat_key}_cfg_form"):
        top_apply = _render_floating_apply_submit("Apply New Settings")

        is_hgsa = is_hgsa_mode(engine_mode)
        is_civ = is_civ_rbe_mode(engine_mode)
        is_v106 = is_v106_mode(engine_mode)
        sec1_title = (
            "1. HAA Offensive & Defensive Universe (and 2x ETF Swaps)"
            if is_haa
            else (
                "1. HGS-Adaptive Risk-On Ballast, Primary Safe & Rate-Shock Escape Mixes"
                if is_hgsa
                else (
                    "1. Neutrino Quant v1.0.6 Frozen Risk Caps & Pool Summary"
                    if is_v106
                    else (
                        "1. CIV-RBE Prior Risk-Budget Sleeves"
                        if is_civ
                        else "1. Regime Allocations (ETFs in Each Active Tier)"
                    )
                )
            )
        )
        with st.expander(sec1_title, expanded=(expand_alloc or False)):
            render_allocations_editor(strat_key, draft_cfg)

        sec2_title = (
            "2. HAA Canary, Lookbacks, Leverage Mode & Financing Rules"
            if is_haa
            else (
                "2. HGS-Adaptive Dual-Sleeve Gates, 40d Inv-Vol Weighting & Bond-Trend Escape Valve"
                if is_hgsa
                else (
                    "2. Neutrino Quant v1.0.6 Tier, Idle Cash Sweep & Slippage Model"
                    if is_v106
                    else (
                        "2. CIV-RBE Dual-Speed Target Vol, Gross Cap & Drift Band"
                        if is_civ
                        else "2. Engine Mode, Volatility Estimator, VIX Assist & Signal Rules"
                    )
                )
            )
        )
        with st.expander(sec2_title, expanded=(not collapse_others)):
            render_signal_config_editor(strat_key, draft_cfg, ui_mode)

        with st.expander("3. Backtest Window, Benchmark, Slippage, Rebalancing & Cash Flows", expanded=False):
            r1_c1, r1_c2, r1_c3, r1_c4 = st.columns([1.0, 1.0, 1.0, 1.6])
            with r1_c1:
                draft_bt["starting_value"] = float(
                    st.number_input("Starting Value ($)", 100.0, 100000000.0, float(draft_bt.get("starting_value", 10000.0)), 1000.0, key=f"{strat_key}_bt_start_val")
                )
            with r1_c2:
                try:
                    s_dt_default = dt.date.fromisoformat(draft_bt.get("start_date", "2001-01-01"))
                except Exception:
                    s_dt_default = dt.date(2001, 1, 1)
                draft_bt["start_date"] = st.date_input("Start Date", value=s_dt_default, min_value=dt.date(1970, 1, 1), max_value=dt.date.today(), key=f"{strat_key}_bt_start_dt").isoformat()
            with r1_c3:
                try:
                    e_dt_default = dt.date.fromisoformat(draft_bt.get("end_date", dt.date.today().isoformat()))
                except Exception:
                    e_dt_default = dt.date.today()
                draft_bt["end_date"] = st.date_input("End Date", value=e_dt_default, min_value=dt.date(1970, 1, 1), max_value=dt.date.today(), key=f"{strat_key}_bt_end_dt").isoformat()
            with r1_c4:
                bench_in = st.text_input(
                    "Benchmark Ticker(s)",
                    value=str(draft_bt.get("benchmark_ticker", "SPY")),
                    key=f"{strat_key}_bt_bench",
                    placeholder="e.g., SPY or 57% QQQ, 43% S&P 500",
                    help="Enter a single ticker (SPY) or a weighted blend (57% QQQ, 43% S&P 500 or 63% ITOT, 37% VXUS). Multi-ticker benchmarks rebalance quarterly.",
                ).strip()
                draft_bt["benchmark_ticker"] = bench_in or "SPY"
                _, parsed_b_lbl = parse_benchmark_spec(draft_bt["benchmark_ticker"])
                st.caption(f"Parsed benchmark: {parsed_b_lbl}")

            r2_c1, r2_c2, r2_c3, r2_c4 = st.columns(4)
            with r2_c1:
                if is_haa:
                    st.caption("HAA evaluates strictly at month-end close and tracks daily NAV.")
                else:
                    freq_opts = ["Daily", "Weekly"]
                    cur_freq = draft_bt.get("trading_frequency", "Daily")
                    draft_bt["trading_frequency"] = st.selectbox("Trading Frequency", options=freq_opts, index=freq_opts.index(cur_freq) if cur_freq in freq_opts else 0, key=f"{strat_key}_bt_freq")
            with r2_c2:
                if is_haa:
                    st.caption("Monthly HAA rebalance resets all active slots automatically.")
                else:
                    reb_opts = ["Switch + 90-Day Quarterly", "Custom Drift Band", "Switch-Only", "Daily"]
                    cur_reb = draft_bt.get("rebalance_policy", "Switch + 90-Day Quarterly")
                    if cur_reb == "5% Drift Band":
                        cur_reb = "Custom Drift Band"
                    draft_bt["rebalance_policy"] = st.selectbox("Intra-Regime Rebalance Policy", options=reb_opts, index=reb_opts.index(cur_reb) if cur_reb in reb_opts else 0, key=f"{strat_key}_bt_reb")
            with r2_c3:
                draft_bt["annual_drag_pct"] = float(st.number_input("Annual Fee / Drag (%)", 0.0, 5.0, float(draft_bt.get("annual_drag_pct", 0.05)), 0.05, format="%.2f", key=f"{strat_key}_bt_drag"))
            with r2_c4:
                draft_bt["trading_cost_pct"] = float(st.number_input("Base One-Way Slippage (%)", 0.0, 2.0, float(draft_bt.get("trading_cost_pct", 0.05)), 0.01, format="%.2f", key=f"{strat_key}_bt_cost"))

            r3_c1, r3_c2, r3_c3, r3_c4 = st.columns(4)
            with r3_c1:
                if not is_haa:
                    draft_bt["drift_band_pct"] = float(st.number_input("Drift Band Threshold (%)", 1.0, 25.0, float(draft_bt.get("drift_band_pct", 5.0)), 0.5, format="%.1f", key=f"{strat_key}_bt_drift"))
                    cur_wd_idx = int(draft_bt.get("weekly_offset", 4))
                    sel_wd = st.selectbox("Weekly Evaluation Day", options=WEEKDAY_NAMES, index=cur_wd_idx if 0 <= cur_wd_idx <= 4 else 4, key=f"{strat_key}_bt_wd")
                    draft_bt["weekly_offset"] = WEEKDAY_MAP[sel_wd]
                else:
                    st.caption("Crisis-spread slippage adds extra spread penalty during risk-off transitions.")
            with r3_c2:
                draft_bt["use_crisis_slippage"] = st.checkbox("Crisis-Spread Slippage", value=bool(draft_bt.get("use_crisis_slippage", False)), key=f"{strat_key}_bt_use_cslip")
            with r3_c3:
                draft_bt["crisis_slippage_extra_pct"] = float(st.number_input("Extra Crisis Spread (%)", 0.0, 1.0, float(draft_bt.get("crisis_slippage_extra_pct", 0.15)), 0.05, format="%.2f", key=f"{strat_key}_bt_cslip_ex"))
            with r3_c4:
                draft_bt["crisis_vol_trigger_pct"] = float(st.number_input("Crisis Vol Trigger (%)", 15.0, 60.0, float(draft_bt.get("crisis_vol_trigger_pct", 30.0)), 2.0, format="%.1f", key=f"{strat_key}_bt_cslip_v"))

            st.markdown("**Recurring & One-Time Cash Flows** (positive = deposit, negative = withdrawal)")
            cf_c1, cf_c2, cf_c3 = st.columns([1.1, 1.1, 1.8])
            with cf_c1:
                draft_bt["recurring_cashflow"] = float(st.number_input("Recurring Cash Flow ($)", -1000000.0, 1000000.0, float(draft_bt.get("recurring_cashflow", 0.0)), 100.0, key=f"{strat_key}_bt_rec_cf"))
            with cf_c2:
                cf_freqs = ["Weekly", "Monthly", "Quarterly", "Yearly"]
                cur_cf_f = draft_bt.get("recurring_frequency", "Monthly")
                draft_bt["recurring_frequency"] = st.selectbox("Recurring Frequency", options=cf_freqs, index=cf_freqs.index(cur_cf_f) if cur_cf_f in cf_freqs else 1, key=f"{strat_key}_bt_rec_freq")
            with cf_c3:
                existing_ot = draft_bt.get("one_time_cashflows", [])
                ot_rows = []
                for item in existing_ot:
                    try:
                        ot_rows.append({"Date": dt.date.fromisoformat(str(item["date"])), "Amount ($)": float(item["amount"])})
                    except Exception:
                        continue
                ot_df_in = (
                    pd.DataFrame(ot_rows)
                    if ot_rows
                    else pd.DataFrame({"Date": pd.Series(dtype="object"), "Amount ($)": pd.Series(dtype="float64")})
                )
                ot_edited = st.data_editor(
                    ot_df_in, num_rows="dynamic", width="stretch", hide_index=True,
                    column_config={
                        "Date": st.column_config.DateColumn("One-Time Date", required=True),
                        "Amount ($)": st.column_config.NumberColumn("Amount ($)", step=500.0, format="%.2f", required=True),
                    },
                    key=f"{strat_key}_bt_ot_cf",
                )
                cleaned_ot = []
                for _, r in ot_edited.iterrows():
                    d_val = r.get("Date")
                    a_val = r.get("Amount ($)")
                    if pd.isna(d_val) or pd.isna(a_val):
                        continue
                    d_str = d_val.isoformat() if isinstance(d_val, (dt.date, dt.datetime)) else str(d_val)[:10]
                    cleaned_ot.append({"date": d_str, "amount": float(a_val)})
                draft_bt["one_time_cashflows"] = cleaned_ot

        bot_apply = st.form_submit_button(
            "Apply New Settings & Recalculate",
            type="primary",
            width="stretch",
        )

    if top_apply or bot_apply:
        st.session_state["config"]["strategies"][strat_key] = draft_cfg
        st.session_state[f"{strat_key}_applied_msg"] = (
            "Applied new settings for this session. Use Download Settings (.json) to save them on your computer."
            if is_cloud_mode()
            else "Applied new settings and recalculated backtest. Click Save Settings to persist to disk."
        )
        st.rerun()

    if should_scroll:
        components.html(
            f"""
            <script>
                const el = window.parent.document.getElementById("{anchor_id}");
                if (el) {{ el.scrollIntoView({{ behavior: "smooth", block: "start" }}); }}
            </script>
            """,
            height=0,
        )

    bt_cfg = strat_cfg["backtest"]
    allocs_valid = _check_allocations_valid(strat_cfg)
    if not allocs_valid:
        st.warning("Fix the configuration errors above before running the backtest.")
        return

    bt_res = run_backtest(prices_df, strat_cfg, include_sleeves=True)
    if bt_res.get("error"):
        st.error(bt_res["error"])
        return

    st.caption(bt_res["clamped_note"])

    s_stats = bt_res["strategy_stats"]
    k1, k2, k3, k4, k5, k6, k7 = st.columns(7)
    k1.metric("Ending Value", f"${bt_res['ending_value']:,.0f}")
    k2.metric("CAGR", f"{s_stats['cagr'] * 100.0:.2f}%")
    k3.metric("Daily Max DD", f"{s_stats['max_drawdown'] * 100.0:.2f}%")
    k4.metric("Daily UPI", f"{s_stats['upi']:.2f}")
    k5.metric("Sharpe / Calmar", f"{s_stats['sharpe']:.2f} / {s_stats['calmar']:.2f}")
    k6.metric("Rotations" if is_haa else "Switches", f"{bt_res['total_switches']}", delta=f"{bt_res['switches_per_year']:.2f}/yr", delta_color="off")
    k7.metric(
        "Avg Risk-On" if (is_haa or engine_mode == "Continuous Inverse-Vol (Moreira & Muir)") else "Eff. Slippage",
        f"{bt_res['avg_risk_on_pct']:.1f}%" if (is_haa or engine_mode == "Continuous Inverse-Vol (Moreira & Muir)") else f"{bt_res['effective_avg_slippage_bps']:.1f} bps",
    )

    if is_haa and bt_res.get("monthly_stats"):
        mo = bt_res["monthly_stats"]
        st.info(
            f"Daily vs. Month-End Distortion Check: Daily Max DD is {s_stats['max_drawdown'] * 100.0:.2f}% "
            f"(Daily Ulcer: {s_stats['ulcer_index']:.2f}, Daily UPI: {s_stats['upi']:.2f}) vs. "
            f"Month-End-Only Max DD of {mo['monthly_max_dd'] * 100.0:.2f}% "
            f"(Monthly Ulcer: {mo['monthly_ulcer_index']:.2f}, Monthly UPI: {mo['monthly_upi']:.2f}). "
            "Always compare Daily UPI against daily volatility-gated ladders."
        )

    if is_haa:
        delay_val = int(strat_cfg["haa"].get("rebalance_delay_days", 1))
        delay_status = f"{delay_val}d month-end delay (OK)" if delay_val >= 1 else "WARNING: 0-day delay (close-on-signal)"
    else:
        sig = strat_cfg["signals"]
        delay_val = int(sig.get("mm_delay_days", 1)) if engine_mode == "Continuous Inverse-Vol (Moreira & Muir)" else int(sig.get("s4_delay_days", 1))
        delay_status = "1+ day delay (OK)" if delay_val >= 1 else "WARNING: 0-day delay (lookahead bias)"
    churn_status = "Practical IRA turnover" if bt_res["switches_per_year"] <= 12.0 else "High turnover"
    st.caption(
        f"Execution Guardrails: {delay_status} | {churn_status} | "
        f"Avg One-Way Slippage: {bt_res['effective_avg_slippage_bps']:.1f} bps "
        f"({bt_res['crisis_trade_events']} crisis-spread fills) | Annual Turnover: {bt_res['annual_turnover_pct']:.0f}%"
    )

    ch_c1, ch_c2, ch_c3 = st.columns(3)
    with ch_c1:
        log_scale = st.checkbox("Logarithmic Scale", value=True, key=f"{strat_key}_log_scale")
    with ch_c2:
        show_sleeves = st.checkbox("Overlay Static Sleeves", value=True, key=f"{strat_key}_show_sleeves")
    with ch_c3:
        has_cf = (bt_cfg.get("recurring_cashflow", 0.0) != 0.0) or bool(bt_cfg.get("one_time_cashflows"))
        show_contrib = st.checkbox("Show Total Contributed Line", value=has_cf, key=f"{strat_key}_show_contrib")

    fig = build_equity_and_drawdown_chart(
        bt_res,
        engine_mode=strat_cfg["engine_mode"],
        log_scale=log_scale,
        show_sleeves=show_sleeves,
        show_contributed=show_contrib,
    )
    st.plotly_chart(fig, width="stretch")

    st.subheader("Performance Statistics (Daily Close Basis)")
    st.dataframe(
        _format_stats_table(bt_res, strat_cfg["name"], strat_cfg["engine_mode"]),
        width="stretch",
        hide_index=True,
    )

    if not bt_res["annual_df"].empty:
        with st.expander("Calendar-Year Returns Table (Color Coded)", expanded=True):
            st.dataframe(style_annual_returns(bt_res["annual_df"]), width="stretch", hide_index=True)

    # Rolling X-Year Returns Table (Default X = 5 years, user customizable)
    roll_yrs_key = f"{strat_key}_applied_rolling_years"
    roll_freq_key = f"{strat_key}_applied_rolling_freq"
    if roll_yrs_key not in st.session_state:
        st.session_state[roll_yrs_key] = max(1, int(bt_cfg.get("rolling_years", 5)))
    if roll_freq_key not in st.session_state:
        st.session_state[roll_freq_key] = "Year-End Periods"

    cur_roll_yrs = int(st.session_state[roll_yrs_key])
    cur_roll_freq = str(st.session_state[roll_freq_key])

    with st.expander(f"Rolling {cur_roll_yrs}-Year Returns Table (Annualized CAGR)", expanded=True):
        with st.form(key=f"{strat_key}_rolling_returns_form"):
            rr_c1, rr_c2, rr_c3 = st.columns([1.1, 1.3, 1.2])
            with rr_c1:
                in_roll_yrs = int(
                    st.number_input(
                        "Rolling Window (Years)",
                        min_value=1,
                        max_value=30,
                        value=cur_roll_yrs,
                        step=1,
                        key=f"{strat_key}_roll_yrs_input",
                        help="Enter any rolling horizon in years (e.g., 3, 5, 7, 10) and click Update Rolling Table.",
                    )
                )
            with rr_c2:
                freq_choices = ["Year-End Periods", "Month-End Periods"]
                in_roll_freq = st.selectbox(
                    "Table Period Sampling",
                    options=freq_choices,
                    index=freq_choices.index(cur_roll_freq) if cur_roll_freq in freq_choices else 0,
                    key=f"{strat_key}_roll_freq_input",
                )
            with rr_c3:
                st.write("")
                st.write("")
                roll_submit = st.form_submit_button(
                    "Update Rolling Table",
                    type="primary",
                    width="stretch",
                )

        if roll_submit:
            st.session_state[roll_yrs_key] = in_roll_yrs
            st.session_state[roll_freq_key] = in_roll_freq
            st.session_state["config"]["strategies"][strat_key]["backtest"]["rolling_years"] = in_roll_yrs
            st.rerun()

        roll_summary_df, roll_periods_df, roll_note = compute_rolling_returns_tables(
            equity_df=bt_res["equity_df"],
            bench_ticker=bt_res.get("benchmark_ticker", "SPY"),
            window_years=cur_roll_yrs,
            sample_freq=cur_roll_freq,
        )
        if roll_note:
            st.info(roll_note)
        else:
            st.markdown(f"**Rolling {cur_roll_yrs}-Year Summary Statistics (All Daily Rolling Windows)**")
            st.dataframe(roll_summary_df, width="stretch", hide_index=True)

            st.markdown(f"**Rolling {cur_roll_yrs}-Year Annualized Returns ({cur_roll_freq}, Color Coded)**")
            st.dataframe(style_rolling_returns(roll_periods_df), width="stretch", hide_index=True)
            st.caption(
                f"Values show annualized CAGR (%) over each rolling {cur_roll_yrs}-year window. "
                "Summary statistics evaluate every daily rolling window; the table below samples by "
                f"{cur_roll_freq.lower()}."
            )

    with st.expander(
        f"Holding Period / Rotation Log ({bt_res['total_switches']} Changes | {bt_res['total_rebalances']} Rebalances)",
        expanded=False,
    ):
        st.dataframe(style_trade_log(bt_res["trade_log"]), width="stretch", hide_index=True)
        st.download_button(
            label="Download Backtest Equity Curve (CSV)",
            data=bt_res["equity_df"].to_csv().encode("utf-8"),
            file_name=f"{strat_key}_backtest_{dt.date.today().isoformat()}.csv",
            mime="text/csv",
            key=f"{strat_key}_dl_bt",
        )


# =============================================================================
# FREE LOCAL 2D PARAMETER GRID SEARCH VIEW (VOL LADDERS + HAA)
# =============================================================================
def render_grid_search_section(
    strat_key: str,
    strat_cfg: Dict,
    prices_df: pd.DataFrame,
) -> None:
    engine_mode = strat_cfg.get("engine_mode", ENGINE_MODES[0])
    if is_v106_mode(engine_mode):
        st.info(
            "Neutrino Quant v1.0.6 uses a frozen SHA-256 manifest (11 atomic sleeves + 8-constraint water-fill overlay) "
            "to prevent post-freeze parameter overfitting. Use Backtest & Configuration to switch between T0-T4, "
            "SGOV/UBIL.U idle cash sweep, and 5/15/SD-25/SD-40 bps slippage stress models."
        )
        return
    is_haa = is_haa_mode(engine_mode)

    if is_haa:
        st.subheader("Free Local 2D HAA Sensitivity Map (Leverage, Top-N, Financing & Delay)")
        st.caption(
            "Sweep HAA target leverage, Top-N offensive slots, financing spreads, or execution delay "
            "on daily closes to see where Daily UPI peaks and where leverage starts eroding risk-adjusted returns."
        )
        param_keys = HAA_GRID_KEYS
        if engine_mode == "Adaptive Asset Allocation (AAA)":
            def_x, def_y = ("haa_top_n", "haa_cov_lookback_days")
        elif engine_mode == "Bold Asset Allocation (BAA-G12)":
            def_x, def_y = ("haa_top_n", "haa_def_top_n")
        else:
            def_x, def_y = ("haa_target_leverage", "haa_top_n")
    else:
        vol_est = strat_cfg.get("vol_estimator", VOL_ESTIMATOR_OPTIONS[0])
        st.subheader(f"Free Local 2D Parameter Grid Search ({engine_mode} | {vol_est})")
        st.caption(
            "Sweep any two signal, EWMA, VIX term-structure, or drift-band parameters locally to verify "
            "flat UPI plateaus and spot cliff edges."
        )
        param_keys = [k for k in GRID_PARAM_CATALOG.keys() if not k.startswith("haa_")]
        if vol_est in ("Downside EWMA (Fast Decay)", "Total EWMA") and engine_mode == "Binary S4 (Single Vol Gate)":
            def_x, def_y = ("s4_vol_threshold", "ewma_span_days")
        elif vol_est == "Dual-Speed Max(Fast, Slow)":
            def_x, def_y = ("dual_fast_days", "dual_slow_days")
        else:
            default_pair_map = {
                "Binary S4 (Single Vol Gate)": ("s4_vol_threshold", "s4_vol_days"),
                "Adaptive Dual-Sleeve Vol Switch (HGS-A)": ("s4_vol_threshold", "hgsa_sleeve2_vol_threshold"),
                "2-Tier Pure Volatility (Full / Half / Safe)": ("s2_vol_threshold", "s4_vol_threshold"),
                "4-Tier Unified Volatility (M&M Quintiles)": ("s0_vol_threshold", "s4_vol_threshold"),
                "Continuous Inverse-Vol (Moreira & Muir)": ("mm_target_vol", "mm_deadband_pct"),
                "Classic 3-Regime Ladder (EMA + Vol)": ("s2_vol_threshold", "s4_vol_threshold"),
                "Trend-Only SMA / Dual-SMA Switch": ("sma_slow_days", "sma_tolerance_pct"),
            }
            def_x, def_y = default_pair_map.get(engine_mode, ("s2_vol_threshold", "s4_vol_threshold"))

    g1, g2 = st.columns(2)
    with g1:
        x_param = st.selectbox(
            "X-Axis Parameter (Columns)",
            options=param_keys,
            index=param_keys.index(def_x) if def_x in param_keys else 0,
            format_func=lambda k: GRID_PARAM_CATALOG[k][0],
            key=f"{strat_key}_grid_x_p_{'haa' if is_haa else 'vol'}",
        )
        x_raw = st.text_input(
            "X Values (comma or space separated)",
            value=GRID_PARAM_CATALOG[x_param][1],
            key=f"{strat_key}_grid_x_v_{x_param}",
        )
    with g2:
        y_param = st.selectbox(
            "Y-Axis Parameter (Rows)",
            options=param_keys,
            index=param_keys.index(def_y) if def_y in param_keys else 1,
            format_func=lambda k: GRID_PARAM_CATALOG[k][0],
            key=f"{strat_key}_grid_y_p_{'haa' if is_haa else 'vol'}",
        )
        y_raw = st.text_input(
            "Y Values (comma or space separated)",
            value=GRID_PARAM_CATALOG[y_param][1],
            key=f"{strat_key}_grid_y_v_{y_param}",
        )

    x_vals = _parse_number_list(x_raw, is_int=GRID_PARAM_CATALOG[x_param][2])
    y_vals = _parse_number_list(y_raw, is_int=GRID_PARAM_CATALOG[y_param][2])
    combos = len(x_vals) * len(y_vals)

    rc1, rc2 = st.columns([1.4, 2.6])
    with rc1:
        run_btn = st.button(
            f"Run Grid Search ({combos} Combos)",
            type="primary",
            disabled=(combos == 0 or x_param == y_param),
            width="stretch",
            key=f"{strat_key}_grid_run_btn",
        )
    with rc2:
        if x_param == y_param:
            st.warning("Pick two different parameters for X and Y.")
        elif combos > 49:
            st.info(f"{combos} combinations may take several seconds.")

    if run_btn:
        with st.spinner(f"Running {combos} local simulations..."):
            grids = run_2d_grid_search(prices_df, strat_cfg, x_param, x_vals, y_param, y_vals)
            st.session_state[f"{strat_key}_grid_res"] = {
                "grids": grids,
                "x_label": GRID_PARAM_CATALOG[x_param][0],
                "y_label": GRID_PARAM_CATALOG[y_param][0],
            }

    saved = st.session_state.get(f"{strat_key}_grid_res")
    if not saved:
        return

    grids = saved["grids"]
    xl = saved["x_label"]
    yl = saved["y_label"]

    h1, h2 = st.columns(2)
    with h1:
        st.plotly_chart(build_grid_heatmap(grids["UPI"], "Daily UPI Plateau Map", xl, yl, "RdYlGn"), width="stretch")
        st.plotly_chart(build_grid_heatmap(grids["Max DD (%)"], "Daily Max Drawdown (%)", xl, yl, "RdYlGn", "%"), width="stretch")
    with h2:
        st.plotly_chart(build_grid_heatmap(grids["CAGR (%)"], "CAGR (%)", xl, yl, "RdYlGn", "%"), width="stretch")
        st.plotly_chart(build_grid_heatmap(grids["Switches/Yr"], "Rotations / Switches per Year", xl, yl, "Blues"), width="stretch")

    with st.expander("Raw Grid Tables (Sharpe & Daily UPI)", expanded=False):
        st.markdown("**Sharpe Ratio Grid**")
        st.dataframe(grids["Sharpe"], width="stretch")
        st.markdown("**Daily UPI Grid**")
        st.dataframe(grids["UPI"], width="stretch")


# =============================================================================
# EXHAUSTIVE OPTIMIZER & HAA VARIANT BENCHMARK VIEW
# =============================================================================
def _collect_exhaustive_tickers(strat_cfg: Dict, space: Dict) -> List[str]:
    tickers = {strat_cfg["signal_ticker"].strip().upper()}
    if "50/50 Blended (Signal + Secondary)" in space.get("vol_bases", []):
        sec = strat_cfg.get("secondary_signal_ticker", "SPY").strip().upper()
        if sec:
            tickers.add(sec)
    if True in space.get("vix_modes", []):
        tickers.add("^VIX")
        tickers.add("^VIX3M")
    for em in space.get("engine_modes", []):
        if is_haa_mode(em):
            continue
        for reg in get_active_regimes(em):
            for row in strat_cfg["allocations"].get(reg, []):
                t = str(row["ticker"]).strip().upper()
                if t and abs(float(row["weight"])) > 1e-9:
                    tickers.add(t)
    return sorted(t for t in tickers if t)


def _collect_all_haa_preset_tickers() -> List[str]:
    req = {"TIP", "SPY", "BIL", "HYG", "IEF", "SHY", "PULS"}
    for name in HAA_PRESET_NAMES:
        p = STRATEGY_PRESETS.get(name, {})
        haa = p.get("haa", {})
        if haa.get("canary_ticker"):
            req.add(haa["canary_ticker"])
        for r in haa.get("offensive_universe", []):
            req.add(r["ticker"])
            if r.get("lev2x_ticker"):
                req.add(r["lev2x_ticker"])
        for r in haa.get("defensive_universe", []):
            req.add(r["ticker"])
        if float(haa.get("cash_floor_pct", 0.0)) > 0.0 and haa.get("cash_floor_ticker"):
            req.add(str(haa["cash_floor_ticker"]).strip().upper())
    return sorted(t for t in req if t)


def _render_haa_variant_benchmark(
    strat_key: str,
    strat_cfg: Dict,
    csv_overrides: Dict[str, pd.Series],
    csv_merge_mode: str,
) -> None:
    st.subheader("HAA, Return-Stacked HAA & Leveraged HAA Variant Benchmark (Daily Close Basis)")
    n_haa_vars = len(HAA_PRESET_NAMES)
    st.caption(
        f"Runs all {n_haa_vars} HAA variants (Light 50/50 T-Bills & PULS, 1x Balanced, 1x Simple, Return-Stacked RSST/RSSB/RSBT, "
        "1.5x/2x Synthetic Financing, and Live 2x ETF Swaps) on daily closes with Train/OOS UPI splits and Daily vs. Monthly Max DD checks."
    )

    c1, c2 = st.columns([1.4, 2.0])
    with c1:
        split_dt = st.date_input(
            "Out-of-Sample Split Date",
            value=dt.date(2016, 1, 1),
            min_value=dt.date(2004, 1, 1),
            max_value=dt.date.today() - dt.timedelta(days=180),
            key=f"{strat_key}_haa_bench_split",
        )
    with c2:
        st.write("")
        st.write("")
        run_haa_bench = st.button(
            f"Run All {n_haa_vars} HAA & Leveraged HAA Variants",
            type="primary",
            width="stretch",
            key=f"{strat_key}_haa_bench_run_btn",
        )

    if run_haa_bench:
        req_t = _collect_all_haa_preset_tickers()
        with st.spinner(f"Loading data for {len(req_t)} HAA / Return-Stacked / 2x tickers..."):
            haa_prices_df, haa_errs, _, _ = get_merged_prices_for_tickers(
                tickers=req_t,
                use_total_return=bool(strat_cfg.get("use_total_return", True)),
                csv_overrides=csv_overrides,
                csv_merge_mode=csv_merge_mode,
                finnhub_key="",
                include_intraday_preview=False,
            )
        if haa_errs:
            st.warning("Data notices: " + "; ".join(f"{k}: {v}" for k, v in haa_errs.items()))
        with st.spinner(f"Running daily-close backtests for all {n_haa_vars} HAA variants..."):
            cmp_df = run_haa_variant_comparison(
                prices_df=haa_prices_df,
                base_haa_cfg=strat_cfg,
                split_date=split_dt.isoformat(),
            )
            st.session_state[f"{strat_key}_haa_bench_df"] = cmp_df

    cmp_df = st.session_state.get(f"{strat_key}_haa_bench_df")
    if cmp_df is None or cmp_df.empty:
        return

    st.dataframe(cmp_df, width="stretch", hide_index=True)

    valid_plot = cmp_df.dropna(subset=["Daily UPI", "Daily Max DD (%)"])
    if not valid_plot.empty:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=valid_plot["Daily Max DD (%)"].abs().tolist(),
                y=valid_plot["Daily UPI"].tolist(),
                mode="markers+text",
                text=[v.split("(")[0].strip() for v in valid_plot["Variant"].tolist()],
                textposition="top center",
                marker=dict(
                    size=[max(10, min(28, c)) for c in valid_plot["Daily CAGR (%)"].fillna(10).tolist()],
                    color=valid_plot["Daily CAGR (%)"].tolist(),
                    colorscale="Viridis",
                    showscale=True,
                    colorbar=dict(title="CAGR (%)"),
                ),
                hovertemplate="<b>%{text}</b><br>Daily Max DD: -%{x:.2f}%<br>Daily UPI: %{y:.2f}<extra></extra>",
            )
        )
        fig.update_layout(
            title="HAA Variants: Daily UPI vs. Daily Max Drawdown (Upper-Left is Better)",
            xaxis_title="Daily Max Drawdown Magnitude (%)",
            yaxis_title="Daily Ulcer Performance Index (UPI)",
            height=420,
            template="plotly_white",
            margin=dict(l=20, r=20, t=50, b=20),
        )
        st.plotly_chart(fig, width="stretch")

    a1, a2, a3 = st.columns([2.2, 1.4, 1.2])
    with a1:
        chosen_var = st.selectbox(
            "Load Variant onto Current Tab",
            options=HAA_PRESET_NAMES,
            key=f"{strat_key}_haa_bench_pick",
        )
    with a2:
        st.write("")
        st.write("")
        if st.button("Apply Selected Variant", type="primary", width="stretch", key=f"{strat_key}_haa_bench_apply"):
            apply_preset_to_strategy(strat_key, chosen_var)
            st.session_state[f"{strat_key}_active_view"] = VIEW_OPTIONS[1]
            st.rerun()
    with a3:
        st.write("")
        st.write("")
        st.download_button(
            "Download CSV",
            data=cmp_df.to_csv(index=False).encode("utf-8"),
            file_name=f"haa_variants_{dt.date.today().isoformat()}.csv",
            mime="text/csv",
            width="stretch",
            key=f"{strat_key}_haa_bench_dl",
        )


def render_exhaustive_optimizer_section(
    strat_key: str,
    strat_cfg: Dict,
    csv_overrides: Dict[str, pd.Series],
    csv_merge_mode: str,
) -> None:
    if is_v106_mode(strat_cfg.get("engine_mode", ENGINE_MODES[0])):
        st.info(
            "Neutrino Quant v1.0.6 tiers (T0 through T4) are locked to the frozen manifest (SHA-256 4f46398e7bba6e39) "
            "and intentionally excluded from browser-side re-optimization. Use Compare All Strategies to view T0-T4 side by side."
        )
        return
    if is_haa_mode(strat_cfg.get("engine_mode", ENGINE_MODES[0])):
        _render_haa_variant_benchmark(strat_key, strat_cfg, csv_overrides, csv_merge_mode)
        return

    st.subheader("Exhaustive Multi-Engine Strategy Optimizer (Train / Out-of-Sample)")
    st.warning(
        "Overfitting Guardrail: Maximizing raw Full-Sample CAGR or UPI across thousands of settings "
        "often fits historical luck (like dodging two specific crash days). Always compare Train UPI vs. "
        "Out-of-Sample (OOS) UPI, check Family Median UPI for plateau stability, and keep 1-day execution delay active."
    )

    if is_hgsa_mode(strat_cfg.get("engine_mode", ENGINE_MODES[0])):
        st.info(
            "HGS-Adaptive Multi-Pillar Search: To sweep dual-sleeve gates, 40d inverse-vol sizing, defensive escape valves "
            "(KMLM/DBMF/CTA/PULS), and optional HYG/IEF throttling through all 5 anti-overfitting gates (including the 50/50 "
            "FactorReal9 blend check), run `python optimizer.py --mode hgsa-search --budget 250 --require-meta-lift "
            "--export hgsa_search_audit.csv --save-winners hgsa_winners.json` locally and import `hgsa_winners.json` in Strategy Lab."
        )
    def_sp = default_search_space()
    vol_modes = [m for m in ENGINE_MODES if (not is_haa_mode(m)) and (not is_hgsa_mode(m)) and (not is_v106_mode(m)) and (not is_disc172_mode(m)) and (not is_civ_rbe_mode(m))]

    with st.expander("1. Search Dimensions (Engine Modes, Signal Bases, Estimators, VIX & Rebalancing)", expanded=True):
        d1, d2 = st.columns(2)
        with d1:
            sel_modes = st.multiselect("Engine Modes to Compare", options=vol_modes, default=def_sp["engine_modes"], key=f"{strat_key}_opt_modes")
            sel_bases = st.multiselect("Volatility Signal Bases", options=VOL_BASIS_OPTIONS, default=["Single Ticker"], key=f"{strat_key}_opt_bases")
            sel_rebs = st.multiselect("Intra-Regime Rebalance Policies", options=["Switch + 90-Day Quarterly", "Custom Drift Band", "Switch-Only"], default=["Switch + 90-Day Quarterly"], key=f"{strat_key}_opt_rebs")
        with d2:
            sel_ests = st.multiselect(
                "Volatility Estimators",
                options=VOL_ESTIMATOR_OPTIONS,
                default=[
                    "Standard Rolling (Total)",
                    "Zero-Mean Rolling (Total)",
                    "Downside Semivariance (Rolling)",
                    "Downside EWMA (Fast Decay)",
                ],
                key=f"{strat_key}_opt_ests",
            )
            vix_choice = st.multiselect(
                "Forward-Looking ^VIX / ^VIX3M Term Structure Assist",
                options=["OFF", "ON (Inversion > 1.00 / Contango < 0.95)"],
                default=["OFF", "ON (Inversion > 1.00 / Contango < 0.95)"],
                key=f"{strat_key}_opt_vix",
            )

    with st.expander("2. Parameter Grids (Windows, Tolerances, S0 / S2 / S4, Classic EMA & M&M 1/RV)", expanded=False):
        p1, p2, p3 = st.columns(3)
        with p1:
            win_str = st.text_input("Rolling Windows (Days)", value="15, 20, 22, 30", key=f"{strat_key}_opt_wins")
            ewma_str = st.text_input("EWMA Spans (Days)", value="10, 12, 16", key=f"{strat_key}_opt_ewma")
            tol_str = st.text_input("Symmetric Vol Tolerances (+/- pts)", value="1.0, 2.0, 3.0", key=f"{strat_key}_opt_tols")
        with p2:
            s0_str = st.text_input("S0 Ultra-Calm Thresholds (%)", value="17, 19, 21", key=f"{strat_key}_opt_s0")
            s2_str = st.text_input("S2 Full Risk-On Thresholds (%)", value="24, 26, 28, 30", key=f"{strat_key}_opt_s2")
            s4_str = st.text_input("S4 Safe Gate Thresholds (%)", value="28, 30, 32, 34, 36", key=f"{strat_key}_opt_s4")
        with p3:
            ema_str = st.text_input("Classic S1 EMA Days", value="80, 100, 130", key=f"{strat_key}_opt_ema")
            mm_tgt_str = st.text_input("M&M Continuous Target Vols (%)", value="16, 18, 20, 22, 25", key=f"{strat_key}_opt_mm_tgt")
            mm_db_str = st.text_input("M&M Continuous Deadbands (%)", value="10, 15, 20", key=f"{strat_key}_opt_mm_db")

    g1, g2, g3, g4 = st.columns(4)
    with g1:
        split_dt = st.date_input("Out-of-Sample Split Date", value=dt.date(2016, 1, 1), min_value=dt.date(1995, 1, 1), max_value=dt.date.today() - dt.timedelta(days=180), key=f"{strat_key}_opt_split_dt")
    with g2:
        max_sw = float(st.number_input("Max Switches / Year", 1.0, 50.0, 6.0, 0.5, key=f"{strat_key}_opt_max_sw"))
    with g3:
        max_dd_lim = float(st.number_input("Max Drawdown Floor (%)", -95.0, -5.0, -50.0, 5.0, key=f"{strat_key}_opt_max_dd"))
    with g4:
        rank_opts = ["Robust UPI", "OOS UPI", "Full UPI", "Full CAGR (%)", "OOS CAGR (%)", "Full Sharpe"]
        rank_metric = st.selectbox("Rank Leaderboard By", options=rank_opts, index=0, key=f"{strat_key}_opt_rank_m")

    space = copy.deepcopy(def_sp)
    space["engine_modes"] = sel_modes
    space["vol_bases"] = sel_bases
    space["vol_estimators"] = sel_ests
    space["vix_modes"] = [c != "OFF" for c in vix_choice]
    space["rebalance_policies"] = sel_rebs
    space["drift_band_pct"] = float(strat_cfg["backtest"].get("drift_band_pct", 5.0))
    space["rolling_windows"] = _parse_number_list(win_str, is_int=True) or [20]
    space["ewma_spans"] = _parse_number_list(ewma_str, is_int=True) or [12]
    space["vol_tolerances"] = _parse_number_list(tol_str, is_int=False) or [2.0]
    space["s0_thresholds"] = _parse_number_list(s0_str, is_int=False) or [19.0]
    space["s2_thresholds"] = _parse_number_list(s2_str, is_int=False) or [28.0]
    space["s4_thresholds"] = _parse_number_list(s4_str, is_int=False) or [32.0]
    space["s1_ema_days"] = _parse_number_list(ema_str, is_int=True) or [100]
    space["mm_target_vols"] = _parse_number_list(mm_tgt_str, is_int=False) or [20.0]
    space["mm_deadbands"] = _parse_number_list(mm_db_str, is_int=False) or [15.0]

    total_combos = len(build_candidate_specs(space))
    cloud = is_cloud_mode()
    cloud_over_limit = cloud and (total_combos > MAX_CLOUD_OPT_COMBOS)
    rc1, rc2 = st.columns([1.6, 2.4])
    with rc1:
        run_opt_btn = st.button(
            f"Run Exhaustive Analysis ({total_combos:,} Combos)",
            type="primary",
            disabled=(total_combos == 0 or cloud_over_limit),
            width="stretch",
            key=f"{strat_key}_opt_run_btn",
        )
    with rc2:
        if total_combos == 0:
            st.warning("Select at least one mode, basis, estimator, VIX setting, and rebalance policy.")
        elif cloud_over_limit:
            st.warning(
                f"Hosted Cloud Mode caps browser sweeps at {MAX_CLOUD_OPT_COMBOS:,} combinations to protect shared memory "
                f"({total_combos:,} selected). Narrow your grid above, or download the repo and run `python optimizer.py` locally across all CPU cores."
            )
        elif total_combos > 3000:
            st.info(f"{total_combos:,} combos selected (~{total_combos * 0.06:.0f}s in browser). For 5,000+ sweeps across all CPU cores, run `python optimizer.py` in your terminal.")
        else:
            st.caption(f"Estimated browser runtime: ~{max(1, int(total_combos * 0.05))}s | 1-day execution delay enforced across all combinations.")

    if run_opt_btn:
        req_tickers = _collect_exhaustive_tickers(strat_cfg, space)
        with st.spinner(f"Loading full dataset for {len(req_tickers)} tickers (including VIX & all tiers)..."):
            opt_prices_df, opt_errs, _, _ = get_merged_prices_for_tickers(
                tickers=req_tickers,
                use_total_return=bool(strat_cfg.get("use_total_return", True)),
                csv_overrides=csv_overrides,
                csv_merge_mode=csv_merge_mode,
                finnhub_key="",
                include_intraday_preview=False,
            )
        if opt_errs:
            st.warning("Some optional tickers had data warnings: " + "; ".join(f"{k}: {v}" for k, v in opt_errs.items()))

        prog = st.progress(0.0, text=f"Evaluating 0 / {total_combos:,} combinations...")

        def _update_prog(done_n: int, tot_n: int) -> None:
            pct = min(1.0, float(done_n) / max(1, tot_n))
            prog.progress(pct, text=f"Evaluating {done_n:,} / {tot_n:,} combinations...")

        res_df, meta = run_exhaustive_analysis(
            prices_df=opt_prices_df,
            base_strat_cfg=strat_cfg,
            space=space,
            split_date=split_dt.isoformat(),
            max_switches_yr=max_sw,
            max_dd_floor_pct=max_dd_lim,
            n_workers=1,
            progress_cb=_update_prog,
        )
        prog.empty()
        st.session_state[f"{strat_key}_opt_results"] = (res_df, meta)

    saved_opt = st.session_state.get(f"{strat_key}_opt_results")
    if not saved_opt:
        return

    res_df, meta = saved_opt
    if res_df.empty:
        st.warning("No valid configurations returned. Check your Start Date and local database coverage.")
        return

    ranked_df = res_df.sort_values(by=rank_metric, ascending=False).reset_index(drop=True)
    st.success(
        f"Evaluated {meta['total_tested']:,} configurations in {meta['elapsed_sec']:.1f}s | "
        f"{meta['passed_guardrails']:,} passed Switches/Yr (<= {max_sw:.1f}) and Max DD (>= {max_dd_lim:.0f}%) guardrails | "
        f"OOS Split: {meta['split_date']}"
    )

    display_cols = [
        "Engine Mode", "Vol Basis", "Estimator", "Window", "VIX Assist", "Rebalance", "Parameters",
        "Full CAGR (%)", "Full Max DD (%)", "Full UPI", "Train UPI", "OOS CAGR (%)",
        "OOS Max DD (%)", "OOS UPI", "Robust UPI", "Family Median UPI", "Switches/Yr",
    ]

    st.markdown(f"**Best Configuration per Engine Mode (Ranked by {rank_metric})**")
    best_by_mode = ranked_df.groupby("Engine Mode", as_index=False).first().sort_values(by=rank_metric, ascending=False)
    st.dataframe(best_by_mode[display_cols], width="stretch", hide_index=True)

    st.markdown(f"**Top 50 Configurations Overall (Ranked by {rank_metric})**")
    top_n = ranked_df.head(50).copy()
    top_n.insert(0, "Rank", range(1, len(top_n) + 1))
    st.dataframe(top_n[["Rank"] + display_cols], width="stretch", hide_index=True)

    ap1, ap2, ap3 = st.columns([1.2, 1.8, 1.4])
    with ap1:
        pick_rank = int(st.number_input("Select Rank # to Load", min_value=1, max_value=len(top_n), value=1, step=1, key=f"{strat_key}_opt_pick_rank"))
    with ap2:
        st.write("")
        st.write("")
        if st.button(f"Apply Rank #{pick_rank} to Current Tab & Inspect Backtest", type="primary", width="stretch", key=f"{strat_key}_opt_apply_winner_btn"):
            chosen_spec = ranked_df.iloc[pick_rank - 1]["_spec"]
            apply_optimizer_spec_to_config(st.session_state["config"]["strategies"][strat_key], chosen_spec)
            clear_strategy_widget_keys(strat_key)
            st.session_state[f"{strat_key}_active_view"] = VIEW_OPTIONS[1]
            st.rerun()
    with ap3:
        st.write("")
        st.write("")
        export_df = ranked_df.drop(columns=["_spec"])
        st.download_button(
            "Download Full Leaderboard (CSV)",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{strat_key}_exhaustive_{dt.date.today().isoformat()}.csv",
            mime="text/csv",
            width="stretch",
            key=f"{strat_key}_opt_dl_csv",
        )


# =============================================================================
# META-PORTFOLIO BLENDER & STRATEGY CORRELATION MATRIX TAB (UPGRADE 3)
# =============================================================================
META_PORTFOLIO_PRESETS: Dict[str, Dict] = {
    "50% High Growth Switch Adaptive + 50% FactorReal9": {
        "sleeves": [
            {"source": "mid_ladder_adaptive", "weight": 50.0},
            {"source": "factor_real9", "weight": 50.0},
        ],
        "rebalance_policy": "Monthly (Month-End, 5% Drift Band)",
        "benchmark_ticker": "SPY",
    },
    "50% Balanced Switch + 50% FactorReal9": {
        "sleeves": [
            {"source": "lv_ladder", "weight": 50.0},
            {"source": "factor_real9", "weight": 50.0},
        ],
        "rebalance_policy": "Quarterly (90-Day)",
        "benchmark_ticker": "SPY",
    },
    "40% Balanced Switch + 30% BAA-G12 + 30% AAA": {
        "sleeves": [
            {"source": "lv_ladder", "weight": 40.0},
            {"source": "baa_g12", "weight": 30.0},
            {"source": "aaa_mv", "weight": 30.0},
        ],
        "rebalance_policy": "Quarterly (90-Day)",
        "benchmark_ticker": "SPY",
    },
    "50% High Growth Switch + 50% Static RSSB": {
        "sleeves": [
            {"source": "mid_ladder", "weight": 50.0},
            {"source": "STATIC:RSSB", "weight": 50.0},
        ],
        "rebalance_policy": "Quarterly (90-Day)",
        "benchmark_ticker": "SPY",
    },
    "50% Balanced Switch + 50% HAA-Balanced": {
        "sleeves": [
            {"source": "lv_ladder", "weight": 50.0},
            {"source": "haa_lab", "weight": 50.0},
        ],
        "rebalance_policy": "Quarterly (90-Day)",
        "benchmark_ticker": "SPY",
    },
    "40% High Growth + 30% Light Monthly Rotation + 30% 200d SMA Trend": {
        "sleeves": [
            {"source": "mid_ladder", "weight": 40.0},
            {"source": "haa_light", "weight": 30.0},
            {"source": "sma_trend", "weight": 30.0},
        ],
        "rebalance_policy": "5% Sleeve Drift Band",
        "benchmark_ticker": "SPY",
    },
}


def build_meta_equity_chart(
    meta_res: Dict,
    log_scale: bool = True,
    show_components: bool = True,
) -> go.Figure:
    eq_df = meta_res["equity_df"]
    eq_idx = eq_df.index
    bench_col = f"Benchmark ({meta_res['benchmark_label']})"

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.66, 0.34],
        subplot_titles=(
            f"Blended Meta-Portfolio Growth ({eq_idx[0].date()} to {eq_idx[-1].date()})",
            "Blended Daily Drawdown (%)",
        ),
    )

    bx, by = _decimate_xy_minmax(eq_idx, eq_df["Blended Meta-Portfolio"], max_points=1200)
    fig.add_trace(
        go.Scatter(
            x=bx,
            y=by,
            name="Blended Meta-Portfolio",
            line=dict(color="#38bdf8", width=2.8),
            hovertemplate="%{x|%Y-%m-%d}<br>Blended: $%{y:,.2f}<extra></extra>",
        ),
        row=1, col=1,
    )

    if bench_col in eq_df.columns:
        mx, my = _decimate_xy_minmax(eq_idx, eq_df[bench_col], max_points=1000)
        fig.add_trace(
            go.Scatter(
                x=mx,
                y=my,
                name=bench_col,
                line=dict(color="#f59e0b", width=1.9, dash="dash"),
                hovertemplate=f"%{{x|%Y-%m-%d}}<br>{bench_col}: $%{{y:,.2f}}<extra></extra>",
            ),
            row=1, col=1,
        )

    if show_components:
        comp_palette = ["#60a5fa", "#34d399", "#fbbf24", "#c084fc", "#22d3ee", "#f472b6"]
        for i, lbl in enumerate(meta_res["labels"]):
            if lbl in eq_df.columns:
                cx, cy = _decimate_xy_minmax(eq_idx, eq_df[lbl], max_points=900)
                fig.add_trace(
                    go.Scatter(
                        x=cx,
                        y=cy,
                        name=f"{lbl} ({meta_res['target_weights_sleeves'][lbl] * 100.0:.0f}%)",
                        line=dict(color=comp_palette[i % len(comp_palette)], width=1.4),
                        opacity=0.72,
                        hovertemplate=f"%{{x|%Y-%m-%d}}<br>{lbl}: $%{{y:,.2f}}<extra></extra>",
                    ),
                    row=1, col=1,
                )

    dx, dy = _decimate_xy_minmax(eq_idx, eq_df["Drawdown (%)"], max_points=1200)
    fig.add_trace(
        go.Scatter(
            x=dx,
            y=dy,
            name="Blended DD (%)",
            fill="tozeroy",
            fillcolor="rgba(248, 113, 113, 0.24)",
            line=dict(color="#f87171", width=1.6),
            showlegend=False,
            hovertemplate="%{x|%Y-%m-%d}<br>Drawdown: %{y:.2f}%<extra></extra>",
        ),
        row=2, col=1,
    )

    fig.update_yaxes(title_text="Value ($)", type="log" if log_scale else "linear", tickprefix="$", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", ticksuffix="%", row=2, col=1)
    fig.update_layout(
        height=640,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=20, r=20, t=55, b=20),
        template="plotly_white",
    )
    return fig


def build_corr_heatmap(corr_df: pd.DataFrame, title: str) -> go.Figure:
    short_labels = [c if len(c) <= 24 else (c[:22] + "..") for c in corr_df.columns]
    z_vals = corr_df.values.astype(float).tolist()
    txt = [[f"{v:.2f}" if np.isfinite(v) else "-" for v in row] for row in z_vals]
    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=short_labels,
            y=short_labels,
            text=txt,
            texttemplate="%{text}",
            textfont={"size": 12},
            colorscale="RdYlGn_r",
            zmin=-0.25,
            zmax=1.0,
            hovertemplate="%{y} vs %{x}<br>Correlation: %{text}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        height=390,
        margin=dict(l=20, r=20, t=48, b=20),
        template="plotly_white",
        yaxis=dict(autorange="reversed"),
    )
    return fig


def _render_meta_netted_order_section(
    cfg: Dict,
    meta_cfg: Dict,
    meta_res: Dict,
    prices_df: pd.DataFrame,
    live_quotes: Dict[str, Dict],
) -> None:
    """Consolidated & netted brokerage order ticket across all blended Meta-Portfolio sleeves."""
    st.subheader("Consolidated & Netted Brokerage Order Ticket")
    netted_w = meta_res["netted_target_weights"]
    overlaps = meta_res["overlapping_etfs"]

    if overlaps:
        st.success(
            f"Netted Overlapping ETFs Across Sleeves: **{', '.join(overlaps)}** "
            "(positions shared by multiple strategies are combined into a single trade to avoid paying bid-ask spread twice)."
        )
    else:
        st.caption("No overlapping ETFs between sleeves today; all live sleeve positions are distinct.")

    with st.expander("Sleeve-by-Sleeve Live Target Breakdown & ETF Contribution Matrix", expanded=True):
        st.markdown("**Active Sleeve Live Status**")
        st.dataframe(meta_res["sleeve_live_df"], width="stretch", hide_index=True)
        st.markdown("**ETF Weight Contribution by Sleeve (%)**")
        st.dataframe(meta_res["etf_contrib_df"], width="stretch", hide_index=True)

    saved_shares = dict(meta_cfg.get("current_shares", {}))
    all_meta_tickers = sorted(set(netted_w.keys()) | set(saved_shares.keys()))

    # In-memory brokerage positions CSV importer for the Meta-Portfolio
    with st.expander(
        "Import Meta-Portfolio Positions from Brokerage CSV (Fidelity, Vanguard, Questrade, IBKR)",
        expanded=False,
    ):
        st.caption(
            "Upload a Positions CSV export to populate your Meta-Portfolio balance and current share counts in session RAM."
        )
        up_m = st.file_uploader(
            "Upload Brokerage Positions CSV",
            type=["csv"],
            key="meta_broker_pos_csv",
            label_visibility="collapsed",
        )
        if up_m is not None:
            parsed_m = parse_brokerage_positions_csv(up_m.getvalue(), filename=up_m.name)
            if parsed_m.get("error"):
                st.error(parsed_m["error"])
            else:
                accts = parsed_m.get("accounts", [])
                a_opts = (["All Accounts"] + accts) if len(accts) > 1 else (accts or ["All Accounts"])
                mc1, mc2 = st.columns([1.4, 1.6])
                with mc1:
                    sel_a = st.selectbox("Account in CSV", options=a_opts, key="meta_csv_acct")
                summ = summarize_imported_positions(
                    parsed=parsed_m,
                    selected_account=sel_a,
                    strategy_tickers=all_meta_tickers,
                    prices_df=prices_df,
                    live_quotes=live_quotes,
                )
                v_modes = [
                    f"All Holdings + Cash (${summ['total_account_value']:,.2f})",
                    f"Meta ETFs + Cash (${summ['matched_plus_cash_value']:,.2f})",
                    "Keep Current Meta Balance",
                ]
                with mc2:
                    v_pick = st.selectbox(
                        "Update Meta-Portfolio Value ($)?",
                        options=v_modes,
                        index=0 if summ["total_account_value"] >= 100.0 else 2,
                        key="meta_csv_val_mode",
                    )
                if not summ["preview_df"].empty:
                    st.dataframe(summ["preview_df"], width="stretch", hide_index=True)
                inc_oth = st.checkbox(
                    "Also import non-meta holdings into Current Shares (shows SELL deltas)",
                    value=False,
                    key="meta_csv_inc_other",
                )
                if st.button("Apply Imported Positions to Netted Ticket", type="primary", width="stretch", key="meta_csv_apply_btn"):
                    new_sh = dict(summ["all_shares"] if inc_oth else summ["matched_shares"])
                    for t in all_meta_tickers:
                        new_sh.setdefault(t, 0.0)
                    meta_cfg["current_shares"] = new_sh
                    for t, sv in new_sh.items():
                        st.session_state[f"meta_sh_{t}"] = float(sv)
                    if v_pick == v_modes[0] and summ["total_account_value"] >= 100.0:
                        meta_cfg["account_value"] = round(float(summ["total_account_value"]), 2)
                        st.session_state["meta_acct_val_in"] = meta_cfg["account_value"]
                    elif v_pick == v_modes[1] and summ["matched_plus_cash_value"] >= 100.0:
                        meta_cfg["account_value"] = round(float(summ["matched_plus_cash_value"]), 2)
                        st.session_state["meta_acct_val_in"] = meta_cfg["account_value"]
                    st.session_state["meta_feedback_msg"] = f"Imported positions from {parsed_m.get('broker', 'CSV')} in session RAM."
                    st.rerun()

    # Buffered Meta Account Balance & Share Counts form
    acct_val = float(meta_cfg.get("account_value", 50000.0))
    with st.form(key="meta_acct_shares_form"):
        ma_c1, ma_c2 = st.columns([1.2, 2.8])
        with ma_c1:
            in_acct_val = float(
                st.number_input(
                    "Meta-Portfolio Account Value ($)",
                    min_value=100.0,
                    max_value=100000000.0,
                    value=acct_val,
                    step=1000.0,
                    key="meta_acct_val_in",
                )
            )
        with ma_c2:
            st.caption(
                "Enter your total Meta-Portfolio dollar amount and optional current share counts below, "
                "then click Apply Account & Shares to calculate exact netted buy/sell deltas."
            )

        new_shares = dict(saved_shares)
        with st.expander("Optional: Enter Current Share Counts for Exact Netted Deltas", expanded=False):
            scols = st.columns(min(4, max(1, len(all_meta_tickers))))
            for idx, tkr in enumerate(all_meta_tickers):
                with scols[idx % len(scols)]:
                    new_shares[tkr] = float(
                        st.number_input(
                            f"{tkr} Shares Held",
                            min_value=0.0,
                            value=float(saved_shares.get(tkr, 0.0)),
                            step=1.0,
                            format="%.4f",
                            key=f"meta_sh_{tkr}",
                        )
                    )
        meta_acct_submit = st.form_submit_button("Apply Account & Shares", type="primary", width="stretch")

    if meta_acct_submit:
        meta_cfg["account_value"] = float(in_acct_val)
        meta_cfg["current_shares"] = new_shares
        st.session_state["meta_feedback_msg"] = "Updated Meta-Portfolio balance and share counts."
        st.rerun()

    # Order ticket options: Whole Shares Only + Minimum-Trade Filter
    acct_val = float(meta_cfg.get("account_value", 50000.0))
    saved_shares = dict(meta_cfg.get("current_shares", {}))
    all_meta_tickers = sorted(set(netted_w.keys()) | set(saved_shares.keys()))
    limit_order_tickers = {"RSBT", "GDE", "KMLM", "DBMF", "CTA", "RSST", "RSIT", "RSSB", "EFO", "EET", "URE", "UST", "UBT", "TYD", "CURE", "EDC", "ERX", "FAS", "SOXL", "TECL", "TMF", "TNA", "UDOW", "AGQ", "UGL", "ROM", "UWM", "EDV"}

    o1, o2, o3 = st.columns([1.4, 1.0, 1.4])
    with o1:
        whole_only = st.checkbox(
            "Whole Shares Only (No Fractional ETFs)",
            value=bool(st.session_state.get("whole_shares_only", False)),
            key="meta_ticket_whole_shares",
        )
        st.session_state["whole_shares_only"] = bool(whole_only)
    with o2:
        cash_buf_pct = (
            float(
                st.number_input(
                    "Cash Buffer (%)",
                    min_value=0.0,
                    max_value=5.0,
                    value=0.0,
                    step=0.25,
                    format="%.2f",
                    key="meta_ticket_cash_buf",
                )
            )
            if whole_only
            else 0.0
        )
    with o3:
        enable_min_f = st.checkbox(
            "Minimum-Trade Filter (Ignore Minor Drift)",
            value=bool(meta_cfg.get("enable_min_trade_filter", False)),
            key="meta_ticket_min_f_en",
        )
        meta_cfg["enable_min_trade_filter"] = bool(enable_min_f)

    min_dlr = float(meta_cfg.get("min_trade_dollars", 250.0))
    min_pct = float(meta_cfg.get("min_trade_pct", 2.0))
    eff_min_dlr = 0.0
    if enable_min_f:
        f1, f2, f3 = st.columns([1.0, 1.0, 1.8])
        with f1:
            min_dlr = float(st.number_input("Min Trade Floor ($)", 0.0, 1000000.0, min_dlr, 50.0, format="%.0f", key="meta_min_dlr"))
            meta_cfg["min_trade_dollars"] = min_dlr
        with f2:
            min_pct = float(st.number_input("Min Trade Floor (%)", 0.0, 25.0, min_pct, 0.5, format="%.1f", key="meta_min_pct"))
            meta_cfg["min_trade_pct"] = min_pct
        eff_min_dlr = max(min_dlr, acct_val * (min_pct / 100.0))
        with f3:
            st.write("")
            st.caption(f"Active cutoff: **${eff_min_dlr:,.0f}**. Full exits and brand-new entries are exempt.")

    inv_val = acct_val * (1.0 - cash_buf_pct / 100.0)
    ticket_rows = []
    tot_alloc = 0.0
    all_px_ok = True
    filt_cnt = 0

    for tkr in all_meta_tickers:
        tw = netted_w.get(tkr, 0.0)
        csh = float(saved_shares.get(tkr, 0.0))
        if tw == 0.0 and csh == 0.0:
            continue
        px, px_src = latest_ticker_price(tkr, prices_df, live_quotes)
        raw_dlr = inv_val * tw
        if px and px > 0:
            if whole_only:
                tsh = float(math.floor(raw_dlr / px))
                tdlr = tsh * px
                dsh = float(round(tsh - csh)) if abs(csh - round(csh)) < 1e-6 else (tsh - csh)
            else:
                tsh = raw_dlr / px
                tdlr = raw_dlr
                dsh = tsh - csh
            tot_alloc += tdlr
            ddlr = dsh * px
        else:
            all_px_ok = False
            tsh, tdlr, dsh, ddlr = np.nan, raw_dlr, np.nan, np.nan

        note = "Midpoint Limit (10:00 AM - 3:45 PM ET)" if tkr in limit_order_tickers else "Limit at Midpoint or Marketable Limit"
        if tkr in overlaps:
            note = f"Netted across sleeves | {note}"
        thresh = 0.5 if whole_only else 0.01
        is_full_exit = (tw <= 1e-9) and (csh > thresh)
        is_new_entry = (csh <= 1e-9) and (tw > 1e-9)

        if pd.isna(dsh):
            act = "CHECK QUOTE"
        elif dsh > thresh:
            act = "BUY"
        elif dsh < -thresh:
            act = "SELL"
        else:
            act = "HOLD"

        if enable_min_f and act in ("BUY", "SELL") and (not is_full_exit) and (not is_new_entry) and pd.notna(ddlr) and abs(ddlr) < eff_min_dlr:
            filt_cnt += 1
            act = "SKIP (< MIN)"
            note = f"Filtered minor drift (${abs(ddlr):,.0f} < ${eff_min_dlr:,.0f})"

        ticket_rows.append(
            {
                "Ticker": tkr,
                "Target Weight (%)": round(tw * 100.0, 2),
                "Ref Price ($)": round(px, 2) if px else np.nan,
                "Price Source": px_src,
                "Target Value ($)": round(tdlr, 2),
                "Target Shares": round(tsh, 0 if whole_only else 3) if pd.notna(tsh) else np.nan,
                "Current Shares": round(csh, 3),
                "Trade Action": act,
                "Share Delta": round(dsh, 0 if whole_only else 3) if pd.notna(dsh) else np.nan,
                "Est. Trade ($)": round(ddlr, 2) if pd.notna(ddlr) else np.nan,
                "Execution Note": note,
            }
        )

    if ticket_rows:
        t_df = pd.DataFrame(ticket_rows)
        st.dataframe(style_order_ticket(t_df), width="stretch", hide_index=True)
        if enable_min_f and filt_cnt > 0:
            st.info(f"Minimum-Trade Filter suppressed **{filt_cnt}** minor drift trade(s) under **${eff_min_dlr:,.0f}**.")
        if whole_only and all_px_ok:
            rem_c = max(0.0, acct_val - tot_alloc)
            st.info(f"Whole-Share Netted Ticket Total: **${tot_alloc:,.2f}** | Leftover Cash Buffer: **${rem_c:,.2f} ({(rem_c / acct_val * 100.0) if acct_val > 0 else 0.0:.2f}%)**")
        st.download_button(
            label="Download Netted Meta-Portfolio Order Ticket (CSV)",
            data=t_df.to_csv(index=False).encode("utf-8"),
            file_name=f"meta_portfolio_ticket_{dt.date.today().isoformat()}.csv",
            mime="text/csv",
            key="meta_dl_ticket_csv",
        )


def _normalize_imported_custom_strategy(raw_sc: Dict, fallback_name: str = "Imported Strategy") -> Dict:
    """Fill all required strategy keys (signals, haa, allocations, backtest, live_account) on an imported CLI winner."""
    sc = copy.deepcopy(raw_sc)
    sc["name"] = str(sc.get("name") or fallback_name)
    sc.setdefault("description", f"Imported from local CLI Robustness Auditor ({sc['name']}).")
    sc.setdefault("engine_mode", ENGINE_MODES[0])
    sc.setdefault("vol_basis", VOL_BASIS_OPTIONS[0])
    sc.setdefault("vol_estimator", VOL_ESTIMATOR_OPTIONS[0])
    sc.setdefault("signal_ticker", "QQQ")
    sc.setdefault("secondary_signal_ticker", "SPY")
    sc.setdefault("use_total_return", True)
    sc["signals"] = deep_merge_defaults(_base_signal_defaults(), sc.get("signals", {}) or {})
    sc["haa"] = deep_merge_defaults(_base_haa_defaults(), sc.get("haa", {}) or {})
    sc["hgsa"] = deep_merge_defaults(_base_hgsa_defaults(), sc.get("hgsa", {}) or {})
    sc["civ_rbe"] = deep_merge_defaults(_base_civ_rbe_defaults(), sc.get("civ_rbe", {}) or {})
    sc["disc172"] = deep_merge_defaults(_base_disc172_defaults(), sc.get("disc172", {}) or {})
    sc["v106"] = deep_merge_defaults(_base_v106_defaults(), sc.get("v106", {}) or {})
    sc["backtest"] = deep_merge_defaults(_base_backtest_defaults(), sc.get("backtest", {}) or {})
    sc.setdefault(
        "allocations",
        {
            "Ultra-Calm": [{"ticker": "SPY", "weight": 100.0}],
            "Calm Bull": [{"ticker": "SPY", "weight": 100.0}],
            "Volatile Bull": [{"ticker": "SPY", "weight": 50.0}, {"ticker": "IEF", "weight": 50.0}],
            "Safe Assets": [{"ticker": "IEF", "weight": 50.0}, {"ticker": "BIL", "weight": 50.0}],
        },
    )
    la_defaults = {
        "account_value": 25000.0,
        "current_regime": "Calm Bull",
        "current_risk_on_pct": 100.0,
        "last_rebalance_date": dt.date.today().isoformat(),
        "current_shares": {},
        "enable_min_trade_filter": False,
        "min_trade_dollars": 250.0,
        "min_trade_pct": 2.0,
    }
    sc["live_account"] = deep_merge_defaults(la_defaults, sc.get("live_account", {}) or {})
    return sc


def _render_meta_winners_importer(cfg: Dict, meta_cfg: Dict) -> None:
    """In-memory importer for CLI --save-meta JSON files inside Meta-Portfolio Blender."""
    with st.expander("Import CLI Meta-Audit Winners (meta_winners.json)", expanded=False):
        st.caption(
            "Upload a `meta_winners.json` file generated locally via `python optimizer.py --mode meta-audit --save-meta meta_winners.json` "
            "to load any 4-gate winning blend (and its discovered companion strategies) into this tab in one click."
        )
        up_mj = st.file_uploader(
            "Upload meta_winners.json",
            type=["json"],
            key="meta_winners_json_up",
            label_visibility="collapsed",
        )
        if up_mj is None:
            return
        try:
            items = json.loads(up_mj.getvalue().decode("utf-8"))
        except Exception as exc:
            st.error(f"Could not parse JSON file: {exc}")
            return
        if not isinstance(items, list) or not items:
            st.warning("Uploaded JSON contains no winning Meta-Portfolios.")
            return
        valid_items = [x for x in items if isinstance(x, dict) and isinstance(x.get("meta_portfolio"), dict)]
        if not valid_items:
            st.error("No valid Meta-Portfolio entries found. Make sure you uploaded a `--save-meta` file (not `discovery_winners.json`).")
            return

        prev_rows = []
        for idx_i, item in enumerate(valid_items, start=1):
            m = item.get("metrics", {}) or {}
            prev_rows.append(
                {
                    "#": idx_i,
                    "Anchor": m.get("Anchor", item.get("anchor", "-")),
                    "Blend": item.get("label", f"Blend #{idx_i}"),
                    "Window": m.get("Window", "-"),
                    "Full CAGR (%)": m.get("Full CAGR (%)", np.nan),
                    "Max DD (%)": m.get("Full Max DD (%)", np.nan),
                    "DD Saved (pts)": m.get("DD Saved (pts)", np.nan),
                    "WF OOS UPI": m.get("WF OOS UPI", np.nan),
                    "WF UPI Lift": m.get("WF UPI Lift", np.nan),
                    "Stress Corr": m.get("Stress Corr", np.nan),
                    "DSR Prob": m.get("DSR Prob", np.nan),
                }
            )
        st.dataframe(pd.DataFrame(prev_rows), width="stretch", hide_index=True)

        sel_idx = st.selectbox(
            "Select Meta-Portfolio Blend to Load",
            options=list(range(len(valid_items))),
            format_func=lambda i: f"#{i + 1}: {valid_items[i].get('label', f'Blend #{i + 1}')}",
            key="meta_winners_pick_idx",
        )
        if st.button("Load Selected Meta-Blend into Blender", type="primary", width="stretch", key="meta_winners_load_btn"):
            chosen = valid_items[sel_idx]
            custom_strats = chosen.get("custom_strategies", {}) or {}
            loaded_names: List[str] = []
            for c_key, c_sc in custom_strats.items():
                if isinstance(c_sc, dict):
                    cfg["strategies"][c_key] = _normalize_imported_custom_strategy(c_sc, fallback_name=c_key)
                    clear_strategy_widget_keys(c_key)
                    loaded_names.append(c_key)

            mp_cfg = chosen["meta_portfolio"]
            meta_cfg["sleeves"] = copy.deepcopy(mp_cfg.get("sleeves", []))
            meta_cfg["rebalance_policy"] = mp_cfg.get("rebalance_policy", "Quarterly (90-Day)")
            if mp_cfg.get("start_date"):
                meta_cfg["start_date"] = str(mp_cfg["start_date"])
            if mp_cfg.get("benchmark_ticker"):
                meta_cfg["benchmark_ticker"] = str(mp_cfg["benchmark_ticker"])
            if mp_cfg.get("trading_cost_pct") is not None:
                meta_cfg["trading_cost_pct"] = float(mp_cfg["trading_cost_pct"])

            for wk in ("meta_sleeves_ed", "meta_reb_pol", "meta_bench_in", "meta_start_dt", "meta_cost_in"):
                st.session_state.pop(wk, None)
            extra_s = f" (registered {len(loaded_names)} discovered sleeve(s) under Strategy Lab -> Custom)" if loaded_names else ""
            st.session_state["meta_feedback_msg"] = f"Loaded CLI Meta-Blend: {chosen.get('label', '')}{extra_s}."
            st.rerun()


def _render_discovery_winners_importer(cfg: Dict) -> None:
    """In-memory importer for CLI discovery_winners.json inside Strategy Lab."""
    with st.expander("Import CLI Discovered Strategy (discovery_winners.json)", expanded=False):
        st.caption(
            "Upload `discovery_winners.json` from `python optimizer.py --mode discover --save-winners discovery_winners.json` "
            "to inspect any 4-gate winner inside Strategy Lab (full backtest, post-2015 live window, and Meta-Portfolio Blender)."
        )
        up_dj = st.file_uploader(
            "Upload discovery_winners.json",
            type=["json"],
            key="strat_lab_disc_json_up",
            label_visibility="collapsed",
        )
        if up_dj is None:
            return
        try:
            items = json.loads(up_dj.getvalue().decode("utf-8"))
        except Exception as exc:
            st.error(f"Could not parse JSON file: {exc}")
            return
        if not isinstance(items, list) or not items:
            st.warning("Uploaded JSON contains no discovered strategies.")
            return
        valid_items = [x for x in items if isinstance(x, dict) and isinstance(x.get("strategy_config"), dict)]
        if not valid_items:
            st.error("No valid discovered strategy configs found in this JSON.")
            return

        rows = []
        for idx_i, item in enumerate(valid_items, start=1):
            m = item.get("metrics", {}) or {}
            rows.append(
                {
                    "#": idx_i,
                    "Family": item.get("family", m.get("Family", "-")),
                    "Candidate": item.get("label", f"Winner #{idx_i}"),
                    "Window": m.get("Window", "-"),
                    "Full CAGR (%)": m.get("Full CAGR (%)", np.nan),
                    "Max DD (%)": m.get("Full Max DD (%)", np.nan),
                    "WF OOS UPI": m.get("WF OOS UPI", np.nan),
                    "Plateau Ratio": m.get("Plateau Ratio", np.nan),
                    "DSR Prob": m.get("DSR Prob", np.nan),
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        pick_i = st.selectbox(
            "Select Discovered Strategy to Import",
            options=list(range(len(valid_items))),
            format_func=lambda i: f"#{i + 1}: {valid_items[i].get('label', f'Winner #{i + 1}')}",
            key="strat_lab_disc_pick_i",
        )
        if st.button("Load Selected Winner into Strategy Lab", type="primary", width="stretch", key="strat_lab_disc_load_btn"):
            chosen = valid_items[pick_i]
            lbl = str(chosen.get("label") or chosen["strategy_config"].get("name") or f"Discovered #{pick_i + 1}")
            clean = "".join(ch.lower() if ch.isalnum() else "_" for ch in lbl)
            clean = "_".join(tok for tok in clean.split("_") if tok)[:28]
            ck = f"disc_{pick_i + 1:02d}_{clean}" if clean else f"disc_{pick_i + 1:02d}"
            cfg["strategies"][ck] = _normalize_imported_custom_strategy(chosen["strategy_config"], fallback_name=lbl)
            clear_strategy_widget_keys(ck)
            st.session_state["strategy_lab_group"] = "Custom"
            st.session_state["strategy_lab_selected_key"] = ck
            st.session_state[f"{ck}_applied_msg"] = f"Imported discovered strategy into Strategy Lab: {lbl}"
            st.rerun()


def render_meta_portfolio_tab(
    cfg: Dict,
    csv_overrides: Dict[str, pd.Series],
    finnhub_key: str,
    include_intraday: bool,
) -> None:
    """Expert-mode Meta-Portfolio Blender & Strategy Correlation Matrix tab (Upgrade 3)."""
    st.markdown("### Meta-Portfolio Blender & Strategy Correlation Matrix")
    st.caption(
        "Combine custom weights across multiple tactical strategies and/or static ETF anchors, audit whether blending "
        "actually improves Daily UPI and Stress-Day diversification, and generate one netted brokerage order ticket."
    )

    meta_cfg = cfg.setdefault(
        "meta_portfolio",
        {
            "sleeves": [
                {"source": "lv_ladder", "weight": 40.0},
                {"source": "baa_g12", "weight": 30.0},
                {"source": "aaa_mv", "weight": 30.0},
            ],
            "rebalance_policy": "Quarterly (90-Day)",
            "start_date": "2001-01-01",
            "end_date": dt.date.today().isoformat(),
            "starting_value": 10000.0,
            "benchmark_ticker": "SPY",
            "trading_cost_pct": 0.05,
            "account_value": 50000.0,
            "current_shares": {},
            "enable_min_trade_filter": False,
            "min_trade_dollars": 250.0,
            "min_trade_pct": 2.0,
        },
    )

    fb_msg = st.session_state.pop("meta_feedback_msg", None)
    if fb_msg:
        st.success(fb_msg)

    # Quick-Load Meta-Portfolio Presets
    p1, p2 = st.columns([2.6, 1.2])
    preset_list = list(META_PORTFOLIO_PRESETS.keys())
    with p1:
        sel_mp = st.selectbox("Quick-Load Meta-Portfolio Preset", options=preset_list, key="meta_preset_sel")
    with p2:
        st.write("")
        st.write("")
        if st.button("Apply Meta Preset", width="stretch", key="meta_preset_apply_btn"):
            pr = META_PORTFOLIO_PRESETS[sel_mp]
            meta_cfg["sleeves"] = copy.deepcopy(pr["sleeves"])
            meta_cfg["rebalance_policy"] = pr["rebalance_policy"]
            meta_cfg["benchmark_ticker"] = pr["benchmark_ticker"]
            for k in ("meta_sleeves_ed", "meta_reb_pol", "meta_bench_in"):
                st.session_state.pop(k, None)
            st.session_state["meta_feedback_msg"] = f"Loaded Meta-Portfolio preset: {sel_mp}"
            st.rerun()

    _render_meta_winners_importer(cfg=cfg, meta_cfg=meta_cfg)

    # Build clean dropdown options mapping friendly labels <-> internal source keys
    strategies = cfg.get("strategies", {})
    ordered_sk = [k for ks in STRATEGY_LAB_GROUPS.values() for k in ks if k in strategies] + [
        k for k in strategies.keys() if k not in {x for ks in STRATEGY_LAB_GROUPS.values() for x in ks}
    ]
    label_to_src: Dict[str, str] = {}
    src_to_label: Dict[str, str] = {}
    for sk in ordered_sk:
        lbl = f"[{get_strategy_group_name(sk)}] {strategies[sk]['name']}"
        label_to_src[lbl] = sk
        src_to_label[sk] = lbl
    for st_t in META_STATIC_TICKERS:
        src_k = f"STATIC:{st_t}"
        lbl = f"[Static ETF] {st_t}"
        label_to_src[lbl] = src_k
        src_to_label[src_k] = lbl

    sleeve_options = list(label_to_src.keys())

    # Buffered Meta-Portfolio Configuration Form with top-left sticky Apply New Settings
    with st.form(key="meta_cfg_form"):
        top_apply = _render_floating_apply_submit("Apply New Settings")

        ed_rows = []
        for row in meta_cfg.get("sleeves", []):
            src_val = str(row.get("source", "")).strip()
            disp_lbl = src_to_label.get(src_val, src_val)
            if disp_lbl and disp_lbl not in sleeve_options:
                sleeve_options.append(disp_lbl)
                label_to_src[disp_lbl] = src_val
            ed_rows.append({"Sleeve": disp_lbl, "Weight (%)": float(row.get("weight", 0.0))})

        ed_df_in = pd.DataFrame(ed_rows) if ed_rows else pd.DataFrame(columns=["Sleeve", "Weight (%)"])

        left_c, right_c = st.columns([1.8, 1.5])
        with left_c:
            st.markdown("**1. Blended Sleeves (Must Sum to 100%)**")
            edited_sleeves = st.data_editor(
                ed_df_in,
                num_rows="dynamic",
                width="stretch",
                hide_index=True,
                column_config={
                    "Sleeve": st.column_config.SelectboxColumn("Sleeve", options=sleeve_options, required=True),
                    "Weight (%)": st.column_config.NumberColumn("Weight (%)", min_value=0.0, max_value=100.0, step=5.0, format="%.1f", required=True),
                },
                key="meta_sleeves_ed",
            )
            st.caption("Tip: Add a custom static ETF or blend below (e.g., `60% VTI, 40% VXUS`) if not in the dropdown.")
            cs1, cs2 = st.columns([2.0, 1.0])
            with cs1:
                custom_static_spec = st.text_input(
                    "Optional Custom Static Ticker / Blend",
                    value="",
                    placeholder="e.g., VTI or 60% SPY, 40% IEF",
                    key="meta_custom_static_spec",
                ).strip()
            with cs2:
                custom_static_w = float(
                    st.number_input("Custom Weight (%)", 0.0, 100.0, 0.0, 5.0, format="%.1f", key="meta_custom_static_w")
                )

        with right_c:
            st.markdown("**2. Meta-Rebalancing, Window & Friction**")
            cur_pol = meta_cfg.get("rebalance_policy", META_REBALANCE_POLICIES[0])
            in_reb_pol = st.selectbox(
                "Sleeve-to-Sleeve Rebalance Policy",
                options=META_REBALANCE_POLICIES,
                index=META_REBALANCE_POLICIES.index(cur_pol) if cur_pol in META_REBALANCE_POLICIES else 0,
                key="meta_reb_pol",
                help="Controls how often capital shifts between sleeves. Avoids unrealistic daily meta-rebalancing.",
            )
            r1, r2 = st.columns(2)
            with r1:
                try:
                    ms_dt = dt.date.fromisoformat(str(meta_cfg.get("start_date", "2001-01-01")))
                except Exception:
                    ms_dt = dt.date(2001, 1, 1)
                in_start_dt = st.date_input("Start Date", value=ms_dt, min_value=dt.date(1970, 1, 1), max_value=dt.date.today(), key="meta_start_dt")
            with r2:
                try:
                    me_dt = dt.date.fromisoformat(str(meta_cfg.get("end_date", dt.date.today().isoformat())))
                except Exception:
                    me_dt = dt.date.today()
                in_end_dt = st.date_input("End Date", value=me_dt, min_value=dt.date(1970, 1, 1), max_value=dt.date.today(), key="meta_end_dt")

            r3, r4 = st.columns(2)
            with r3:
                in_bench = st.text_input(
                    "Benchmark Ticker(s)",
                    value=str(meta_cfg.get("benchmark_ticker", "SPY")),
                    key="meta_bench_in",
                ).strip() or "SPY"
            with r4:
                in_cost = float(
                    st.number_input(
                        "Meta-Rebal Slippage (%)",
                        min_value=0.0,
                        max_value=2.0,
                        value=float(meta_cfg.get("trading_cost_pct", 0.05)),
                        step=0.01,
                        format="%.2f",
                        key="meta_cost_in",
                    )
                )

        bot_apply = st.form_submit_button("Apply Meta-Portfolio Settings & Run Blend", type="primary", width="stretch")

    if top_apply or bot_apply:
        cleaned_sleeves = []
        for _, r in edited_sleeves.iterrows():
            s_lbl = str(r.get("Sleeve", "")).strip()
            w_raw = r.get("Weight (%)", 0.0)
            if not s_lbl or s_lbl == "nan" or pd.isna(w_raw) or float(w_raw) <= 0.0:
                continue
            cleaned_sleeves.append({"source": label_to_src.get(s_lbl, s_lbl), "weight": float(w_raw)})
        if custom_static_spec and custom_static_w > 0.0:
            cleaned_sleeves.append({"source": f"STATIC:{custom_static_spec}", "weight": custom_static_w})
        meta_cfg["sleeves"] = cleaned_sleeves
        meta_cfg["rebalance_policy"] = in_reb_pol
        meta_cfg["start_date"] = in_start_dt.isoformat()
        meta_cfg["end_date"] = in_end_dt.isoformat()
        meta_cfg["benchmark_ticker"] = in_bench
        meta_cfg["trading_cost_pct"] = in_cost
        st.session_state["meta_feedback_msg"] = "Applied Meta-Portfolio settings and recalculated blend."
        st.rerun()

    # Validate weights sum to 100%
    tot_w = sum(float(s.get("weight", 0.0)) for s in meta_cfg.get("sleeves", []))
    if abs(tot_w - 100.0) > 0.15:
        st.error(f"Meta-Portfolio weights total **{tot_w:.1f}%** (must equal 100.0%). Adjust sleeve weights above and click Apply New Settings.")
        return

    req_tickers = collect_meta_portfolio_tickers(cfg, meta_cfg)
    with st.spinner(f"Fetching aligned market data ({len(req_tickers)} tickers) and simulating Meta-Portfolio..."):
        meta_prices_df, meta_errs, live_quotes, _ = get_merged_prices_for_tickers(
            tickers=req_tickers,
            use_total_return=True,
            csv_overrides=csv_overrides,
            csv_merge_mode=cfg.get("csv_merge_mode", "Stitch (Backfill older CSV + live Yahoo)"),
            finnhub_key=finnhub_key,
            include_intraday_preview=include_intraday,
        )
        if meta_errs:
            st.warning("Data warnings: " + "; ".join(f"{k}: {v}" for k, v in meta_errs.items()))
        meta_res = run_meta_portfolio_backtest(meta_prices_df, cfg, meta_cfg)

    if meta_res.get("error"):
        st.error(meta_res["error"])
        return

    st.caption(meta_res["clamped_note"])

    bs = meta_res["blended_stats"]
    dv = meta_res["diversification"]
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Blended Ending ($10k)", f"${meta_res['ending_value']:,.0f}")
    k2.metric("Blended CAGR", f"{bs['cagr'] * 100.0:.2f}%")
    k3.metric(
        "Blended Daily Max DD",
        f"{bs['max_drawdown'] * 100.0:.2f}%",
        delta=f"{dv['dd_saved_pts']:+.1f} pts vs avg sleeve",
        delta_color="normal",
    )
    k4.metric(
        "Blended Daily UPI",
        f"{bs['upi']:.2f}",
        delta=f"{dv['upi_lift']:+.2f} vs avg sleeve",
        delta_color="normal",
    )
    k5.metric("Sharpe / Calmar", f"{bs['sharpe']:.2f} / {bs['calmar']:.2f}")
    stress_c_str = f"{dv['avg_corr_stress']:.2f}" if pd.notna(dv["avg_corr_stress"]) else "-"
    all_c_str = f"{dv['avg_corr_all']:.2f}" if pd.notna(dv["avg_corr_all"]) else "-"
    k6.metric(
        "Stress Correlation",
        stress_c_str,
        delta=f"All days: {all_c_str} ({dv['stress_day_count']} stress d)",
        delta_color="off",
    )

    ch1, ch2 = st.columns(2)
    with ch1:
        m_log = st.checkbox("Logarithmic Scale", value=True, key="meta_chart_log")
    with ch2:
        m_ov = st.checkbox("Overlay Individual Component Sleeves", value=True, key="meta_chart_comp")
    st.plotly_chart(build_meta_equity_chart(meta_res, log_scale=m_log, show_components=m_ov), width="stretch")

    # Aligned Performance Comparison Table
    st.subheader("Aligned Performance Comparison (Blended vs. Component Sleeves)")
    perf_rows = []
    eq_df = meta_res["equity_df"]

    def _add_perf_row(name_lbl: str, wt_str: str, st_d: Dict, end_v: float) -> None:
        if not st_d:
            return
        perf_rows.append(
            {
                "Portfolio / Sleeve": name_lbl,
                "Weight": wt_str,
                "Ending ($10k)": f"${end_v:,.0f}",
                "CAGR": f"{st_d['cagr'] * 100.0:.2f}%",
                "Daily Max DD": f"{st_d['max_drawdown'] * 100.0:.2f}%",
                "Longest DD": f"{st_d['longest_dd_years']:.2f}y",
                "Volatility": f"{st_d['volatility'] * 100.0:.2f}%",
                "Sharpe": f"{st_d['sharpe']:.2f}",
                "Calmar": f"{st_d['calmar']:.2f}",
                "Ulcer Index": f"{st_d['ulcer_index']:.2f}",
                "Daily UPI": f"{st_d['upi']:.2f}",
            }
        )

    _add_perf_row("Blended Meta-Portfolio", "100.0%", bs, float(eq_df["Blended Meta-Portfolio"].iloc[-1]))
    b_col = f"Benchmark ({meta_res['benchmark_label']})"
    if meta_res["benchmark_stats"] and b_col in eq_df.columns:
        _add_perf_row(b_col, "-", meta_res["benchmark_stats"], float(eq_df[b_col].iloc[-1]))
    for lbl in meta_res["labels"]:
        _add_perf_row(
            lbl,
            f"{meta_res['target_weights_sleeves'][lbl] * 100.0:.1f}%",
            meta_res["component_stats"][lbl],
            float(eq_df[lbl].iloc[-1]),
        )
    st.dataframe(pd.DataFrame(perf_rows), width="stretch", hide_index=True)

    # Strategy Return Correlation Matrices (All Days vs. Market Stress Days)
    st.divider()
    st.subheader("Strategy Return Correlation Matrices (All Days vs. Market Stress Days)")
    st.caption(
        "Lower correlation during **Market Stress Days (SPY down > 1.0%)** is what actually reduces portfolio crash depth. "
        "Two strategies that look independent in calm months can still snap to high positive correlation during selloffs."
    )
    hm_l, hm_r = st.columns(2)
    with hm_l:
        if not meta_res["corr_all"].empty:
            st.plotly_chart(build_corr_heatmap(meta_res["corr_all"], "All Trading Days Correlation"), width="stretch")
    with hm_r:
        if not meta_res["corr_stress"].empty:
            st.plotly_chart(
                build_corr_heatmap(
                    meta_res["corr_stress"],
                    f"Market Stress Days: SPY Down > 1% ({dv['stress_day_count']} Days)",
                ),
                width="stretch",
            )
        else:
            st.info("Not enough SPY down > 1% days in the selected window to compute a stress correlation matrix.")

    with st.expander("Numeric Correlation Tables (Color Coded)", expanded=False):
        t_c1, t_c2 = st.columns(2)
        with t_c1:
            st.markdown("**All Trading Days**")
            st.dataframe(style_corr_matrix(meta_res["corr_all"]), width="stretch")
        with t_c2:
            st.markdown(f"**SPY Down > 1% ({dv['stress_day_count']} Days)**")
            if not meta_res["corr_stress"].empty:
                st.dataframe(style_corr_matrix(meta_res["corr_stress"]), width="stretch")

    if not meta_res["annual_df"].empty:
        with st.expander("Calendar-Year Returns Table (Blended vs. Component Sleeves)", expanded=False):
            st.dataframe(style_annual_returns(meta_res["annual_df"]), width="stretch", hide_index=True)

    st.divider()
    _render_meta_netted_order_section(
        cfg=cfg,
        meta_cfg=meta_cfg,
        meta_res=meta_res,
        prices_df=meta_prices_df,
        live_quotes=live_quotes,
    )


# =============================================================================
# SIDE-BY-SIDE COMPARISON TAB (ALL LADDERS + HAA & LEVERAGED HAA VARIANTS)
# =============================================================================
def render_comparison_tab(
    cfg: Dict,
    csv_overrides: Dict[str, pd.Series],
) -> None:
    st.markdown("### Side-by-Side Strategy Comparison (Aligned Daily Closes)")
    st.caption(
        "Evaluates selected strategies on their exact common overlapping daily date window so CAGR, "
        "Max Drawdown, Ulcer Index, and UPI are apples-to-apples. Defaults to the 5 core strategies "
        "to keep cloud memory light; opt into any experimentation models or extra HAA presets below."
    )

    strat_order = [
        "nq_t0", "nq_t1", "nq_t2", "nq_t3", "nq_t4",
        "mid_ladder", "mid_ladder_adaptive", "lv_ladder", "aggressive_ladder", "haa_lab", "haa_light",
        "factor_real9", "baa_g12", "vaa_g4", "gem_adm", "sma_trend", "aaa_mv", "civ_rbe",
        "disc172_full", "disc172_m2_only", "disc172_zero_signal",
    ]
    ordered_keys = [k for k in strat_order if k in cfg["strategies"]] + [
        k for k in cfg["strategies"].keys() if k not in strat_order
    ]
    default_core_keys = [k for k in CORE_COMPARE_KEYS if k in ordered_keys] or ordered_keys[:5]

    if "cmp_applied_log_scale" not in st.session_state:
        st.session_state["cmp_applied_log_scale"] = True
    if "cmp_applied_strat_keys" not in st.session_state:
        st.session_state["cmp_applied_strat_keys"] = list(default_core_keys)
    else:
        st.session_state["cmp_applied_strat_keys"] = [
            k for k in st.session_state["cmp_applied_strat_keys"] if k in ordered_keys
        ] or list(default_core_keys)
    if "cmp_applied_extra_haa" not in st.session_state:
        st.session_state["cmp_applied_extra_haa"] = []

    with st.form(key="cmp_settings_form"):
        cmp_top_apply = _render_floating_apply_submit("Apply New Settings")
        c1, c2 = st.columns([1.0, 3.0])
        with c1:
            in_log = st.checkbox(
                "Logarithmic Scale",
                value=bool(st.session_state["cmp_applied_log_scale"]),
                key="cmp_log_scale",
            )
        with c2:
            in_strat_keys = st.multiselect(
                "Strategies to Compare (Core + Experimentation Models)",
                options=ordered_keys,
                default=list(st.session_state["cmp_applied_strat_keys"]),
                format_func=lambda k: f"[{get_strategy_group_name(k)}] {cfg['strategies'][k]['name']}",
                key="cmp_sel_strat_keys",
            )
        in_overlays = st.multiselect(
            "Optional: Overlay Extra HAA / Leveraged HAA Presets",
            options=HAA_PRESET_NAMES,
            default=list(st.session_state["cmp_applied_extra_haa"]),
            key="cmp_extra_haa",
        )
        cmp_bot_apply = st.form_submit_button(
            "Apply Comparison Settings",
            type="primary",
            width="stretch",
        )

    if cmp_top_apply or cmp_bot_apply:
        st.session_state["cmp_applied_log_scale"] = bool(in_log)
        st.session_state["cmp_applied_strat_keys"] = list(in_strat_keys)
        st.session_state["cmp_applied_extra_haa"] = list(in_overlays)
        st.rerun()

    log_scale = bool(st.session_state["cmp_applied_log_scale"])
    selected_keys = list(st.session_state["cmp_applied_strat_keys"])
    extra_haa_overlays = list(st.session_state["cmp_applied_extra_haa"])

    merge_mode = cfg.get("csv_merge_mode", "Stitch (Backfill older CSV + live Yahoo)")
    compare_items: List[Tuple[str, Dict]] = [
        (cfg["strategies"][k]["name"], cfg["strategies"][k]) for k in selected_keys if k in cfg["strategies"]
    ]

    haa_template = cfg["strategies"].get("haa_lab") or next(iter(cfg["strategies"].values()))
    for preset_name in extra_haa_overlays:
        if preset_name not in STRATEGY_PRESETS:
            continue
        p = STRATEGY_PRESETS[preset_name]
        ov_cfg = copy.deepcopy(haa_template)
        ov_cfg["name"] = preset_name
        ov_cfg["engine_mode"] = "Hybrid Asset Allocation (HAA)"
        ov_cfg["haa"] = deep_merge_defaults(ov_cfg["haa"], p["haa"])
        for bt_k, bt_v in p.get("backtest", {}).items():
            ov_cfg["backtest"][bt_k] = bt_v
        compare_items.append((preset_name, ov_cfg))

    if not compare_items:
        st.info("Select at least one strategy or preset above, then click Apply Comparison Settings.")
        return

    # Single batched market-data fetch across all selected comparison strategies
    all_cmp_tickers = set()
    use_tr_all = True
    for _, s_cfg in compare_items:
        all_cmp_tickers.update(collect_required_tickers(s_cfg))
        if not bool(s_cfg.get("use_total_return", True)):
            use_tr_all = False

    results_list: List[Tuple[str, Dict, Dict]] = []
    skipped_msgs: List[str] = []
    with st.spinner(f"Running aligned daily simulations across {len(compare_items)} selected strategies..."):
        shared_px_df, _, _, _ = get_merged_prices_for_tickers(
            tickers=sorted(all_cmp_tickers),
            use_total_return=use_tr_all,
            csv_overrides=csv_overrides,
            csv_merge_mode=merge_mode,
            finnhub_key="",
            include_intraday_preview=False,
        )
        for label, s_cfg in compare_items:
            if shared_px_df.empty:
                skipped_msgs.append(f"{label}: missing price data")
                continue
            res = run_backtest(shared_px_df, s_cfg, include_sleeves=False)
            if res.get("error"):
                skipped_msgs.append(f"{label}: {res['error']}")
            else:
                results_list.append((label, s_cfg, res))

    if skipped_msgs:
        st.warning("Skipped in comparison: " + " | ".join(skipped_msgs))

    if not results_list:
        st.warning("Unable to run comparison backtests. Check data connections or strategy allocations.")
        return

    common_idx = None
    for _, _, res in results_list:
        idx = res["equity_df"].index
        common_idx = idx if common_idx is None else common_idx.intersection(idx)

    if common_idx is None or len(common_idx) < 5:
        st.warning(
            "Selected strategies do not share enough overlapping trading days. "
            "Run `python build_sim_csvs.py --haa-only --keep-existing` to backfill HAA/RSST histories."
        )
        return

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.65, 0.35],
        subplot_titles=(
            f"Normalized $10,000 Growth ({common_idx[0].date()} to {common_idx[-1].date()})",
            "Daily Drawdown Comparison (%)",
        ),
    )

    palette = [
        "#38bdf8", "#f59e0b", "#f87171", "#34d399",
        "#c084fc", "#22d3ee", "#f472b6", "#cbd5e1",
        "#2dd4bf", "#fb923c",
    ]
    summary_rows = []

    for idx_i, (label, s_cfg, res) in enumerate(results_list):
        color = palette[idx_i % len(palette)]
        sub_nav = res["equity_df"].loc[common_idx, "Unit NAV"]
        norm_val = (sub_nav / float(sub_nav.iloc[0])) * 10000.0
        dd_pct = ((norm_val / norm_val.cummax()) - 1.0) * 100.0

        nv_x, nv_y = _decimate_xy_minmax(common_idx, norm_val, max_points=1000)
        dd_x, dd_y = _decimate_xy_minmax(common_idx, dd_pct, max_points=1000)

        fig.add_trace(
            go.Scatter(
                x=nv_x,
                y=nv_y,
                name=label,
                line=dict(color=color, width=2.2),
                hovertemplate=f"%{{x|%Y-%m-%d}}<br>{label}: $%{{y:,.2f}}<extra></extra>",
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=dd_x,
                y=dd_y,
                name=f"{label} DD",
                line=dict(color=color, width=1.4),
                showlegend=False,
                hovertemplate=f"%{{x|%Y-%m-%d}}<br>{label} DD: %{{y:.2f}}%<extra></extra>",
            ),
            row=2, col=1,
        )

        # Recompute performance strictly on full daily common_idx for exact metrics
        aligned_stats = compute_performance_stats(norm_val, bench_nav=None, rf_annual=0.03)
        diag = res["diagnostics"]
        em = s_cfg.get("engine_mode", ENGINE_MODES[0])
        if is_haa_mode(em):
            live_tgt = diag.get("active_holdings_str", "-")
            est_lbl = diag.get("leverage_mode", "HAA")
        elif is_v106_mode(em):
            live_tgt = diag.get("active_holdings_str", "-")
            est_lbl = f"v1.0.6 {diag.get('v106_tier_key', '')} (Rule 8)"
        elif is_hgsa_mode(em):
            live_tgt = diag.get("active_holdings_str", "-")
            est_lbl = f"{s_cfg.get('vol_estimator', VOL_ESTIMATOR_OPTIONS[0])} (Dual-Sleeve)"
        elif em == "Continuous Inverse-Vol (Moreira & Muir)":
            live_tgt = f"{diag.get('mm_delayed_w_latest', 1.0) * 100.0:.0f}% Risk-On"
            est_lbl = s_cfg.get("vol_estimator", VOL_ESTIMATOR_OPTIONS[0])
        else:
            live_tgt = get_regime_display_label(diag.get("delayed_regime_latest", "-"), em)
            est_lbl = s_cfg.get("vol_estimator", VOL_ESTIMATOR_OPTIONS[0])

        summary_rows.append(
            {
                "Strategy": label,
                "Engine Mode": em,
                "Profile / Estimator": est_lbl,
                "Live Target": live_tgt,
                "Ending ($10k)": f"${float(norm_val.iloc[-1]):,.0f}",
                "CAGR": f"{aligned_stats['cagr'] * 100.0:.2f}%",
                "Daily Max DD": f"{aligned_stats['max_drawdown'] * 100.0:.2f}%",
                "Ulcer Index": f"{aligned_stats['ulcer_index']:.2f}",
                "Daily UPI": f"{aligned_stats['upi']:.2f}",
                "Sharpe": f"{aligned_stats['sharpe']:.2f}",
                "Calmar": f"{aligned_stats['calmar']:.2f}",
                "Switches/Yr": f"{res['switches_per_year']:.2f}",
            }
        )

    fig.update_yaxes(title_text="Value ($)", type="log" if log_scale else "linear", tickprefix="$", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", ticksuffix="%", row=2, col=1)
    fig.update_layout(
        height=640,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=20, r=20, t=55, b=20),
        template="plotly_white",
    )
    st.plotly_chart(fig, width="stretch")
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)


# =============================================================================
# STRATEGY WORKSPACE COORDINATOR
# =============================================================================
def sync_strategy_mode_state(strat_key: str, strat_cfg: Dict) -> None:
    """Retained for compatibility; strategy edits now commit explicitly on Apply New Settings."""
    return


def render_strategy_lab_tab(
    cfg: Dict,
    csv_overrides: Dict[str, pd.Series],
    finnhub_key: str,
    include_intraday: bool,
    ui_mode: str,
) -> None:
    """
    Consolidated Strategy Lab tab (Upgrade 1):
    Replaces 10 top-level strategy tabs with a clean grouped selector
    (Volatility Switches, Monthly Rotations, Trend & Risk-Parity, or All Strategies).
    """
    strategies = cfg.get("strategies", {})
    if not strategies:
        st.error("No strategies found in configuration.")
        return

    _render_discovery_winners_importer(cfg=cfg)

    all_ordered_keys: List[str] = []
    for grp_keys in STRATEGY_LAB_GROUPS.values():
        for k in grp_keys:
            if k in strategies and k not in all_ordered_keys:
                all_ordered_keys.append(k)
    for k in strategies.keys():
        if k not in all_ordered_keys:
            all_ordered_keys.append(k)

    group_options = ["All Strategies"] + [
        g for g, ks in STRATEGY_LAB_GROUPS.items() if any(k in strategies for k in ks)
    ]
    custom_keys = [k for k in all_ordered_keys if get_strategy_group_name(k) == "Custom"]
    if custom_keys:
        group_options.append("Custom")

    if "strategy_lab_group" not in st.session_state or st.session_state["strategy_lab_group"] not in group_options:
        st.session_state["strategy_lab_group"] = group_options[0]

    sel_c1, sel_c2 = st.columns([1.2, 2.5])
    with sel_c1:
        sel_group = st.selectbox(
            "Strategy Category",
            options=group_options,
            key="strategy_lab_group",
            help="Filter strategies by engine family, or choose All Strategies to browse all built-in strategies.",
        )

    if sel_group == "All Strategies":
        visible_keys = list(all_ordered_keys)
    elif sel_group == "Custom":
        visible_keys = list(custom_keys)
    else:
        visible_keys = [k for k in STRATEGY_LAB_GROUPS.get(sel_group, []) if k in strategies]
    if not visible_keys:
        visible_keys = list(all_ordered_keys)

    if (
        "strategy_lab_selected_key" not in st.session_state
        or st.session_state["strategy_lab_selected_key"] not in visible_keys
    ):
        st.session_state["strategy_lab_selected_key"] = visible_keys[0]

    def _fmt_lab_strategy(k: str) -> str:
        name = strategies[k]["name"]
        if sel_group == "All Strategies":
            return f"[{get_strategy_group_name(k)}] {name}"
        return name

    with sel_c2:
        sel_key = st.selectbox(
            "Active Strategy",
            options=visible_keys,
            format_func=_fmt_lab_strategy,
            key="strategy_lab_selected_key",
        )

    st.divider()
    render_strategy_workspace(
        strat_key=sel_key,
        strat_cfg=strategies[sel_key],
        csv_overrides=csv_overrides,
        csv_merge_mode=cfg["csv_merge_mode"],
        finnhub_key=finnhub_key,
        include_intraday=include_intraday,
        ui_mode=ui_mode,
    )


def render_strategy_workspace(
    strat_key: str,
    strat_cfg: Dict,
    csv_overrides: Dict[str, pd.Series],
    csv_merge_mode: str,
    finnhub_key: str,
    include_intraday: bool,
    ui_mode: str,
) -> None:
    sync_strategy_mode_state(strat_key, strat_cfg)
    hdr_l, hdr_r1, hdr_r2 = st.columns([3.2, 1.0, 1.0])
    with hdr_l:
        st.markdown(f"### {strat_cfg['name']}")
        if ui_mode == "Expert" and strat_cfg.get("technical_name"):
            st.caption(f"Technical profile: {strat_cfg['technical_name']} | {strat_cfg.get('description', '')}")
        else:
            st.caption(strat_cfg.get("description", ""))
    with hdr_r1:
        if is_cloud_mode():
            st.download_button(
                label="Download Settings (.json)",
                data=json.dumps(st.session_state["config"], indent=2).encode("utf-8"),
                file_name="tactical_portfolio_settings.json",
                mime="application/json",
                key=f"{strat_key}_dl_cfg_btn",
                width="stretch",
                type="primary",
            )
        else:
            if st.button("Save Settings", key=f"{strat_key}_save_btn", width="stretch", type="primary"):
                ok, msg = save_config(st.session_state["config"])
                st.success(msg) if ok else st.error(msg)
    with hdr_r2:
        is_builtin = strat_key in DEFAULT_CONFIG["strategies"]
        rst_lbl = "Reset Strategy Defaults" if is_builtin else "Remove Custom Strategy"
        if st.button(rst_lbl, key=f"{strat_key}_reset_btn", width="stretch"):
            reset_strategy_to_default(strat_key)
            if not is_cloud_mode():
                save_config(st.session_state["config"])
            st.info(f"Reset {strat_cfg['name']} to defaults." if is_builtin else f"Removed custom strategy {strat_cfg['name']}.")
            st.rerun()

    with st.spinner(f"Fetching market data for {strat_cfg['name']}..."):
        prices_df, errors, live_quotes, coverage_df = get_merged_prices(
            strat_cfg=strat_cfg,
            csv_overrides=csv_overrides,
            csv_merge_mode=csv_merge_mode,
            finnhub_key=finnhub_key,
            include_intraday_preview=include_intraday,
        )

    if errors:
        err_text = "; ".join(f"{t}: {m}" for t, m in errors.items())
        st.warning(f"Data warnings: {err_text}")

    if prices_df.empty:
        st.error("Unable to retrieve pricing data. Check internet connection or ticker symbols.")
        return

    with st.expander("Loaded Ticker History & Permanent DB Stitch Coverage", expanded=False):
        st.dataframe(coverage_df, width="stretch", hide_index=True)

    view_key = f"{strat_key}_active_view"
    if view_key not in st.session_state or st.session_state[view_key] not in VIEW_OPTIONS:
        st.session_state[view_key] = VIEW_OPTIONS[0]

    selected_view = st.radio(
        "Workspace View",
        options=VIEW_OPTIONS,
        horizontal=True,
        key=view_key,
        label_visibility="collapsed",
    )
    st.divider()

    if selected_view == VIEW_OPTIONS[0]:
        render_live_monitor_section(
            strat_key=strat_key,
            strat_cfg=strat_cfg,
            prices_df=prices_df,
            live_quotes=live_quotes,
            ui_mode=ui_mode,
        )
    elif selected_view == VIEW_OPTIONS[1]:
        render_backtest_section(
            strat_key=strat_key,
            strat_cfg=strat_cfg,
            prices_df=prices_df,
            ui_mode=ui_mode,
        )
    elif selected_view == VIEW_OPTIONS[2]:
        render_grid_search_section(
            strat_key=strat_key,
            strat_cfg=strat_cfg,
            prices_df=prices_df,
        )
    else:
        render_exhaustive_optimizer_section(
            strat_key=strat_key,
            strat_cfg=strat_cfg,
            csv_overrides=csv_overrides,
            csv_merge_mode=csv_merge_mode,
        )

# =============================================================================
# METHODOLOGY & PUBLIC DATA AUDIT TAB (EXPERT MODE)
# =============================================================================
PROXY_METHODOLOGY_ROWS: List[Dict[str, str]] = [
    {
        "Ticker": "QQQ",
        "Asset Role": "Signal Ticker / Nasdaq-100 Equity",
        "Live ETF Start": "1999-03-10",
        "Pre-Inception Backfill Method": "^NDX daily price return + 0.80%/yr dividend yield estimate (from 1988).",
        "Public Data Source": "Yahoo Finance (^NDX, QQQ)",
    },
    {
        "Ticker": "SPY",
        "Asset Role": "US Large-Cap Equity / Benchmark",
        "Live ETF Start": "1993-01-29",
        "Pre-Inception Backfill Method": "^GSPC daily price return + 1.85%/yr dividend yield estimate (from 1986).",
        "Public Data Source": "Yahoo Finance (^GSPC, SPY)",
    },
    {
        "Ticker": "TQQQ",
        "Asset Role": "3x Daily Nasdaq-100 Leveraged ETF",
        "Live ETF Start": "2010-02-11",
        "Pre-Inception Backfill Method": "3.0 * r_QQQ - 2.0 * r_RF(^IRX) - 1.35%/yr (ER + financing spread).",
        "Public Data Source": "Yahoo Finance (QQQ, ^NDX, ^IRX, TQQQ)",
    },
    {
        "Ticker": "UPRO",
        "Asset Role": "3x Daily S&P 500 Leveraged ETF",
        "Live ETF Start": "2009-06-25",
        "Pre-Inception Backfill Method": "3.0 * r_SPY - 2.0 * r_RF(^IRX) - 1.40%/yr (ER + financing spread).",
        "Public Data Source": "Yahoo Finance (SPY, ^GSPC, ^IRX, UPRO)",
    },
    {
        "Ticker": "GLDM",
        "Asset Role": "Physical Gold Bullion Sleeve",
        "Live ETF Start": "2018-06-26",
        "Pre-Inception Backfill Method": "Stooq XAUUSD spot gold -> GC=F -> GLD (-0.40%/yr) -> GLDM (+0.30%/yr ER diff).",
        "Public Data Source": "Stooq (XAUUSD) + Yahoo Finance (GC=F, GLD, GLDM)",
    },
    {
        "Ticker": "SPMO",
        "Asset Role": "S&P 500 Momentum Factor Sleeve",
        "Live ETF Start": "2015-10-09",
        "Pre-Inception Backfill Method": "r_SPX_TR + 0.35 * Mom(Ken French) - 0.15%/yr -> MTUM (2013) -> SPMO (2015).",
        "Public Data Source": "Ken French Data Library + Yahoo Finance (MTUM, SPMO)",
    },
    {
        "Ticker": "QUAL",
        "Asset Role": "US Quality Factor Sleeve",
        "Live ETF Start": "2013-07-18",
        "Pre-Inception Backfill Method": "r_SPX_TR + 0.30 * RMW + 0.15 * CMA (Ken French) - 0.15%/yr -> QUAL (2013).",
        "Public Data Source": "Ken French Data Library + Yahoo Finance (QUAL)",
    },
    {
        "Ticker": "RSBT",
        "Asset Role": "Return-Stacked Bonds + Managed Futures (2x)",
        "Live ETF Start": "2023-02-08",
        "Pre-Inception Backfill Method": "r_IEF + r_ManagedFutures_Excess - 0.98%/yr. MF excess uses 4-asset TSMOM (EQ/BD/GL/FX) pre-2009, then AQMIX -> DBMF -> KMLM -> live RSBT.",
        "Public Data Source": "Yahoo Finance (IEF, VFITX, AQMIX, DBMF, KMLM, RSBT)",
    },
    {
        "Ticker": "RSST",
        "Asset Role": "Return-Stacked US Stocks + Managed Futures (2x)",
        "Live ETF Start": "2023-09-06",
        "Pre-Inception Backfill Method": "r_SPY + r_ManagedFutures_Excess (same TSMOM/AQMIX/DBMF/KMLM chain) - 0.98%/yr -> live RSST.",
        "Public Data Source": "Yahoo Finance (SPY, AQMIX, DBMF, KMLM, RSST)",
    },
    {
        "Ticker": "RSSB",
        "Asset Role": "Return-Stacked Global Stocks + Treasuries (2x)",
        "Live ETF Start": "2023-12-05",
        "Pre-Inception Backfill Method": "r_VT(60% SPY/40% EFA) + (r_IEF - r_RF) - 0.36%/yr -> live RSSB.",
        "Public Data Source": "Yahoo Finance (VT, SPY, EFA, IEF, ^IRX, RSSB)",
    },
    {
        "Ticker": "GDE",
        "Asset Role": "WisdomTree Efficient Gold Plus Equity (90% US Stocks + 90% Gold Futures)",
        "Live ETF Start": "2022-03-17",
        "Pre-Inception Backfill Method": "0.90*r_US_Eq + 0.90*r_Gold_Spot - 0.80*r_RF(^IRX) - 0.35%/yr (0.20% ER + 0.15% futures roll) from 1975 -> live GDE.",
        "Public Data Source": "Stooq (XAUUSD) + Yahoo Finance (^GSPC, SPY, GC=F, GLD, GLDM, ^IRX, GDE)",
    },
    {
        "Ticker": "KMLM",
        "Asset Role": "Managed Futures Trend (Non-Equity Futures + T-Bills, HGS-A Escape Valve)",
        "Live ETF Start": "2020-12-01",
        "Pre-Inception Backfill Method": "r_RF(^IRX) + 3-sector non-equity TSMOM (Bonds/Gold/FX) -> AQMIX (2010) -> DBMF (2019) -> live KMLM (-0.90%/yr).",
        "Public Data Source": "Yahoo Finance (^IRX, IEF, GLDM, DX-Y.NYB, AQMIX, DBMF, KMLM)",
    },
    {
        "Ticker": "DBMF",
        "Asset Role": "Managed Futures CTA Trend Replication (HGS-A Escape Valve Alternative)",
        "Live ETF Start": "2019-05-07",
        "Pre-Inception Backfill Method": "r_RF(^IRX) + 4-sector TSMOM (EQ/BD/GL/FX) -> AQMIX (2010) -> live DBMF (-0.85%/yr).",
        "Public Data Source": "Yahoo Finance (^IRX, SPY, IEF, GLDM, DX-Y.NYB, AQMIX, DBMF)",
    },
    {
        "Ticker": "CTA",
        "Asset Role": "Managed Futures Rates & Commodities Trend (HGS-A Escape Valve Alternative)",
        "Live ETF Start": "2022-03-07",
        "Pre-Inception Backfill Method": "r_RF(^IRX) + 3-sector non-equity TSMOM -> AQMIX (2010) -> DBMF (2019) -> live CTA (-0.86%/yr).",
        "Public Data Source": "Yahoo Finance (^IRX, IEF, GLDM, DX-Y.NYB, AQMIX, DBMF, CTA)",
    },
    {
        "Ticker": "TIP",
        "Asset Role": "HAA Inflation / Rate Canary",
        "Live ETF Start": "2003-12-05",
        "Pre-Inception Backfill Method": "VIPSX (Vanguard Inflation-Protected Securities, Jun 2000) -> live TIP (Dec 2003).",
        "Public Data Source": "Yahoo Finance (VIPSX, TIP)",
    },
    {
        "Ticker": "IEF",
        "Asset Role": "Intermediate US Treasuries (7-10Y)",
        "Live ETF Start": "2002-07-30",
        "Pre-Inception Backfill Method": "^TNX synthetic duration-6.5 bond -> VFITX (1991) -> live IEF (2002).",
        "Public Data Source": "Yahoo Finance (^TNX, VFITX, IEF)",
    },
    {
        "Ticker": "TLT",
        "Asset Role": "Long-Term US Treasuries (20Y+)",
        "Live ETF Start": "2002-07-30",
        "Pre-Inception Backfill Method": "^TYX synthetic duration-14 bond -> VUSTX (1986) -> live TLT (2002).",
        "Public Data Source": "Yahoo Finance (^TYX, VUSTX, TLT)",
    },
    {
        "Ticker": "BIL",
        "Asset Role": "1-3 Month US Treasury Bills (Cash Bunker)",
        "Live ETF Start": "2007-05-30",
        "Pre-Inception Backfill Method": "^IRX daily T-bill yield minus 0.14%/yr ER -> live BIL (2007).",
        "Public Data Source": "Yahoo Finance (^IRX, BIL)",
    },
    {
        "Ticker": "PULS",
        "Asset Role": "PGIM Ultra-Short IG Bond ETF (Light Rotation Default Floor)",
        "Live ETF Start": "2018-04-05",
        "Pre-Inception Backfill Method": "1986-2009: r_RF + 0.03*(r_IEF - r_RF) + 0.50*(r_VFSTX - (0.36*r_IEF + 0.64*r_RF)) - 0.15%/yr; 2009-2018: live MINT (unpadded); 2018+: live PULS.",
        "Public Data Source": "Yahoo Finance (^IRX, IEF, VFSTX, MINT, PULS)",
    },
    {
        "Ticker": "IWM / EFA / EEM / VNQ / DBC",
        "Asset Role": "HAA Global Offensive Universe",
        "Live ETF Start": "2000-2006",
        "Pre-Inception Backfill Method": "IWM <- ^RUT (+1.30% div); EFA <- VGTSX; EEM <- VEIEX; VNQ <- VGSIX; DBC <- QRAAX (1997) -> PCRIX (2002) -> DBC (2006).",
        "Public Data Source": "Yahoo Finance (Index & Vanguard/PIMCO mutual fund proxies)",
    },
    {
        "Ticker": "SSO / QLD / UWM / EFO / EET / URE / UST / UBT",
        "Asset Role": "2x Daily Leveraged ETF Swaps & Benchmarks",
        "Live ETF Start": "2006-2010",
        "Pre-Inception Backfill Method": "2.0 * r_1x - 1.0 * r_RF(^IRX) - (1.20% to 1.55%/yr ER + financing spread) -> live 2x ETF.",
        "Public Data Source": "Yahoo Finance (Underlying 1x proxies + ^IRX + live 2x ETFs)",
    },
    {
        "Ticker": "HYG",
        "Asset Role": "US High-Yield Corporate Bonds (HYG/IEF Credit Canary & BAA-G12)",
        "Live ETF Start": "2007-04-11",
        "Pre-Inception Backfill Method": "VWEHX (Vanguard High-Yield Corporate total return) -> live HYG (Apr 2007).",
        "Public Data Source": "Yahoo Finance (VWEHX, HYG)",
    },
    {
        "Ticker": "SHY",
        "Asset Role": "1-3 Year US Treasuries (IEF/SHY Duration Filter & VAA/AAA)",
        "Live ETF Start": "2002-07-30",
        "Pre-Inception Backfill Method": "Synthetic 2y Treasury (0.25*IEF + 0.75*^IRX - 0.15%) -> VFISX (1991) -> live SHY (Jul 2002).",
        "Public Data Source": "Yahoo Finance (VFISX, SHY, ^IRX, IEF)",
    },
    {
        "Ticker": "AGG / LQD",
        "Asset Role": "US Aggregate & IG Corporate Bonds (BAA-G12, VAA-G4, GEM)",
        "Live ETF Start": "2002-2003",
        "Pre-Inception Backfill Method": "AGG <- VBMFX (1986); LQD <- VWESX -> VFICX (1993) -> live LQD (2002).",
        "Public Data Source": "Yahoo Finance (VBMFX, VWESX, VFICX, AGG, LQD)",
    },
    {
        "Ticker": "VGK / EWJ / SCZ",
        "Asset Role": "Regional Developed & Intl Small-Cap Equities (BAA-G12, ADM, AAA)",
        "Live ETF Start": "1996-2007",
        "Pre-Inception Backfill Method": "VGK <- VEURX (1990); EWJ <- VPACX (1990); SCZ <- VGTSX -> VINEX (1996) -> live SCZ (2007).",
        "Public Data Source": "Yahoo Finance (VEURX, VPACX, VINEX, VGK, EWJ, SCZ)",
    },
    {
        "Ticker": "^VIX / ^VIX3M",
        "Asset Role": "Optional Options Term Structure Assist",
        "Live ETF Start": "2006-07-18 (VIX3M)",
        "Pre-Inception Backfill Method": "Not synthesized prior to Jul 2006; overlay gracefully passes through to realized volatility before ^VIX3M inception.",
        "Public Data Source": "Yahoo Finance / CBOE (^VIX, ^VIX3M)",
    },
]

PROXY_METHODOLOGY_LOOKUP: Dict[str, str] = {
    "QQQ": "^NDX + 0.80%/yr div -> QQQ (1999)",
    "SPY": "^GSPC + 1.85%/yr div -> SPY (1993)",
    "TQQQ": "3x QQQ - 2x ^IRX - 1.35%/yr -> TQQQ (2010)",
    "UPRO": "3x SPY - 2x ^IRX - 1.40%/yr -> UPRO (2009)",
    "GLDM": "Stooq XAUUSD -> GC=F -> GLD -> GLDM (2018)",
    "SPMO": "SPX + 0.35*Mom(FF) -> MTUM -> SPMO (2015)",
    "QUAL": "SPX + 0.30*RMW + 0.15*CMA(FF) -> QUAL (2013)",
    "RSBT": "IEF + MF_Excess(TSMOM/AQMIX/DBMF/KMLM) - 0.98% -> RSBT (2023)",
    "RSST": "SPY + MF_Excess(TSMOM/AQMIX/DBMF/KMLM) - 0.98% -> RSST (2023)",
    "RSSB": "VT(60/40) + (IEF - ^IRX) - 0.36% -> RSSB (2023)",
    "GDE": "0.90*US_Eq + 0.90*Gold_Spot - 0.80*^IRX - 0.35%/yr (1975+) -> GDE (2022)",
    "KMLM": "^IRX + 3-sector TSMOM -> AQMIX -> DBMF -> KMLM (2020)",
    "DBMF": "^IRX + 4-sector TSMOM -> AQMIX -> DBMF (2019)",
    "CTA": "^IRX + 3-sector TSMOM -> AQMIX -> DBMF -> CTA (2022)",
    "TIP": "VIPSX (2000) -> TIP (2003)",
    "IEF": "^TNX dur-6.5 -> VFITX -> IEF (2002)",
    "TLT": "^TYX dur-14 -> VUSTX -> TLT (2002)",
    "BIL": "^IRX - 0.14%/yr -> BIL (2007)",
    "PULS": "^IRX + 0.03*Dur + 0.50*VFSTX_Credit - 0.15% -> MINT (2009) -> PULS (2018)",
    "IWM": "^RUT + 1.30%/yr div -> IWM (2000)",
    "EFA": "VGTSX -> EFA (2001)",
    "EEM": "VEIEX -> EEM (2003)",
    "VNQ": "VGSIX -> VNQ (2004)",
    "DBC": "QRAAX -> PCRIX -> DBC (2006)",
    "SSO": "2x SPY - ^IRX - 1.25%/yr -> SSO (2006)",
    "QLD": "2x QQQ - ^IRX - 1.25%/yr -> QLD (2006)",
    "UWM": "2x IWM - ^IRX - 1.35%/yr -> UWM (2007)",
    "EFO": "2x EFA - ^IRX - 1.45%/yr -> EFO (2007)",
    "EET": "2x EEM - ^IRX - 1.55%/yr -> EET (2007)",
    "URE": "2x VNQ - ^IRX - 1.45%/yr -> URE (2007)",
    "UST": "2x IEF - ^IRX - 1.20%/yr -> UST (2010)",
    "UBT": "2x TLT - ^IRX - 1.25%/yr -> UBT (2010)",
    "HYG": "VWEHX (1991) -> HYG (2007)",
    "SHY": "Synth 2Y -> VFISX (1991) -> SHY (2002)",
    "AGG": "VBMFX (1986) -> AGG (2003)",
    "LQD": "VWESX -> VFICX (1993) -> LQD (2002)",
    "VGK": "VEURX (1990) -> VGK (2005)",
    "EWJ": "VPACX (1990) -> EWJ (1996)",
    "SCZ": "VGTSX -> VINEX (1996) -> SCZ (2007)",
    "^VIX": "Live CBOE VIX Index (Yahoo Finance)",
    "^VIX3M": "Live CBOE 3-Month VIX Index (Jul 2006+)",
}


def _style_audit_returns_df(df: pd.DataFrame):
    num_cols = [c for c in df.columns if c not in ("Date", "Month")]
    fmt = {c: "{:+.2f}%" for c in num_cols}
    styler = df.style.format(fmt, na_rep="-")
    if hasattr(styler, "map"):
        return styler.map(_color_return_cell, subset=num_cols)
    return styler.applymap(_color_return_cell, subset=num_cols)


def render_methodology_audit_tab(
    cfg: Dict,
    perm_db: Dict[str, pd.Series],
    db_info: Dict,
    csv_overrides: Dict[str, pd.Series],
) -> None:
    """
    Expert-mode Methodology & Public Data Audit tab modeled on Capital-Efficient ETF Suite v0.2a.
    Openly documents every backfill formula, engine equation, academic paper, and lets users
    inspect and export the exact underlying price/return datasets.
    """
    st.markdown("### Methodology & Public Data Audit")
    st.caption(
        "Open documentation of Tactical Portfolio Lab's signal equations, synthetic pre-inception backfills, "
        "academic citations, and an interactive viewer to inspect and export every underlying return series."
    )

    # -------------------------------------------------------------------------
    # SECTION A: QUANTITATIVE METHODOLOGY, FORMULAS & ACADEMIC CITATIONS
    # -------------------------------------------------------------------------
    st.markdown("## Section A: Quantitative Methodology & Asset Specifications")

    with st.expander("1. Empirical Data Proxies & Pre-Inception Backfill Rules", expanded=True):
        st.markdown(
            "To evaluate strategies across full multi-decade macro cycles (including the 2000-2002 dot-com bear market, "
            "the 2008 global financial crisis, the 2020 liquidity shock, and the 2022 inflation/rate spike), pre-inception "
            "periods for newer ETFs are constructed strictly from public indices, mutual funds, and academic factor datasets "
            "inside `build_sim_csvs.py` and stitched backward onto live Yahoo Finance total returns using ratio scaling at the "
            "inception overlap boundary (zero proprietary or Testfol.io exports are used)."
        )
        st.dataframe(pd.DataFrame(PROXY_METHODOLOGY_ROWS), width="stretch", hide_index=True)

    with st.expander("2. Mathematical Strategy Engines, Volatility Estimators & Execution Costs", expanded=True):
        st.markdown(
            """
**A. Realized Volatility Estimators (Annualized %)**
* **Standard Rolling (Total):** Rolling sample standard deviation of daily returns over $N$ trading days multiplied by $\\sqrt{252} \\times 100$.
* **Zero-Mean Rolling (Total):** $\\sqrt{\\text{mean}(r_t^2) \\cdot 252} \\times 100$ (Moreira & Muir convention).
* **Downside Semivariance (Default on Volatility Switches):** Isolates negative return days $r_t^- = \\min(r_t, 0)$ and scales by $\\sqrt{2}$ so thresholds remain directly comparable to total annualized volatility:
  $$\\sigma_{\\text{down}, N} = \\sqrt{2 \\cdot \\frac{1}{N} \\sum_{i=0}^{N-1} (r_{t-i}^-)^2 \\cdot 252} \\times 100$$
* **Downside / Total EWMA:** Exponentially weighted moving variance with span $S$ days (`ewm(span=S, adjust=False)`), preventing abrupt 20-day drop-off cliffs.
* **Dual-Speed Max(Fast, Slow):** Takes $\\max(\\sigma_{\\text{fast}}, \\sigma_{\\text{slow}})$ to react rapidly on crash onset while remaining cautious during aftershocks.

**B. Signal Hysteresis, Execution Delay & Switching Rules**
* **Symmetric Hysteresis Band:** For a volatility threshold $T$ and tolerance $\\delta$ (default $T = 34\\%$, $\\delta = 2.0$ pts), a Calm Bull state flips to Safe Assets only when volatility rises above $T + \\delta$ (`36%`), and returns to Calm Bull only when volatility cools below $T - \\delta$ (`32%`).
* **1-Day Execution Delay Guardrail:** Every default strategy shifts raw close-of-day signals forward by 1 trading day (`shift(1)`), enforcing realistic next-session execution and preventing same-close lookahead bias.
* **Continuous Inverse-Vol (Moreira & Muir):** Computes target Risk-On weight $w_t = \\min((V_{\\text{target}} / RV_t)^p, 1.0)$ with $p=1$ (`1/RV`) or $p=2$ (`1/RV^2`), filtered through a turnover deadband.
* **Optional VIX Term Structure Assist:** When enabled, compares CBOE `^VIX / ^VIX3M` (active from July 2006; passes through unchanged pre-2006) to step down risk on curve inversion (`> 1.00`) or enable guarded re-entry on contango (`< 0.95`).

**C. Hybrid Asset Allocation (HAA) & Light Monthly Rotation**
* **13612U Unweighted Momentum Score:** Evaluated strictly at month-end close across 1, 3, 6, and 12 month total returns:
  $$\\text{Score}_{13612U} = \\frac{1}{4}(r_{1m} + r_{3m} + r_{6m} + r_{12m})$$
* **Canary & Slot Allocation:** If the `TIP` canary score is positive (`> 0%`), active capital divides equally across the Top-$N$ (default `4`) assets in the 8-ETF offensive universe (`SPY`, `IWM`, `EFA`, `EEM`, `VNQ`, `DBC`, `IEF`, `TLT`). Any Top-$N$ slot with a non-positive score falls back to the higher-scoring defensive asset (`IEF` or `BIL`). If `TIP <= 0%`, 100% of active capital moves to the best defensive asset.
* **Permanent Cash / Ultra-Short Floor (Light Monthly Rotation):** Holds a permanent floor fraction $f$ (default `50%` in `PULS`, or optionally `BIL`/`SGOV`) while scaling each active HAA slot to $(1 - f) / N$ (`12.5%` per offensive slot).
* **Daily-Close Accounting & Synthetic Financing:** Although HAA signals update monthly, NAV, Max Drawdown, Ulcer Index, and UPI are tracked on **daily closes** for apples-to-apples comparison against daily volatility-gated strategies (alongside a Month-End-Only distortion check). Synthetic leverage ($L > 1$) deducts daily T-bill financing plus borrowing spread and swap ER:
  $$r_{\\text{lev}, t} = L \\cdot r_t - (L - 1)(r_{\\text{rf}, t} + s_{\\text{fin}}) - \\min(L - 1, 1) \\cdot ER_{\\text{swap}}$$

**D. v0.1b Multi-Canary, Dual Momentum, SMA Trend, AAA & Macro Filters (`HYG/IEF` & `IEF/SHY`)**
* **BAA-G12 (Bold Asset Allocation) & VAA-G4 (Vigilant Asset Allocation):** Evaluate 4 global canary barometers (`SPY`, `EFA`, `EEM`, `AGG`) using front-weighted `13612W` momentum:
  $$\\text{Score}_{13612W} = \\frac{12 r_{1m} + 4 r_{3m} + 2 r_{6m} + 1 r_{12m}}{19}$$
  If all 4 are positive, `VAA-G4` holds the top offensive ETF while `BAA-G12` holds Top 6 of 12 offensive assets ranked by 13-month SMA ratio ($P / \\text{SMA}_{13m} - 1$). If any canary turns negative, `VAA-G4` rotates to the top of `LQD`/`IEF`/`SHY` while `BAA-G12` holds Top 3 of 7 defensive ETFs (replacing any asset scoring below `BIL` with `BIL`).
* **GEM / ADM (Global & Accelerated Dual Momentum):** Compares US vs. International equities (`SPY`/`EFA` over 12M for GEM; `SPY`/`SCZ` over 1/3/6M for ADM) and requires the winner to beat its absolute momentum hurdle (`BIL` or `0%`), otherwise sheltering in bonds (`AGG` or `TLT`).
* **200-Day SMA / Dual-SMA Trend Switch:** Holds the Risk-On sleeve (`SSO` / `UPRO`) when `Price > SMA_200` (or `SMA_50 > SMA_200`) with symmetric hysteresis and 1-day execution delay, rotating to defensive assets below trend.
* **Adaptive Asset Allocation (AAA):** Ranks 10 global asset classes by 6-month return, selects Top 5, and sizes them via long-only Minimum Variance (pure-NumPy accelerated projected gradient descent over 60-day covariance) or Inverse Volatility.
* **`HYG / IEF` Credit Spread Canary & `IEF / SHY` Rate Momentum Filter:** Monthly rotations can add total-return `Close(HYG) / Close(IEF)` as a Strict AND Gate, 50/50 Split Canary, or Replacement (`13612U`/`13612W` or `> SMA_126`), and can enable an `IEF / SHY` monthly defensive trend veto (`> SMA_126` or `6M excess > 0`) that disqualifies duration bonds during rising-rate bear markets. Volatility ladders and SMA switches can enable the daily `IEF / SHY` defensive-sleeve router to divert `IEF`/`UST`/`TYD` into `PULS`/`BIL` (or a custom blend) whenever `IEF / SHY <= SMA_126`.

**E. Trading Friction, Rebalancing & Performance Metrics**
* **Rebalancing & Slippage:** Default volatility switches use a `5%` intra-regime drift band, `0.05%/yr` extra drag, `10 bps` base one-way slippage, and an extra `+15 bps` crisis-spread penalty (`25 bps` total one-way) whenever realized volatility exceeds `30%` or `^VIX > 25`.
* **Volatility-Matched Benchmarks:** Multi-ticker benchmarks rebalance quarterly with zero extra drag.
* **Risk-Adjusted Ratios:** Sharpe, Sortino, and Ulcer Performance Index (`UPI = ((CAGR - 3.0%) * 100) / Ulcer Index`) use a `3.0%` baseline annual risk-free rate across the full sample.
            """
        )

    with st.expander("3. Academic & Practitioner Research Citations", expanded=True):
        st.markdown(
            "Every quantitative engine, factor backfill, and risk metric in Tactical Portfolio Lab is grounded in "
            "published peer-reviewed academic studies and practitioner research (including empirical critiques "
            "that inform the app's overfitting guardrails):"
        )
        st.markdown(
            """
1. **Moreira, A., & Muir, T. (2017).** *Volatility-Managed Portfolios.* The Journal of Finance, 72(4), 1611-1644.
   [DOI: 10.1111/jofi.12513](https://doi.org/10.1111/jofi.12513) | [NBER Working Paper w22208](https://www.nber.org/papers/w22208)
   *Role in App:* Theoretical and empirical basis for the volatility-gated switching engines, 4-tier volatility quintiles, and continuous `1/RV` / `1/RV^2` inverse-volatility scaling.
2. **Cederburg, S., O'Doherty, M. S., Wang, F., & Yan, X. (2020).** *On the Performance of Volatility-Managed Portfolios.* Journal of Financial Economics, 138(1), 95-117.
   [EconPapers / JFE](https://econpapers.repec.org/RePEc:eee:jfinec:v:138:y:2020:i:1:p:95-117) | [Author PDF](https://www.lehigh.edu/~xuy219/research/COWY.pdf)
   *Role in App:* Crucial out-of-sample critique showing real-time volatility timing can lag buy-and-hold after estimation noise and trading costs; directly informs the app's Train/OOS optimizer splits, hysteresis bands, 1-day execution delay, and crisis-spread slippage penalties.
3. **Barroso, P., & Santa-Clara, P. (2015).** *Momentum Has Its Moments.* Journal of Financial Economics, 116(1), 111-120.
   [IDEAS/RePEc](https://ideas.repec.org/a/eee/jfinec/v116y2015i1p111-120.html)
   *Role in App:* Shows that scaling equity momentum exposure inversely to realized volatility dramatically cuts crash risk; informs volatility gating over momentum/growth sleeves (`TQQQ`, `SPMO`).
4. **Keller, W. J., & Keuning, J. W. (2023).** *Dual and Canary Momentum with Rising Yields/Inflation: Hybrid Asset Allocation (HAA).* SSRN Electronic Journal.
   [SSRN 4346906 (DOI: 10.2139/ssrn.4346906)](https://doi.org/10.2139/ssrn.4346906)
   *Role in App:* Exact source of the `TIP` inflation canary, `13612U` monthly momentum score, 8-asset offensive universe, and `IEF`/`BIL` defensive fallback used in Monthly Asset Rotation and Light Monthly Rotation.
5. **Moskowitz, T. J., Ooi, Y. H., & Pedersen, L. H. (2012).** *Time Series Momentum.* Journal of Financial Economics, 104(2), 228-250.
   [IDEAS/RePEc](https://ideas.repec.org/a/eee/jfinec/v104y2012i2p228-250.html)
   *Role in App:* Foundation for the 4-asset-class volatility-scaled time-series momentum (`TSMOM`) trend replication used to backfill managed futures overlays (`RSBT` / `RSST`) prior to live ETF inception.
6. **Hurst, B. K., Ooi, Y. H., & Pedersen, L. H. (2017).** *A Century of Evidence on Trend-Following Investing.* The Journal of Portfolio Management, 44(1), 15-29.
   [AQR Research Article](https://www.aqr.com/Insights/Research/Journal-Article/A-Century-of-Evidence-on-Trend-Following-Investing) | [JPM Page](https://www.pm-research.com/content/iijpormgmt/44/1/15)
   *Role in App:* Century-scale empirical evidence of trend-following crisis alpha during extended equity drawdowns, supporting managed futures ballast inside the Safe Assets sleeve (`RSBT`).
7. **Fama, E. F., & French, K. R. (2015).** *A Five-Factor Asset Pricing Model.* Journal of Financial Economics, 116(1), 1-22.
   [DOI: 10.1016/j.jfineco.2014.10.010](https://doi.org/10.1016/j.jfineco.2014.10.010) | [Ken French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)
   *Role in App:* Provides the public daily `RMW` (profitability), `CMA` (investment), and `Mom` (momentum) factor series used to backfill `QUAL` and `SPMO` prior to ETF launch.
8. **Martin, P. G., & McCann, B. B. (1989).** *The Investor's Guide to Fidelity Funds (The Ulcer Index & Ulcer Performance Index).*
   [TangoTools Original Specification](https://www.tangotools.com/ui/ui.htm)
   *Role in App:* Defines the Ulcer Index (RMS drawdown depth and duration) and Ulcer Performance Index (`UPI`), used throughout the app as the primary drawdown-adjusted quality metric.
9. **Hoffstein, C., Gordillo, R., & Philbrick, M. (2021).** *Return Stacking: Strategies for Overcoming a Low Return Environment.* Newfound Research & ReSolve Asset Management.
   [Return Stacked Portfolio Solutions](https://www.returnstacked.com/)
   *Role in App:* Conceptual framework behind capital-efficient stacked ETFs (`RSBT`, `RSST`, `RSSB`) used in Safe Assets sleeves and Return-Stacked HAA presets.
10. **Keller, W. J., & Keuning, J. W. (2022).** *Bold Asset Allocation (BAA): A Generalized Momentum Approach.* SSRN Electronic Journal.
    [SSRN / Allocate Smartly Overview](https://allocatesmartly.com/bold-asset-allocation/)
    *Role in App:* Basis for the `BAA-G12` Expert tab (4-canary `13612W` breadth filter, 12-asset offensive universe, and `SMA12` ratio defensive selection with `BIL` cash filter).
11. **Keller, W. J., & Keuning, J. W. (2017).** *Breadth Momentum and the Vigilant Asset Allocation (VAA): Winning More by Losing Less.* SSRN Electronic Journal.
    [SSRN 3002624 (DOI: 10.2139/ssrn.3002624)](https://doi.org/10.2139/ssrn.3002624)
    *Role in App:* Exact source of the `13612W` front-weighted momentum formula and 4-canary crash-protection filter used in the `VAA-G4` Expert tab.
12. **Antonacci, G. (2014).** *Dual Momentum Investing: An Innovative Strategy for Higher Returns with Lower Risk.* McGraw-Hill.
    [Optimal Momentum Research](https://www.optimalmomentum.com/)
    *Role in App:* Source of Global Dual Momentum (`GEM`) combining relative equity strength (`SPY` vs `EFA`) with an absolute T-bill (`BIL`) trend hurdle.
13. **Faber, M. T. (2007).** *A Quantitative Approach to Tactical Asset Allocation.* The Journal of Wealth Management, 9(4), 69-79.
    [SSRN 962461 (DOI: 10.2139/ssrn.962461)](https://doi.org/10.2139/ssrn.962461)
    *Role in App:* Classic long-term moving-average trend-following framework underlying the `200-Day SMA / Dual-SMA Trend Switch` Expert tab.
14. **Butler, A., Philbrick, M., & Gordillo, R. (2012).** *Adaptive Asset Allocation: A Primer.* ReSolve Asset Management / SSRN.
    [SSRN 2328254 (DOI: 10.2139/ssrn.2328254)](https://doi.org/10.2139/ssrn.2328254)
    *Role in App:* Foundation for the `Adaptive Asset Allocation (AAA)` Expert tab pairing 6-month momentum selection with 60-day Minimum Variance and Inverse Volatility weighting.
            """
        )

    with st.expander("4. Overfitting Caveat, Data Attribution & Nominative Fair Use", expanded=False):
        st.markdown(
            """
* **Hindsight & Parameter Selection Notice:** Default volatility-switch parameters (such as the 20-day downside semivariance `< 34% +/- 2.0` gate and 5% drift band) were selected after reviewing 1988-2026 historical performance and Train/Out-of-Sample stability. Similarly, HAA's `TIP` canary was published in 2023 immediately following 2022's inflationary selloff. Backtested UPI and CAGR figures should be treated as upper-bound historical diagnostics rather than forward guarantees.
* **Data Attribution:** Live and historical market prices are retrieved from [Yahoo Finance](https://finance.yahoo.com/), optional real-time intraday quotes from [Finnhub](https://finnhub.io/), daily equity factor series from the [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), and pre-futures spot gold history from [Stooq](https://stooq.com/).
* **Nominative Fair Use:** "Return Stacked" is a registered trademark of ReSolve Asset Management and Newfound Research. References to publicly traded ETF and mutual fund tickers (including ProShares, State Street, Invesco, BlackRock/iShares, Vanguard, PGIM, and PIMCO products) are made solely under nominative fair use for independent educational research and software modeling. Tactical Portfolio Lab is not affiliated with, sponsored by, or endorsed by any fund issuer.
            """
        )

    # -------------------------------------------------------------------------
    # SECTION B: LIVE PUBLIC UNDERLYING DATA AUDIT VIEWER
    # -------------------------------------------------------------------------
    st.divider()
    st.markdown("## Section B: Live Public Underlying Data Audit Viewer")
    st.caption(
        f"Inspect and download the exact underlying daily prices or monthly/daily returns loaded from `{SIM_SQLITE_DB}` "
        "(plus any session-uploaded CSVs or live Yahoo Finance data) so every calculation in this app can be verified independently."
    )

    # 1. Complete Database Inventory Table (metadata-only for SQLite to conserve RAM)
    inv_rows: List[Dict] = []
    meta_by_tkr = {str(r["ticker"]).strip().upper(): r for r in db_info.get("meta", [])}
    for tkr in sorted(csv_overrides.keys()):
        is_sess = bool(
            getattr(csv_overrides, "is_session_override", lambda _t: False)(tkr)
            or (tkr not in perm_db)
        )
        m_row = meta_by_tkr.get(tkr, {})
        if (not is_sess) and m_row and int(m_row.get("rows", 0)) > 0:
            inv_rows.append(
                {
                    "Ticker": tkr,
                    "Loaded Source": str(m_row.get("source", "Permanent SQLite DB")),
                    "Start Date": str(m_row.get("start_date", "-")),
                    "End Date": str(m_row.get("end_date", "-")),
                    "Trading Days": int(m_row.get("rows", 0)),
                    "Pre-Inception Backfill Method": PROXY_METHODOLOGY_LOOKUP.get(
                        tkr, "Live Yahoo Finance / User-Supplied CSV"
                    ),
                }
            )
            continue

        s = csv_overrides[tkr].dropna().sort_index()
        if s.empty:
            continue
        src_lbl = "Session CSV Override" if is_sess else str(m_row.get("source", "Permanent SQLite DB"))
        inv_rows.append(
            {
                "Ticker": tkr,
                "Loaded Source": src_lbl,
                "Start Date": s.index[0].strftime("%Y-%m-%d"),
                "End Date": s.index[-1].strftime("%Y-%m-%d"),
                "Trading Days": int(len(s)),
                "Pre-Inception Backfill Method": PROXY_METHODOLOGY_LOOKUP.get(
                    tkr, "Live Yahoo Finance / User-Supplied CSV"
                ),
            }
        )

    if inv_rows:
        st.markdown(f"**Loaded Underlying Database Inventory ({len(inv_rows)} Tickers Available for Audit)**")
        st.dataframe(pd.DataFrame(inv_rows), width="stretch", hide_index=True)
    else:
        st.info(
            "No local SQLite historical database is currently loaded. Click the button below to pull live Yahoo Finance "
            "histories for all configured strategy tickers into the audit viewer."
        )

    # Allow user to inspect either the local DB directly or live Yahoo-stitched data for all strategy tickers
    all_strat_tickers = collect_all_strategy_tickers(cfg)
    available_audit_tickers = sorted(set(csv_overrides.keys()) | set(all_strat_tickers))

    c_src1, c_src2 = st.columns([2.2, 1.4])
    with c_src1:
        use_live_stitch = st.checkbox(
            "Stitch Live Yahoo Finance Tail onto Database Series (Matches Exact Backtest Inputs)",
            value=bool(not csv_overrides),
            key="audit_use_live_stitch",
        )
    with c_src2:
        st.caption(f"Total auditable tickers across strategies & DB: {len(available_audit_tickers)}")

    default_audit_picks = [
        t for t in ["QQQ", "SPY", "TQQQ", "UPRO", "GLDM", "RSBT", "TIP", "IEF", "BIL", "PULS"]
        if t in available_audit_tickers
    ][:8]
    if not default_audit_picks:
        default_audit_picks = available_audit_tickers[:6]

    f1, f2, f3 = st.columns([2.4, 1.3, 1.1])
    with f1:
        sel_tickers = st.multiselect(
            "Tickers to Audit in Table",
            options=available_audit_tickers,
            default=default_audit_picks,
            key="audit_sel_tickers",
        )
    with f2:
        view_mode = st.selectbox(
            "Audit Table Format",
            options=["Monthly Returns (%)", "Daily Returns (%)", "Daily Closing Prices ($)"],
            index=0,
            key="audit_view_mode",
        )
    with f3:
        st.write("")
        st.caption("All values reflect dividend-adjusted total return series.")

    if not sel_tickers:
        st.info("Select at least one ticker above to inspect the underlying series.")
        return

    if use_live_stitch:
        with st.spinner(f"Loading stitched audit series for {len(sel_tickers)} ticker(s)..."):
            audit_px_df, audit_errs, _, _ = get_merged_prices_for_tickers(
                tickers=sel_tickers,
                use_total_return=True,
                csv_overrides=csv_overrides,
                csv_merge_mode=cfg.get("csv_merge_mode", "Stitch (Backfill older CSV + live Yahoo)"),
                finnhub_key="",
                include_intraday_preview=False,
            )
        if audit_errs:
            st.warning("Audit fetch notices: " + "; ".join(f"{k}: {v}" for k, v in audit_errs.items()))
    else:
        cols_map = {t: csv_overrides[t] for t in sel_tickers if t in csv_overrides}
        missing_local = [t for t in sel_tickers if t not in cols_map]
        if missing_local:
            st.caption(
                f"Note: {', '.join(missing_local)} not stored in local DB (check 'Stitch Live Yahoo Finance Tail' above to include live Yahoo history)."
            )
        audit_px_df = pd.DataFrame(cols_map).sort_index() if cols_map else pd.DataFrame()

    if audit_px_df.empty:
        st.warning("No underlying data available for the selected tickers.")
        return

    all_years = sorted({int(y) for y in audit_px_df.index.year.unique()}, reverse=True)
    yr_options = ["All Available Years (Full History)"] + [str(y) for y in all_years]
    default_yr_idx = 0 if view_mode == "Monthly Returns (%)" else (1 if len(yr_options) > 1 else 0)

    y_col1, y_col2 = st.columns([1.4, 2.6])
    with y_col1:
        sel_year = st.selectbox(
            "Filter by Calendar Year",
            options=yr_options,
            index=default_yr_idx,
            key=f"audit_yr_sel_{view_mode}",
        )

    if view_mode == "Monthly Returns (%)":
        try:
            monthly_px = audit_px_df.resample("ME").last()
        except ValueError:
            monthly_px = audit_px_df.resample("M").last()
        monthly_ret = monthly_px.pct_change() * 100.0
        monthly_ret = monthly_ret.dropna(how="all")
        if sel_year != "All Available Years (Full History)":
            monthly_ret = monthly_ret[monthly_ret.index.year == int(sel_year)]
        disp_df = monthly_ret.iloc[::-1].copy()
        disp_df.insert(0, "Month", disp_df.index.strftime("%Y-%m"))
        disp_df = disp_df.reset_index(drop=True)
        with y_col2:
            st.write("")
            st.write("")
            st.caption(f"Showing {len(disp_df):,} monthly return rows across {len(audit_px_df.columns)} ticker(s).")
        st.dataframe(_style_audit_returns_df(disp_df), width="stretch", hide_index=True, height=440)
    elif view_mode == "Daily Returns (%)":
        daily_ret = (audit_px_df.pct_change() * 100.0).dropna(how="all")
        if sel_year != "All Available Years (Full History)":
            daily_ret = daily_ret[daily_ret.index.year == int(sel_year)]
        disp_df = daily_ret.iloc[::-1].copy()
        disp_df.insert(0, "Date", disp_df.index.strftime("%Y-%m-%d"))
        disp_df = disp_df.reset_index(drop=True)
        with y_col2:
            st.write("")
            st.write("")
            st.caption(f"Showing {len(disp_df):,} daily return rows across {len(audit_px_df.columns)} ticker(s).")
        if len(disp_df) <= 1500:
            st.dataframe(_style_audit_returns_df(disp_df), width="stretch", hide_index=True, height=440)
        else:
            st.caption("Tip: Select a single calendar year for color-coded daily cells (showing fast unstyled view for 1,500+ rows).")
            st.dataframe(disp_df.round(3), width="stretch", hide_index=True, height=440)
    else:
        px_view = audit_px_df.copy()
        if sel_year != "All Available Years (Full History)":
            px_view = px_view[px_view.index.year == int(sel_year)]
        disp_df = px_view.iloc[::-1].round(4).copy()
        disp_df.insert(0, "Date", disp_df.index.strftime("%Y-%m-%d"))
        disp_df = disp_df.reset_index(drop=True)
        with y_col2:
            st.write("")
            st.write("")
            st.caption(f"Showing {len(disp_df):,} daily closing price rows across {len(audit_px_df.columns)} ticker(s).")
        st.dataframe(disp_df, width="stretch", hide_index=True, height=440)

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label="Download Filtered Audit Table (CSV)",
            data=disp_df.to_csv(index=False).encode("utf-8"),
            file_name=f"tpl_audit_{view_mode.split()[0].lower()}_{sel_year[:4].lower()}_{dt.date.today().isoformat()}.csv",
            mime="text/csv",
            width="stretch",
            key="audit_dl_filtered_csv",
        )
    with dl2:
        full_export = audit_px_df.copy()
        full_export.index.name = "Date"
        st.download_button(
            label="Download Full Daily Closing Prices for Selected Tickers (CSV)",
            data=full_export.to_csv().encode("utf-8"),
            file_name=f"tpl_underlying_prices_{dt.date.today().isoformat()}.csv",
            mime="text/csv",
            width="stretch",
            key="audit_dl_full_px_csv",
        )


# =============================================================================
# CANADIAN TFSA BROKERAGE GUIDE TAB (EXPERT MODE)
# =============================================================================
def render_canadian_tfsa_guide_tab() -> None:
    """
    Expert-mode Canadian TFSA Brokerage Guide adapted from the November 2026 fee comparison,
    applicable to all US-listed ETF strategies in Tactical Portfolio Lab.
    """
    st.markdown("### Canadian TFSA Brokerage Guide")
    st.caption(
        "Fee Comparison Under CA$1,000 | Questrade vs. IBKR Canada vs. Wealthsimple | Updated November 2026"
    )

    st.info(
        "**TL;DR Summary:** For a Canadian TFSA under CA$1,000 running Tactical Portfolio Lab's US-listed ETF "
        "strategies, **Questrade** is the best choice. You pay a one-time 1.5% currency fee (CA$7.50 to CA$15.00), "
        "hold USD cash for free, and execute every future switch or monthly rotation at $0 commission and $0 repeat FX. "
        "Standard **Wealthsimple (Core)** drains returns through repeated 1.5% FX conversions (~2.1% of the portfolio lost "
        "on a typical 70%-turnover switch) or a CA$10/month USD fee, unless you already qualify for free Premium status "
        "($100k+ assets, or $4,000+/month direct deposit starting Dec 11, 2026). **Interactive Brokers (IBKR)** offers "
        "near-zero FX fees (0.03%) but charges ongoing per-trade commissions, making it worthwhile only once you add "
        "CA$3,000 to CA$5,000+ per year in new CAD deposits. Avoid Canadian-listed (TSX) 3x ETFs: their much higher "
        "annual fees, thin liquidity, and lack of an RSBT substitute cost far more than a one-time currency conversion."
    )

    st.markdown("### 1. Why Free USD Cash Holding Matters Across All Strategies")
    st.markdown(
        """
Every strategy in **Tactical Portfolio Lab** (volatility-gated switches and monthly rotation strategies alike) trades
liquid **US-listed (USD) ETFs** such as `TQQQ`, `UPRO`, `SPMO`, `QUAL`, `GLDM`, `RSBT`, `TIP`, `SPY`, `IEF`, `TLT`,
`BIL`, and `PULS`. Because tactical strategies rotate a meaningful portion of the account whenever market stress spikes
or monthly rankings shift (often 50% to 100% turnover across 2 to 6 trades per switch, or monthly partial rotations),
**how your Canadian broker handles USD sale proceeds is the single biggest hidden fee**:

* **With a free dual-currency TFSA (Questrade, IBKR, or Wealthsimple Premium):** You convert CAD to USD once when
  depositing new cash. Every future sell settles directly in USD and buys the next US ETF in USD with **$0 repeat FX fees**.
* **Without a USD account (Wealthsimple Core default):** Every time you sell a US ETF to switch regimes or rotate
  monthly, your proceeds automatically convert from USD back into CAD (-1.5%) and immediately back into USD (-1.5%)
  on the buy side, silently destroying roughly **2% to 3% of the rotated amount on every single switch**.
        """
    )

    st.divider()
    st.markdown("### 2. Brokerage Comparison for a TFSA Under CA$1,000")
    st.caption(
        "All strategy ETFs are US-listed (USD). Illustrative cost estimates below model a CA$500 to CA$1,000 "
        "(~$350 to $700 USD) TFSA making initial buys plus 4 regime switches per year (16 switch trades/year at 70% turnover per switch):"
    )

    broker_df = pd.DataFrame(
        [
            {
                "Feature / Fee": "US ETF Commissions",
                "Questrade (Best Under $1k)": "$0 on US & Canadian ETFs (whole and fractional shares).",
                "IBKR Canada (Pro)": "Tiered (opt-in): $0.35 USD min/order (+ ~$0.01 pass-through), max 1% of trade. Fixed (default): $1.00 USD min, max 1%.",
                "Wealthsimple (Core vs. Premium)": "$0 on US & Canadian ETFs (whole and fractional shares).",
            },
            {
                "Feature / Fee": "Hold USD Cash in TFSA",
                "Questrade (Best Under $1k)": "Free dual-currency TFSA. Set settlement to 'currency of transaction'.",
                "IBKR Canada (Pro)": "Free multi-currency TFSA. USD proceeds stay in USD automatically.",
                "Wealthsimple (Core vs. Premium)": "Core: $10 CAD/mo + tax for USD account. Premium ($100k+ assets, or $4k/mo direct deposit from Dec 11, 2026): Free.",
            },
            {
                "Feature / Fee": "CAD-to-USD FX Fee",
                "Questrade (Best Under $1k)": "1.5% one-time fee (CA$7.50 on $500; CA$15 on $1,000). Journaling: $9.95.",
                "IBKR Canada (Pro)": "0.03% auto-FX (~CA$0.15 to $0.30), or 0.002% manual ($2 USD min).",
                "Wealthsimple (Core vs. Premium)": "1.5% under $10,000 (on top of WS corporate exchange rate). Journaling: $9.95.",
            },
            {
                "Feature / Fee": "Est. Year-1 Cost (Entry + 4 Switches)",
                "Questrade (Best Under $1k)": "CA$7.50 to CA$15.00 (Paid once on entry; $0 on all trades).",
                "IBKR Canada (Pro)": "~CA$9 to CA$10 (Tiered pricing); ~CA$22 to CA$24 (Fixed default).",
                "Wealthsimple (Core vs. Premium)": "Core (No USD): ~CA$48 to CA$96/yr. Core ($10/mo USD): CA$128 to CA$135/yr*. Premium: CA$7.50 to CA$15.00.",
            },
            {
                "Feature / Fee": "Est. 3-Year Total Cost (No New Deposits)",
                "Questrade (Best Under $1k)": "CA$7.50 to CA$15.00 total (Lowest multi-year total cost).",
                "IBKR Canada (Pro)": "~CA$26 (Tiered pricing); ~CA$60 to CA$66 (Fixed default).",
                "Wealthsimple (Core vs. Premium)": "Core (No USD): ~CA$118 to CA$235. Core ($10/mo USD): CA$368 to CA$375*. Premium: CA$7.50 to CA$15.00.",
            },
            {
                "Feature / Fee": "Usability & Fractional Shares",
                "Questrade (Best Under $1k)": "Beginner-friendly app, instant Interac funding, fractional shares on major US ETFs.",
                "IBKR Canada (Pro)": "Pro interface, 15-min delayed US quotes by default, cash buffer needed for market orders.",
                "Wealthsimple (Core vs. Premium)": "Easiest mobile app, instant funding, fractional shares on major US ETFs.",
            },
        ]
    )
    st.dataframe(broker_df, width="stretch", hide_index=True)

    st.caption(
        "*Wealthsimple USD subscription figures shown before sales tax (in Quebec, 14.975% GST+QST raises $10/month to "
        "CA$137.97/year). Without a USD account, each 70%-turnover switch converts 70% of the portfolio USD to CAD (-1.5%) "
        "and immediately back to USD (-1.5%), losing ~2.08% of total account value per switch (~9.6% lost in Year 1 including "
        "initial entry). Monthly rotation strategies (HAA) incur repeated FX drag every month holdings rotate. If you already "
        "hold Wealthsimple Premium status, Wealthsimple ties Questrade on fees."
    )

    st.divider()
    st.markdown("### 3. How the Fee Estimates Work & When IBKR Makes More Sense")
    st.markdown(
        """
* **Questrade math (one-time entry cost):** Converting CA$500 or CA$1,000 at Questrade's 1.5% FX rate costs CA$7.50 or
  CA$15.00 once. Because Questrade charges $0 ETF commissions and holds USD cash for free in a TFSA, every future
  switch or monthly rebalance costs CA$0 (4 switches/year = CA$0 ongoing). Norbert's Gambit ($9.95 journaling fee) is
  more expensive than direct conversion on CA$500 and saves only ~CA$5 on CA$1,000 while adding settlement delay.
* **IBKR Canada math (cheap FX, recurring commissions):** Auto-FX adds just 0.03% (CA$0.15 on $500; CA$0.30 on $1,000).
  On IBKR's opt-in Tiered plan ($0.35 USD minimum + ~$0.01 exchange fee, capped at 1% of trade value), 2 initial buys
  plus 16 switch trades cost ~$6.48 USD (~CA$9.25) in Year 1 and ~CA$8.20/year thereafter (~CA$26 over 3 years). On
  IBKR's default Fixed plan ($1.00 USD minimum, capped at 1% on sub-$100 orders), Year 1 costs ~CA$22 to CA$24 and
  3 years cost ~CA$60 to CA$66.
* **The IBKR breakeven vs. practical switch threshold:** On a static balance under CA$1,000, Questrade wins because
  you never pay recurring trade commissions. On recurring new CAD deposits, IBKR saves 1.47% in FX (1.50% minus 0.03%).
  Pure fee breakeven against IBKR Tiered commissions (~CA$8.20/year) happens at ~CA$560/year in fresh CAD deposits
  (~CA$1,300 to CA$1,450/year on Fixed pricing). Practically, because IBKR has a steeper interface and delayed quotes by
  default, switching makes sense once you contribute **CA$3,000 to CA$5,000+ per year** in new CAD, where IBKR saves
  CA$45 to CA$75+ annually in FX fees.
        """
    )

    st.divider()
    st.markdown("### 4. Why Avoid Canadian-Listed (TSX) Equivalent ETFs?")
    st.write(
        "Buying Canadian-dollar ETFs on the TSX looks like an easy shortcut to stay in CAD, but for leveraged and "
        "return-stacked strategies it creates much higher annual costs every single year and breaks the defensive engine:"
    )

    tsx_df = pd.DataFrame(
        [
            {
                "Strategy Sleeve": "3x Nasdaq-100",
                "US-Listed ETF (USD)": "TQQQ (ProShares): 0.78% net ER; $27B+ AUM",
                "Closest TSX Alternative (CAD)": "TSX:TQQQ (BetaPro, CAD-hedged); QQQU (LongPoint, unhedged)",
                "Why TSX Hurts Returns": "Ticker-twin trap: BetaPro TSX:TQQQ has 1.44% MER + 4.15% TER (>5.5% annual drag). LongPoint QQQU charges 1.79% MER on small AUM.",
            },
            {
                "Strategy Sleeve": "3x S&P 500",
                "US-Listed ETF (USD)": "UPRO (ProShares): 0.88% net ER; deep liquidity",
                "Closest TSX Alternative (CAD)": "SPYU (LongPoint, unhedged); TSPX (BetaPro, CAD-hedged)",
                "Why TSX Hurts Returns": "LongPoint SPYU charges 1.84% MER (~1% extra drag/year) with small AUM and wider spreads on every switch.",
            },
            {
                "Strategy Sleeve": "Bonds + Managed Futures",
                "US-Listed ETF (USD)": "RSBT (Return Stacked): 1.01% ER (100% bonds + 100% trend)",
                "Closest TSX Alternative (CAD)": "No clean 1-to-1 TSX equivalent (RGBM mixes in 50% stocks)",
                "Why TSX Hurts Returns": "No pure TSX bonds + trend fund exists; replacing RSBT with plain bonds or cash removes the strategy's core crisis-alpha diversifier.",
            },
            {
                "Strategy Sleeve": "Physical Gold",
                "US-Listed ETF (USD)": "GLDM (SPDR MiniShares): 0.10% gross ER; $27B+ AUM",
                "Closest TSX Alternative (CAD)": "VALT / ZGLD / KILO: 0.16% to 0.20% mgmt fee",
                "Why TSX Hurts Returns": "Gold is the only sleeve with reasonable TSX options, yet GLDM is still cheaper and far more liquid once you are already in USD.",
            },
        ]
    )
    st.dataframe(tsx_df, width="stretch", hide_index=True)

    st.info(
        "**No TFSA tax advantage either:** Under the Canada-US tax treaty, TFSAs are not exempt from the 15% US dividend "
        "withholding tax. Holding a TSX ETF that owns US equities still loses 15% internally before dividends reach the "
        "fund. Paying a one-time 1.5% FX fee on Questrade to hold liquid US ETFs directly beats paying 1% to 4%+ extra "
        "in Canadian leveraged fund fees every year."
    )

    st.divider()
    st.markdown("### 5. Quick Setup Checklist (Questrade TFSA)")
    st.markdown(
        """
1. Fund your TFSA in CAD via Interac e-Transfer.
2. Convert CAD to USD once inside the TFSA.
3. Confirm currency settlement is set to **"currency of transaction"** in account preferences so future US sells stay in USD.
4. Double-check ticker exchange symbols show US exchanges (**Nasdaq / NYSE Arca, USD**) rather than **TSX (CAD)** (especially for `TQQQ`).
5. Use **Limit Orders** near the Bid/Ask midpoint during regular market hours (10:00 AM to 3:45 PM ET), particularly for `RSBT`.
        """
    )

    st.divider()
    st.markdown("### 6. Verified Sources & Fee Schedules (Active Links)")
    c_s1, c_s2 = st.columns(2)
    with c_s1:
        st.markdown(
            """
1. [Questrade Pricing & Commissions ($0 ETFs, dual-currency, $9.95 journaling)](https://www.questrade.com/pricing-fees)
2. [Questrade Self-Directed Fees (1.5% currency conversion & USD settlement)](https://www.questrade.com/pricing/self-directed-commissions-plans-fees/)
3. [Questrade Fractional Shares FAQ (TFSA eligibility & market-order rules)](https://www.questrade.com/learning/stocks-etfs/have-questions-about-fractional-shares-faq)
4. [Interactive Brokers Canada Commissions Overview (Tiered vs. Fixed US ETFs)](https://www.interactivebrokers.ca/en/pricing/commissions-home.php)
5. [Interactive Brokers Canada US Stock/ETF Fee Schedule (min & 1% cap rules)](https://www.interactivebrokers.ca/en/pricing/commissions-stocks.php)
6. [Interactive Brokers Canada Spot Currencies (0.03% auto-FX & $2 min manual)](https://www.interactivebrokers.ca/en/pricing/commissions-spot-currencies.php)
7. [Wealthsimple Trade Fee Schedule (1.5% FX markup & $10/mo USD account)](https://www.wealthsimple.com/en-ca/legal/fees/trade)
8. [Wealthsimple Premium Overview ($100,000 threshold for free USD accounts)](https://help.wealthsimple.com/hc/en-ca/articles/360058004234-Wealthsimple-Premium-overview)
9. [Wealthsimple Client Status Update ($4,000/mo direct deposit Premium path, Dec 11, 2026)](https://help.wealthsimple.com/hc/en-ca/articles/59070811001755-Learn-what-s-changing-with-your-Wealthsimple-client-status)
            """
        )
    with c_s2:
        st.markdown(
            """
10. [ProShares UltraPro QQQ (TQQQ) Official Product Page](https://www.proshares.com/our-etfs/leveraged-and-inverse/tqqq)
11. [ProShares UltraPro S&P500 (UPRO) Official Product Page](https://www.proshares.com/our-etfs/leveraged-and-inverse/upro)
12. [SPDR Gold MiniShares (GLDM) Official Product Page (0.10% gross ER)](https://www.ssga.com/us/en/intermediary/etfs/spdr-gold-minishares-gldm)
13. [Return Stacked Bonds & Managed Futures (RSBT) Official Page (1.01% ER)](https://www.returnstackedetfs.com/rsbt-return-stacked-bonds-managed-futures/)
14. [BetaPro 3x Nasdaq-100 TSX:TQQQ Official Page (1.44% MER & 4.15% TER)](https://betapro.ca/product/tqqq)
15. [LongPoint MegaLong 3X Nasdaq-100 (QQQU, 1.79% MER) & S&P 500 (SPYU, 1.84% MER)](https://www.longpointetfs.com/etfs/qqqu)
16. [LongPoint MegaLong 3X S&P 500 (SPYU) Official Product Page](https://www.longpointetfs.com/etfs/spyu)
17. [Questrade Guide: US Dividend Withholding Tax in a TFSA (15% IRS rule)](https://www.questrade.com/learning/accounts-taxes/us-dividend-withholding-tax-canada)
18. [Wealthsimple Help Centre: Non-Resident Withholding Taxes in a TFSA](https://help.wealthsimple.com/hc/en-ca/articles/360056584994-Non-resident-withholding-taxes-and-how-to-minimize-them)
            """
        )
