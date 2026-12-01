import copy
import datetime as dt
import json
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components

from config_data import (
    ENGINE_MODES,
    HAA_LEVERAGE_MODES,
    MAX_CLOUD_OPT_COMBOS,
    MM_SCALING_OPTIONS,
    SIM_SQLITE_DB,
    STRATEGY_PRESETS,
    VIX_EXIT_ACTIONS,
    VOL_BASIS_OPTIONS,
    VOL_ESTIMATOR_OPTIONS,
    apply_preset_to_strategy,
    clear_strategy_widget_keys,
    collect_all_strategy_tickers,
    deep_merge_defaults,
    get_active_regimes,
    get_merged_prices,
    get_merged_prices_for_tickers,
    get_regime_display_label,
    is_cloud_mode,
    is_haa_mode,
    latest_ticker_price,
    parse_benchmark_spec,
    reset_strategy_to_default,
    save_config,
)
from engine import (
    _color_return_cell,
    blend_weights,
    compute_performance_stats,
    compute_rolling_returns_tables,
    evaluate_signals,
    normalize_allocations,
    run_2d_grid_search,
    run_backtest,
    style_annual_returns,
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
    "haa_target_leverage": ("HAA Synthetic Target Leverage (x)", "1.0, 1.25, 1.5, 1.75, 2.0, 2.5", False),
    "haa_top_n": ("HAA Top-N Offensive Slots", "1, 2, 3, 4, 5, 6", True),
    "haa_rebalance_delay_days": ("HAA Rebalance Execution Delay (Days)", "0, 1, 2", True),
    "haa_financing_spread_pct": ("HAA Financing Spread Over T-Bills (%)", "0.0, 0.5, 0.65, 1.0, 1.5", False),
    "haa_swap_er_pct": ("HAA Leveraged Swap ER (%)", "0.0, 0.5, 0.95, 1.25", False),
    "trading_cost_pct": ("Base One-Way Slippage (%)", "0.0, 0.05, 0.10, 0.20", False),
}

HAA_GRID_KEYS = [
    "haa_target_leverage",
    "haa_top_n",
    "haa_rebalance_delay_days",
    "haa_financing_spread_pct",
    "haa_swap_er_pct",
    "trading_cost_pct",
]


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
    x_dates = eq_df.index.tolist()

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

    fig.add_trace(
        go.Scatter(
            x=x_dates,
            y=eq_df["Portfolio Value"].astype(float).tolist(),
            name="Strategy Portfolio",
            line=dict(color="#111827", width=2.5),
            hovertemplate="%{x|%Y-%m-%d}<br>Strategy: $%{y:,.2f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    if show_contributed:
        fig.add_trace(
            go.Scatter(
                x=x_dates,
                y=eq_df["Total Contributed"].astype(float).tolist(),
                name="Total Contributed",
                line=dict(color="#6b7280", width=1.5, dash="dot"),
                hovertemplate="%{x|%Y-%m-%d}<br>Contributed: $%{y:,.2f}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    if bench_col in eq_df.columns:
        fig.add_trace(
            go.Scatter(
                x=x_dates,
                y=eq_df[bench_col].astype(float).tolist(),
                name=bench_col,
                line=dict(color="#6366f1", width=1.6, dash="dash"),
                hovertemplate=f"%{{x|%Y-%m-%d}}<br>{bench_col}: $%{{y:,.2f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    if show_sleeves:
        sleeve_styles = {
            "Ultra-Calm": ("#059669", 1.2),
            "Calm Bull": ("#2563eb", 1.2),
            "Volatile Bull": ("#d97706", 1.2),
            "Safe Assets": ("#6b7280", 1.2),
        }
        for s_name, (s_color, s_width) in sleeve_styles.items():
            if s_name in eq_df.columns:
                disp = (
                    "Equal-Weight Offensive Universe"
                    if (is_haa and s_name == "Calm Bull")
                    else ("Equal-Weight Defensive Universe" if (is_haa and s_name == "Safe Assets") else f"Static {get_regime_display_label(s_name, engine_mode)}")
                )
                fig.add_trace(
                    go.Scatter(
                        x=x_dates,
                        y=eq_df[s_name].astype(float).tolist(),
                        name=disp,
                        line=dict(color=s_color, width=s_width),
                        opacity=0.68,
                        hovertemplate=f"%{{x|%Y-%m-%d}}<br>{disp}: $%{{y:,.2f}}<extra></extra>",
                    ),
                    row=1,
                    col=1,
                )

    fig.add_trace(
        go.Scatter(
            x=x_dates,
            y=eq_df["Drawdown (%)"].astype(float).tolist(),
            name="Drawdown (%)",
            fill="tozeroy",
            fillcolor="rgba(239, 68, 68, 0.22)",
            line=dict(color="#dc2626", width=1.4),
            hovertemplate="%{x|%Y-%m-%d}<br>Drawdown: %{y:.2f}%<extra></extra>",
            showlegend=False,
        ),
        row=2,
        col=1,
    )

    if show_risk_on_panel:
        fig.add_trace(
            go.Scatter(
                x=x_dates,
                y=eq_df["Risk-On Weight (%)"].astype(float).tolist(),
                name="Risk-On Weight (%)",
                fill="tozeroy",
                fillcolor="rgba(37, 99, 235, 0.18)",
                line=dict(color="#1d4ed8", width=1.6),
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
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.36, 0.36, 0.28],
        subplot_titles=(
            f"HAA Canary Price ({canary_ticker}, Total Return)",
            f"{canary_ticker} 13612U Momentum Score (% > 0 = Risk-On)",
            "Active Offensive Risk-On Allocation (%)",
        ),
    )
    fig.add_trace(
        go.Scatter(
            x=x_dates,
            y=recent["price"].astype(float).tolist(),
            name=canary_ticker,
            line=dict(color="#111827", width=2.1),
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
    fig.update_layout(
        height=610,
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
    show_vix = bool(sig_cfg.get("use_vix_overlay", False)) and (
        "vix_ratio" in sig_df.columns and sig_df["vix_ratio"].dropna().shape[0] > 5
    )

    req_col = "vol_mm" if is_continuous else ("ema" if is_classic else "vol_s4")
    recent = sig_df.dropna(subset=[req_col]).tail(lookback_days)
    x_dates = recent.index.tolist()

    n_rows = 3 if show_vix else 2
    row_h = [0.38, 0.36, 0.26] if show_vix else [0.50, 0.50]

    if is_continuous:
        titles = [
            f"{basis_label}: {vol_est} vs. Target Vol",
            f"Moreira & Muir Risk-On Weight (%) ({sig_cfg['mm_scaling_formula']}, Deadband {sig_cfg['mm_deadband_pct']:.0f}%)",
        ]
        if show_vix:
            titles.append("^VIX / ^VIX3M Term Structure Ratio (> 1.0 = Inversion, < 0.95 = Contango)")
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
    else:
        top_title = (
            f"{basis_label} Price vs. {int(sig_cfg['s1_ema_days'])}-Day EMA (+/-{sig_cfg['s1_tolerance_pct']:.1f}% Band)"
            if is_classic
            else f"{basis_label} Price Index (Total Return)"
        )
        titles = [top_title, f"{vol_est} (%) vs. Active Gates"]
        if show_vix:
            titles.append("^VIX / ^VIX3M Term Structure Ratio")
        fig = make_subplots(
            rows=n_rows, cols=1, shared_xaxes=True, vertical_spacing=0.075,
            row_heights=row_h, subplot_titles=tuple(titles),
        )
        if is_classic:
            tol = float(sig_cfg["s1_tolerance_pct"]) / 100.0
            fig.add_trace(go.Scatter(x=x_dates, y=(recent["ema"] * (1.0 + tol)).astype(float).tolist(), line=dict(width=0), showlegend=False, hoverinfo="skip"), row=1, col=1)
            fig.add_trace(go.Scatter(x=x_dates, y=(recent["ema"] * (1.0 - tol)).astype(float).tolist(), fill="tonexty", fillcolor="rgba(59, 130, 246, 0.14)", line=dict(width=0), name="EMA Hysteresis Band", hoverinfo="skip"), row=1, col=1)
            fig.add_trace(go.Scatter(x=x_dates, y=recent["ema"].astype(float).tolist(), name=f"{int(sig_cfg['s1_ema_days'])}d EMA", line=dict(color="#2563eb", width=1.6, dash="dash")), row=1, col=1)

        fig.add_trace(go.Scatter(x=x_dates, y=recent["price"].astype(float).tolist(), name=basis_label, line=dict(color="#111827", width=2.2)), row=1, col=1)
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

    if show_vix:
        fig.add_trace(go.Scatter(x=x_dates, y=recent["vix_ratio"].astype(float).tolist(), name="^VIX / ^VIX3M", line=dict(color="#7c3aed", width=1.9)), row=3, col=1)
        fig.add_hline(y=float(sig_cfg.get("vix_inversion_exit", 1.00)), line_dash="dash", line_color="#dc2626", annotation_text=f"Inversion ({sig_cfg.get('vix_inversion_exit', 1.00):.2f})", row=3, col=1)
        if sig_cfg.get("vix_enable_fast_reentry", True):
            fig.add_hline(y=float(sig_cfg.get("vix_contango_reentry", 0.95)), line_dash="dot", line_color="#059669", annotation_text=f"Contango ({sig_cfg.get('vix_contango_reentry', 0.95):.2f})", row=3, col=1)
        fig.update_yaxes(title_text="VIX/VIX3M", row=3, col=1)

    fig.update_layout(
        height=650 if show_vix else 510,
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
            {"Tab": "2. High Growth Switch", "Purpose": "Primary high-growth tactical sleeve (40% TQQQ / 30% UPRO / 10% GLDM / 20% RSBT) using Binary S4 (20d Downside Semivariance < 34% +/- 2.0, 5% Drift Band)."},
            {"Tab": "3. Balanced Growth & Safety Switch", "Purpose": "Lower-drawdown factor core switch (25% TQQQ / 10% UPRO / 15% SPMO / 10% QUAL / 15% GLDM / 25% RSBT) using Binary S4 (20d Downside Semivariance < 34% +/- 2.0, 5% Drift Band)."},
            {"Tab": "4. Aggressive Tech Growth Switch", "Purpose": "High-octane 100% TQQQ / Safe Assets Binary S4 switch (20d Downside Semivariance < 34% +/- 2.0, 5% Drift Band)."},
            {"Tab": "5. HAA & Leveraged HAA Lab", "Purpose": "Monthly Keller & Keuning Hybrid Asset Allocation (1x, Return-Stacked RSST/RSSB/RSBT, and 1.5x/2x variants)."},
            {"Tab": "6. Light Monthly Rotation", "Purpose": "Light-risk monthly rotation holding a permanent 50% ultra-short investment-grade bond floor (PULS) alongside 50% HAA-Balanced."},
            {"Tab": "7. Compare All Strategies", "Purpose": "Normalized $10,000 side-by-side comparison across all strategies on their exact overlapping daily window."},
            {"Tab": "8. Methodology & Audit", "Purpose": "Open documentation of all proxy backfills, signal formulas, cited academic papers, and a live underlying data audit viewer with CSV exports."},
            {"Tab": "9. Canadian TFSA Brokerage Guide", "Purpose": "Fee comparison (Questrade vs. IBKR Canada vs. Wealthsimple), USD currency conversion warnings, and TSX ETF pitfalls for Canadian investors."},
        ]
    )
    st.dataframe(tabs_guide, use_container_width=True, hide_index=True)

    st.markdown(
        """
Inside each strategy tab, switch between four workspace views:
1. **Live Signal Monitor & Trade Alerts:** Shows today's HOLD / PENDING / TRADE alert banner, signal diagnostics, and a brokerage share-delta order calculator. Click **Mark Trade Executed Today** after placing fills to reset the rebalance clock.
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
    st.code("python build_sim_csvs.py --haa-only --keep-existing", language="bash")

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
        use_container_width=False,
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
    "SPMO": "Top-Trending Large US Stocks (No Leverage)",
    "QUAL": "High-Quality Large US Stocks (No Leverage)",
    "GLDM": "Physical Gold",
    "GLD": "Physical Gold",
    "RSBT": "US Treasury Bonds + Trend-Following Fund (Defense / 2x Exposure)",
    "RSST": "US Stock Market + Trend-Following Fund (2x Exposure)",
    "RSSB": "Global Stocks + US Treasury Bonds (2x Exposure)",
    "RSIT": "International Stocks + Trend-Following Fund (2x Exposure)",
    "GDE": "US Stock Market + Gold (1.8x Exposure)",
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
    "VTI": "Total US Stock Market (No Leverage)",
    "ITOT": "Total US Stock Market (No Leverage)",
    "VXUS": "Total International Stock Market (No Leverage)",
    "VT": "Total World Stock Market (No Leverage)",
}

# Ordered sequentially from lowest risk to highest risk in Simplified Mode.
# Aggressive Tech Growth Switch (100% 3x Tech) is intentionally reserved for Expert Mode.
SIMPLE_STRATEGY_ORDER = ["haa_light", "haa_lab", "lv_ladder", "mid_ladder"]

SIMPLE_STRATEGY_META: Dict[str, Dict[str, str]] = {
    "haa_light": {
        "dropdown": "Light Risk (2 to 4+ Years) - Light Monthly Rotation",
        "risk_tier": "Light Risk",
        "horizon": "Flexible 2 to 4+ years",
        "typical_dip": "5% to 10%",
        "uses_leverage": "No",
        "summary": (
            "Light Risk (Flexible 2 to 4+ Years): Best for money you may need in a few years where "
            "protecting your balance comes first. Keeps half your money parked in ultra-short investment-grade bonds (PULS) "
            "at all times and rotates the other half once a month into rising funds or safer bonds. "
            "Expect smaller temporary drops of about 5% to 10%. (Money needed for a fixed bill under 2 years belongs in plain cash.)"
        ),
    },
    "haa_lab": {
        "dropdown": "Moderate Risk (5+ Years) - Monthly Asset Rotation",
        "risk_tier": "Moderate Risk",
        "horizon": "5+ years",
        "typical_dip": "10% to 20%",
        "uses_leverage": "No",
        "summary": (
            "Moderate Risk (5+ Years): Best for medium-term money you can leave untouched for at least 5 years. "
            "Uses no leverage and checks once a month to hold the strongest rising stock, bond, or commodity funds, "
            "or move to safe Treasury bonds and cash when markets weaken. Expect occasional temporary drops of about 10% to 20%."
        ),
    },
    "lv_ladder": {
        "dropdown": "Moderate-High Risk (10+ Years) - Balanced Growth & Safety Switch",
        "risk_tier": "Moderate-High Risk",
        "horizon": "10+ years",
        "typical_dip": "25% to 35%",
        "uses_leverage": "Yes (Blended)",
        "summary": (
            "Moderate-High Risk (10+ Years): Best for long-term retirement money. Blends regular US stock funds "
            "with 3x leveraged stock funds, gold, and bonds when markets are calm, and switches into bonds and gold "
            "when market stress spikes. Expect temporary drops of about 25% to 35%."
        ),
    },
    "mid_ladder": {
        "dropdown": "High Risk (15+ Years) - High Growth Switch",
        "risk_tier": "High Risk",
        "horizon": "15+ years",
        "typical_dip": "35% to 50%",
        "uses_leverage": "Yes (3x Leveraged)",
        "summary": (
            "High Risk (15+ Years): Best for patient long-term money you will not touch for 15+ years. "
            "Holds 3x leveraged US stock funds (which move 3x as much as the market each day) alongside gold and "
            "bonds when markets are calm, and switches to bonds and gold during storms. Expect sharp temporary drops of about 35% to 50%."
        ),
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

    available_keys = [k for k in SIMPLE_STRATEGY_ORDER if k in cfg["strategies"]]
    if not available_keys:
        available_keys = [k for k in cfg["strategies"].keys() if k != "aggressive_ladder"]

    if (
        "simple_selected_strat" not in st.session_state
        or st.session_state["simple_selected_strat"] not in available_keys
    ):
        st.session_state["simple_selected_strat"] = available_keys[0]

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
    strat_cfg = cfg["strategies"][sel_key]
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
    strat_cfg["live_account"]["account_value"] = acct_val

    if sel_key in SIMPLE_STRATEGY_META:
        st.caption(SIMPLE_STRATEGY_META[sel_key]["summary"])
    else:
        st.caption(strat_cfg.get("description", ""))

    with st.expander("Not sure which risk level fits you? (Quick Guide)", expanded=False):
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
                        "Strategy": cfg["strategies"][k]["name"],
                    }
                )
        st.dataframe(pd.DataFrame(guide_rows), use_container_width=True, hide_index=True)
        st.caption(
            "Higher risk does not guarantee higher profits; it means wider swings in both directions. "
            "Money needed for a fixed bill within 2 years belongs in plain cash or Treasury bills. "
            "An advanced Very High Risk (100% 3x Tech) option is available in Expert Mode."
        )

    with st.spinner("Checking latest market prices..."):
        prices_df, errors, live_quotes, _ = get_merged_prices(
            strat_cfg=strat_cfg,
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
    if is_haa and diag.get("pending_month_end_execution", False):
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

    # Determine target ETFs and weights for today
    if is_haa:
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

    st.subheader("What to Own Today")

    etf_rows = []
    used_finnhub = False
    for tkr, w in sorted(target_weights.items(), key=lambda kv: (-kv[1], kv[0])):
        if abs(w) <= 1e-6:
            continue
        px, px_src = latest_ticker_price(tkr, prices_df, live_quotes)
        if px_src == "Finnhub Live":
            used_finnhub = True
        tgt_dlr = acct_val * w
        tgt_sh = (tgt_dlr / px) if (px and px > 0) else np.nan
        etf_rows.append(
            {
                "Ticker": tkr,
                "What It Is": _describe_etf_plain(tkr),
                "Split (%)": f"{w * 100.0:.1f}%",
                "Target Amount ($)": f"${tgt_dlr:,.2f}",
                "Est. Shares": f"{tgt_sh:,.2f}" if pd.notna(tgt_sh) else "-",
                "Latest Price ($)": f"${px:,.2f}" if px else "-",
            }
        )

    if etf_rows:
        st.dataframe(pd.DataFrame(etf_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No target funds configured for today's mode.")

    src_note = (
        f"Prices combine live intraday quotes (Finnhub) and daily market closes through {latest_date_str}."
        if used_finnhub
        else f"Prices reflect latest daily market closes through {latest_date_str} (Yahoo Finance)."
    )
    st.caption(src_note)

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
        use_container_width=False,
    )


# =============================================================================
# SHARED LIVE ACCOUNT FORM & ORDER TICKET RENDERER
# =============================================================================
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
            use_container_width=True,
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
            use_container_width=True,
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
    limit_order_tickers = {"RSBT", "GDE", "KMLM", "RSST", "RSIT", "RSSB", "EFO", "EET", "URE", "UST", "UBT"}
    ticket_rows = []
    saved_shares = live_acct.get("current_shares", {})

    for tkr in all_tickers:
        tgt_w = target_weights.get(tkr, 0.0)
        curr_sh = float(saved_shares.get(tkr, 0.0))
        if tgt_w == 0.0 and curr_sh == 0.0:
            continue

        px, px_src = latest_ticker_price(tkr, prices_df, live_quotes)
        tgt_dollars = acct_val * tgt_w
        tgt_shares = (tgt_dollars / px) if (px and px > 0) else np.nan
        delta_shares = (tgt_shares - curr_sh) if pd.notna(tgt_shares) else np.nan
        delta_dollars = (delta_shares * px) if (pd.notna(delta_shares) and px) else np.nan

        if pd.isna(delta_shares):
            action = "CHECK QUOTE"
        elif delta_shares > 0.01:
            action = "BUY"
        elif delta_shares < -0.01:
            action = "SELL"
        else:
            action = "HOLD"

        order_guidance = (
            "Midpoint Limit (10:00 AM - 3:45 PM ET)"
            if tkr in limit_order_tickers
            else "Limit at Midpoint or Marketable Limit"
        )

        ticket_rows.append(
            {
                "Ticker": tkr,
                "Target Weight (%)": round(tgt_w * 100.0, 2),
                "Ref Price ($)": round(px, 2) if px else np.nan,
                "Price Source": px_src,
                "Target Value ($)": round(tgt_dollars, 2),
                "Target Shares": round(tgt_shares, 3) if pd.notna(tgt_shares) else np.nan,
                "Current Shares": round(curr_sh, 3),
                "Trade Action": action,
                "Share Delta": round(delta_shares, 3) if pd.notna(delta_shares) else np.nan,
                "Est. Trade ($)": round(delta_dollars, 2) if pd.notna(delta_dollars) else np.nan,
                "Execution Note": order_guidance,
            }
        )

    if ticket_rows:
        ticket_df = pd.DataFrame(ticket_rows)
        st.dataframe(style_order_ticket(ticket_df), use_container_width=True, hide_index=True)
        st.download_button(
            label="Download Order Ticket (CSV)",
            data=ticket_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{strat_key}_order_ticket_{dt.date.today().isoformat()}.csv",
            mime="text/csv",
            key=f"{strat_key}_dl_ticket",
        )
    else:
        st.info("No active target holdings configured for this regime.")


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
        use_container_width=True,
    )

    st.subheader(f"HAA Live Canary & Momentum Dashboard ({diag['leverage_mode']})")
    st.caption(
        f"Canary: {diag['canary_ticker']} | Estimator: {diag['vol_estimator']} | "
        f"Effective Gross Exposure: {diag['effective_gross_exposure']:.2f}x | Latest Bar: {latest_date_str}"
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        f"Month-End Canary ({diag['canary_ticker']})",
        "RISK-ON" if diag["canary_risk_on_month_end"] else "RISK-OFF",
        delta=f"13612U: {diag['canary_score_month_end']:+.2f}% ({last_me_dt.isoformat()})",
        delta_color="off",
    )
    k2.metric(
        "Mid-Month Provisional Canary",
        "RISK-ON" if diag["canary_risk_on_latest"] else "RISK-OFF",
        delta=f"Live 13612U: {diag['canary_score_latest']:+.2f}% ({latest_date_str})",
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
        st.dataframe(diag["haa_scores_latest_df"], use_container_width=True, hide_index=True)
    with tab_me:
        st.dataframe(diag["haa_scores_month_end_df"], use_container_width=True, hide_index=True)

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
                use_container_width=True,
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
        | set(strat_cfg["live_account"].get("current_shares", {}).keys())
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

    is_continuous = engine_mode == "Continuous Inverse-Vol (Moreira & Muir)"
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
                use_container_width=True,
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
                use_container_width=True,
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
                use_container_width=True,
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
                    use_container_width=True,
                )
            with b2:
                st.button(
                    f"Compare Held {get_regime_display_label(held_regime, engine_mode)} ETFs ->",
                    key=f"{strat_key}_jump_held_btn",
                    on_click=_cb_jump_to_allocations,
                    args=(strat_key, held_regime),
                    use_container_width=True,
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
                    use_container_width=True,
                )
            with b2:
                st.button(
                    f"Preview {get_regime_display_label(pending_next, engine_mode)} ETFs ->",
                    key=f"{strat_key}_jump_prev_btn",
                    on_click=_cb_jump_to_allocations,
                    args=(strat_key, pending_next),
                    type="primary",
                    use_container_width=True,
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
                use_container_width=True,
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
        elif engine_mode == "Binary S4 (Single Vol Gate)":
            cols = st.columns(3)
            cols[0].metric("S4 Safe Gate", "TRUE (Calm)" if diag["s4_state"] else "FALSE (Safe)", delta=f"{diag['latest_vol_s4']:.2f}% (flip @ {diag['s4_flip_vol']:.1f}%)", delta_color="off")
            cols[0].caption(f"Buffer to flip: {diag['s4_buffer']:+.2f} pts")
            cols[1].metric("Delayed vs. Raw Regime", target_today, delta=f"Raw latest: {pending_next}", delta_color="off")
            cols[2].metric("Active Streak", f"{diag['days_in_regime']} days", delta=f"Since {diag['regime_start_date'].strftime('%Y-%m-%d')}", delta_color="off")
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
                use_container_width=True,
            )

    st.divider()
    st.subheader("Live Portfolio Tracker & Brokerage Order Calculator")

    alloc_map = normalize_allocations(strat_cfg["allocations"])
    if is_continuous:
        target_weights = blend_weights(
            alloc_map.get("Calm Bull", {}),
            alloc_map.get("Safe Assets", {}),
            target_w_today,
        )
    else:
        target_weights = alloc_map.get(target_today, {})

    all_sleeve_tickers = sorted(
        {t for reg in active_regs for t in alloc_map.get(reg, {}).keys()}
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
            use_container_width=True,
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
            use_container_width=True,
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
        canary = st.text_input(
            "Canary Ticker (Risk-On if Score > 0%)",
            value=haa.get("canary_ticker", "TIP"),
            key=f"{strat_key}_haa_canary",
        ).strip().upper()
        if canary:
            haa["canary_ticker"] = canary
            strat_cfg["signal_ticker"] = canary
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

    r2_c1, r2_c2, r2_c3 = st.columns([1.4, 1.8, 1.0])
    with r2_c1:
        lb_default = ", ".join(str(m) for m in haa.get("lookback_months", [1, 3, 6, 12]))
        lb_raw = st.text_input(
            "Momentum Lookbacks (Months, Equal-Weighted)",
            value=lb_default,
            key=f"{strat_key}_haa_lbs",
            help="Classic HAA 13612U uses 1, 3, 6, 12 months.",
        )
        parsed_lb = [int(x) for x in _parse_number_list(lb_raw, is_int=True) if int(x) >= 1]
        haa["lookback_months"] = sorted(set(parsed_lb)) if parsed_lb else [1, 3, 6, 12]
    with r2_c2:
        cur_lm = haa.get("leverage_mode", HAA_LEVERAGE_MODES[0])
        haa["leverage_mode"] = st.selectbox(
            "HAA Leverage / Stacking Mode",
            options=HAA_LEVERAGE_MODES,
            index=HAA_LEVERAGE_MODES.index(cur_lm) if cur_lm in HAA_LEVERAGE_MODES else 0,
            key=f"{strat_key}_haa_lev_mode",
        )
    with r2_c3:
        strat_cfg["use_total_return"] = st.checkbox(
            "Total Return (Adj)",
            value=bool(strat_cfg.get("use_total_return", True)),
            key=f"{strat_key}_use_tr",
        )

    r3_c1, r3_c2, r3_c3 = st.columns([1.3, 1.1, 1.8])
    with r3_c1:
        haa["cash_floor_pct"] = float(
            st.number_input(
                "Permanent Cash / Ultra-Short Floor (%)",
                min_value=0.0,
                max_value=90.0,
                value=float(haa.get("cash_floor_pct", 0.0)),
                step=5.0,
                format="%.1f",
                key=f"{strat_key}_haa_cash_floor_pct",
                help="Set to 50% for Light Risk (50% permanent PULS ultra-short bonds or BIL T-bills + 50% active HAA-Balanced).",
            )
        )
    with r3_c2:
        cf_t = st.text_input(
            "Cash Floor Ticker",
            value=str(haa.get("cash_floor_ticker", "BIL")),
            key=f"{strat_key}_haa_cash_floor_tkr",
            help="Default is PULS (backfilled to 1988 via VFSTX credit excess -> MINT -> PULS). Use BIL/SGOV for pure T-bills.",
        ).strip().upper()
        if cf_t:
            haa["cash_floor_ticker"] = cf_t
    with r3_c3:
        st.caption(
            "A permanent ultra-short bond or T-bill floor scales active HAA exposure down cleanly without overfitting extra indicators "
            "(e.g., 50% PULS floor -> 12.5% per offensive slot when TIP > 0)."
        )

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


def render_allocations_editor(strat_key: str, strat_cfg: Dict) -> bool:
    engine_mode = strat_cfg.get("engine_mode", ENGINE_MODES[0])
    if is_haa_mode(engine_mode):
        return render_haa_universe_editor(strat_key, strat_cfg)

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
                use_container_width=True,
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
                use_container_width=True,
            )

    p_c1, p_c2, p_c3 = st.columns([2.6, 1.1, 1.1])
    preset_names = list(STRATEGY_PRESETS.keys())
    if strat_key == "haa_light" and "Light HAA-Balanced (50% HAA / 50% PULS Ultra-Short Bond)" in preset_names:
        default_p_idx = preset_names.index("Light HAA-Balanced (50% HAA / 50% PULS Ultra-Short Bond)")
    elif is_haa and "HAA-Balanced (1x Classic Keller & Keuning)" in preset_names:
        default_p_idx = preset_names.index("HAA-Balanced (1x Classic Keller & Keuning)")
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
        if st.button("Apply Preset to Tab", key=f"{strat_key}_apply_preset_btn", use_container_width=True):
            apply_preset_to_strategy(strat_key, sel_preset)
            st.session_state[f"{strat_key}_applied_msg"] = f"Loaded preset: {sel_preset}"
            st.rerun()
    with p_c3:
        st.write("")
        st.write("")
        if st.button("Snap to Max History", key=f"{strat_key}_snap_max_hist", use_container_width=True):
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

        sec1_title = (
            "1. HAA Offensive & Defensive Universe (and 2x ETF Swaps)"
            if is_haa
            else "1. Regime Allocations (ETFs in Each Active Tier)"
        )
        with st.expander(sec1_title, expanded=(expand_alloc or False)):
            render_allocations_editor(strat_key, draft_cfg)

        sec2_title = (
            "2. HAA Canary, Lookbacks, Leverage Mode & Financing Rules"
            if is_haa
            else "2. Engine Mode, Volatility Estimator, VIX Assist & Signal Rules"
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
                    ot_df_in, num_rows="dynamic", use_container_width=True, hide_index=True,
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
            use_container_width=True,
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
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Performance Statistics (Daily Close Basis)")
    st.dataframe(
        _format_stats_table(bt_res, strat_cfg["name"], strat_cfg["engine_mode"]),
        use_container_width=True,
        hide_index=True,
    )

    if not bt_res["annual_df"].empty:
        with st.expander("Calendar-Year Returns Table (Color Coded)", expanded=True):
            st.dataframe(style_annual_returns(bt_res["annual_df"]), use_container_width=True, hide_index=True)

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
                    use_container_width=True,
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
            st.dataframe(roll_summary_df, use_container_width=True, hide_index=True)

            st.markdown(f"**Rolling {cur_roll_yrs}-Year Annualized Returns ({cur_roll_freq}, Color Coded)**")
            st.dataframe(style_rolling_returns(roll_periods_df), use_container_width=True, hide_index=True)
            st.caption(
                f"Values show annualized CAGR (%) over each rolling {cur_roll_yrs}-year window. "
                "Summary statistics evaluate every daily rolling window; the table below samples by "
                f"{cur_roll_freq.lower()}."
            )

    with st.expander(
        f"Holding Period / Rotation Log ({bt_res['total_switches']} Changes | {bt_res['total_rebalances']} Rebalances)",
        expanded=False,
    ):
        st.dataframe(style_trade_log(bt_res["trade_log"]), use_container_width=True, hide_index=True)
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
    is_haa = is_haa_mode(engine_mode)

    if is_haa:
        st.subheader("Free Local 2D HAA Sensitivity Map (Leverage, Top-N, Financing & Delay)")
        st.caption(
            "Sweep HAA target leverage, Top-N offensive slots, financing spreads, or execution delay "
            "on daily closes to see where Daily UPI peaks and where leverage starts eroding risk-adjusted returns."
        )
        param_keys = HAA_GRID_KEYS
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
                "2-Tier Pure Volatility (Full / Half / Safe)": ("s2_vol_threshold", "s4_vol_threshold"),
                "4-Tier Unified Volatility (M&M Quintiles)": ("s0_vol_threshold", "s4_vol_threshold"),
                "Continuous Inverse-Vol (Moreira & Muir)": ("mm_target_vol", "mm_deadband_pct"),
                "Classic 3-Regime Ladder (EMA + Vol)": ("s2_vol_threshold", "s4_vol_threshold"),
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
            use_container_width=True,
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
        st.plotly_chart(build_grid_heatmap(grids["UPI"], "Daily UPI Plateau Map", xl, yl, "RdYlGn"), use_container_width=True)
        st.plotly_chart(build_grid_heatmap(grids["Max DD (%)"], "Daily Max Drawdown (%)", xl, yl, "RdYlGn", "%"), use_container_width=True)
    with h2:
        st.plotly_chart(build_grid_heatmap(grids["CAGR (%)"], "CAGR (%)", xl, yl, "RdYlGn", "%"), use_container_width=True)
        st.plotly_chart(build_grid_heatmap(grids["Switches/Yr"], "Rotations / Switches per Year", xl, yl, "Blues"), use_container_width=True)

    with st.expander("Raw Grid Tables (Sharpe & Daily UPI)", expanded=False):
        st.markdown("**Sharpe Ratio Grid**")
        st.dataframe(grids["Sharpe"], use_container_width=True)
        st.markdown("**Daily UPI Grid**")
        st.dataframe(grids["UPI"], use_container_width=True)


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
    req = {"TIP", "SPY", "BIL"}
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
            use_container_width=True,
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

    st.dataframe(cmp_df, use_container_width=True, hide_index=True)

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
        st.plotly_chart(fig, use_container_width=True)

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
        if st.button("Apply Selected Variant", type="primary", use_container_width=True, key=f"{strat_key}_haa_bench_apply"):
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
            use_container_width=True,
            key=f"{strat_key}_haa_bench_dl",
        )


def render_exhaustive_optimizer_section(
    strat_key: str,
    strat_cfg: Dict,
    csv_overrides: Dict[str, pd.Series],
    csv_merge_mode: str,
) -> None:
    if is_haa_mode(strat_cfg.get("engine_mode", ENGINE_MODES[0])):
        _render_haa_variant_benchmark(strat_key, strat_cfg, csv_overrides, csv_merge_mode)
        return

    st.subheader("Exhaustive Multi-Engine Strategy Optimizer (Train / Out-of-Sample)")
    st.warning(
        "Overfitting Guardrail: Maximizing raw Full-Sample CAGR or UPI across thousands of settings "
        "often fits historical luck (like dodging two specific crash days). Always compare Train UPI vs. "
        "Out-of-Sample (OOS) UPI, check Family Median UPI for plateau stability, and keep 1-day execution delay active."
    )

    def_sp = default_search_space()
    vol_modes = [m for m in ENGINE_MODES if not is_haa_mode(m)]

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
            use_container_width=True,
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
    st.dataframe(best_by_mode[display_cols], use_container_width=True, hide_index=True)

    st.markdown(f"**Top 50 Configurations Overall (Ranked by {rank_metric})**")
    top_n = ranked_df.head(50).copy()
    top_n.insert(0, "Rank", range(1, len(top_n) + 1))
    st.dataframe(top_n[["Rank"] + display_cols], use_container_width=True, hide_index=True)

    ap1, ap2, ap3 = st.columns([1.2, 1.8, 1.4])
    with ap1:
        pick_rank = int(st.number_input("Select Rank # to Load", min_value=1, max_value=len(top_n), value=1, step=1, key=f"{strat_key}_opt_pick_rank"))
    with ap2:
        st.write("")
        st.write("")
        if st.button(f"Apply Rank #{pick_rank} to Current Tab & Inspect Backtest", type="primary", use_container_width=True, key=f"{strat_key}_opt_apply_winner_btn"):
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
            use_container_width=True,
            key=f"{strat_key}_opt_dl_csv",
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
        "Evaluates all configured volatility-gated ladders alongside HAA and leveraged/return-stacked HAA variants "
        "on their exact common overlapping daily date window so CAGR, Max Drawdown, Ulcer Index, and UPI are apples-to-apples."
    )

    default_overlays = [
        "Return-Stacked HAA-Simple (RSST / IEF-BIL)",
        "Leveraged HAA-Balanced 1.5x (Synthetic Financing)",
        "Leveraged HAA-Balanced 2.0x (Synthetic Financing)",
    ]
    if "cmp_applied_log_scale" not in st.session_state:
        st.session_state["cmp_applied_log_scale"] = True
    if "cmp_applied_extra_haa" not in st.session_state:
        st.session_state["cmp_applied_extra_haa"] = default_overlays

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
            in_overlays = st.multiselect(
                "Overlay Extra HAA / Leveraged HAA Presets",
                options=HAA_PRESET_NAMES,
                default=list(st.session_state["cmp_applied_extra_haa"]),
                key="cmp_extra_haa",
            )
        cmp_bot_apply = st.form_submit_button(
            "Apply Comparison Settings",
            type="primary",
            use_container_width=True,
        )

    if cmp_top_apply or cmp_bot_apply:
        st.session_state["cmp_applied_log_scale"] = bool(in_log)
        st.session_state["cmp_applied_extra_haa"] = list(in_overlays)
        st.rerun()

    log_scale = bool(st.session_state["cmp_applied_log_scale"])
    extra_haa_overlays = list(st.session_state["cmp_applied_extra_haa"])

    merge_mode = cfg.get("csv_merge_mode", "Stitch (Backfill older CSV + live Yahoo)")
    strat_order = ["mid_ladder", "lv_ladder", "aggressive_ladder", "haa_lab", "haa_light"]
    ordered_keys = [k for k in strat_order if k in cfg["strategies"]] + [
        k for k in cfg["strategies"].keys() if k not in strat_order
    ]
    compare_items: List[Tuple[str, Dict]] = [
        (cfg["strategies"][k]["name"], cfg["strategies"][k]) for k in ordered_keys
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

    results_list: List[Tuple[str, Dict, Dict]] = []
    skipped_msgs: List[str] = []
    with st.spinner("Running aligned daily simulations across all strategies..."):
        for label, s_cfg in compare_items:
            prices_df, _, _, _ = get_merged_prices(
                strat_cfg=s_cfg,
                csv_overrides=csv_overrides,
                csv_merge_mode=merge_mode,
                finnhub_key="",
                include_intraday_preview=False,
            )
            if prices_df.empty:
                skipped_msgs.append(f"{label}: missing price data")
                continue
            res = run_backtest(prices_df, s_cfg, include_sleeves=False)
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
        "#1d4ed8", "#d97706", "#dc2626", "#059669",
        "#7c3aed", "#0891b2", "#be185d", "#4b5563",
    ]
    summary_rows = []

    for idx_i, (label, s_cfg, res) in enumerate(results_list):
        color = palette[idx_i % len(palette)]
        sub_nav = res["equity_df"].loc[common_idx, "Unit NAV"]
        norm_val = (sub_nav / float(sub_nav.iloc[0])) * 10000.0
        dd_pct = ((norm_val / norm_val.cummax()) - 1.0) * 100.0

        fig.add_trace(
            go.Scatter(
                x=common_idx.tolist(),
                y=norm_val.astype(float).tolist(),
                name=label,
                line=dict(color=color, width=2.2),
                hovertemplate=f"%{{x|%Y-%m-%d}}<br>{label}: $%{{y:,.2f}}<extra></extra>",
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=common_idx.tolist(),
                y=dd_pct.astype(float).tolist(),
                name=f"{label} DD",
                line=dict(color=color, width=1.4),
                showlegend=False,
                hovertemplate=f"%{{x|%Y-%m-%d}}<br>{label} DD: %{{y:.2f}}%<extra></extra>",
            ),
            row=2, col=1,
        )

        # Recompute performance strictly on common_idx for true apples-to-apples metrics
        aligned_stats = compute_performance_stats(norm_val, bench_nav=None, rf_annual=0.03)
        diag = res["diagnostics"]
        em = s_cfg.get("engine_mode", ENGINE_MODES[0])
        if is_haa_mode(em):
            live_tgt = diag.get("active_holdings_str", "-")
            est_lbl = diag.get("leverage_mode", "HAA")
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
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)


# =============================================================================
# STRATEGY WORKSPACE COORDINATOR
# =============================================================================
def sync_strategy_mode_state(strat_key: str, strat_cfg: Dict) -> None:
    """Retained for compatibility; strategy edits now commit explicitly on Apply New Settings."""
    return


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
                use_container_width=True,
                type="primary",
            )
        else:
            if st.button("Save Settings", key=f"{strat_key}_save_btn", use_container_width=True, type="primary"):
                ok, msg = save_config(st.session_state["config"])
                st.success(msg) if ok else st.error(msg)
    with hdr_r2:
        if st.button("Reset Strategy Defaults", key=f"{strat_key}_reset_btn", use_container_width=True):
            reset_strategy_to_default(strat_key)
            if not is_cloud_mode():
                save_config(st.session_state["config"])
            st.info(f"Reset {strat_cfg['name']} to defaults.")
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
        st.dataframe(coverage_df, use_container_width=True, hide_index=True)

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
        st.dataframe(pd.DataFrame(PROXY_METHODOLOGY_ROWS), use_container_width=True, hide_index=True)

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
* **Symmetric Hysteresis Band:** For a volatility threshold $T$ and tolerance $\\delta$ (default $T = 34\%$, $\\delta = 2.0$ pts), a Calm Bull state flips to Safe Assets only when volatility rises above $T + \\delta$ (`36%`), and returns to Calm Bull only when volatility cools below $T - \\delta$ (`32%`).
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

**D. Trading Friction, Rebalancing & Performance Metrics**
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

    # 1. Complete Database Inventory Table
    inv_rows: List[Dict] = []
    meta_by_tkr = {str(r["ticker"]): r for r in db_info.get("meta", [])}
    for tkr in sorted(csv_overrides.keys()):
        s = csv_overrides[tkr].dropna().sort_index()
        if s.empty:
            continue
        m_row = meta_by_tkr.get(tkr, {})
        src_lbl = str(m_row.get("source", "Session CSV Override" if tkr not in perm_db else "Permanent SQLite DB"))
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
        st.dataframe(pd.DataFrame(inv_rows), use_container_width=True, hide_index=True)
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
        st.dataframe(_style_audit_returns_df(disp_df), use_container_width=True, hide_index=True, height=440)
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
            st.dataframe(_style_audit_returns_df(disp_df), use_container_width=True, hide_index=True, height=440)
        else:
            st.caption("Tip: Select a single calendar year for color-coded daily cells (showing fast unstyled view for 1,500+ rows).")
            st.dataframe(disp_df.round(3), use_container_width=True, hide_index=True, height=440)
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
        st.dataframe(disp_df, use_container_width=True, hide_index=True, height=440)

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label="Download Filtered Audit Table (CSV)",
            data=disp_df.to_csv(index=False).encode("utf-8"),
            file_name=f"tpl_audit_{view_mode.split()[0].lower()}_{sel_year[:4].lower()}_{dt.date.today().isoformat()}.csv",
            mime="text/csv",
            use_container_width=True,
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
            use_container_width=True,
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
    st.dataframe(broker_df, use_container_width=True, hide_index=True)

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
    st.dataframe(tsx_df, use_container_width=True, hide_index=True)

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
