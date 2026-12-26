import copy
import itertools
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config_data import (
    AAA_WEIGHTING_METHODS,
    CREDIT_CANARY_MODES,
    CREDIT_CANARY_SIGNALS,
    ENGINE_MODES,
    HAA_LEVERAGE_MODES,
    IEF_SHY_VETO_METHODS,
    IEF_SHY_VETO_SCOPES,
    MONTHLY_SCORE_METHODS,
    SMA_MODE_OPTIONS,
    VOL_ESTIMATOR_OPTIONS,
    _base_civ_rbe_defaults,
    _base_hgsa_defaults,
    deep_merge_defaults,
    get_active_regimes,
    is_civ_rbe_mode,
    is_disc172_mode,
    is_haa_mode,
    is_v106_mode,
    is_hgsa_mode,
    is_monthly_rotation_mode,
    parse_benchmark_spec,
)


# =============================================================================
# SIGNAL BASIS & ADVANCED VOLATILITY ESTIMATORS
# =============================================================================
def normalize_allocations(alloc_cfg: Dict) -> Dict[str, Dict[str, float]]:
    """Convert UI allocation lists into clean {regime: {ticker: decimal_weight}} maps."""
    norm: Dict[str, Dict[str, float]] = {}
    for regime, rows in alloc_cfg.items():
        w_map: Dict[str, float] = {}
        for row in rows:
            t = str(row["ticker"]).strip().upper()
            w = float(row["weight"]) / 100.0
            if t and abs(w) > 1e-9:
                w_map[t] = w_map.get(t, 0.0) + w
        norm[regime] = w_map
    return norm


def blend_weights(
    risk_on_map: Dict[str, float],
    safe_map: Dict[str, float],
    risk_on_weight: float,
) -> Dict[str, float]:
    """Blend Risk-On (Calm Bull) and Safe Assets weights for Continuous M&M scaling."""
    w = float(np.clip(risk_on_weight, 0.0, 1.0))
    all_t = set(risk_on_map.keys()) | set(safe_map.keys())
    blended: Dict[str, float] = {}
    for t in all_t:
        val = w * risk_on_map.get(t, 0.0) + (1.0 - w) * safe_map.get(t, 0.0)
        if abs(val) > 1e-6:
            blended[t] = val
    return blended


def build_signal_series(
    prices_df: pd.DataFrame, strat_cfg: Dict
) -> Tuple[pd.Series, str, Optional[str]]:
    """
    Build the total-return series used to measure trend and realized volatility.
    Supports:
      - Single Ticker (e.g., QQQ)
      - 50/50 Blended (Signal + Secondary, e.g., QQQ + SPY)
      - Risk-On Sleeve (Portfolio Vol, Moreira & Muir Sec. I.E)
    """
    vol_basis = strat_cfg.get("vol_basis", "Single Ticker")
    primary = strat_cfg["signal_ticker"].strip().upper()

    if vol_basis == "50/50 Blended (Signal + Secondary)":
        secondary = strat_cfg.get("secondary_signal_ticker", "SPY").strip().upper()
        if primary in prices_df.columns and secondary in prices_df.columns:
            pair = prices_df[[primary, secondary]].dropna()
            if len(pair) >= 30:
                rets = (
                    0.5 * pair[primary].pct_change().fillna(0.0)
                    + 0.5 * pair[secondary].pct_change().fillna(0.0)
                )
                synth = 100.0 * (1.0 + rets).cumprod()
                return synth.rename(f"{primary}/{secondary}"), f"50/50 {primary}+{secondary}", None
        return pd.Series(dtype=float), f"50/50 {primary}+{secondary}", (
            f"Missing data to build 50/50 blend of {primary} and {secondary}."
        )

    if vol_basis == "Risk-On Sleeve (Portfolio Vol)":
        alloc_map = normalize_allocations(strat_cfg["allocations"])
        calm_w = alloc_map.get("Calm Bull", {})
        tickers = [t for t in calm_w.keys() if t in prices_df.columns]
        if calm_w and len(tickers) == len(calm_w):
            sub = prices_df[tickers].dropna()
            if len(sub) >= 30:
                rets_df = sub.pct_change().fillna(0.0)
                port_ret = sum(calm_w[t] * rets_df[t] for t in tickers)
                synth = 100.0 * (1.0 + port_ret).cumprod()
                return synth.rename("Risk-On Sleeve"), "Risk-On Sleeve (Calm Bull)", None
        missing = [t for t in calm_w.keys() if t not in prices_df.columns]
        return pd.Series(dtype=float), "Risk-On Sleeve", (
            f"Missing tickers for Risk-On Sleeve volatility basis: {', '.join(missing) or 'none'}."
        )

    if primary not in prices_df.columns or prices_df[primary].dropna().empty:
        return pd.Series(dtype=float), primary, f"Signal ticker '{primary}' is missing from loaded price data."
    return prices_df[primary].dropna().sort_index(), primary, None


def compute_volatility_series(
    daily_ret: pd.Series,
    window: int,
    vol_estimator: str,
    sig_cfg: Dict,
) -> pd.Series:
    """
    Compute annualized volatility (%) using the selected estimator.
    Downside estimators scale semivariance by sqrt(2) so thresholds stay directly
    comparable to standard annualized volatility percentages.
    """
    win = max(2, int(window))
    est = vol_estimator if vol_estimator in VOL_ESTIMATOR_OPTIONS else VOL_ESTIMATOR_OPTIONS[0]

    if est == "Standard Rolling (Total)":
        return daily_ret.rolling(win).std(ddof=1) * np.sqrt(252.0) * 100.0

    if est == "Zero-Mean Rolling (Total)":
        return np.sqrt((daily_ret ** 2).rolling(win).mean() * 252.0) * 100.0

    if est == "Downside Semivariance (Rolling)":
        down = np.minimum(daily_ret, 0.0)
        return np.sqrt(2.0 * (down ** 2).rolling(win).mean() * 252.0) * 100.0

    if est == "Downside EWMA (Fast Decay)":
        span = max(3, int(sig_cfg.get("ewma_span_days", 12)))
        down = np.minimum(daily_ret, 0.0)
        min_p = max(5, min(span, 10))
        ewm_var = (down ** 2).ewm(span=span, adjust=False, min_periods=min_p).mean()
        return np.sqrt(2.0 * ewm_var * 252.0) * 100.0

    if est == "Total EWMA":
        span = max(3, int(sig_cfg.get("ewma_span_days", 12)))
        min_p = max(5, min(span, 10))
        ewm_var = (daily_ret ** 2).ewm(span=span, adjust=False, min_periods=min_p).mean()
        return np.sqrt(ewm_var * 252.0) * 100.0

    # Dual-Speed Max(Fast, Slow)
    fast_d = max(3, int(sig_cfg.get("dual_fast_days", 10)))
    slow_d = max(fast_d, int(sig_cfg.get("dual_slow_days", 22)))
    use_down = bool(sig_cfg.get("dual_use_downside", True))
    if use_down:
        down = np.minimum(daily_ret, 0.0)
        v_fast = np.sqrt(2.0 * (down ** 2).rolling(fast_d).mean() * 252.0) * 100.0
        v_slow = np.sqrt(2.0 * (down ** 2).rolling(slow_d).mean() * 252.0) * 100.0
    else:
        v_fast = np.sqrt((daily_ret ** 2).rolling(fast_d).mean() * 252.0) * 100.0
        v_slow = np.sqrt((daily_ret ** 2).rolling(slow_d).mean() * 252.0) * 100.0
    return pd.Series(np.maximum(v_fast, v_slow), index=daily_ret.index)


def _solve_next_day_drop_for_gate(
    daily_ret: pd.Series,
    window: int,
    vol_estimator: str,
    sig_cfg: Dict,
    target_vol: float,
) -> Tuple[float, Optional[float]]:
    """
    Return (vol_if_flat_pct, exact_drop_pct) for tomorrow's single trading day.
    - vol_if_flat_pct: projected volatility (%) if tomorrow's return is 0.0% (or positive for downside estimators).
    - exact_drop_pct: negative return (%) needed tomorrow to reach target_vol (None if already >= target_vol at 0%,
      or unreachable within -50% single-day move).
    """
    win = max(2, int(window))
    est = vol_estimator if vol_estimator in VOL_ESTIMATOR_OPTIONS else VOL_ESTIMATOR_OPTIONS[0]
    clean_ret = daily_ret.dropna().astype(np.float64)
    if len(clean_ret) < max(win, 5):
        return np.nan, None

    if est == "Downside Semivariance (Rolling)":
        kept = np.minimum(clean_ret.iloc[-(win - 1):].to_numpy(dtype=np.float64), 0.0)
        s_keep = float(np.sum(kept ** 2))
        vol_flat = float(np.sqrt((504.0 / win) * s_keep) * 100.0)
        req_sq = (win / 504.0) * ((target_vol / 100.0) ** 2) - s_keep
        if req_sq <= 1e-14:
            return vol_flat, 0.0
        return vol_flat, -float(np.sqrt(req_sq) * 100.0)

    if est == "Zero-Mean Rolling (Total)":
        kept = clean_ret.iloc[-(win - 1):].to_numpy(dtype=np.float64)
        s_keep = float(np.sum(kept ** 2))
        vol_flat = float(np.sqrt((252.0 / win) * s_keep) * 100.0)
        req_sq = (win / 252.0) * ((target_vol / 100.0) ** 2) - s_keep
        if req_sq <= 1e-14:
            return vol_flat, 0.0
        return vol_flat, -float(np.sqrt(req_sq) * 100.0)

    if est in ("Downside EWMA (Fast Decay)", "Total EWMA"):
        span = max(3, int(sig_cfg.get("ewma_span_days", 12)))
        alpha = 2.0 / (span + 1.0)
        mult = 504.0 if est == "Downside EWMA (Fast Decay)" else 252.0
        cur_series = compute_volatility_series(clean_ret, win, est, sig_cfg).dropna()
        if cur_series.empty:
            return np.nan, None
        cur_vol = float(cur_series.iloc[-1])
        cur_var = ((cur_vol / 100.0) ** 2) / mult
        flat_var = (1.0 - alpha) * cur_var
        vol_flat = float(np.sqrt(mult * flat_var) * 100.0)
        tgt_var = ((target_vol / 100.0) ** 2) / mult
        req_sq = (tgt_var - flat_var) / alpha
        if req_sq <= 1e-14:
            return vol_flat, 0.0
        return vol_flat, -float(np.sqrt(req_sq) * 100.0)

    # Standard Rolling (Total) and Dual-Speed Max(Fast, Slow): exact numerical evaluation
    tail_len = max(win, int(sig_cfg.get("dual_slow_days", 22))) + 15
    tail_s = clean_ret.iloc[-tail_len:]
    next_ts = tail_s.index[-1] + pd.offsets.BDay(1)

    def _eval_next(r_val: float) -> float:
        aug = pd.concat([tail_s, pd.Series([r_val], index=[next_ts])])
        vs = compute_volatility_series(aug, win, est, sig_cfg)
        return float(vs.iloc[-1]) if pd.notna(vs.iloc[-1]) else np.nan

    vol_flat = _eval_next(0.0)
    if np.isnan(vol_flat):
        return np.nan, None
    if vol_flat >= target_vol:
        return vol_flat, 0.0
    if _eval_next(-0.50) < target_vol:
        return vol_flat, None

    lo, hi = -0.50, 0.0
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        if _eval_next(mid) >= target_vol:
            lo = mid
        else:
            hi = mid
    return vol_flat, float(lo * 100.0)


def compute_vol_trigger_and_rolloff(
    sig_df: pd.DataFrame,
    diag: Dict,
    strat_cfg: Dict,
    custom_lookback_days: int = 19,
    projection_days: int = 5,
) -> Dict:
    """
    Expert-mode volatility trigger proximity & roll-off diagnostics (Upgrade 2):
    - Closed-form / exact next-day return drop required to trip or stay below the active volatility gate
    - Multi-day calm roll-off countdown showing exact historical dates dropping out of the window
    - Active-window negative days contribution table
    - Custom trailing X-day Downside Semivariance (Rolling) heat check
    """
    engine_mode = strat_cfg.get("engine_mode", ENGINE_MODES[0])
    if is_haa_mode(engine_mode) or engine_mode == "Trend-Only SMA / Dual-SMA Switch":
        return {"supported": False}

    if sig_df is None or sig_df.empty or "price" not in sig_df.columns:
        return {"supported": False}

    daily_ret = sig_df["price"].pct_change().dropna().astype(np.float64)
    if len(daily_ret) < 10:
        return {"supported": False}

    sig_cfg = strat_cfg.get("signals", {})
    vol_est = strat_cfg.get("vol_estimator", VOL_ESTIMATOR_OPTIONS[0])
    is_ewma = vol_est in ("Downside EWMA (Fast Decay)", "Total EWMA")
    is_dual = vol_est == "Dual-Speed Max(Fast, Slow)"
    is_downside = vol_est in ("Downside Semivariance (Rolling)", "Downside EWMA (Fast Decay)") or (
        is_dual and bool(sig_cfg.get("dual_use_downside", True))
    )

    # Assemble active gates for this engine mode
    gates: List[Dict] = []
    if engine_mode == "Binary S4 (Single Vol Gate)":
        gates.append(
            {
                "name": "S4 Safe Gate",
                "window": max(5, int(sig_cfg.get("s4_vol_days", 20))),
                "current_vol": float(diag.get("latest_vol_s4", np.nan)),
                "flip_vol": float(diag.get("s4_flip_vol", sig_cfg.get("s4_vol_threshold", 34.0))),
                "is_calm": bool(diag.get("s4_state", True)),
                "calm_label": "Calm Bull",
                "stress_label": "Safe Assets",
            }
        )
    elif is_hgsa_mode(engine_mode):
        h_cfg = diag.get("_hgsa_cfg") or strat_cfg.get("hgsa", {})
        gates.append(
            {
                "name": f"Sleeve 1 Gate ({h_cfg.get('sleeve1_signal_ticker', 'QQQ')} -> {h_cfg.get('sleeve1_ticker', 'TQQQ')})",
                "window": max(5, int(sig_cfg.get("s4_vol_days", 20))),
                "current_vol": float(diag.get("latest_vol_s4", np.nan)),
                "flip_vol": float(diag.get("s4_flip_vol", sig_cfg.get("s4_vol_threshold", 34.0))),
                "is_calm": bool(diag.get("s4_state", True)),
                "calm_label": f"{h_cfg.get('sleeve1_ticker', 'TQQQ')} Calm",
                "stress_label": f"{h_cfg.get('sleeve1_ticker', 'TQQQ')} Safe",
                "ret_series": daily_ret,
            }
        )
        if bool(h_cfg.get("use_dual_sleeve_gate", True)) and "price_s2" in sig_df.columns:
            r2_s = sig_df["price_s2"].pct_change().dropna().astype(np.float64)
            gates.append(
                {
                    "name": f"Sleeve 2 Gate ({h_cfg.get('sleeve2_signal_ticker', 'SPY')} -> {h_cfg.get('sleeve2_ticker', 'UPRO')})",
                    "window": max(5, int(h_cfg.get("sleeve2_vol_days", 20))),
                    "current_vol": float(diag.get("latest_vol_s2", np.nan)),
                    "flip_vol": float(diag.get("s2_flip_vol", h_cfg.get("sleeve2_vol_threshold", 26.0))),
                    "is_calm": bool(diag.get("s2_state", True)),
                    "calm_label": f"{h_cfg.get('sleeve2_ticker', 'UPRO')} Calm",
                    "stress_label": f"{h_cfg.get('sleeve2_ticker', 'UPRO')} Safe",
                    "ret_series": r2_s,
                }
            )
    elif engine_mode == "2-Tier Pure Volatility (Full / Half / Safe)":
        gates.append(
            {
                "name": "S2 Full Risk-On Gate",
                "window": max(5, int(sig_cfg.get("s2_vol_days", 20))),
                "current_vol": float(diag.get("latest_vol_s2", np.nan)),
                "flip_vol": float(diag.get("s2_flip_vol", sig_cfg.get("s2_vol_threshold", 28.0))),
                "is_calm": bool(diag.get("s2_state", True)),
                "calm_label": "Full Risk-On",
                "stress_label": "Half Risk-On",
            }
        )
        gates.append(
            {
                "name": "S4 Safe Gate",
                "window": max(5, int(sig_cfg.get("s4_vol_days", 20))),
                "current_vol": float(diag.get("latest_vol_s4", np.nan)),
                "flip_vol": float(diag.get("s4_flip_vol", sig_cfg.get("s4_vol_threshold", 33.0))),
                "is_calm": bool(diag.get("s4_state", True)),
                "calm_label": "Half Risk-On",
                "stress_label": "Safe Assets",
            }
        )
    elif engine_mode == "4-Tier Unified Volatility (M&M Quintiles)":
        gates.append(
            {
                "name": "S0 Ultra-Calm Gate",
                "window": max(5, int(sig_cfg.get("s0_vol_days", 20))),
                "current_vol": float(diag.get("latest_vol_s0", np.nan)),
                "flip_vol": float(diag.get("s0_flip_vol", sig_cfg.get("s0_vol_threshold", 19.0))),
                "is_calm": bool(diag.get("s0_state", True)),
                "calm_label": "Ultra-Calm",
                "stress_label": "Balanced Growth",
            }
        )
        gates.append(
            {
                "name": "S2 Balanced Gate",
                "window": max(5, int(sig_cfg.get("s2_vol_days", 20))),
                "current_vol": float(diag.get("latest_vol_s2", np.nan)),
                "flip_vol": float(diag.get("s2_flip_vol", sig_cfg.get("s2_vol_threshold", 28.0))),
                "is_calm": bool(diag.get("s2_state", True)),
                "calm_label": "Balanced Growth",
                "stress_label": "Half Risk-On",
            }
        )
        gates.append(
            {
                "name": "S4 Safe Gate",
                "window": max(5, int(sig_cfg.get("s4_vol_days", 20))),
                "current_vol": float(diag.get("latest_vol_s4", np.nan)),
                "flip_vol": float(diag.get("s4_flip_vol", sig_cfg.get("s4_vol_threshold", 33.0))),
                "is_calm": bool(diag.get("s4_state", True)),
                "calm_label": "Half Risk-On",
                "stress_label": "Safe Assets",
            }
        )
    elif engine_mode == "Continuous Inverse-Vol (Moreira & Muir)":
        mm_win = max(5, int(sig_cfg.get("mm_vol_days", 22)))
        mm_vol = float(diag.get("latest_vol_mm", np.nan))
        tgt_v = float(sig_cfg.get("mm_target_vol", 20.0))
        gates.append(
            {
                "name": "M&M Target Vol",
                "window": mm_win,
                "current_vol": mm_vol,
                "flip_vol": tgt_v,
                "is_calm": bool(mm_vol <= tgt_v) if np.isfinite(mm_vol) else True,
                "calm_label": "100% Risk-On",
                "stress_label": "Vol-Scaled Down",
            }
        )
        if sig_cfg.get("mm_use_crisis_cutoff", False):
            c_vol = float(sig_cfg.get("mm_crisis_vol", 40.0))
            gates.append(
                {
                    "name": "M&M Crisis Cutoff",
                    "window": mm_win,
                    "current_vol": mm_vol,
                    "flip_vol": c_vol,
                    "is_calm": bool(mm_vol < c_vol) if np.isfinite(mm_vol) else True,
                    "calm_label": "Active Scaling",
                    "stress_label": "0% Safe Assets",
                }
            )
    else:
        # Classic 3-Regime Ladder (EMA + Vol)
        gates.append(
            {
                "name": "S2 Calm Vol Gate",
                "window": max(5, int(sig_cfg.get("s2_vol_days", 20))),
                "current_vol": float(diag.get("latest_vol_s2", np.nan)),
                "flip_vol": float(diag.get("s2_flip_vol", sig_cfg.get("s2_vol_threshold", 25.0))),
                "is_calm": bool(diag.get("s2_state", True)),
                "calm_label": "Calm Bull",
                "stress_label": "Volatile Bull",
            }
        )
        gates.append(
            {
                "name": "S4 Crisis Vol Gate",
                "window": max(5, int(sig_cfg.get("s4_vol_days", 20))),
                "current_vol": float(diag.get("latest_vol_s4", np.nan)),
                "flip_vol": float(diag.get("s4_flip_vol", sig_cfg.get("s4_vol_threshold", 32.0))),
                "is_calm": bool(diag.get("s4_state", True)),
                "calm_label": "Volatile Bull",
                "stress_label": "Safe Assets",
            }
        )

    # Evaluate next-day trigger for every active gate
    gate_summary_rows: List[Dict] = []
    for g in gates:
        vol_flat, drop_req = _solve_next_day_drop_for_gate(
            daily_ret=g.get("ret_series", daily_ret),
            window=g["window"],
            vol_estimator=vol_est,
            sig_cfg=sig_cfg,
            target_vol=g["flip_vol"],
        )
        g["vol_if_flat"] = vol_flat
        g["drop_to_flip_pct"] = drop_req
        if g["is_calm"]:
            if drop_req is None:
                trig_txt = "> 50% drop (Far from flip)"
            elif abs(drop_req) < 1e-6:
                trig_txt = "Trips even on 0.0% flat day"
            else:
                trig_txt = f"{drop_req:.2f}% drop" if is_downside else f"{drop_req:.2f}% drop (or +{abs(drop_req):.2f}% move)"
        else:
            if np.isfinite(vol_flat) and vol_flat < g["flip_vol"]:
                if drop_req is not None and drop_req < -1e-6:
                    trig_txt = f"Cools tomorrow (stays cool if > {drop_req:.2f}%)"
                else:
                    trig_txt = "Cools below flip tomorrow if flat/up"
            else:
                trig_txt = "Cannot cool tomorrow (wait for roll-off)"
        g["trigger_label"] = trig_txt
        gate_summary_rows.append(
            {
                "Gate": g["name"],
                "Window": f"{int(sig_cfg.get('ewma_span_days', 12))}d EWMA" if is_ewma else f"{g['window']}d",
                "Current Vol (%)": round(g["current_vol"], 2) if np.isfinite(g["current_vol"]) else np.nan,
                "Flip Threshold (%)": round(g["flip_vol"], 2),
                "State": f"CALM ({g['calm_label']})" if g["is_calm"] else f"STRESSED ({g['stress_label']})",
                "Tomorrow If Flat/Up (%)": round(vol_flat, 2) if np.isfinite(vol_flat) else np.nan,
                "Tomorrow's Trigger": trig_txt,
            }
        )

    # Primary focus gate: S4 Safe Gate (or Sleeve 1 gate for HGS-A)
    primary = gates[0] if is_hgsa_mode(engine_mode) else next((g for g in gates if "S4" in g["name"]), gates[-1])
    p_win = int(primary["window"])
    p_flip = float(primary["flip_vol"])
    p_calm = bool(primary["is_calm"])

    # Multi-day calm roll-off countdown (extend up to 10 sessions when stressed to pinpoint re-entry day)
    max_proj = max(int(projection_days), 10 if (not p_calm) else int(projection_days))
    n_proj = min(max_proj, max(1, p_win - 1)) if not is_ewma else max_proj

    rolloff_rows: List[Dict] = []
    first_reentry_day: Optional[int] = None
    tail_for_sim = daily_ret.iloc[-max(p_win + 20, 60):].copy()
    last_dt = daily_ret.index[-1]

    for k in range(1, n_proj + 1):
        # Historical bar dropping out of the active rolling window on Day +k
        if (not is_ewma) and (not is_dual) and len(daily_ret) >= p_win:
            ro_idx = len(daily_ret) - p_win + (k - 1)
            ro_dt_str = daily_ret.index[ro_idx].strftime("%Y-%m-%d")
            ro_ret_pct = float(daily_ret.iloc[ro_idx] * 100.0)
        elif is_ewma:
            ro_dt_str = "EWMA Decay"
            ro_ret_pct = np.nan
        else:
            ro_dt_str = "Dual-Speed Roll-Off"
            ro_ret_pct = np.nan

        # Build k-day flat projection (append k zeros)
        future_dts = pd.bdate_range(last_dt + pd.offsets.BDay(1), periods=k)
        aug_k = pd.concat([tail_for_sim, pd.Series(np.zeros(k, dtype=np.float64), index=future_dts)])
        vs_k = compute_volatility_series(aug_k, p_win, vol_est, sig_cfg)
        proj_vol_k = float(vs_k.iloc[-1]) if pd.notna(vs_k.iloc[-1]) else np.nan

        # Compute exact drop needed on Day +k assuming Days +1..(k-1) were flat/up
        aug_prev = aug_k.iloc[:-1] if k > 1 else tail_for_sim
        _, drop_k = _solve_next_day_drop_for_gate(
            daily_ret=aug_prev,
            window=p_win,
            vol_estimator=vol_est,
            sig_cfg=sig_cfg,
            target_vol=p_flip,
        )

        if p_calm:
            status_k = (
                f"Stays {primary['calm_label']}"
                if (np.isfinite(proj_vol_k) and proj_vol_k < p_flip)
                else f"Flips to {primary['stress_label']}"
            )
            drop_col_txt = (
                "0.00% (Already >= flip)"
                if (drop_k is not None and abs(drop_k) < 1e-6)
                else (f"{drop_k:.2f}%" if drop_k is not None else "> -50%")
            )
        else:
            if np.isfinite(proj_vol_k) and proj_vol_k < p_flip:
                if first_reentry_day is None:
                    first_reentry_day = k
                status_k = f"Cools < {p_flip:.1f}% (Re-Entry Eligible)"
                drop_col_txt = f"Holds if > {drop_k:.2f}%" if (drop_k is not None and drop_k < 0) else "Re-Entry Eligible"
            else:
                status_k = f"Remains in {primary['stress_label']}"
                drop_col_txt = "Needs more roll-off"

        rolloff_rows.append(
            {
                "Session": f"Day +{k}",
                "Rolling Off Date": ro_dt_str,
                "Rolling Off Return (%)": round(ro_ret_pct, 2) if np.isfinite(ro_ret_pct) else np.nan,
                "Projected Vol If Flat/Up (%)": round(proj_vol_k, 2) if np.isfinite(proj_vol_k) else np.nan,
                "Status vs. Flip Gate": status_k,
                "1-Day Cushion / Drop to Flip": drop_col_txt,
            }
        )

    # Active window negative days breakdown (exact days contributing to rolling downside semivariance)
    eff_win = min(p_win, len(daily_ret))
    win_slice = daily_ret.iloc[-eff_win:]
    win_neg_sq = np.minimum(win_slice.to_numpy(dtype=np.float64), 0.0) ** 2
    tot_neg_sq = float(np.sum(win_neg_sq))
    red_rows: List[Dict] = []
    for pos_i, (dts_i, ret_i) in enumerate(win_slice.items()):
        if ret_i < 0:
            var_share = (float(ret_i ** 2) / tot_neg_sq * 100.0) if tot_neg_sq > 0 else 0.0
            red_rows.append(
                {
                    "Date": dts_i.strftime("%Y-%m-%d"),
                    "Daily Return (%)": round(float(ret_i * 100.0), 2),
                    "Share of Downside Var (%)": round(var_share, 1),
                    "Rolls Off In": f"Day +{pos_i + 1}",
                }
            )
    red_rows.sort(key=lambda r: r["Daily Return (%)"])

    # Custom trailing X-day Downside Semivariance (Rolling) heat check
    x_days = max(2, min(int(custom_lookback_days), len(daily_ret)))
    x_slice = daily_ret.iloc[-x_days:]
    x_down = np.minimum(x_slice.to_numpy(dtype=np.float64), 0.0)
    custom_x_vol = float(np.sqrt(2.0 * np.mean(x_down ** 2) * 252.0) * 100.0)
    custom_x_red_cnt = int(np.sum(x_slice.to_numpy(dtype=np.float64) < 0.0))
    worst_x_dt = x_slice.idxmin()
    worst_x_ret = float(x_slice.loc[worst_x_dt] * 100.0)

    return {
        "supported": True,
        "engine_mode": engine_mode,
        "vol_estimator": vol_est,
        "is_ewma": is_ewma,
        "is_downside": is_downside,
        "primary_gate": primary,
        "gates_df": pd.DataFrame(gate_summary_rows),
        "rolloff_df": pd.DataFrame(rolloff_rows),
        "window_red_days_df": pd.DataFrame(red_rows),
        "first_reentry_day": first_reentry_day,
        "custom_x_days": x_days,
        "custom_x_downside_vol": custom_x_vol,
        "custom_x_red_days": custom_x_red_cnt,
        "custom_x_worst_date": worst_x_dt.strftime("%Y-%m-%d"),
        "custom_x_worst_ret_pct": worst_x_ret,
    }


# =============================================================================
# HYSTERESIS & CONTINUOUS SCALING SIGNAL PRIMITIVES
# =============================================================================
def compute_hysteresis_ema_signal(
    price: pd.Series, ema: pd.Series, tol_pct: float
) -> pd.Series:
    """True when Price > EMA with symmetric percentage hysteresis band."""
    n = len(price)
    out = np.full(n, np.nan, dtype=float)
    p_vals = price.values
    e_vals = ema.values
    tol = max(0.0, float(tol_pct)) / 100.0

    state = None
    for i in range(n):
        p = p_vals[i]
        e = e_vals[i]
        if np.isnan(p) or np.isnan(e):
            continue
        if state is None:
            state = bool(p > e)
        elif state:
            if p < e * (1.0 - tol):
                state = False
        else:
            if p > e * (1.0 + tol):
                state = True
        out[i] = 1.0 if state else 0.0

    return pd.Series(out, index=price.index).astype("boolean")


def compute_hysteresis_vol_signal(
    vol: pd.Series, threshold: float, tol_abs: float
) -> pd.Series:
    """True when Annualized Volatility (%) < Threshold with symmetric tolerance."""
    n = len(vol)
    out = np.full(n, np.nan, dtype=float)
    v_vals = vol.values
    thresh = float(threshold)
    tol = max(0.0, float(tol_abs))

    state = None
    for i in range(n):
        v = v_vals[i]
        if np.isnan(v):
            continue
        if state is None:
            state = bool(v < thresh)
        elif state:
            if v > (thresh + tol):
                state = False
        else:
            if v < (thresh - tol):
                state = True
        out[i] = 1.0 if state else 0.0

    return pd.Series(out, index=vol.index).astype("boolean")


def compute_continuous_mm_weights(
    vol: pd.Series,
    target_vol: float,
    deadband_pct: float,
    scaling_formula: str = "1/RV (Inverse Volatility)",
    use_crisis_cutoff: bool = False,
    crisis_vol: float = 40.0,
    vix_ratio: Optional[pd.Series] = None,
    use_vix_overlay: bool = False,
    vix_inversion_exit: float = 1.00,
    vix_inversion_cap_pct: float = 50.0,
    vix_enable_fast_reentry: bool = True,
    vix_contango_reentry: float = 0.95,
    vix_reentry_max_vol: float = 45.0,
) -> Tuple[pd.Series, pd.Series]:
    """
    Moreira & Muir (2017) capped inverse-volatility or inverse-variance scaling
    with deadband turnover control and optional ^VIX / ^VIX3M term-structure assist.
    """
    n = len(vol)
    v_vals = vol.values
    vr_vals = vix_ratio.reindex(vol.index).values if (vix_ratio is not None) else np.full(n, np.nan)
    tgt = max(1.0, float(target_vol))
    deadband = max(0.0, float(deadband_pct)) / 100.0
    power = 2.0 if "RV^2" in scaling_formula else 1.0
    inv_cap = float(np.clip(vix_inversion_cap_pct, 0.0, 100.0)) / 100.0

    raw_w = np.full(n, np.nan, dtype=float)
    filt_w = np.full(n, np.nan, dtype=float)
    curr_w: Optional[float] = None

    for i in range(n):
        v = v_vals[i]
        if np.isnan(v) or v <= 0.0:
            continue

        if use_crisis_cutoff and v > float(crisis_vol):
            cand = 0.0
        else:
            cand = float(min((tgt / v) ** power, 1.0))

        forced_cut = False
        vr = vr_vals[i]
        if use_vix_overlay and not np.isnan(vr):
            if vr > float(vix_inversion_exit):
                if cand > inv_cap:
                    cand = inv_cap
                    forced_cut = True
            elif (
                vix_enable_fast_reentry
                and vr < float(vix_contango_reentry)
                and v <= float(vix_reentry_max_vol)
            ):
                cand = max(cand, 0.50)

        raw_w[i] = cand

        if curr_w is None:
            curr_w = cand
        elif use_crisis_cutoff and cand == 0.0 and curr_w > 0.0:
            curr_w = 0.0
        elif forced_cut and curr_w > inv_cap + 1e-6:
            curr_w = inv_cap
        elif abs(cand - curr_w) >= deadband:
            curr_w = cand
        elif cand >= 0.999 and curr_w < 0.999 and (1.0 - curr_w) >= (deadband * 0.5):
            curr_w = 1.0

        filt_w[i] = curr_w

    return (
        pd.Series(raw_w, index=vol.index, dtype=float),
        pd.Series(filt_w, index=vol.index, dtype=float),
    )


def _continuous_weight_bucket(w: Optional[float]) -> Optional[str]:
    if w is None or pd.isna(w):
        return None
    if w >= 0.80:
        return "Calm Bull"
    if w >= 0.40:
        return "Volatile Bull"
    return "Safe Assets"


def _apply_vix_discrete_overlay(
    base_regimes: pd.Series,
    vol_series: pd.Series,
    vix_ratio_series: pd.Series,
    active_regs: List[str],
    vix_inversion_exit: float,
    vix_exit_action: str,
    vix_enable_fast_reentry: bool,
    vix_contango_reentry: float,
    vix_reentry_max_vol: float,
) -> pd.Series:
    """
    Apply ^VIX / ^VIX3M curve inversion step-down and contango fast re-entry
    to discrete regime series. Pre-2006 NaN dates pass through unchanged.
    """
    out: List[Optional[str]] = []
    v_vals = vol_series.reindex(base_regimes.index).values
    vr_vals = vix_ratio_series.reindex(base_regimes.index).values
    max_idx = len(active_regs) - 1

    for reg, vol_v, vr in zip(base_regimes.values, v_vals, vr_vals):
        if reg is None or pd.isna(reg):
            out.append(None)
            continue
        reg_s = str(reg)
        if np.isnan(vr) or reg_s not in active_regs:
            out.append(reg_s)
            continue

        cur_i = active_regs.index(reg_s)
        if vr > float(vix_inversion_exit):
            if vix_exit_action == "Force Safe Assets":
                out.append("Safe Assets")
            else:
                out.append(active_regs[min(cur_i + 1, max_idx)])
        elif (
            vix_enable_fast_reentry
            and reg_s == "Safe Assets"
            and vr < float(vix_contango_reentry)
            and (not np.isnan(vol_v))
            and vol_v <= float(vix_reentry_max_vol)
            and max_idx >= 1
        ):
            out.append(active_regs[max_idx - 1])
        else:
            out.append(reg_s)

    return pd.Series(out, index=base_regimes.index, dtype="object")


# =============================================================================
# PURE-NUMPY PORTFOLIO WEIGHTING & MACRO RATIO HELPERS (AAA, HYG/IEF, IEF/SHY)
# =============================================================================
def _project_capped_simplex(v: np.ndarray, cap: float = 1.0) -> np.ndarray:
    """Euclidean projection onto {w : sum(w) = 1, 0 <= w_i <= cap}."""
    n = len(v)
    if n == 0:
        return np.array([], dtype=float)
    eff_cap = max(float(cap), 1.0 / float(n) + 1e-9)
    if eff_cap >= 1.0 - 1e-9:
        # Exact Duchi et al. (2008) simplex projection
        u = np.sort(v)[::-1]
        cssv = np.cumsum(u) - 1.0
        ind = np.arange(1, n + 1, dtype=float)
        cond = u - cssv / ind > 0
        rho = int(np.nonzero(cond)[0][-1]) if np.any(cond) else 0
        theta = cssv[rho] / float(rho + 1)
        return np.maximum(v - theta, 0.0)

    # Exact bisection for capped simplex: find lam s.t. sum(clip(v - lam, 0, eff_cap)) == 1
    lo = float(np.min(v) - eff_cap - 1.0)
    hi = float(np.max(v) + 1.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        s = float(np.sum(np.clip(v - mid, 0.0, eff_cap)))
        if s > 1.0:
            lo = mid
        else:
            hi = mid
    w = np.clip(v - 0.5 * (lo + hi), 0.0, eff_cap)
    tot = float(np.sum(w))
    return (w / tot) if tot > 0 else np.full(n, 1.0 / float(n))


def solve_min_variance_weights(
    daily_rets: pd.DataFrame, max_weight: float = 1.0
) -> Dict[str, float]:
    """
    Pure-NumPy long-only Minimum Variance solver via Nesterov-accelerated projected
    gradient descent (requires zero SciPy dependency).
    """
    cols = list(daily_rets.columns)
    k = len(cols)
    if k == 0:
        return {}
    if k == 1 or len(daily_rets.dropna()) < 10:
        return {c: 1.0 / float(k) for c in cols}

    mat = daily_rets.dropna().to_numpy(dtype=np.float64)
    if mat.shape[0] < 10:
        return {c: 1.0 / float(k) for c in cols}

    cov = np.cov(mat, rowvar=False)
    if cov.ndim == 0:
        return {cols[0]: 1.0}
    tr = float(np.trace(cov))
    eps = 1e-5 * (tr / float(k)) + 1e-10
    cov_reg = cov + eps * np.eye(k, dtype=np.float64)

    eigvals = np.linalg.eigvalsh(cov_reg)
    lip = max(2.0 * float(np.max(eigvals)), 1e-12)
    step = 1.0 / lip
    cap = float(np.clip(max_weight, 1.0 / float(k), 1.0))

    w = np.full(k, 1.0 / float(k), dtype=np.float64)
    y = w.copy()
    t_acc = 1.0
    for _ in range(2500):
        grad = 2.0 * (cov_reg @ y)
        w_next = _project_capped_simplex(y - step * grad, cap=cap)
        if float(np.max(np.abs(w_next - w))) < 1e-10:
            w = w_next
            break
        if float(np.dot(y - w_next, w_next - w)) > 0.0:
            t_acc = 1.0
            y = w_next.copy()
        else:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_acc * t_acc))
            y = w_next + ((t_acc - 1.0) / t_next) * (w_next - w)
            t_acc = t_next
        w = w_next

    w = np.maximum(w, 0.0)
    tot = float(np.sum(w))
    if tot <= 0:
        w = np.full(k, 1.0 / float(k))
    else:
        w = w / tot
    return {c: float(wi) for c, wi in zip(cols, w)}


def solve_inverse_vol_weights(
    daily_rets: pd.DataFrame, max_weight: float = 1.0
) -> Dict[str, float]:
    """Long-only inverse-volatility (1 / sigma) weights with optional per-asset cap."""
    cols = list(daily_rets.columns)
    k = len(cols)
    if k == 0:
        return {}
    if k == 1 or len(daily_rets.dropna()) < 5:
        return {c: 1.0 / float(k) for c in cols}

    vols = daily_rets.dropna().std(ddof=1).to_numpy(dtype=np.float64)
    vols = np.where((np.isfinite(vols)) & (vols > 1e-8), vols, np.nanmedian(vols[vols > 1e-8]) if np.any(vols > 1e-8) else 1.0)
    inv_v = 1.0 / vols
    w = inv_v / float(np.sum(inv_v))
    cap = float(np.clip(max_weight, 1.0 / float(k), 1.0))
    if cap < 1.0 - 1e-6:
        for _ in range(20):
            over = w > cap + 1e-9
            if not np.any(over):
                break
            excess = float(np.sum(w[over] - cap))
            w[over] = cap
            under = ~over
            if not np.any(under):
                break
            u_sum = float(np.sum(w[under]))
            w[under] += excess * (w[under] / u_sum if u_sum > 0 else 1.0 / float(np.sum(under)))
    w = w / float(np.sum(w))
    return {c: float(wi) for c, wi in zip(cols, w)}


def _select_low_corr_subset(
    tickers: List[str],
    daily_rets: Optional[pd.DataFrame],
    keep_n: int,
) -> List[str]:
    """
    Pick the subset of size keep_n from tickers with the lowest average pairwise
    trailing return correlation (FAA / Low-Correlation Subset Filter).
    """
    k = max(1, int(keep_n))
    if len(tickers) <= k or daily_rets is None:
        return list(tickers[:k])
    avail = [t for t in tickers if t in daily_rets.columns]
    if len(avail) <= k:
        return list(tickers[:k])
    sub = daily_rets[avail].dropna()
    if len(sub) < 20:
        return list(tickers[:k])

    corr = sub.corr().to_numpy(dtype=np.float64)
    corr = np.where(np.isfinite(corr), corr, 1.0)
    idx_map = {t: i for i, t in enumerate(avail)}

    best_combo: Optional[Tuple[str, ...]] = None
    best_avg_corr = np.inf
    for combo in itertools.combinations(avail, k):
        if k == 1:
            return [combo[0]]
        pair_sum = 0.0
        pair_cnt = 0
        for a_i in range(k):
            ia = idx_map[combo[a_i]]
            for b_i in range(a_i + 1, k):
                ib = idx_map[combo[b_i]]
                pair_sum += float(corr[ia, ib])
                pair_cnt += 1
        avg_c = pair_sum / float(max(1, pair_cnt))
        if avg_c < best_avg_corr - 1e-12:
            best_avg_corr = avg_c
            best_combo = combo
    return list(best_combo) if best_combo is not None else list(tickers[:k])


def _parse_ticker_list_str(raw: str) -> set:
    if not raw:
        return set()
    return {
        tok.strip().upper()
        for tok in str(raw).replace(";", ",").split(",")
        if tok.strip()
    }


def apply_ief_shy_routing_to_weights(
    weights_map: Dict[str, float],
    regime: str,
    duration_ok: Optional[bool],
    sig_cfg: Dict,
) -> Dict[str, float]:
    """
    Route duration-sensitive bond tickers (e.g., IEF, UST, TYD) to fallback (e.g., PULS or
    50% PULS / 50% GLDM) whenever IEF/SHY <= SMA_N on defensive tiers (or all regimes).
    """
    if not bool(sig_cfg.get("use_ief_shy_router", False)):
        return dict(weights_map)
    if duration_ok is None or bool(duration_ok):
        return dict(weights_map)

    apply_all = bool(sig_cfg.get("ief_shy_apply_all_regimes", False))
    if (not apply_all) and regime in ("Ultra-Calm", "Calm Bull"):
        return dict(weights_map)

    target_set = _parse_ticker_list_str(sig_cfg.get("ief_shy_target_tickers", "IEF, UST, TYD"))
    if not target_set:
        return dict(weights_map)

    fb_weights, _ = parse_benchmark_spec(str(sig_cfg.get("ief_shy_fallback_spec", "PULS")))
    if not fb_weights:
        fb_weights = {"PULS": 1.0}

    routed: Dict[str, float] = {}
    for tkr, w in weights_map.items():
        if tkr in target_set and abs(w) > 1e-9:
            for fb_t, fb_w in fb_weights.items():
                routed[fb_t] = routed.get(fb_t, 0.0) + w * fb_w
        elif abs(w) > 1e-9:
            routed[tkr] = routed.get(tkr, 0.0) + w
    return routed


def compute_ratio_series(
    prices_df: pd.DataFrame, num_ticker: str, den_ticker: str, target_index: pd.DatetimeIndex
) -> pd.Series:
    """Compute total-return price ratio Close(num) / Close(den) aligned to target_index."""
    if num_ticker not in prices_df.columns or den_ticker not in prices_df.columns:
        return pd.Series(np.nan, index=target_index, dtype=float)
    pair = prices_df[[num_ticker, den_ticker]].dropna()
    if pair.empty:
        return pd.Series(np.nan, index=target_index, dtype=float)
    ratio = (pair[num_ticker] / pair[den_ticker].replace(0.0, np.nan)).dropna()
    return ratio.reindex(target_index).ffill(limit=5)


def _compute_monthly_score_table(
    m_px: pd.DataFrame, method: str, lookbacks: List[int]
) -> pd.DataFrame:
    """
    Compute monthly momentum/trend score DataFrame on month-end prices m_px:
      - '13612U': unweighted average of 1, 3, 6, 12m (or configured lookbacks)
      - '13612W': Keller & Keuning weighted (12*r1 + 4*r3 + 2*r6 + 1*r12) / 19
      - 'SMA12 Ratio': Price / mean(last 13 month-end prices) - 1 (BAA rule)
      - 'Lookback Avg': unweighted average over configured lookbacks (GEM/ADM/AAA)
    """
    if method == "13612W":
        r1 = m_px.pct_change(1)
        r3 = m_px.pct_change(3)
        r6 = m_px.pct_change(6)
        r12 = m_px.pct_change(12)
        return (12.0 * r1 + 4.0 * r3 + 2.0 * r6 + 1.0 * r12) / 19.0
    if method == "SMA12 Ratio":
        sma13 = m_px.rolling(13, min_periods=13).mean()
        return (m_px / sma13) - 1.0
    lbs = lookbacks if lookbacks else [1, 3, 6, 12]
    return sum(m_px.pct_change(m) for m in lbs) / float(len(lbs))


def _compute_single_series_monthly_score(
    m_s: pd.Series, method: str, lookbacks: List[int]
) -> pd.Series:
    df_out = _compute_monthly_score_table(m_s.to_frame("X"), method=method, lookbacks=lookbacks)
    return df_out["X"]


# =============================================================================
# UNIFIED MONTHLY TACTICAL ROTATION ENGINE (HAA, BAA-G12, VAA-G4, GEM/ADM, AAA)
# WITH HYG/IEF CREDIT CANARY & IEF/SHY DURATION TREND VETO
# =============================================================================
def _clean_haa_config(strat_cfg: Dict) -> Dict:
    haa = strat_cfg.get("haa", {}) or {}
    engine_mode = strat_cfg.get("engine_mode", ENGINE_MODES[0])

    canary = str(haa.get("canary_ticker", "")).strip().upper()
    raw_canaries = haa.get("canary_tickers", [])
    canary_list = [str(t).strip().upper() for t in raw_canaries if str(t).strip()]
    if not canary_list and canary:
        canary_list = [canary]
    if engine_mode == "Hybrid Asset Allocation (HAA)" and not canary_list:
        canary = "TIP"
        canary_list = ["TIP"]

    raw_lb = haa.get("lookback_months", [1, 3, 6, 12])
    lookbacks = sorted({max(1, int(m)) for m in raw_lb if int(m) >= 1}) or [1, 3, 6, 12]

    off_rows: List[Dict] = []
    seen_off = set()
    for row in haa.get("offensive_universe", []):
        t = str(row.get("ticker", "")).strip().upper()
        if not t or t in seen_off:
            continue
        seen_off.add(t)
        t2 = str(row.get("lev2x_ticker", "")).strip().upper() or t
        lbl = str(row.get("label", "")).strip() or t
        off_rows.append({"ticker": t, "lev2x_ticker": t2, "label": lbl})

    def_rows: List[Dict] = []
    seen_def = set()
    for row in haa.get("defensive_universe", []):
        t = str(row.get("ticker", "")).strip().upper()
        if not t or t in seen_def:
            continue
        seen_def.add(t)
        lbl = str(row.get("label", "")).strip() or t
        def_rows.append({"ticker": t, "label": lbl})

    if not off_rows:
        off_rows = [{"ticker": "SPY", "lev2x_ticker": "SSO", "label": "US Large Cap"}]
    if not def_rows:
        def_rows = [
            {"ticker": "IEF", "label": "Interm Treasuries"},
            {"ticker": "BIL", "label": "T-Bills"},
        ]

    lev_mode = haa.get("leverage_mode", HAA_LEVERAGE_MODES[0])
    if lev_mode not in HAA_LEVERAGE_MODES:
        lev_mode = HAA_LEVERAGE_MODES[0]

    canary_sc_m = haa.get("canary_score_method", "13612U")
    if canary_sc_m not in MONTHLY_SCORE_METHODS:
        canary_sc_m = "13612U"
    sel_sc_m = haa.get("selection_score_method", "13612U")
    if sel_sc_m not in MONTHLY_SCORE_METHODS:
        sel_sc_m = "13612U"

    wt_m = haa.get("weighting_method", "Equal Weight")
    if wt_m not in AAA_WEIGHTING_METHODS:
        wt_m = "Equal Weight"

    cc_mode = haa.get("credit_canary_mode", "Off")
    if cc_mode not in CREDIT_CANARY_MODES:
        cc_mode = "Off"
    cc_sig = haa.get("credit_canary_signal", CREDIT_CANARY_SIGNALS[0])
    if cc_sig not in CREDIT_CANARY_SIGNALS:
        cc_sig = CREDIT_CANARY_SIGNALS[0]

    veto_m = haa.get("ief_shy_veto_method", IEF_SHY_VETO_METHODS[0])
    if veto_m not in IEF_SHY_VETO_METHODS:
        veto_m = IEF_SHY_VETO_METHODS[0]
    veto_sc = haa.get("ief_shy_veto_scope", IEF_SHY_VETO_SCOPES[0])
    if veto_sc not in IEF_SHY_VETO_SCOPES:
        veto_sc = IEF_SHY_VETO_SCOPES[0]

    return {
        "engine_mode": engine_mode,
        "canary_ticker": canary_list[0] if canary_list else "",
        "canary_tickers": canary_list,
        "lookback_months": lookbacks,
        "canary_score_method": canary_sc_m,
        "selection_score_method": sel_sc_m,
        "top_n": max(1, min(int(haa.get("top_n", 4)), len(off_rows))),
        "def_top_n": max(1, min(int(haa.get("def_top_n", 1)), len(def_rows))),
        "def_cash_filter_ticker": str(haa.get("def_cash_filter_ticker", "")).strip().upper(),
        "require_positive_off": bool(haa.get("require_positive_off", True)),
        "abs_mom_ref_ticker": str(haa.get("abs_mom_ref_ticker", "")).strip().upper(),
        "weighting_method": wt_m,
        "cov_lookback_days": max(15, int(haa.get("cov_lookback_days", 60))),
        "max_asset_weight_pct": float(np.clip(float(haa.get("max_asset_weight_pct", 100.0)), 10.0, 100.0)),
        "offensive_universe": off_rows,
        "defensive_universe": def_rows,
        "leverage_mode": lev_mode,
        "target_leverage": float(np.clip(float(haa.get("target_leverage", 1.0)), 0.25, 3.0)),
        "apply_leverage_to_defensive": bool(haa.get("apply_leverage_to_defensive", False)),
        "financing_spread_pct": max(0.0, float(haa.get("financing_spread_pct", 0.65))),
        "swap_er_pct": max(0.0, float(haa.get("swap_er_pct", 0.95))),
        "rebalance_delay_days": max(0, min(5, int(haa.get("rebalance_delay_days", 1)))),
        "cash_floor_pct": float(np.clip(float(haa.get("cash_floor_pct", 0.0)), 0.0, 90.0)),
        "cash_floor_ticker": str(haa.get("cash_floor_ticker", "BIL")).strip().upper() or "BIL",
        "credit_canary_mode": cc_mode,
        "credit_canary_signal": cc_sig,
        "credit_canary_sma_days": max(20, int(haa.get("credit_canary_sma_days", 126))),
        "use_ief_shy_veto": bool(haa.get("use_ief_shy_veto", False)),
        "ief_shy_veto_method": veto_m,
        "ief_shy_sma_days": max(20, int(haa.get("ief_shy_sma_days", 126))),
        "ief_shy_veto_scope": veto_sc,
        "ief_shy_veto_fallback": str(haa.get("ief_shy_veto_fallback", "PULS")).strip().upper() or "PULS",
        "use_corr_filter": bool(haa.get("use_corr_filter", False)),
        "corr_keep_n": max(1, min(int(haa.get("corr_keep_n", 3)), len(off_rows))),
        "corr_lookback_days": max(20, int(haa.get("corr_lookback_days", 252))),
        "month_day_offset": max(0, min(20, int(haa.get("month_day_offset", 0)))),
    }


def _get_month_end_positions(
    idx: pd.DatetimeIndex, day_offset: int = 0
) -> Tuple[List[int], bool]:
    """
    Return integer indices of monthly evaluation days and whether idx[-1] is an evaluation day.
    day_offset == 0: standard last trading day of each calendar month (month-end).
    day_offset in 1..20: Nth trading day of each calendar month (clamped to month length),
    used by the local Robustness Auditor for 21-day timing-luck dispersion tests.
    """
    n = len(idx)
    if n == 0:
        return [], False
    off = max(0, int(day_offset))
    months = idx.month.to_numpy()
    years = idx.year.to_numpy()
    if off == 0:
        pos: List[int] = []
        for i in range(n - 1):
            if months[i + 1] != months[i] or years[i + 1] != years[i]:
                pos.append(i)
        last_dt = idx[-1]
        last_bday = last_dt + pd.offsets.BMonthEnd(0)
        last_is_completed = bool(last_dt.normalize() >= last_bday.normalize())
        if last_is_completed:
            pos.append(n - 1)
        return pos, last_is_completed

    # Group positions by (year, month)
    pos = []
    start_m = 0
    for i in range(1, n + 1):
        if i == n or months[i] != months[start_m] or years[i] != years[start_m]:
            m_len = i - start_m
            if i < n:
                pick = start_m + min(off - 1, m_len - 1)
                pos.append(pick)
            else:
                if m_len >= off:
                    pos.append(start_m + (off - 1))
            start_m = i
    last_is_completed = bool(pos and pos[-1] == n - 1)
    return pos, last_is_completed


def _compute_haa_slot_allocation(
    canary_scores_row: Dict[str, float],
    sel_scores_row: Dict[str, float],
    haa_cfg: Dict,
    available_cols: set,
    credit_pass: Optional[bool] = None,
    credit_score: float = np.nan,
    ief_shy_pass: Optional[bool] = None,
    ief_shy_val: float = np.nan,
    trailing_daily_rets: Optional[pd.DataFrame] = None,
    corr_daily_rets: Optional[pd.DataFrame] = None,
) -> Tuple[str, Dict[Tuple[str, bool], float], Dict[str, float], float, str, List[Dict], bool]:
    """
    Evaluate monthly tactical rules (HAA, BAA-G12, VAA-G4, GEM/ADM, AAA) on a single snapshot,
    supporting multi-canary breadth, HYG/IEF credit canary (AND / 50-50 Split / Replace),
    IEF/SHY defensive duration veto, BAA BIL cash-filter, and AAA Min-Var / Inverse-Vol weighting.
    """
    canary_list = haa_cfg["canary_tickers"]
    has_primary_canary = len(canary_list) > 0
    if has_primary_canary:
        primary_canary_on = all(
            np.isfinite(float(canary_scores_row.get(ct, np.nan)))
            and float(canary_scores_row.get(ct, np.nan)) > 0.0
            for ct in canary_list
        )
    else:
        primary_canary_on = True

    cc_mode = haa_cfg["credit_canary_mode"]
    c_pass_eff = True if credit_pass is None else bool(credit_pass)

    # Determine fraction of active capital authorized for Offense by canary layer
    if cc_mode == "Strict AND Gate (Canary & HYG/IEF)":
        offense_auth_frac = 1.0 if (primary_canary_on and c_pass_eff) else 0.0
        combined_canary_on = bool(primary_canary_on and c_pass_eff)
    elif cc_mode == "50/50 Split Canary (Canary + HYG/IEF)":
        offense_auth_frac = (0.5 if primary_canary_on else 0.0) + (0.5 if c_pass_eff else 0.0)
        combined_canary_on = offense_auth_frac > 0.0
    elif cc_mode == "Replace Canary with HYG/IEF":
        offense_auth_frac = 1.0 if c_pass_eff else 0.0
        combined_canary_on = bool(c_pass_eff)
    else:
        offense_auth_frac = 1.0 if primary_canary_on else 0.0
        combined_canary_on = bool(primary_canary_on)

    # Defensive universe with optional IEF/SHY duration trend veto
    def_rows = haa_cfg["defensive_universe"]
    veto_active = bool(haa_cfg["use_ief_shy_veto"]) and (ief_shy_pass is False)
    if veto_active:
        veto_set = (
            {"IEF", "TLT", "AGG", "LQD"}
            if haa_cfg["ief_shy_veto_scope"] == "All Duration Bonds (IEF, TLT, AGG, LQD)"
            else {"IEF"}
        )
    else:
        veto_set = set()

    def_scored = [
        (
            r["ticker"],
            float(sel_scores_row.get(r["ticker"], -1e9)),
            r["label"],
            r["ticker"] in veto_set,
        )
        for r in def_rows
    ]
    eligible_def = [d for d in def_scored if not d[3]]
    eligible_def.sort(key=lambda x: x[1], reverse=True)

    # BAA defensive Top-K + optional BIL cash filter
    def_top_n = haa_cfg["def_top_n"]
    cash_filt_t = haa_cfg["def_cash_filter_ticker"]
    cash_filt_score = (
        float(sel_scores_row.get(cash_filt_t, -1e9))
        if cash_filt_t
        else -1e9
    )

    def_alloc_unit: Dict[str, float] = {}
    if not eligible_def:
        fb_t = haa_cfg["ief_shy_veto_fallback"]
        def_alloc_unit[fb_t] = 1.0
        best_def = fb_t
    else:
        best_def = eligible_def[0][0]
        pick_k = min(def_top_n, len(eligible_def))
        for tkr, sc, _, _ in eligible_def[:pick_k]:
            chosen_t = tkr
            if cash_filt_t and np.isfinite(cash_filt_score) and sc < cash_filt_score:
                chosen_t = cash_filt_t
            def_alloc_unit[chosen_t] = def_alloc_unit.get(chosen_t, 0.0) + (1.0 / float(pick_k))

    # Offensive universe ranking
    off_rows = haa_cfg["offensive_universe"]
    top_n = haa_cfg["top_n"]
    use_2x_swap = haa_cfg["leverage_mode"] == "2x Leveraged ETF Mapping (Auto-Swap)"
    apply_def_lev = haa_cfg["apply_leverage_to_defensive"]
    off_2x_lookup = {r["ticker"]: r["lev2x_ticker"] for r in off_rows}

    def _resolve_exec_ticker(base_t: str, is_off_slot: bool) -> str:
        if not use_2x_swap:
            return base_t
        if is_off_slot or (apply_def_lev and base_t not in ("BIL", "PULS", "SHY")):
            cand = off_2x_lookup.get(base_t, base_t)
            if cand in available_cols:
                return cand
        return base_t

    off_scored = [
        (r["ticker"], float(sel_scores_row.get(r["ticker"], -1e9)), r["label"], r["lev2x_ticker"])
        for r in off_rows
    ]
    off_scored.sort(key=lambda x: x[1], reverse=True)

    # Absolute momentum hurdle for offensive slots (0.0 or abs_mom_ref_ticker like BIL for GEM)
    abs_ref_t = haa_cfg["abs_mom_ref_ticker"]
    abs_hurdle = (
        float(sel_scores_row.get(abs_ref_t, 0.0))
        if (abs_ref_t and np.isfinite(float(sel_scores_row.get(abs_ref_t, np.nan))))
        else 0.0
    )
    req_pos_off = haa_cfg["require_positive_off"]

    floor_frac = float(np.clip(haa_cfg.get("cash_floor_pct", 0.0), 0.0, 90.0)) / 100.0
    active_frac = 1.0 - floor_frac
    cash_floor_t = str(haa_cfg.get("cash_floor_ticker", "BIL")).strip().upper() or "BIL"

    slot_weights: Dict[Tuple[str, bool], float] = {}
    selected_off_weights: Dict[str, float] = {}
    def_fallback_weights: Dict[str, float] = {}

    def _add_def_weight(amount: float) -> None:
        if amount <= 1e-9:
            return
        for d_tkr, d_u in def_alloc_unit.items():
            w_add = amount * d_u
            exec_d = _resolve_exec_ticker(d_tkr, is_off_slot=False)
            slot_weights[(exec_d, False)] = slot_weights.get((exec_d, False), 0.0) + w_add
            def_fallback_weights[d_tkr] = def_fallback_weights.get(d_tkr, 0.0) + w_add

    # Defensive portion from canary block (or 50% split canary)
    canary_def_amount = active_frac * (1.0 - offense_auth_frac)
    canary_off_amount = active_frac * offense_auth_frac
    if canary_def_amount > 1e-9:
        _add_def_weight(canary_def_amount)

    # Offensive portion among top_n candidates (with optional Low-Correlation Subset Filter)
    kept_tickers: List[str] = []
    use_corr_f = bool(haa_cfg.get("use_corr_filter", False))
    corr_keep_n = min(int(haa_cfg.get("corr_keep_n", top_n)), top_n)
    eff_slot_denom = corr_keep_n if use_corr_f else top_n
    if canary_off_amount > 1e-9:
        top_cands = off_scored[:top_n]
        if use_corr_f and len(top_cands) > corr_keep_n:
            cand_tickers = [x[0] for x in top_cands]
            picked_set = set(_select_low_corr_subset(cand_tickers, corr_daily_rets, corr_keep_n))
            top_cands = [x for x in top_cands if x[0] in picked_set]

        for tkr, sc, _, _ in top_cands:
            passes_abs = (not req_pos_off) or (np.isfinite(sc) and sc > abs_hurdle)
            if passes_abs:
                kept_tickers.append(tkr)

        kept_slots = len(kept_tickers)
        dropped_slots = eff_slot_denom - kept_slots
        if dropped_slots > 0:
            _add_def_weight(canary_off_amount * (float(dropped_slots) / float(eff_slot_denom)))

        off_kept_capital = canary_off_amount * (float(kept_slots) / float(eff_slot_denom))
        if kept_slots > 0 and off_kept_capital > 1e-9:
            wt_method = haa_cfg["weighting_method"]
            max_cap = haa_cfg["max_asset_weight_pct"] / 100.0
            if wt_method == "Minimum Variance" and trailing_daily_rets is not None:
                exec_for_kept = [_resolve_exec_ticker(t, is_off_slot=True) for t in kept_tickers]
                if use_2x_swap and len(set(exec_for_kept)) == len(kept_tickers) and all(et in trailing_daily_rets.columns for et in exec_for_kept):
                    exec_unit_w = solve_min_variance_weights(trailing_daily_rets[exec_for_kept], max_weight=max_cap)
                    unit_off_w = {bt: exec_unit_w.get(et, 1.0 / float(kept_slots)) for bt, et in zip(kept_tickers, exec_for_kept)}
                elif all(t in trailing_daily_rets.columns for t in kept_tickers):
                    unit_off_w = solve_min_variance_weights(trailing_daily_rets[kept_tickers], max_weight=max_cap)
                else:
                    unit_off_w = {t: 1.0 / float(kept_slots) for t in kept_tickers}
            elif (
                wt_method == "Inverse Volatility"
                and trailing_daily_rets is not None
                and all(t in trailing_daily_rets.columns for t in kept_tickers)
            ):
                unit_off_w = solve_inverse_vol_weights(trailing_daily_rets[kept_tickers], max_weight=max_cap)
            else:
                unit_off_w = {t: 1.0 / float(kept_slots) for t in kept_tickers}

            for tkr, u_w in unit_off_w.items():
                w_add = off_kept_capital * u_w
                exec_t = _resolve_exec_ticker(tkr, is_off_slot=True)
                slot_weights[(exec_t, True)] = slot_weights.get((exec_t, True), 0.0) + w_add
                selected_off_weights[tkr] = selected_off_weights.get(tkr, 0.0) + w_add

    risk_on_frac = sum(selected_off_weights.values())
    regime = "Calm Bull" if risk_on_frac > 1e-6 else "Safe Assets"

    if floor_frac > 1e-6:
        slot_weights[(cash_floor_t, False)] = slot_weights.get((cash_floor_t, False), 0.0) + floor_frac

    display_weights: Dict[str, float] = {}
    for (tkr, _), w in slot_weights.items():
        if abs(w) > 1e-9:
            display_weights[tkr] = display_weights.get(tkr, 0.0) + w

    score_col_name = f"Score ({haa_cfg['selection_score_method']}, %)"
    breakdown: List[Dict] = []

    # Primary canary rows
    for ct in canary_list:
        csc = float(canary_scores_row.get(ct, np.nan))
        c_ok = bool(np.isfinite(csc) and csc > 0.0)
        breakdown.append(
            {
                "Role": "Canary",
                "Signal Ticker": ct,
                "Exec Ticker": "-",
                "Asset Class": f"Primary Canary ({haa_cfg['canary_score_method']})",
                "13612U Score (%)": round(csc * 100.0, 2) if np.isfinite(csc) else np.nan,
                "Status": "RISK-ON (> 0%)" if c_ok else "RISK-OFF (<= 0%)",
                "Target Weight (%)": 0.0,
            }
        )

    # HYG/IEF credit spread canary row if enabled
    if cc_mode != "Off":
        breakdown.append(
            {
                "Role": "Credit Canary",
                "Signal Ticker": "HYG/IEF",
                "Exec Ticker": "-",
                "Asset Class": f"Credit Ratio ({haa_cfg['credit_canary_signal']})",
                "13612U Score (%)": round(credit_score * 100.0, 2) if np.isfinite(credit_score) else np.nan,
                "Status": (
                    f"PASS ({cc_mode.split(' ')[0]})" if c_pass_eff else f"RISK-OFF ({cc_mode.split(' ')[0]})"
                ),
                "Target Weight (%)": 0.0,
            }
        )

    # IEF/SHY duration trend veto row if enabled
    if bool(haa_cfg["use_ief_shy_veto"]):
        breakdown.append(
            {
                "Role": "Duration Veto",
                "Signal Ticker": "IEF/SHY",
                "Exec Ticker": "-",
                "Asset Class": f"Rate Filter ({haa_cfg['ief_shy_veto_method']})",
                "13612U Score (%)": round(ief_shy_val * 100.0, 2) if np.isfinite(ief_shy_val) else np.nan,
                "Status": "PASS (Bonds Allowed)" if (ief_shy_pass is not False) else "VETOED (Duration Blocked)",
                "Target Weight (%)": 0.0,
            }
        )

    # Offensive universe ranked
    for rank_i, (tkr, sc, lbl, lev2x) in enumerate(off_scored, start=1):
        exec_t = _resolve_exec_ticker(tkr, is_off_slot=True)
        w_pct = selected_off_weights.get(tkr, 0.0) * 100.0
        if offense_auth_frac <= 1e-6:
            status = f"Rank #{rank_i} (Blocked by Canary)"
        elif w_pct > 1e-4:
            status = f"SELECTED (Rank #{rank_i})"
        elif rank_i <= top_n:
            hurdle_lbl = abs_ref_t if abs_ref_t else "0%"
            status = f"Rank #{rank_i} (<= {hurdle_lbl} -> {best_def})"
        else:
            status = f"Rank #{rank_i} (Outside Top {top_n})"
        breakdown.append(
            {
                "Role": "Offensive",
                "Signal Ticker": tkr,
                "Exec Ticker": exec_t if w_pct > 0 else (lev2x if use_2x_swap else tkr),
                "Asset Class": lbl,
                "13612U Score (%)": round(sc * 100.0, 2) if np.isfinite(sc) else np.nan,
                "Status": status,
                "Target Weight (%)": round(w_pct, 2),
            }
        )

    # Defensive universe ranked
    floor_shown = False
    def_sorted_all = sorted(def_scored, key=lambda x: x[1], reverse=True)
    for rank_i, (tkr, sc, lbl, is_vetoed) in enumerate(def_sorted_all, start=1):
        exec_t = _resolve_exec_ticker(tkr, is_off_slot=False)
        w_def = def_fallback_weights.get(tkr, 0.0) * 100.0
        w_pct = w_def
        if floor_frac > 1e-6 and tkr == cash_floor_t:
            w_pct += floor_frac * 100.0
            floor_shown = True
        if is_vetoed:
            status = "DISQUALIFIED (IEF/SHY Veto)"
        elif floor_frac > 1e-6 and tkr == cash_floor_t:
            status = (
                f"ACTIVE DEFENSIVE + {floor_frac * 100.0:.0f}% Cash Floor"
                if w_def > 0
                else f"PERMANENT CASH FLOOR ({floor_frac * 100.0:.0f}%)"
            )
        elif w_def > 0:
            status = f"ACTIVE DEFENSIVE (#{rank_i})"
        else:
            status = "Best Defensive (Standby)" if tkr == best_def else f"Defensive #{rank_i}"
        breakdown.append(
            {
                "Role": "Defensive",
                "Signal Ticker": tkr,
                "Exec Ticker": exec_t,
                "Asset Class": lbl,
                "13612U Score (%)": round(sc * 100.0, 2) if np.isfinite(sc) else np.nan,
                "Status": status,
                "Target Weight (%)": round(w_pct, 2),
            }
        )

    # If veto forced fallback outside defensive_universe, show it explicitly
    if not eligible_def:
        fb_t = haa_cfg["ief_shy_veto_fallback"]
        w_fb = def_fallback_weights.get(fb_t, 0.0) * 100.0
        if w_fb > 0 and fb_t not in {r["ticker"] for r in def_rows}:
            breakdown.append(
                {
                    "Role": "Veto Fallback",
                    "Signal Ticker": fb_t,
                    "Exec Ticker": fb_t,
                    "Asset Class": "Duration Veto Cash Fallback",
                    "13612U Score (%)": np.nan,
                    "Status": "ACTIVE FALLBACK (IEF/SHY Veto)",
                    "Target Weight (%)": round(w_fb, 2),
                }
            )

    if floor_frac > 1e-6 and not floor_shown:
        breakdown.append(
            {
                "Role": "Cash Floor",
                "Signal Ticker": cash_floor_t,
                "Exec Ticker": cash_floor_t,
                "Asset Class": "Permanent Cash / Ultra-Short Anchor",
                "13612U Score (%)": np.nan,
                "Status": f"PERMANENT CASH FLOOR ({floor_frac * 100.0:.0f}%)",
                "Target Weight (%)": round(floor_frac * 100.0, 2),
            }
        )

    return regime, slot_weights, display_weights, risk_on_frac, best_def, breakdown, combined_canary_on


def _format_holdings_str(weights_map: Dict[str, float]) -> str:
    items = sorted(weights_map.items(), key=lambda kv: (-kv[1], kv[0]))
    return ", ".join(f"{t} {w * 100.0:.0f}%" for t, w in items if w > 1e-6)


def evaluate_haa_signals(
    prices_df: pd.DataFrame, strat_cfg: Dict
) -> Tuple[pd.DataFrame, Dict]:
    """
    Evaluate monthly tactical signals (HAA, BAA-G12, VAA-G4, GEM/ADM, AAA) on daily price
    data, with optional HYG/IEF credit spread canary and IEF/SHY duration trend veto.
    """
    haa_cfg = _clean_haa_config(strat_cfg)
    engine_mode = haa_cfg["engine_mode"]
    canary_list = haa_cfg["canary_tickers"]
    primary_canary = canary_list[0] if canary_list else haa_cfg["offensive_universe"][0]["ticker"]
    lookbacks = haa_cfg["lookback_months"]
    cc_mode = haa_cfg["credit_canary_mode"]
    use_veto = haa_cfg["use_ief_shy_veto"]

    # Determine required warmup months based on active score methods
    warmup_m = max(lookbacks)
    if haa_cfg["canary_score_method"] in ("13612U", "13612W") and canary_list:
        warmup_m = max(warmup_m, 12)
    if haa_cfg["selection_score_method"] in ("13612U", "13612W", "SMA12 Ratio"):
        warmup_m = max(warmup_m, 12)
    if cc_mode != "Off" and haa_cfg["credit_canary_signal"] in ("13612U Momentum > 0", "13612W Momentum > 0"):
        warmup_m = max(warmup_m, 12)
    if use_veto and haa_cfg["ief_shy_veto_method"] == "6M Excess Return > 0":
        warmup_m = max(warmup_m, 6)

    sig_tickers = sorted(
        set(canary_list)
        | {r["ticker"] for r in haa_cfg["offensive_universe"]}
        | {r["ticker"] for r in haa_cfg["defensive_universe"]}
        | ({haa_cfg["def_cash_filter_ticker"]} if haa_cfg["def_cash_filter_ticker"] else set())
        | ({haa_cfg["abs_mom_ref_ticker"]} if haa_cfg["abs_mom_ref_ticker"] else set())
        | ({"HYG", "IEF"} if cc_mode != "Off" else set())
        | ({"IEF", "SHY"} if use_veto else set())
    )
    missing = [t for t in sig_tickers if t not in prices_df.columns or prices_df[t].dropna().empty]
    if missing:
        return pd.DataFrame(), {
            "error": (
                f"Missing monthly rotation price data for: {', '.join(missing)}. "
                "Check internet access or run `python build_sim_csvs.py --haa-only --keep-existing` to generate extended backfills."
            )
        }

    sub_px = prices_df[sig_tickers].dropna().sort_index()
    if len(sub_px) < 40:
        return pd.DataFrame(), {"error": "Not enough overlapping trading days across strategy universe."}

    idx = sub_px.index
    me_pos, last_is_completed = _get_month_end_positions(idx, day_offset=haa_cfg.get("month_day_offset", 0))
    if len(me_pos) <= warmup_m:
        return pd.DataFrame(), {
            "error": (
                f"{engine_mode} requires at least {warmup_m + 1} completed months of overlapping history "
                f"(currently {len(me_pos)} months starting {idx[0].strftime('%Y-%m-%d')}). "
                "Run `python build_sim_csvs.py --haa-only --keep-existing` to backfill required tickers."
            )
        }

    m_px = sub_px.iloc[me_pos]
    m_canary_scores = _compute_monthly_score_table(m_px, haa_cfg["canary_score_method"], lookbacks)
    m_sel_scores = _compute_monthly_score_table(m_px, haa_cfg["selection_score_method"], lookbacks)
    exec_cov_tickers = sorted(
        {
            r.get("lev2x_ticker", r["ticker"])
            for r in haa_cfg["offensive_universe"]
            if r.get("lev2x_ticker") and r.get("lev2x_ticker") in prices_df.columns
        }
        - set(sig_tickers)
    )
    if exec_cov_tickers:
        cov_px = pd.concat([sub_px, prices_df[exec_cov_tickers].reindex(idx).ffill()], axis=1)
        daily_rets_full = cov_px.pct_change()
    else:
        daily_rets_full = sub_px.pct_change()

    # Precompute daily HYG/IEF credit spread ratio & signal
    credit_ratio_daily = (
        (sub_px["HYG"] / sub_px["IEF"].replace(0.0, np.nan))
        if cc_mode != "Off"
        else pd.Series(np.nan, index=idx, dtype=float)
    )
    credit_sma_daily = (
        credit_ratio_daily.rolling(haa_cfg["credit_canary_sma_days"]).mean()
        if cc_mode != "Off"
        else pd.Series(np.nan, index=idx, dtype=float)
    )
    if cc_mode != "Off":
        m_credit_px = credit_ratio_daily.iloc[me_pos]
        if haa_cfg["credit_canary_signal"] == "13612W Momentum > 0":
            m_credit_scores = _compute_single_series_monthly_score(m_credit_px, "13612W", [1, 3, 6, 12])
        elif haa_cfg["credit_canary_signal"] == "13612U Momentum > 0":
            m_credit_scores = _compute_single_series_monthly_score(m_credit_px, "13612U", [1, 3, 6, 12])
        else:
            m_credit_scores = (m_credit_px / credit_sma_daily.iloc[me_pos]) - 1.0
    else:
        m_credit_scores = pd.Series(np.nan, index=m_px.index, dtype=float)

    # Precompute daily IEF/SHY duration ratio & trend veto
    dur_ratio_daily = (
        (sub_px["IEF"] / sub_px["SHY"].replace(0.0, np.nan))
        if use_veto
        else pd.Series(np.nan, index=idx, dtype=float)
    )
    dur_sma_daily = (
        dur_ratio_daily.rolling(haa_cfg["ief_shy_sma_days"]).mean()
        if use_veto
        else pd.Series(np.nan, index=idx, dtype=float)
    )
    if use_veto:
        m_dur_px = dur_ratio_daily.iloc[me_pos]
        if haa_cfg["ief_shy_veto_method"] == "6M Excess Return > 0":
            m_dur_scores = m_px["IEF"].pct_change(6) - m_px["SHY"].pct_change(6)
        else:
            m_dur_scores = (m_dur_px / dur_sma_daily.iloc[me_pos]) - 1.0
    else:
        m_dur_scores = pd.Series(np.nan, index=m_px.index, dtype=float)

    avail_cols = set(prices_df.columns)
    delay_days = haa_cfg["rebalance_delay_days"]
    cov_lb = haa_cfg["cov_lookback_days"]
    n_days = len(idx)

    # Evaluate every completed month-end with warmed-up scores
    me_decisions: List[Dict] = []
    for k in range(warmup_m, len(me_pos)):
        day_pos = me_pos[k]
        dt_me = idx[day_pos]
        c_row = {t: float(m_canary_scores.iloc[k][t]) for t in sig_tickers}
        s_row = {t: float(m_sel_scores.iloc[k][t]) for t in sig_tickers}

        c_sc = float(m_credit_scores.iloc[k]) if cc_mode != "Off" else np.nan
        c_pass = (bool(np.isfinite(c_sc) and c_sc > 0.0) if np.isfinite(c_sc) else True) if cc_mode != "Off" else None

        d_sc = float(m_dur_scores.iloc[k]) if use_veto else np.nan
        d_pass = (bool(np.isfinite(d_sc) and d_sc > 0.0) if np.isfinite(d_sc) else True) if use_veto else None

        trail_rets = None
        if haa_cfg["weighting_method"] != "Equal Weight":
            st_r = max(1, day_pos - cov_lb + 1)
            trail_rets = daily_rets_full.iloc[st_r : day_pos + 1]

        corr_rets = None
        if haa_cfg.get("use_corr_filter", False):
            c_lb = int(haa_cfg.get("corr_lookback_days", 252))
            st_c = max(1, day_pos - c_lb + 1)
            corr_rets = daily_rets_full.iloc[st_c : day_pos + 1]

        regime, slot_w, disp_w, risk_on_f, best_def, breakdown, combined_on = _compute_haa_slot_allocation(
            canary_scores_row=c_row,
            sel_scores_row=s_row,
            haa_cfg=haa_cfg,
            available_cols=avail_cols,
            credit_pass=c_pass,
            credit_score=c_sc,
            ief_shy_pass=d_pass,
            ief_shy_val=d_sc,
            trailing_daily_rets=trail_rets,
            corr_daily_rets=corr_rets,
        )
        exec_pos = day_pos + delay_days
        # Representative canary score for chart/metrics (min across multi-canaries so <= 0 triggers visual line!)
        if canary_list:
            rep_canary_sc = min(float(c_row.get(ct, np.nan)) for ct in canary_list)
        elif cc_mode != "Off" and np.isfinite(c_sc):
            rep_canary_sc = c_sc
        else:
            rep_canary_sc = max(float(s_row.get(r["ticker"], -1e9)) for r in haa_cfg["offensive_universe"])

        me_decisions.append(
            {
                "me_pos": day_pos,
                "me_date": dt_me,
                "exec_pos": exec_pos,
                "canary_score": rep_canary_sc,
                "canary_on": combined_on,
                "credit_score": c_sc,
                "credit_pass": c_pass,
                "ief_shy_score": d_sc,
                "ief_shy_pass": d_pass,
                "regime": regime,
                "slot_weights": slot_w,
                "display_weights": disp_w,
                "risk_on_frac": risk_on_f,
                "best_def": best_def,
                "breakdown": breakdown,
                "canary_scores_row": c_row,
                "sel_scores_row": s_row,
            }
        )

    # Map completed month-end decisions onto daily index
    raw_regime_arr = np.full(n_days, None, dtype=object)
    delayed_regime_arr = np.full(n_days, None, dtype=object)
    risk_on_arr = np.full(n_days, np.nan, dtype=float)
    holdings_arr = np.full(n_days, "", dtype=object)

    # Smooth daily canary chart indicator on primary_canary
    chart_lbs = lookbacks if lookbacks else [1, 3, 6, 12]
    c_acc = sum(sub_px[primary_canary].pct_change(int(round(m * 21.0))) for m in chart_lbs)
    canary_daily_score = (c_acc / float(len(chart_lbs))) * 100.0

    for dec_i, dec in enumerate(me_decisions):
        start_raw = dec["me_pos"]
        end_raw = me_decisions[dec_i + 1]["me_pos"] if dec_i + 1 < len(me_decisions) else n_days
        raw_regime_arr[start_raw:end_raw] = dec["regime"]
        if np.isfinite(dec["canary_score"]):
            canary_daily_score.iloc[start_raw] = dec["canary_score"] * 100.0

        start_del = dec["exec_pos"]
        end_del = me_decisions[dec_i + 1]["exec_pos"] if dec_i + 1 < len(me_decisions) else n_days
        if start_del < n_days:
            clipped_end = min(end_del, n_days)
            delayed_regime_arr[start_del:clipped_end] = dec["regime"]
            risk_on_arr[start_del:clipped_end] = dec["risk_on_frac"] * 100.0
            holdings_arr[start_del:clipped_end] = _format_holdings_str(dec["display_weights"])

    # Compute live provisional snapshot on idx[-1]
    if not last_is_completed:
        ext_m_px = pd.concat([m_px, sub_px.iloc[[-1]]])
        ext_c_sc = _compute_monthly_score_table(ext_m_px, haa_cfg["canary_score_method"], lookbacks)
        ext_s_sc = _compute_monthly_score_table(ext_m_px, haa_cfg["selection_score_method"], lookbacks)
        prov_c_row = {t: float(ext_c_sc.iloc[-1][t]) for t in sig_tickers}
        prov_s_row = {t: float(ext_s_sc.iloc[-1][t]) for t in sig_tickers}
        if cc_mode != "Off":
            ext_cr = pd.concat([credit_ratio_daily.iloc[me_pos], credit_ratio_daily.iloc[[-1]]])
            if haa_cfg["credit_canary_signal"] == "13612W Momentum > 0":
                prov_cc_sc = float(_compute_single_series_monthly_score(ext_cr, "13612W", [1, 3, 6, 12]).iloc[-1])
            elif haa_cfg["credit_canary_signal"] == "13612U Momentum > 0":
                prov_cc_sc = float(_compute_single_series_monthly_score(ext_cr, "13612U", [1, 3, 6, 12]).iloc[-1])
            else:
                prov_cc_sc = float((credit_ratio_daily.iloc[-1] / credit_sma_daily.iloc[-1]) - 1.0)
            prov_cc_pass = bool(np.isfinite(prov_cc_sc) and prov_cc_sc > 0.0) if np.isfinite(prov_cc_sc) else True
        else:
            prov_cc_sc, prov_cc_pass = np.nan, None
        if use_veto:
            if haa_cfg["ief_shy_veto_method"] == "6M Excess Return > 0":
                prov_dur_sc = float(ext_m_px["IEF"].pct_change(6).iloc[-1] - ext_m_px["SHY"].pct_change(6).iloc[-1])
            else:
                prov_dur_sc = float((dur_ratio_daily.iloc[-1] / dur_sma_daily.iloc[-1]) - 1.0)
            prov_dur_pass = bool(np.isfinite(prov_dur_sc) and prov_dur_sc > 0.0) if np.isfinite(prov_dur_sc) else True
        else:
            prov_dur_sc, prov_dur_pass = np.nan, None
        comp_m_px = ext_m_px
    else:
        prov_c_row = dict(me_decisions[-1]["canary_scores_row"])
        prov_s_row = dict(me_decisions[-1]["sel_scores_row"])
        prov_cc_sc = me_decisions[-1]["credit_score"]
        prov_cc_pass = me_decisions[-1]["credit_pass"]
        prov_dur_sc = me_decisions[-1]["ief_shy_score"]
        prov_dur_pass = me_decisions[-1]["ief_shy_pass"]
        comp_m_px = m_px

    prov_trail_rets = (
        daily_rets_full.iloc[max(1, n_days - cov_lb) : n_days]
        if haa_cfg["weighting_method"] != "Equal Weight"
        else None
    )
    prov_corr_rets = (
        daily_rets_full.iloc[max(1, n_days - int(haa_cfg.get("corr_lookback_days", 252))) : n_days]
        if haa_cfg.get("use_corr_filter", False)
        else None
    )
    prov_regime, prov_slot_w, prov_disp_w, prov_risk_on, prov_best_def, prov_breakdown, prov_on = (
        _compute_haa_slot_allocation(
            canary_scores_row=prov_c_row,
            sel_scores_row=prov_s_row,
            haa_cfg=haa_cfg,
            available_cols=avail_cols,
            credit_pass=prov_cc_pass,
            credit_score=prov_cc_sc,
            ief_shy_pass=prov_dur_pass,
            ief_shy_val=prov_dur_sc,
            trailing_daily_rets=prov_trail_rets,
            corr_daily_rets=prov_corr_rets,
        )
    )
    # Attach individual lookback returns (e.g., 1M, 3M, 6M, 12M) to provisional table
    for row in prov_breakdown:
        tkr = row["Signal Ticker"]
        if tkr in comp_m_px.columns:
            cur_p = float(comp_m_px[tkr].iloc[-1])
            for m in lookbacks:
                if len(comp_m_px) > m:
                    prev_p = float(comp_m_px[tkr].iloc[-1 - m])
                    r_val = (cur_p / prev_p) - 1.0 if prev_p > 0 else np.nan
                    row[f"{m}M (%)"] = round(r_val * 100.0, 2) if np.isfinite(r_val) else np.nan

    active_dec = None
    for dec in reversed(me_decisions):
        if dec["exec_pos"] < n_days:
            active_dec = dec
            break
    if active_dec is None:
        active_dec = me_decisions[-1]

    last_me_dec = me_decisions[-1]
    pending_me_trade = (last_me_dec["exec_pos"] >= n_days)

    sig_df = pd.DataFrame(
        {
            "price": sub_px[primary_canary],
            "canary_score": canary_daily_score,
            "credit_ratio": credit_ratio_daily,
            "credit_sma": credit_sma_daily,
            "ief_shy_ratio": dur_ratio_daily,
            "ief_shy_sma": dur_sma_daily,
            "raw_regime": pd.Series(raw_regime_arr, index=idx, dtype="object"),
            "delayed_regime": pd.Series(delayed_regime_arr, index=idx, dtype="object"),
            "risk_on_pct": pd.Series(risk_on_arr, index=idx, dtype=float),
            "holdings": pd.Series(holdings_arr, index=idx, dtype="object"),
        },
        index=idx,
    )

    latest_date = idx[-1]
    prev_date = idx[-2] if len(idx) >= 2 else latest_date
    del_valid = sig_df.dropna(subset=["delayed_regime"])
    curr_del_reg = active_dec["regime"]
    regime_start_date = active_dec["me_date"]
    if not del_valid.empty:
        for idx_pos in range(len(del_valid) - 1, -1, -1):
            if del_valid["delayed_regime"].iloc[idx_pos] == curr_del_reg:
                regime_start_date = del_valid.index[idx_pos]
            else:
                break
    days_in_regime = int((latest_date - regime_start_date).days)

    lev_mode = haa_cfg["leverage_mode"]
    tgt_lev = haa_cfg["target_leverage"]
    if lev_mode == "Synthetic Target Leverage (Daily Reset - Financing)":
        eff_gross = (
            tgt_lev
            if haa_cfg["apply_leverage_to_defensive"]
            else active_dec["risk_on_frac"] * tgt_lev + (1.0 - active_dec["risk_on_frac"]) * 1.0
        )
    elif lev_mode == "2x Leveraged ETF Mapping (Auto-Swap)":
        eff_gross = active_dec["risk_on_frac"] * 2.0 + (1.0 - active_dec["risk_on_frac"]) * 1.0
    else:
        eff_gross = 1.0

    canary_label = "/".join(canary_list) if canary_list else ("HYG/IEF" if cc_mode != "Off" else "Momentum")
    prov_rep_sc = (
        min(float(prov_c_row.get(ct, np.nan)) for ct in canary_list)
        if canary_list
        else (prov_cc_sc if (cc_mode != "Off" and np.isfinite(prov_cc_sc)) else max(float(prov_s_row.get(r["ticker"], -1e9)) for r in haa_cfg["offensive_universe"]))
    )

    extra_tags = []
    if cc_mode != "Off":
        extra_tags.append(f"HYG/IEF: {cc_mode.split(' ')[0]}")
    if use_veto:
        extra_tags.append("IEF/SHY Veto: ON")
    if haa_cfg["weighting_method"] != "Equal Weight":
        extra_tags.append(haa_cfg["weighting_method"])
    tag_str = f" | {', '.join(extra_tags)}" if extra_tags else ""

    diagnostics: Dict = {
        "error": None,
        "basis_label": f"{engine_mode} | Canary: {canary_label}{tag_str}",
        "engine_mode": engine_mode,
        "vol_estimator": f"{haa_cfg['selection_score_method']} ({'/'.join(str(m) for m in lookbacks)}M)",
        "use_vix_overlay": False,
        "vix_coverage_note": "",
        "latest_date": latest_date,
        "prev_date": prev_date,
        "last_month_end_date": last_me_dec["me_date"],
        "is_provisional_mid_month": not last_is_completed,
        "pending_month_end_execution": pending_me_trade,
        "canary_ticker": canary_label,
        "canary_score_latest": round(prov_rep_sc * 100.0, 2) if np.isfinite(prov_rep_sc) else 0.0,
        "canary_score_month_end": round(last_me_dec["canary_score"] * 100.0, 2) if np.isfinite(last_me_dec["canary_score"]) else 0.0,
        "canary_risk_on_latest": bool(prov_on),
        "canary_risk_on_month_end": bool(last_me_dec["canary_on"]),
        "credit_canary_mode": cc_mode,
        "credit_canary_pass_latest": prov_cc_pass,
        "credit_canary_score_latest": round(prov_cc_sc * 100.0, 2) if np.isfinite(prov_cc_sc) else np.nan,
        "use_ief_shy_veto": use_veto,
        "ief_shy_pass_latest": prov_dur_pass,
        "ief_shy_score_latest": round(prov_dur_sc * 100.0, 2) if np.isfinite(prov_dur_sc) else np.nan,
        "best_defensive_latest": prov_best_def,
        "best_defensive_month_end": last_me_dec["best_def"],
        "haa_scores_latest_df": pd.DataFrame(prov_breakdown),
        "haa_scores_month_end_df": pd.DataFrame(last_me_dec["breakdown"]),
        "target_weights_today": dict(active_dec["display_weights"]),
        "pending_weights_next": dict(last_me_dec["display_weights"] if pending_me_trade else prov_disp_w),
        "active_holdings_str": _format_holdings_str(active_dec["display_weights"]),
        "provisional_holdings_str": _format_holdings_str(prov_disp_w),
        "raw_regime_latest": last_me_dec["regime"] if pending_me_trade else prov_regime,
        "raw_regime_prev": active_dec["regime"],
        "delayed_regime_latest": curr_del_reg,
        "regime_start_date": regime_start_date,
        "days_in_regime": days_in_regime,
        "mm_delayed_w_latest": active_dec["risk_on_frac"],
        "mm_raw_w_latest": prov_risk_on,
        "leverage_mode": lev_mode,
        "target_leverage": tgt_lev,
        "effective_gross_exposure": round(eff_gross, 2),
        "cash_floor_pct": haa_cfg["cash_floor_pct"],
        "cash_floor_ticker": haa_cfg["cash_floor_ticker"],
        "_haa_decisions": me_decisions,
        "_haa_cfg": haa_cfg,
    }

    return sig_df, diagnostics



def _build_15x_etf_swap_prices(prices_df, offensive_universe):
    """Blend 50% 1x base ETF + 50% 2x ETF daily returns for offensive tickers when available."""
    out = prices_df.copy()
    for row in offensive_universe or []:
        t1 = str(row.get("ticker", "")).strip().upper()
        t2 = str(row.get("lev2x_ticker", "")).strip().upper()
        if t1 and t2 and t1 != t2 and t1 in out.columns and t2 in out.columns:
            pair = out[[t1, t2]].dropna().sort_index()
            if len(pair) >= 2:
                r1 = pair[t1].pct_change().fillna(0.0).to_numpy(dtype=float)
                r2 = pair[t2].pct_change().fillna(0.0).to_numpy(dtype=float)
                r_15 = 0.5 * r1 + 0.5 * r2
                lvl_15 = float(pair[t1].iloc[0]) * np.cumprod(1.0 + r_15)
                s_15 = pd.Series(lvl_15, index=pair.index, dtype=float)
                out[t2] = s_15.reindex(out.index).ffill().astype(out[t2].dtype)
    return out

def run_haa_backtest(
    prices_df: pd.DataFrame,
    strat_cfg: Dict,
    rf_annual: float = 0.03,
    include_sleeves: bool = True,
) -> Dict:
    """
    Simulate Monthly Tactical Rotation strategies (HAA, BAA-G12, VAA-G4, GEM/ADM, AAA)
    strictly on daily closes so Max Drawdown, Ulcer Index, and UPI compare apples-to-apples
    against daily volatility-gated strategies.
    """
    _haa_tmp = strat_cfg.get("haa", {}) if isinstance(strat_cfg, dict) else {}
    if (
        _haa_tmp.get("leverage_mode") == "2x Leveraged ETF Mapping (Auto-Swap)"
        and abs(float(_haa_tmp.get("target_leverage", 1.0)) - 1.5) < 1e-6
    ):
        prices_df = _build_15x_etf_swap_prices(
            prices_df, _haa_tmp.get("offensive_universe", [])
        )
    sig_df, diagnostics = evaluate_haa_signals(prices_df, strat_cfg)
    if diagnostics.get("error"):
        return {"error": diagnostics["error"]}

    haa_cfg = diagnostics["_haa_cfg"]
    decisions = diagnostics["_haa_decisions"]
    engine_mode = haa_cfg["engine_mode"]
    bt_cfg = strat_cfg["backtest"]
    bench_raw = bt_cfg.get("benchmark_ticker", "SPY")
    bench_weights, bench_label = parse_benchmark_spec(bench_raw)

    exec_tickers = sorted({t for d in decisions for (t, _) in d["slot_weights"].keys()})
    missing_exec = [t for t in exec_tickers if t not in prices_df.columns]
    if missing_exec:
        return {"error": f"Missing execution price data for tickers: {', '.join(missing_exec)}"}

    cols_needed = list(exec_tickers)
    for bt_tkr in bench_weights.keys():
        if bt_tkr in prices_df.columns and bt_tkr not in cols_needed:
            cols_needed.append(bt_tkr)

    valid_prices = prices_df[cols_needed].dropna()
    valid_signals = sig_df.dropna(subset=["delayed_regime"])
    common_idx = valid_prices.index.intersection(valid_signals.index)

    if len(common_idx) < 20:
        return {
            "error": (
                "Not enough overlapping trading days across execution ETFs after warmup. "
                "Run `python build_sim_csvs.py --haa-only --keep-existing` to generate full backfills."
            )
        }

    req_start = pd.Timestamp(bt_cfg["start_date"])
    req_end = pd.Timestamp(bt_cfg["end_date"])
    sim_idx = common_idx[(common_idx >= req_start) & (common_idx <= req_end)]
    if len(sim_idx) < 20:
        sim_idx = common_idx

    lev_mode = haa_cfg["leverage_mode"]
    tgt_lev = haa_cfg["target_leverage"]
    apply_def_lev = haa_cfg["apply_leverage_to_defensive"]
    is_synth_lev = lev_mode == "Synthetic Target Leverage (Daily Reset - Financing)"
    lev_desc = (
        f"Synthetic {tgt_lev:.2f}x (Fin +{haa_cfg['financing_spread_pct']:.2f}%, ER {haa_cfg['swap_er_pct']:.2f}%)"
        if is_synth_lev
        else lev_mode
    )
    floor_tag = (
        f"Cash Floor: {haa_cfg['cash_floor_pct']:.0f}% {haa_cfg['cash_floor_ticker']} | "
        if haa_cfg["cash_floor_pct"] > 0.0
        else ""
    )
    cc_tag = f"HYG/IEF: {haa_cfg['credit_canary_mode'].split(' ')[0]} | " if haa_cfg["credit_canary_mode"] != "Off" else ""
    veto_tag = "IEF/SHY Veto: ON | " if haa_cfg["use_ief_shy_veto"] else ""
    wt_tag = f"Weights: {haa_cfg['weighting_method']} | " if haa_cfg["weighting_method"] != "Equal Weight" else ""
    clamped_note = (
        f"{engine_mode} Daily-Close Backtest: {sim_idx[0].date()} to {sim_idx[-1].date()} "
        f"(earliest overlap: {common_idx[0].date()} | Canary: {diagnostics['canary_ticker']} | "
        f"{floor_tag}{cc_tag}{veto_tag}{wt_tag}Top {haa_cfg['top_n']} of {len(haa_cfg['offensive_universe'])} | {lev_desc} | "
        f"Delay: {haa_cfg['rebalance_delay_days']}d)."
    )

    sim_prices = valid_prices.loc[sim_idx]
    asset_rets = sim_prices.pct_change().fillna(0.0)

    if "BIL" in prices_df.columns and not prices_df["BIL"].dropna().empty:
        bil_ret = prices_df["BIL"].pct_change().rolling(21, min_periods=5).mean()
        rf_daily_s = bil_ret.reindex(sim_idx).ffill().bfill().clip(lower=0.0, upper=0.15 / 252.0)
    else:
        rf_daily_s = pd.Series(rf_annual / 252.0, index=sim_idx, dtype=float)
    rf_daily_arr = rf_daily_s.to_numpy(dtype=float)

    fin_spread_daily = (haa_cfg["financing_spread_pct"] / 100.0) / 252.0
    swap_er_daily = (haa_cfg["swap_er_pct"] / 100.0) / 252.0

    daily_drag_factor = (
        1.0 - max(0.0, float(bt_cfg.get("annual_drag_pct", 0.05))) / 100.0
    ) ** (1.0 / 252.0)
    base_cost_rate = max(0.0, float(bt_cfg.get("trading_cost_pct", 0.05))) / 100.0
    use_crisis_slip = bool(bt_cfg.get("use_crisis_slippage", False))
    crisis_extra_rate = max(0.0, float(bt_cfg.get("crisis_slippage_extra_pct", 0.15))) / 100.0

    start_val = float(bt_cfg.get("starting_value", 10000.0))
    rec_cf = float(bt_cfg.get("recurring_cashflow", 0.0))
    rec_freq = bt_cfg.get("recurring_frequency", "Monthly")

    one_time_map: Dict[pd.Timestamp, float] = {}
    for cf_item in bt_cfg.get("one_time_cashflows", []):
        try:
            cf_dt = pd.Timestamp(cf_item["date"])
            cf_amt = float(cf_item["amount"])
            later = sim_idx[sim_idx >= cf_dt]
            if len(later) > 0 and abs(cf_amt) > 0:
                one_time_map[later[0]] = one_time_map.get(later[0], 0.0) + cf_amt
        except Exception:
            continue

    sig_idx_full = sig_df.index
    rebal_schedule: Dict[pd.Timestamp, Dict] = {}
    initial_dec = decisions[0]
    for dec in decisions:
        ep = dec["exec_pos"]
        if ep >= len(sig_idx_full):
            continue
        exec_ts = sig_idx_full[ep]
        if exec_ts <= sim_idx[0]:
            initial_dec = dec
        elif exec_ts in sim_idx:
            rebal_schedule[exec_ts] = dec
        else:
            later = sim_idx[sim_idx >= exec_ts]
            if len(later) > 0 and exec_ts <= sim_idx[-1]:
                rebal_schedule[later[0]] = dec

    n = len(sim_idx)
    unit_nav = np.ones(n, dtype=float)
    port_val = np.zeros(n, dtype=float)
    total_contrib = np.zeros(n, dtype=float)
    active_regimes: List[str] = [""] * n
    risk_on_hist = np.zeros(n, dtype=float)

    curr_slots: Dict[Tuple[str, bool], float] = dict(initial_dec["slot_weights"])
    curr_regime = initial_dec["regime"]
    curr_risk_on = initial_dec["risk_on_frac"]
    curr_holdings_str = _format_holdings_str(initial_dec["display_weights"])

    port_val[0] = start_val
    total_contrib[0] = start_val
    active_regimes[0] = curr_regime
    risk_on_hist[0] = curr_risk_on

    trade_records: List[Dict] = []
    period_start_idx = 0
    total_switches = 0
    total_rebalances = 0
    crisis_trade_events = 0
    total_turnover = 0.0
    total_cost_paid_turnover = 0.0

    def _slot_daily_ret(tkr: str, is_off: bool, raw_r: float, rf_d: float) -> float:
        if not is_synth_lev:
            return raw_r
        apply_l = is_off or (apply_def_lev and tkr not in ("BIL", "PULS", "SHY", haa_cfg["cash_floor_ticker"]))
        if not apply_l or abs(tgt_lev - 1.0) < 1e-6:
            return raw_r
        if tgt_lev > 1.0:
            borrowed = tgt_lev - 1.0
            drag = borrowed * (rf_d + fin_spread_daily) + min(borrowed, 1.0) * swap_er_daily
            return max(-0.99, tgt_lev * raw_r - drag)
        return tgt_lev * raw_r + (1.0 - tgt_lev) * rf_d

    for i in range(1, n):
        prev_ts = sim_idx[i - 1]
        curr_ts = sim_idx[i]
        row_ret = asset_rets.iloc[i]
        rf_d = float(rf_daily_arr[i])

        day_ret = 0.0
        slot_eff_rets: Dict[Tuple[str, bool], float] = {}
        for key, w in curr_slots.items():
            tkr, is_off = key
            raw_r = float(row_ret.get(tkr, 0.0))
            eff_r = _slot_daily_ret(tkr, is_off, raw_r, rf_d)
            slot_eff_rets[key] = eff_r
            day_ret += w * eff_r

        unit_nav[i] = max(1e-9, unit_nav[i - 1] * (1.0 + day_ret) * daily_drag_factor)
        port_val[i] = max(0.0, port_val[i - 1] * (1.0 + day_ret) * daily_drag_factor)
        total_contrib[i] = total_contrib[i - 1]

        denom = 1.0 + day_ret
        if denom > 0:
            curr_slots = {
                k: w * (1.0 + slot_eff_rets[k]) / denom for k, w in curr_slots.items()
            }

        cf_today = 0.0
        if rec_cf != 0.0 and _is_recurring_cashflow_day(prev_ts, curr_ts, rec_freq):
            cf_today += rec_cf
        if curr_ts in one_time_map:
            cf_today += one_time_map[curr_ts]
        if cf_today != 0.0:
            port_val[i] = max(0.0, port_val[i] + cf_today)
            total_contrib[i] += cf_today

        if curr_ts in rebal_schedule:
            next_dec = rebal_schedule[curr_ts]
            next_slots = dict(next_dec["slot_weights"])
            next_regime = next_dec["regime"]
            next_holdings_str = _format_holdings_str(next_dec["display_weights"])

            cur_agg: Dict[str, float] = {}
            for (tkr, _), w in curr_slots.items():
                cur_agg[tkr] = cur_agg.get(tkr, 0.0) + w
            nxt_agg: Dict[str, float] = {}
            for (tkr, _), w in next_slots.items():
                nxt_agg[tkr] = nxt_agg.get(tkr, 0.0) + w

            all_t = set(cur_agg.keys()) | set(nxt_agg.keys())
            turnover = sum(abs(nxt_agg.get(t, 0.0) - cur_agg.get(t, 0.0)) for t in all_t)

            is_crisis_day = use_crisis_slip and (next_regime == "Safe Assets" or curr_regime == "Safe Assets")
            eff_cost = base_cost_rate + (crisis_extra_rate if is_crisis_day else 0.0)
            if is_crisis_day and turnover > 1e-4:
                crisis_trade_events += 1

            total_turnover += turnover
            total_cost_paid_turnover += turnover * eff_cost
            slip_factor = max(0.0, 1.0 - turnover * eff_cost)
            unit_nav[i] *= slip_factor
            port_val[i] *= slip_factor

            holdings_changed = (next_holdings_str != curr_holdings_str) or (next_regime != curr_regime)
            if holdings_changed:
                period_ret = (unit_nav[i] / unit_nav[period_start_idx]) - 1.0
                trade_records.append(
                    {
                        "Start Date": sim_idx[period_start_idx].strftime("%Y-%m-%d"),
                        "End Date": curr_ts.strftime("%Y-%m-%d"),
                        "Days": int((curr_ts - sim_idx[period_start_idx]).days),
                        "Regime": curr_regime,
                        "Holdings": curr_holdings_str,
                        "Period Return (%)": round(period_ret * 100.0, 2),
                    }
                )
                period_start_idx = i
                total_switches += 1
            elif turnover > 0.01:
                total_rebalances += 1

            curr_slots = next_slots
            curr_regime = next_regime
            curr_risk_on = next_dec["risk_on_frac"]
            curr_holdings_str = next_holdings_str

        active_regimes[i] = curr_regime
        risk_on_hist[i] = curr_risk_on

    period_ret = (unit_nav[-1] / unit_nav[period_start_idx]) - 1.0
    trade_records.append(
        {
            "Start Date": sim_idx[period_start_idx].strftime("%Y-%m-%d"),
            "End Date": sim_idx[-1].strftime("%Y-%m-%d"),
            "Days": int((sim_idx[-1] - sim_idx[period_start_idx]).days),
            "Regime": curr_regime,
            "Holdings": curr_holdings_str,
            "Period Return (%)": round(period_ret * 100.0, 2),
        }
    )

    unit_nav_series = pd.Series(unit_nav, index=sim_idx, name="Strategy")
    port_val_series = pd.Series(port_val, index=sim_idx, name="Portfolio Value")
    contrib_series = pd.Series(total_contrib, index=sim_idx, name="Total Contributed")
    regime_series = pd.Series(active_regimes, index=sim_idx, name="Regime")
    risk_on_series = pd.Series(risk_on_hist * 100.0, index=sim_idx, name="Risk-On Weight (%)")

    bench_nav, bench_ticker = _build_benchmark_nav(sim_prices, bench_raw)
    bench_val = (bench_nav * start_val) if bench_nav is not None else None

    sleeve_navs: Dict[str, pd.Series] = {}
    sleeve_stats: Dict[str, Dict] = {}
    if include_sleeves:
        off_t = [r["ticker"] for r in haa_cfg["offensive_universe"] if r["ticker"] in asset_rets.columns]
        def_t = [r["ticker"] for r in haa_cfg["defensive_universe"] if r["ticker"] in asset_rets.columns]
        if off_t:
            eq_w = {t: 1.0 / len(off_t) for t in off_t}
            s_nav = _simulate_static_sleeve(
                asset_rets, eq_w, "Switch + 90-Day Quarterly", 5.0,
                float(bt_cfg.get("annual_drag_pct", 0.05)),
                float(bt_cfg.get("trading_cost_pct", 0.05)),
            )
            sleeve_navs["Calm Bull"] = s_nav
            sleeve_stats["Calm Bull"] = compute_performance_stats(s_nav, bench_nav, rf_annual)
        if def_t:
            def_w = {t: 1.0 / len(def_t) for t in def_t}
            s_nav = _simulate_static_sleeve(
                asset_rets, def_w, "Switch + 90-Day Quarterly", 5.0,
                float(bt_cfg.get("annual_drag_pct", 0.05)),
                float(bt_cfg.get("trading_cost_pct", 0.05)),
            )
            sleeve_navs["Safe Assets"] = s_nav
            sleeve_stats["Safe Assets"] = compute_performance_stats(s_nav, bench_nav, rf_annual)

    strat_stats = compute_performance_stats(unit_nav_series, bench_nav, rf_annual)
    bench_stats = (
        compute_performance_stats(bench_nav, bench_nav, rf_annual)
        if bench_nav is not None
        else {}
    )

    me_pos_sim, _ = _get_month_end_positions(sim_idx)
    monthly_stats: Dict[str, float] = {}
    if len(me_pos_sim) >= 3:
        m_nav = unit_nav_series.iloc[me_pos_sim]
        m_dd = (m_nav / m_nav.cummax()) - 1.0
        m_ulcer = float(np.sqrt(np.mean((m_dd * 100.0) ** 2)))
        m_upi = float(((strat_stats["cagr"] - rf_annual) * 100.0) / m_ulcer) if m_ulcer > 0 else 0.0
        monthly_stats = {
            "monthly_max_dd": float(m_dd.min()),
            "monthly_ulcer_index": m_ulcer,
            "monthly_upi": m_upi,
        }

    years = max((sim_idx[-1] - sim_idx[0]).days / 365.25, 1.0 / 252.0)
    dd_series = ((unit_nav_series / unit_nav_series.cummax()) - 1.0) * 100.0

    equity_df = pd.DataFrame(
        {
            "Portfolio Value": port_val_series,
            "Unit NAV": unit_nav_series * start_val,
            "Total Contributed": contrib_series,
            "Drawdown (%)": dd_series,
            "Regime": regime_series,
            "Risk-On Weight (%)": risk_on_series,
        },
        index=sim_idx,
    )
    if bench_val is not None:
        equity_df[f"Benchmark ({bench_ticker})"] = bench_val
    for reg_name, s_nav in sleeve_navs.items():
        equity_df[reg_name] = s_nav * start_val

    annual_df = (
        compute_annual_returns_table(
            unit_nav_series, bench_nav, sleeve_navs, f"Benchmark ({bench_ticker})"
        )
        if include_sleeves
        else pd.DataFrame()
    )

    reg_counts = regime_series.value_counts(normalize=True) * 100.0
    time_in_regime = {
        "Calm Bull": float(reg_counts.get("Calm Bull", 0.0)),
        "Safe Assets": float(reg_counts.get("Safe Assets", 0.0)),
    }
    eff_avg_bps = (
        (total_cost_paid_turnover / total_turnover) * 10000.0
        if total_turnover > 0
        else base_cost_rate * 10000.0
    )

    return {
        "error": None,
        "clamped_note": clamped_note,
        "equity_df": equity_df,
        "signals_df": sig_df,
        "diagnostics": diagnostics,
        "strategy_stats": strat_stats,
        "monthly_stats": monthly_stats,
        "benchmark_stats": bench_stats,
        "benchmark_ticker": bench_ticker,
        "sleeve_stats": sleeve_stats,
        "annual_df": annual_df,
        "trade_log": pd.DataFrame(trade_records).iloc[::-1].reset_index(drop=True),
        "total_switches": total_switches,
        "switches_per_year": total_switches / years,
        "total_rebalances": total_rebalances,
        "crisis_trade_events": crisis_trade_events,
        "effective_avg_slippage_bps": eff_avg_bps,
        "annual_turnover_pct": (total_turnover / years) * 100.0,
        "time_in_regime": time_in_regime,
        "avg_risk_on_pct": float(risk_on_series.mean()),
        "ending_value": float(port_val_series.iloc[-1]),
        "total_contributed": float(contrib_series.iloc[-1]),
    }


# =============================================================================
# ADAPTIVE DUAL-SLEEVE VOL SWITCH ENGINE (HGS-ADAPTIVE, v0.2d)
# =============================================================================
def _normalize_weight_rows(rows: List[Dict]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for row in rows or []:
        t = str(row.get("ticker", "")).strip().upper()
        w = float(row.get("weight", 0.0))
        if t and abs(w) > 1e-9:
            out[t] = out.get(t, 0.0) + w
    tot = sum(out.values())
    if tot <= 0:
        return {}
    return {t: w / tot for t, w in out.items()}


def _resolve_hgsa_target_weights(
    s1_calm: bool,
    s2_calm: bool,
    s1_inv_share: float,
    def_valve_ok: bool,
    credit_ok: bool,
    hgsa_cfg: Dict,
    available_cols: set,
) -> Tuple[str, Dict[str, float], float]:
    """
    Compute exact target ETF weights for Adaptive Dual-Sleeve Vol Switch (HGS-A).
    Returns (regime_label, weights_map, risk_on_equity_fraction).
    """
    w1_base = max(0.0, float(hgsa_cfg.get("sleeve1_weight", 40.0))) / 100.0
    w2_base = max(0.0, float(hgsa_cfg.get("sleeve2_weight", 30.0))) / 100.0
    eq_budget = min(1.0, w1_base + w2_base)
    ballast_budget = max(0.0, 1.0 - eq_budget)

    throttle_2x = (
        str(hgsa_cfg.get("credit_throttle_mode", "Off")) != "Off"
        and (not bool(credit_ok))
    )
    t1 = str(hgsa_cfg.get("sleeve1_ticker", "TQQQ")).strip().upper()
    t2 = str(hgsa_cfg.get("sleeve2_ticker", "UPRO")).strip().upper()
    if throttle_2x:
        c1 = str(hgsa_cfg.get("sleeve1_2x_ticker", "QLD")).strip().upper()
        c2 = str(hgsa_cfg.get("sleeve2_2x_ticker", "SSO")).strip().upper()
        if c1 in available_cols:
            t1 = c1
        if c2 in available_cols:
            t2 = c2

    ballast_unit = _normalize_weight_rows(hgsa_cfg.get("risk_on_ballast", []))
    safe_prim_unit = _normalize_weight_rows(hgsa_cfg.get("safe_primary", []))
    safe_shock_unit = _normalize_weight_rows(hgsa_cfg.get("safe_rate_shock", [])) or safe_prim_unit

    valve_on = str(hgsa_cfg.get("def_valve_mode", "Off")) != "Off"
    valve_scope = str(hgsa_cfg.get("def_valve_scope", "Safe Assets & Partial Defense"))
    use_shock_safe = valve_on and (not bool(def_valve_ok))

    weights: Dict[str, float] = {}

    def _add_map(unit_map: Dict[str, float], scale: float) -> None:
        if scale <= 1e-9:
            return
        for tkr, u_w in unit_map.items():
            weights[tkr] = weights.get(tkr, 0.0) + scale * u_w

    if s1_calm and s2_calm:
        regime = "Calm Bull"
        if str(hgsa_cfg.get("equity_weight_mode", "Static (Base Weights)")) == "Static (Base Weights)":
            w1, w2 = w1_base, w2_base
        else:
            s1_s = float(np.clip(s1_inv_share, 0.0, 1.0))
            w1 = eq_budget * s1_s
            w2 = eq_budget * (1.0 - s1_s)
        if w1 > 1e-6:
            weights[t1] = weights.get(t1, 0.0) + w1
        if w2 > 1e-6:
            weights[t2] = weights.get(t2, 0.0) + w2
        if use_shock_safe and valve_scope == "All Regimes":
            _add_map(safe_shock_unit, ballast_budget)
        else:
            _add_map(ballast_unit, ballast_budget)
        return regime, weights, (w1 + w2)

    if s1_calm != s2_calm:
        regime = "Volatile Bull"
        if s1_calm:
            eq_w = w1_base
            if eq_w > 1e-6:
                weights[t1] = weights.get(t1, 0.0) + eq_w
        else:
            eq_w = w2_base
            if eq_w > 1e-6:
                weights[t2] = weights.get(t2, 0.0) + eq_w
        def_w = max(0.0, 1.0 - eq_w)
        def_unit = (
            safe_shock_unit
            if (use_shock_safe and valve_scope != "Safe Assets Only")
            else safe_prim_unit
        )
        _add_map(def_unit, def_w)
        return regime, weights, eq_w

    regime = "Safe Assets"
    def_unit = safe_shock_unit if use_shock_safe else safe_prim_unit
    _add_map(def_unit, 1.0)
    return regime, weights, 0.0


def evaluate_hgsa_signals(
    prices_df: pd.DataFrame, strat_cfg: Dict
) -> Tuple[pd.DataFrame, Dict]:
    """
    Evaluate signals for Adaptive Dual-Sleeve Vol Switch (HGS-A):
      - Independent QQQ & SPY downside-semivariance / EWMA hysteresis gates
      - Lagged 40d inverse-vol equity split (TQQQ vs UPRO)
      - Bond-trend defensive escape valve (IEF/SHY > SMA or Monthly IEF vs BIL 13612U)
      - Optional HYG/IEF credit leverage throttle (3x -> 2x)
    """
    h = deep_merge_defaults(_base_hgsa_defaults(), strat_cfg.get("hgsa", {}) or {})
    sig_cfg = strat_cfg.get("signals", {})
    vol_est = strat_cfg.get("vol_estimator", VOL_ESTIMATOR_OPTIONS[0])

    s1_sig_t = h["sleeve1_signal_ticker"]
    s2_sig_t = h["sleeve2_signal_ticker"]
    use_dual = bool(h.get("use_dual_sleeve_gate", True))
    req_sig_cols = sorted({s1_sig_t, s2_sig_t})
    missing_sig = [t for t in req_sig_cols if t not in prices_df.columns or prices_df[t].dropna().empty]
    if missing_sig:
        return pd.DataFrame(), {"error": f"Missing HGS-Adaptive signal ticker(s): {', '.join(missing_sig)}."}

    sub_sig = prices_df[req_sig_cols].dropna().sort_index()
    if len(sub_sig) < 40:
        return pd.DataFrame(), {"error": "Not enough overlapping signal history for HGS-Adaptive."}

    idx = sub_sig.index
    px1 = sub_sig[s1_sig_t].astype(float)
    px2 = sub_sig[s2_sig_t].astype(float)
    r1 = px1.pct_change()
    r2 = px2.pct_change()

    s1_days = max(5, int(sig_cfg.get("s4_vol_days", 20)))
    s1_th = float(sig_cfg.get("s4_vol_threshold", 34.0))
    s1_tol = float(sig_cfg.get("s4_tolerance_pct", 2.0))
    delay_d = max(0, int(sig_cfg.get("s4_delay_days", 1)))

    s2_days = max(5, int(h.get("sleeve2_vol_days", s1_days)))
    s2_th = float(h.get("sleeve2_vol_threshold", 26.0))
    s2_tol = float(h.get("sleeve2_tolerance_pct", s1_tol))

    vol_s1 = compute_volatility_series(r1, s1_days, vol_est, sig_cfg)
    vol_s2 = compute_volatility_series(r2, s2_days, vol_est, sig_cfg)

    s1_calm_raw = compute_hysteresis_vol_signal(vol_s1, s1_th, s1_tol)
    s2_calm_raw = compute_hysteresis_vol_signal(vol_s2, s2_th, s2_tol) if use_dual else s1_calm_raw.copy()

    s1_calm_del = s1_calm_raw.shift(delay_d)
    s2_calm_del = s2_calm_raw.shift(delay_d)

    # Lagged inverse-volatility share inside the leveraged equity bucket (zero lookahead)
    eq_w_mode = str(h.get("equity_weight_mode", "Inverse Vol (QQQ/SPY)"))
    iv_days = max(10, int(h.get("inv_vol_days", 40)))
    min_sh = float(np.clip(float(h.get("min_sleeve1_share_pct", 25.0)) / 100.0, 0.0, 0.9))
    max_sh = float(np.clip(float(h.get("max_sleeve1_share_pct", 75.0)) / 100.0, min_sh, 1.0))
    base_tot = max(1e-6, float(h.get("sleeve1_weight", 40.0)) + float(h.get("sleeve2_weight", 30.0)))
    static_s1_share = float(h.get("sleeve1_weight", 40.0)) / base_tot

    if eq_w_mode == "Downside Inverse Vol (QQQ/SPY)":
        v1_iv = np.sqrt(2.0 * (np.minimum(r1, 0.0) ** 2).rolling(iv_days).mean() * 252.0)
        v2_iv = np.sqrt(2.0 * (np.minimum(r2, 0.0) ** 2).rolling(iv_days).mean() * 252.0)
    else:
        v1_iv = r1.rolling(iv_days).std(ddof=1) * np.sqrt(252.0)
        v2_iv = r2.rolling(iv_days).std(ddof=1) * np.sqrt(252.0)

    inv1 = 1.0 / v1_iv.clip(lower=0.02)
    inv2 = 1.0 / v2_iv.clip(lower=0.02)
    s1_share_raw = (inv1 / (inv1 + inv2)).clip(lower=min_sh, upper=max_sh)
    s1_share_raw = s1_share_raw.fillna(static_s1_share)
    s1_share_del = s1_share_raw.shift(max(1, delay_d)).fillna(static_s1_share)

    # Defensive bond-trend escape valve
    valve_mode = str(h.get("def_valve_mode", "Off"))
    valve_sma_d = max(20, int(h.get("def_valve_sma_days", 126)))
    valve_del = max(0, int(h.get("def_valve_delay_days", 1)))
    ief_shy_ratio = pd.Series(np.nan, index=idx, dtype=float)
    ief_shy_sma = pd.Series(np.nan, index=idx, dtype=float)

    if valve_mode == "IEF / SHY > SMA (Daily)":
        ief_shy_ratio = compute_ratio_series(prices_df, "IEF", "SHY", idx)
        ief_shy_sma = ief_shy_ratio.rolling(valve_sma_d, min_periods=min(valve_sma_d, 60)).mean()
        def_ok_raw = pd.Series(
            np.where(ief_shy_ratio.notna() & ief_shy_sma.notna(), (ief_shy_ratio > ief_shy_sma).astype(float), np.nan),
            index=idx,
        ).astype("boolean")
        def_ok_del = def_ok_raw.shift(valve_del)
    elif valve_mode == "IEF vs BIL 13612U > 0 (Monthly)":
        if "IEF" in prices_df.columns and "BIL" in prices_df.columns:
            ib_df = prices_df[["IEF", "BIL"]].dropna().sort_index()
            me_pos, _ = _get_month_end_positions(ib_df.index, day_offset=0)
            if len(me_pos) > 12:
                m_ib = ib_df.iloc[me_pos]
                m_sc = _compute_monthly_score_table(m_ib, "13612U", [1, 3, 6, 12])
                m_pass = (m_sc["IEF"] > m_sc["BIL"]) & (m_sc["IEF"] > 0.0)
                def_ok_raw = m_pass.reindex(idx).ffill().astype("boolean")
                def_ok_del = def_ok_raw.shift(max(1, valve_del))
            else:
                def_ok_raw = pd.Series(True, index=idx, dtype="boolean")
                def_ok_del = def_ok_raw.copy()
        else:
            def_ok_raw = pd.Series(True, index=idx, dtype="boolean")
            def_ok_del = def_ok_raw.copy()
    else:
        def_ok_raw = pd.Series(True, index=idx, dtype="boolean")
        def_ok_del = def_ok_raw.copy()

    # Optional HYG/IEF credit leverage throttle (monthly 13612U > 0; graceful True pre-history)
    cc_mode = str(h.get("credit_throttle_mode", "Off"))
    if cc_mode != "Off" and "HYG" in prices_df.columns and "IEF" in prices_df.columns:
        cr_pair = prices_df[["HYG", "IEF"]].dropna().sort_index()
        cr_ratio = (cr_pair["HYG"] / cr_pair["IEF"].replace(0.0, np.nan)).dropna()
        me_cr, _ = _get_month_end_positions(cr_ratio.index, day_offset=0)
        if len(me_cr) > 12:
            m_cr = cr_ratio.iloc[me_cr]
            m_cr_sc = _compute_single_series_monthly_score(m_cr, "13612U", [1, 3, 6, 12])
            m_cr_ok = (m_cr_sc > 0.0)
            credit_ok_raw = m_cr_ok.reindex(idx).ffill().fillna(True).astype("boolean")
            credit_ok_del = credit_ok_raw.shift(1).fillna(True).astype("boolean")
        else:
            credit_ok_raw = pd.Series(True, index=idx, dtype="boolean")
            credit_ok_del = credit_ok_raw.copy()
    else:
        credit_ok_raw = pd.Series(True, index=idx, dtype="boolean")
        credit_ok_del = credit_ok_raw.copy()

    # Optional VIX / VIX3M overlay
    use_vix = bool(sig_cfg.get("use_vix_overlay", False))
    vix_s = prices_df["^VIX"].reindex(idx).ffill(limit=3) if "^VIX" in prices_df.columns else pd.Series(np.nan, index=idx)
    vix3m_s = prices_df["^VIX3M"].reindex(idx).ffill(limit=3) if "^VIX3M" in prices_df.columns else pd.Series(np.nan, index=idx)
    vix_ratio_raw = (vix_s / vix3m_s.replace(0.0, np.nan)).rename("vix_ratio")
    vix_valid = vix_ratio_raw.dropna()
    vix_coverage_note = (
        f"^VIX/^VIX3M active from {vix_valid.index[0].strftime('%Y-%m-%d')} to {vix_valid.index[-1].strftime('%Y-%m-%d')}"
        if not vix_valid.empty
        else "^VIX/^VIX3M unavailable"
    )

    if use_vix and not vix_valid.empty:
        vix_inv = float(sig_cfg.get("vix_inversion_exit", 1.00))
        vix_act = str(sig_cfg.get("vix_exit_action", "Step Down One Tier"))
        vix_del_s = vix_ratio_raw.shift(max(0, int(sig_cfg.get("vix_delay_days", 1))))
        inv_raw = vix_ratio_raw > vix_inv
        inv_del = vix_del_s > vix_inv
        # Step down highest-beta sleeve (QQQ) on inversion; Force Safe steps down both
        s1_calm_raw = s1_calm_raw.where(~inv_raw.fillna(False), False)
        s1_calm_del = s1_calm_del.where(~inv_del.fillna(False), False)
        if vix_act == "Force Safe Assets":
            s2_calm_raw = s2_calm_raw.where(~inv_raw.fillna(False), False)
            s2_calm_del = s2_calm_del.where(~inv_del.fillna(False), False)

    def _classify_pair(a_s: pd.Series, b_s: pd.Series) -> pd.Series:
        out: List[Optional[str]] = []
        for a, b in zip(a_s, b_s):
            if pd.isna(a) or pd.isna(b):
                out.append(None)
            elif bool(a) and bool(b):
                out.append("Calm Bull")
            elif bool(a) or bool(b):
                out.append("Volatile Bull")
            else:
                out.append("Safe Assets")
        return pd.Series(out, index=idx, dtype="object")

    raw_regime = _classify_pair(s1_calm_raw, s2_calm_raw)
    delayed_regime = _classify_pair(s1_calm_del, s2_calm_del)

    sig_df = pd.DataFrame(
        {
            "price": px1,
            "price_s2": px2,
            "vol_s4": vol_s1,
            "vol_s2": vol_s2,
            "s1_calm_raw": s1_calm_raw,
            "s2_calm_raw": s2_calm_raw,
            "s1_calm_del": s1_calm_del,
            "s2_calm_del": s2_calm_del,
            "s1_share_raw": s1_share_raw,
            "s1_share_del": s1_share_del,
            "ief_shy_ratio": ief_shy_ratio,
            "ief_shy_sma": ief_shy_sma,
            "def_valve_ok_raw": def_ok_raw,
            "def_valve_ok_del": def_ok_del,
            "credit_ok_raw": credit_ok_raw,
            "credit_ok_del": credit_ok_del,
            "vix": vix_s,
            "vix3m": vix3m_s,
            "vix_ratio": vix_ratio_raw,
            "raw_regime": raw_regime,
            "delayed_regime": delayed_regime,
        },
        index=idx,
    )

    valid = sig_df.dropna(subset=["raw_regime"])
    basis_lbl = f"{s1_sig_t} + {s2_sig_t} (Dual-Sleeve)" if use_dual else f"{s1_sig_t} (Single-Gate)"
    diagnostics: Dict = {
        "error": None,
        "basis_label": basis_lbl,
        "engine_mode": strat_cfg["engine_mode"],
        "vol_estimator": vol_est,
        "use_vix_overlay": use_vix,
        "vix_coverage_note": vix_coverage_note,
        "_hgsa_cfg": h,
    }

    if not valid.empty:
        latest = valid.iloc[-1]
        prev = valid.iloc[-2] if len(valid) >= 2 else latest
        latest_date = valid.index[-1]
        prev_date = valid.index[-2] if len(valid) >= 2 else latest_date

        s1_st = bool(latest["s1_calm_raw"])
        s2_st = bool(latest["s2_calm_raw"])
        s1_flip = (s1_th + s1_tol) if s1_st else (s1_th - s1_tol)
        s2_flip = (s2_th + s2_tol) if s2_st else (s2_th - s2_tol)

        del_valid = sig_df.dropna(subset=["delayed_regime"])
        curr_del_reg = str(del_valid["delayed_regime"].iloc[-1]) if not del_valid.empty else str(latest["raw_regime"])
        d_row = del_valid.iloc[-1] if not del_valid.empty else latest

        s1_del_b = bool(d_row["s1_calm_del"]) if pd.notna(d_row["s1_calm_del"]) else s1_st
        s2_del_b = bool(d_row["s2_calm_del"]) if pd.notna(d_row["s2_calm_del"]) else s2_st
        s1_sh_del = float(d_row["s1_share_del"]) if pd.notna(d_row["s1_share_del"]) else static_s1_share
        dv_del_b = bool(d_row["def_valve_ok_del"]) if pd.notna(d_row["def_valve_ok_del"]) else True
        cr_del_b = bool(d_row["credit_ok_del"]) if pd.notna(d_row["credit_ok_del"]) else True

        _, tgt_w_today, risk_on_f = _resolve_hgsa_target_weights(
            s1_calm=s1_del_b,
            s2_calm=s2_del_b,
            s1_inv_share=s1_sh_del,
            def_valve_ok=dv_del_b,
            credit_ok=cr_del_b,
            hgsa_cfg=h,
            available_cols=set(prices_df.columns),
        )

        regime_start_date = del_valid.index[-1] if not del_valid.empty else latest_date
        if not del_valid.empty:
            for idx_pos in range(len(del_valid) - 1, -1, -1):
                if del_valid["delayed_regime"].iloc[idx_pos] == curr_del_reg:
                    regime_start_date = del_valid.index[idx_pos]
                else:
                    break
        days_in_regime = int((latest_date - regime_start_date).days)

        diagnostics.update(
            {
                "latest_date": latest_date,
                "prev_date": prev_date,
                "latest_price": float(latest["price"]),
                "latest_vol_s4": float(latest["vol_s4"]) if pd.notna(latest["vol_s4"]) else np.nan,
                "latest_vol_s2": float(latest["vol_s2"]) if pd.notna(latest["vol_s2"]) else np.nan,
                "latest_vix": float(latest["vix"]) if pd.notna(latest["vix"]) else np.nan,
                "latest_vix3m": float(latest["vix3m"]) if pd.notna(latest["vix3m"]) else np.nan,
                "latest_vix_ratio": float(latest["vix_ratio"]) if pd.notna(latest["vix_ratio"]) else np.nan,
                "s4_state": s1_st,
                "s4_flip_vol": float(s1_flip),
                "s4_buffer": float(s1_flip - float(latest["vol_s4"])) if pd.notna(latest["vol_s4"]) else np.nan,
                "s2_state": s2_st,
                "s2_flip_vol": float(s2_flip),
                "s2_buffer": float(s2_flip - float(latest["vol_s2"])) if pd.notna(latest["vol_s2"]) else np.nan,
                "hgsa_s1_calm_del": s1_del_b,
                "hgsa_s2_calm_del": s2_del_b,
                "hgsa_s1_share_pct": round(s1_sh_del * 100.0, 1),
                "hgsa_def_valve_mode": valve_mode,
                "hgsa_def_valve_ok": dv_del_b,
                "hgsa_credit_throttle_mode": cc_mode,
                "hgsa_credit_ok": cr_del_b,
                "use_ief_shy_router": valve_mode == "IEF / SHY > SMA (Daily)",
                "latest_ief_shy_ratio": float(latest["ief_shy_ratio"]) if pd.notna(latest["ief_shy_ratio"]) else np.nan,
                "latest_ief_shy_sma": float(latest["ief_shy_sma"]) if pd.notna(latest["ief_shy_sma"]) else np.nan,
                "ief_shy_pass_raw": bool(latest["def_valve_ok_raw"]) if pd.notna(latest["def_valve_ok_raw"]) else None,
                "ief_shy_pass_delayed": dv_del_b,
                "target_weights_today": tgt_w_today,
                "active_holdings_str": _format_holdings_str(tgt_w_today),
                "mm_delayed_w_latest": risk_on_f,
                "mm_raw_w_latest": risk_on_f,
                "raw_regime_latest": str(latest["raw_regime"]),
                "raw_regime_prev": str(prev["raw_regime"]),
                "delayed_regime_latest": curr_del_reg,
                "regime_start_date": regime_start_date,
                "days_in_regime": days_in_regime,
            }
        )

    return sig_df, diagnostics


def run_hgsa_backtest(
    prices_df: pd.DataFrame,
    strat_cfg: Dict,
    rf_annual: float = 0.03,
    include_sleeves: bool = True,
) -> Dict:
    """Full daily-close simulation for Adaptive Dual-Sleeve Vol Switch (HGS-A)."""
    sig_df, diagnostics = evaluate_hgsa_signals(prices_df, strat_cfg)
    if diagnostics.get("error"):
        return {"error": diagnostics["error"]}

    h = diagnostics["_hgsa_cfg"]
    bt_cfg = strat_cfg["backtest"]
    bench_raw = bt_cfg.get("benchmark_ticker", "SPY")
    bench_weights, _ = parse_benchmark_spec(bench_raw)

    exec_tickers = {h["sleeve1_ticker"], h["sleeve2_ticker"]}
    for grp in ("risk_on_ballast", "safe_primary", "safe_rate_shock"):
        for r in h.get(grp, []):
            t = str(r.get("ticker", "")).strip().upper()
            if t and float(r.get("weight", 0.0)) > 0:
                exec_tickers.add(t)
    if str(h.get("credit_throttle_mode", "Off")) != "Off":
        for k in ("sleeve1_2x_ticker", "sleeve2_2x_ticker"):
            if h.get(k) in prices_df.columns:
                exec_tickers.add(h[k])

    missing = [t for t in sorted(exec_tickers) if t not in prices_df.columns]
    if missing:
        return {
            "error": (
                f"Missing HGS-Adaptive ETF price data for: {', '.join(missing)}. "
                "Run `python build_sim_csvs.py --hgsa-only --keep-existing`."
            )
        }

    cols_needed = sorted(exec_tickers)
    for bt_tkr in bench_weights.keys():
        if bt_tkr in prices_df.columns and bt_tkr not in cols_needed:
            cols_needed.append(bt_tkr)

    valid_prices = prices_df[cols_needed].dropna()
    valid_signals = sig_df.dropna(subset=["delayed_regime", "def_valve_ok_del"])
    common_idx = valid_prices.index.intersection(valid_signals.index)
    if len(common_idx) < 20:
        return {"error": "Not enough overlapping trading days across HGS-Adaptive ETFs and signal history."}

    req_start = pd.Timestamp(bt_cfg["start_date"])
    req_end = pd.Timestamp(bt_cfg["end_date"])
    sim_idx = common_idx[(common_idx >= req_start) & (common_idx <= req_end)]
    if len(sim_idx) < 20:
        sim_idx = common_idx

    valve_tag = f" | Valve: {h['def_valve_mode']}" if h["def_valve_mode"] != "Off" else ""
    cc_tag = f" | Throttle: {h['credit_throttle_mode']}" if h["credit_throttle_mode"] != "Off" else ""
    clamped_note = (
        f"HGS-Adaptive Backtest: {sim_idx[0].date()} to {sim_idx[-1].date()} "
        f"(earliest overlap: {common_idx[0].date()}; basis: {diagnostics['basis_label']}; "
        f"estimator: {diagnostics['vol_estimator']}; eq weights: {h['equity_weight_mode']}{valve_tag}{cc_tag})."
    )

    sim_prices = valid_prices.loc[sim_idx]
    asset_rets = sim_prices.pct_change().fillna(0.0)
    sig_slice = valid_signals.loc[sim_idx]
    avail_cols = set(sim_prices.columns)

    trading_freq = bt_cfg.get("trading_frequency", "Daily")
    weekly_offset = int(bt_cfg.get("weekly_offset", 4))
    rebalance_policy = bt_cfg.get("rebalance_policy", "Custom Drift Band")
    drift_band_pct = float(bt_cfg.get("drift_band_pct", 5.0))
    drift_thresh = max(0.5, drift_band_pct) / 100.0

    daily_drag_factor = (1.0 - max(0.0, float(bt_cfg.get("annual_drag_pct", 0.05))) / 100.0) ** (1.0 / 252.0)
    base_cost_rate = max(0.0, float(bt_cfg.get("trading_cost_pct", 0.10))) / 100.0
    use_crisis_slip = bool(bt_cfg.get("use_crisis_slippage", True))
    crisis_extra_rate = max(0.0, float(bt_cfg.get("crisis_slippage_extra_pct", 0.15))) / 100.0
    crisis_vol_trigger = float(bt_cfg.get("crisis_vol_trigger_pct", 30.0))

    start_val = float(bt_cfg.get("starting_value", 10000.0))
    rec_cf = float(bt_cfg.get("recurring_cashflow", 0.0))
    rec_freq = bt_cfg.get("recurring_frequency", "Monthly")

    one_time_map: Dict[pd.Timestamp, float] = {}
    for cf_item in bt_cfg.get("one_time_cashflows", []):
        try:
            cf_dt = pd.Timestamp(cf_item["date"])
            cf_amt = float(cf_item["amount"])
            later = sim_idx[sim_idx >= cf_dt]
            if len(later) > 0 and abs(cf_amt) > 0:
                one_time_map[later[0]] = one_time_map.get(later[0], 0.0) + cf_amt
        except Exception:
            continue

    n = len(sim_idx)
    unit_nav = np.ones(n, dtype=float)
    port_val = np.zeros(n, dtype=float)
    total_contrib = np.zeros(n, dtype=float)
    active_regimes: List[str] = [""] * n
    risk_on_hist = np.zeros(n, dtype=float)

    s1_arr = sig_slice["s1_calm_del"].astype(bool).to_numpy()
    s2_arr = sig_slice["s2_calm_del"].astype(bool).to_numpy()
    sh_arr = sig_slice["s1_share_del"].to_numpy(dtype=float)
    dv_arr = sig_slice["def_valve_ok_del"].astype(bool).to_numpy()
    cr_arr = sig_slice["credit_ok_del"].astype(bool).to_numpy()
    vol1_arr = sig_slice["vol_s4"].to_numpy(dtype=float)
    vol2_arr = sig_slice["vol_s2"].to_numpy(dtype=float)
    vix_arr = sig_slice["vix"].to_numpy(dtype=float)

    weekly_trade_flags = np.zeros(n, dtype=bool)
    if trading_freq == "Weekly":
        for i in range(n):
            curr_d = sim_idx[i]
            if curr_d.weekday() == weekly_offset:
                weekly_trade_flags[i] = True
            elif i < n - 1:
                next_d = sim_idx[i + 1]
                if next_d.isocalendar().week != curr_d.isocalendar().week and curr_d.weekday() < weekly_offset:
                    weekly_trade_flags[i] = True

    def _day_cost_rate(idx_i: int) -> Tuple[float, bool]:
        if not use_crisis_slip:
            return base_cost_rate, False
        prev_i = max(0, idx_i - 1)
        in_crisis = (
            (np.isfinite(vol1_arr[prev_i]) and vol1_arr[prev_i] > crisis_vol_trigger)
            or (np.isfinite(vol2_arr[prev_i]) and vol2_arr[prev_i] > crisis_vol_trigger)
            or (np.isfinite(vix_arr[prev_i]) and vix_arr[prev_i] > 25.0)
        )
        return (base_cost_rate + crisis_extra_rate, True) if in_crisis else (base_cost_rate, False)

    curr_state = (bool(s1_arr[0]), bool(s2_arr[0]), bool(dv_arr[0]), bool(cr_arr[0]))
    current_regime, weights, curr_eq_f = _resolve_hgsa_target_weights(
        curr_state[0], curr_state[1], float(sh_arr[0]), curr_state[2], curr_state[3], h, avail_cols
    )
    curr_target_ref = dict(weights)

    port_val[0] = start_val
    total_contrib[0] = start_val
    active_regimes[0] = current_regime
    risk_on_hist[0] = curr_eq_f
    last_reb_date = sim_idx[0]

    trade_records: List[Dict] = []
    period_start_idx = 0
    total_switches = 0
    total_rebalances = 0
    crisis_trade_events = 0
    total_turnover = 0.0
    total_cost_paid_turnover = 0.0

    for i in range(1, n):
        # Capture prior-close (t-1) weights before day t returns for strict t+1 drift check
        prev_close_weights = dict(weights)
        prev_ts = sim_idx[i - 1]
        curr_ts = sim_idx[i]
        row_ret = asset_rets.iloc[i]

        day_ret = sum(weights.get(t, 0.0) * float(row_ret.get(t, 0.0)) for t in weights)
        unit_nav[i] = max(1e-9, unit_nav[i - 1] * (1.0 + day_ret) * daily_drag_factor)
        port_val[i] = max(0.0, port_val[i - 1] * (1.0 + day_ret) * daily_drag_factor)
        total_contrib[i] = total_contrib[i - 1]

        denom = 1.0 + day_ret
        if denom > 0:
            weights = {t: w * (1.0 + float(row_ret.get(t, 0.0))) / denom for t, w in weights.items()}

        cf_today = 0.0
        if rec_cf != 0.0 and _is_recurring_cashflow_day(prev_ts, curr_ts, rec_freq):
            cf_today += rec_cf
        if curr_ts in one_time_map:
            cf_today += one_time_map[curr_ts]
        if cf_today != 0.0:
            port_val[i] = max(0.0, port_val[i] + cf_today)
            total_contrib[i] += cf_today

        can_switch = (trading_freq == "Daily") or bool(weekly_trade_flags[i])
        eff_cost, is_crisis_day = _day_cost_rate(i)

        next_state = (bool(s1_arr[i]), bool(s2_arr[i]), bool(dv_arr[i]), bool(cr_arr[i]))
        next_regime, live_target_w, next_eq_f = _resolve_hgsa_target_weights(
            next_state[0], next_state[1], float(sh_arr[i]), next_state[2], next_state[3], h, avail_cols
        )

        state_changed = next_state != curr_state
        mix_material_change = any(
            abs(live_target_w.get(t, 0.0) - curr_target_ref.get(t, 0.0)) > 0.015
            for t in (set(live_target_w.keys()) | set(curr_target_ref.keys()))
        )
        switched = can_switch and state_changed and mix_material_change

        if switched:
            period_ret = (unit_nav[i] / unit_nav[period_start_idx]) - 1.0
            trade_records.append(
                {
                    "Start Date": sim_idx[period_start_idx].strftime("%Y-%m-%d"),
                    "End Date": curr_ts.strftime("%Y-%m-%d"),
                    "Days": int((curr_ts - sim_idx[period_start_idx]).days),
                    "Regime": current_regime,
                    "Holdings": _format_holdings_str(curr_target_ref),
                    "Period Return (%)": round(period_ret * 100.0, 2),
                }
            )
            period_start_idx = i

            all_t = set(weights.keys()) | set(live_target_w.keys())
            turnover = sum(abs(live_target_w.get(t, 0.0) - weights.get(t, 0.0)) for t in all_t)
            total_turnover += turnover
            total_cost_paid_turnover += turnover * eff_cost
            if is_crisis_day:
                crisis_trade_events += 1
            slip_factor = max(0.0, 1.0 - turnover * eff_cost)
            unit_nav[i] *= slip_factor
            port_val[i] *= slip_factor

            curr_state = next_state
            current_regime = next_regime
            curr_eq_f = next_eq_f
            weights = dict(live_target_w)
            curr_target_ref = dict(live_target_w)
            last_reb_date = curr_ts
            total_switches += 1
        else:
            # Intra-regime rebalancing compares prior-close (t-1) held weights against lagged inverse-vol target
            # so drift triggers strictly on close t-1 and executes on session t (strict t+1 parity with live SOP)
            target_w = (
                live_target_w
                if rebalance_policy in ("Custom Drift Band", "5% Drift Band", "Switch + 90-Day Quarterly", "Daily")
                else curr_target_ref
            )
            do_reb = False
            if rebalance_policy == "Daily":
                do_reb = True
            elif rebalance_policy == "Switch + 90-Day Quarterly":
                do_reb = (curr_ts - last_reb_date).days >= 90
            elif rebalance_policy in ("Custom Drift Band", "5% Drift Band"):
                _, prev_target_w, _ = _resolve_hgsa_target_weights(
                    curr_state[0], curr_state[1], float(sh_arr[i]), curr_state[2], curr_state[3], h, avail_cols
                )
                all_t = set(prev_close_weights.keys()) | set(prev_target_w.keys())
                do_reb = max(abs(prev_close_weights.get(t, 0.0) - prev_target_w.get(t, 0.0)) for t in all_t) >= drift_thresh

            if do_reb:
                all_t = set(weights.keys()) | set(target_w.keys())
                turnover = sum(abs(target_w.get(t, 0.0) - weights.get(t, 0.0)) for t in all_t)
                if turnover > 1e-4:
                    total_turnover += turnover
                    total_cost_paid_turnover += turnover * eff_cost
                    if is_crisis_day:
                        crisis_trade_events += 1
                    slip_factor = max(0.0, 1.0 - turnover * eff_cost)
                    unit_nav[i] *= slip_factor
                    port_val[i] *= slip_factor
                    weights = dict(target_w)
                    curr_target_ref = dict(target_w)
                    last_reb_date = curr_ts
                    total_rebalances += 1

        active_regimes[i] = current_regime
        risk_on_hist[i] = curr_eq_f

    period_ret = (unit_nav[-1] / unit_nav[period_start_idx]) - 1.0
    trade_records.append(
        {
            "Start Date": sim_idx[period_start_idx].strftime("%Y-%m-%d"),
            "End Date": sim_idx[-1].strftime("%Y-%m-%d"),
            "Days": int((sim_idx[-1] - sim_idx[period_start_idx]).days),
            "Regime": current_regime,
            "Holdings": _format_holdings_str(curr_target_ref),
            "Period Return (%)": round(period_ret * 100.0, 2),
        }
    )

    unit_nav_series = pd.Series(unit_nav, index=sim_idx, name="Strategy")
    port_val_series = pd.Series(port_val, index=sim_idx, name="Portfolio Value")
    contrib_series = pd.Series(total_contrib, index=sim_idx, name="Total Contributed")
    regime_series = pd.Series(active_regimes, index=sim_idx, name="Regime")
    risk_on_series = pd.Series(risk_on_hist * 100.0, index=sim_idx, name="Risk-On Weight (%)")

    bench_nav, bench_ticker = _build_benchmark_nav(sim_prices, bench_raw)
    bench_val = (bench_nav * start_val) if bench_nav is not None else None

    sleeve_navs: Dict[str, pd.Series] = {}
    sleeve_stats: Dict[str, Dict] = {}
    if include_sleeves:
        _, calm_ref, _ = _resolve_hgsa_target_weights(True, True, 40.0 / 70.0, True, True, h, avail_cols)
        _, safe_ref, _ = _resolve_hgsa_target_weights(False, False, 0.5, True, True, h, avail_cols)
        for reg_name, ref_w in [("Calm Bull", calm_ref), ("Safe Assets", safe_ref)]:
            if ref_w:
                s_nav = _simulate_static_sleeve(
                    asset_rets,
                    ref_w,
                    rebalance_policy,
                    drift_band_pct,
                    float(bt_cfg.get("annual_drag_pct", 0.05)),
                    float(bt_cfg.get("trading_cost_pct", 0.10)),
                )
                sleeve_navs[reg_name] = s_nav
                sleeve_stats[reg_name] = compute_performance_stats(s_nav, bench_nav, rf_annual)

    strat_stats = compute_performance_stats(unit_nav_series, bench_nav, rf_annual)
    bench_stats = compute_performance_stats(bench_nav, bench_nav, rf_annual) if bench_nav is not None else {}

    years = max((sim_idx[-1] - sim_idx[0]).days / 365.25, 1.0 / 252.0)
    dd_series = ((unit_nav_series / unit_nav_series.cummax()) - 1.0) * 100.0

    equity_df = pd.DataFrame(
        {
            "Portfolio Value": port_val_series,
            "Unit NAV": unit_nav_series * start_val,
            "Total Contributed": contrib_series,
            "Drawdown (%)": dd_series,
            "Regime": regime_series,
            "Risk-On Weight (%)": risk_on_series,
        },
        index=sim_idx,
    )
    if bench_val is not None:
        equity_df[f"Benchmark ({bench_ticker})"] = bench_val
    for reg_name, s_nav in sleeve_navs.items():
        equity_df[reg_name] = s_nav * start_val

    annual_df = (
        compute_annual_returns_table(unit_nav_series, bench_nav, sleeve_navs, f"Benchmark ({bench_ticker})")
        if include_sleeves
        else pd.DataFrame()
    )

    reg_counts = regime_series.value_counts(normalize=True) * 100.0
    time_in_regime = {r: float(reg_counts.get(r, 0.0)) for r in ["Calm Bull", "Volatile Bull", "Safe Assets"]}
    eff_avg_bps = (total_cost_paid_turnover / total_turnover) * 10000.0 if total_turnover > 0 else base_cost_rate * 10000.0

    return {
        "error": None,
        "clamped_note": clamped_note,
        "equity_df": equity_df,
        "signals_df": sig_df,
        "diagnostics": diagnostics,
        "strategy_stats": strat_stats,
        "benchmark_stats": bench_stats,
        "benchmark_ticker": bench_ticker,
        "sleeve_stats": sleeve_stats,
        "annual_df": annual_df,
        "trade_log": pd.DataFrame(trade_records).iloc[::-1].reset_index(drop=True),
        "total_switches": total_switches,
        "switches_per_year": total_switches / years,
        "total_rebalances": total_rebalances,
        "crisis_trade_events": crisis_trade_events,
        "effective_avg_slippage_bps": eff_avg_bps,
        "annual_turnover_pct": (total_turnover / years) * 100.0,
        "time_in_regime": time_in_regime,
        "avg_risk_on_pct": float(risk_on_series.mean()),
        "ending_value": float(port_val_series.iloc[-1]),
        "total_contributed": float(contrib_series.iloc[-1]),
    }


# =============================================================================
# UNIFIED SIGNAL EVALUATION ENGINE (ALL VOL MODES + HGS-ADAPTIVE + HAA)
# =============================================================================
def evaluate_civ_rbe_signals(
    prices_df: pd.DataFrame, strat_cfg: Dict
) -> Tuple[pd.DataFrame, Dict]:
    """Compute per-sleeve dual-speed continuous inverse-vol weights, PULS floor routing, and drift-band execution."""
    c = deep_merge_defaults(_base_civ_rbe_defaults(), strat_cfg.get("civ_rbe", {}) or {})
    sleeves = [
        r for r in c["risk_sleeves"]
        if str(r.get("ticker", "")).strip() and float(r.get("prior_weight", 0.0)) > 0
    ]
    if not sleeves:
        return pd.DataFrame(), {"error": "CIV-RBE requires at least one risk sleeve with positive prior weight."}

    risk_tickers = [str(r["ticker"]).strip().upper() for r in sleeves]
    def_tkr = str(c["defensive_ticker"]).strip().upper() or "PULS"
    all_cols = list(dict.fromkeys(risk_tickers + [def_tkr]))

    missing = [t for t in all_cols if t not in prices_df.columns or prices_df[t].dropna().empty]
    if missing:
        return pd.DataFrame(), {"error": f"Missing CIV-RBE price data for: {', '.join(missing)}."}

    sub_px = prices_df[all_cols].dropna().sort_index()
    if len(sub_px) < int(c["slow_window"]) + 5:
        return pd.DataFrame(), {"error": "Not enough overlapping trading days for CIV-RBE slow volatility window."}

    idx = sub_px.index
    rets = sub_px.pct_change().fillna(0.0)

    tot_prior = sum(float(r["prior_weight"]) for r in sleeves)
    priors = {
        str(r["ticker"]).strip().upper(): float(r["prior_weight"]) / tot_prior
        for r in sleeves
    }

    fast_w = int(c["fast_window"])
    slow_w = int(c["slow_window"])
    fast_mult = float(c["fast_multiplier"])
    vol_floor = float(c["vol_floor"]) / 100.0
    tgt_vol = float(c["target_vol"]) / 100.0
    max_gross = float(c["max_gross_leverage"])
    min_cash = float(c["min_cash_weight_pct"]) / 100.0
    drift_band = float(c["drift_band_pct"]) / 100.0

    vol_fast = (rets[risk_tickers].rolling(fast_w, min_periods=fast_w).std(ddof=1) * np.sqrt(252.0)).shift(1)
    vol_slow = (rets[risk_tickers].rolling(slow_w, min_periods=slow_w).std(ddof=1) * np.sqrt(252.0)).shift(1)
    eff_vol = np.maximum(vol_slow, fast_mult * vol_fast).clip(lower=vol_floor)

    raw_w = pd.DataFrame(0.0, index=idx, columns=risk_tickers, dtype=float)
    for t in risk_tickers:
        raw_w[t] = priors[t] * (tgt_vol / eff_vol[t])
    raw_w = raw_w.bfill().fillna(0.0)

    gross_risk = raw_w.sum(axis=1)
    scale = np.minimum(1.0, max_gross / gross_risk.replace(0.0, np.nan)).fillna(1.0)
    target_w = pd.DataFrame(0.0, index=idx, columns=all_cols, dtype=float)
    target_w[risk_tickers] = raw_w.mul(scale, axis=0)
    target_w[def_tkr] = np.maximum(min_cash, 1.0 - target_w[risk_tickers].sum(axis=1))

    tot_alloc = target_w.sum(axis=1)
    cap_tot = max_gross + min_cash
    over = tot_alloc > cap_tot
    if over.any():
        target_w.loc[over] = target_w.loc[over].div(tot_alloc[over], axis=0) * cap_tot

    exec_w = pd.DataFrame(0.0, index=idx, columns=all_cols, dtype=float)
    prev_w = target_w.iloc[0].copy()
    exec_w.iloc[0] = prev_w
    for i in range(1, len(idx)):
        des = target_w.iloc[i]
        if (des - prev_w).abs().max() >= drift_band:
            prev_w = des.copy()
        exec_w.iloc[i] = prev_w

    risk_sum_s = exec_w[risk_tickers].sum(axis=1)
    port_vol_proxy = (eff_vol * exec_w[risk_tickers]).sum(axis=1) * 100.0
    regime_s = pd.Series(
        np.where(risk_sum_s > 0.25, "Calm Bull", "Safe Assets"),
        index=idx,
        dtype="object",
    )

    sig_df = pd.DataFrame(
        {
            "price": sub_px[risk_tickers[0]],
            "vol_s4": port_vol_proxy,
            "vol_mm": port_vol_proxy,
            "mm_unfiltered_w": target_w[risk_tickers].sum(axis=1).clip(0.0, 1.0),
            "mm_raw_w": target_w[risk_tickers].sum(axis=1).clip(0.0, 1.0),
            "mm_delayed_w": risk_sum_s.clip(0.0, 1.0),
            "raw_regime": regime_s,
            "delayed_regime": regime_s,
        },
        index=idx,
    )

    latest_w = {t: float(exec_w[t].iloc[-1]) for t in all_cols if float(exec_w[t].iloc[-1]) > 1e-6}
    latest_date = idx[-1]
    prev_date = idx[-2] if len(idx) >= 2 else latest_date

    diagnostics = {
        "error": None,
        "basis_label": f"CIV-RBE ({', '.join(risk_tickers)} -> {def_tkr})",
        "engine_mode": strat_cfg["engine_mode"],
        "vol_estimator": f"Dual-Speed Max({fast_w}d*{fast_mult:.2f}, {slow_w}d)",
        "use_vix_overlay": False,
        "vix_coverage_note": "",
        "latest_date": latest_date,
        "prev_date": prev_date,
        "latest_price": float(sub_px[risk_tickers[0]].iloc[-1]),
        "latest_vol_s4": float(port_vol_proxy.iloc[-1]),
        "latest_vol_mm": float(port_vol_proxy.iloc[-1]),
        "s4_state": bool(risk_sum_s.iloc[-1] > 0.25),
        "s4_flip_vol": float(c["target_vol"]),
        "s4_buffer": float(c["target_vol"]) - float(port_vol_proxy.iloc[-1]),
        "mm_unfiltered_w_latest": float(target_w[risk_tickers].sum(axis=1).iloc[-1]),
        "mm_raw_w_latest": float(target_w[risk_tickers].sum(axis=1).iloc[-1]),
        "mm_delayed_w_latest": float(risk_sum_s.iloc[-1]),
        "target_weights_today": latest_w,
        "active_holdings_str": _format_holdings_str(latest_w),
        "raw_regime_latest": str(regime_s.iloc[-1]),
        "raw_regime_prev": str(regime_s.iloc[-2]) if len(idx) >= 2 else str(regime_s.iloc[-1]),
        "delayed_regime_latest": str(regime_s.iloc[-1]),
        "regime_start_date": latest_date,
        "days_in_regime": 1,
        "_civ_exec_weights": exec_w,
        "_civ_port_vol": port_vol_proxy,
        "_civ_risk_tickers": risk_tickers,
        "_civ_cfg": c,
    }
    return sig_df, diagnostics


def run_civ_rbe_backtest(
    prices_df: pd.DataFrame,
    strat_cfg: Dict,
    rf_annual: float = 0.03,
    include_sleeves: bool = True,
) -> Dict:
    """Full daily-close simulation for Continuous Inverse-Vol Risk Budgeter (CIV-RBE)."""
    sig_df, diagnostics = evaluate_civ_rbe_signals(prices_df, strat_cfg)
    if diagnostics.get("error"):
        return {"error": diagnostics["error"]}

    c = diagnostics["_civ_cfg"]
    exec_w_full: pd.DataFrame = diagnostics["_civ_exec_weights"]
    port_vol_full: pd.Series = diagnostics["_civ_port_vol"]
    risk_tickers: List[str] = diagnostics["_civ_risk_tickers"]

    bt_cfg = strat_cfg["backtest"]
    bench_raw = bt_cfg.get("benchmark_ticker", "60% SPY, 40% IEF")
    bench_weights, _ = parse_benchmark_spec(bench_raw)

    cols_needed = list(exec_w_full.columns)
    for bt_tkr in bench_weights.keys():
        if bt_tkr in prices_df.columns and bt_tkr not in cols_needed:
            cols_needed.append(bt_tkr)

    valid_prices = prices_df[cols_needed].dropna()
    common_idx = valid_prices.index.intersection(exec_w_full.index)
    if len(common_idx) < 20:
        return {"error": "Not enough overlapping trading days for CIV-RBE backtest."}

    req_start = pd.Timestamp(bt_cfg["start_date"])
    req_end = pd.Timestamp(bt_cfg["end_date"])
    sim_idx = common_idx[(common_idx >= req_start) & (common_idx <= req_end)]
    if len(sim_idx) < 20:
        sim_idx = common_idx

    sim_prices = valid_prices.loc[sim_idx]
    asset_rets = sim_prices[list(exec_w_full.columns)].pct_change().fillna(0.0)
    w_df = exec_w_full.loc[sim_idx]
    vol_arr = port_vol_full.loc[sim_idx].to_numpy(dtype=float)

    daily_drag_factor = (1.0 - max(0.0, float(bt_cfg.get("annual_drag_pct", 0.05))) / 100.0) ** (1.0 / 252.0)
    base_cost_rate = max(0.0, float(bt_cfg.get("trading_cost_pct", 0.08))) / 100.0
    use_crisis_slip = bool(bt_cfg.get("use_crisis_slippage", True))
    crisis_extra_rate = max(0.0, float(bt_cfg.get("crisis_slippage_extra_pct", 0.15))) / 100.0
    crisis_vol_trigger = float(bt_cfg.get("crisis_vol_trigger_pct", 30.0))
    start_val = float(bt_cfg.get("starting_value", 10000.0))

    n = len(sim_idx)
    unit_nav = np.ones(n, dtype=float)
    port_val = np.zeros(n, dtype=float)
    total_contrib = np.full(n, start_val, dtype=float)
    port_val[0] = start_val

    total_switches = 0
    crisis_trade_events = 0
    total_turnover = 0.0
    total_cost_paid = 0.0
    trade_records: List[Dict] = []
    period_start_idx = 0

    for i in range(1, n):
        w_prev = w_df.iloc[i - 1]
        w_curr = w_df.iloc[i]
        day_ret = float((w_prev * asset_rets.iloc[i]).sum())
        unit_nav[i] = max(1e-9, unit_nav[i - 1] * (1.0 + day_ret) * daily_drag_factor)
        port_val[i] = max(0.0, port_val[i - 1] * (1.0 + day_ret) * daily_drag_factor)

        turn = float((w_curr - w_prev).abs().sum())
        if turn > 1e-4:
            in_crisis = use_crisis_slip and np.isfinite(vol_arr[i]) and (vol_arr[i] > crisis_vol_trigger)
            eff_c = base_cost_rate + (crisis_extra_rate if in_crisis else 0.0)
            if in_crisis:
                crisis_trade_events += 1
            total_turnover += turn
            total_cost_paid += turn * eff_c
            slip = max(0.0, 1.0 - turn * eff_c)
            unit_nav[i] *= slip
            port_val[i] *= slip
            total_switches += 1

            period_ret = (unit_nav[i] / unit_nav[period_start_idx]) - 1.0
            trade_records.append(
                {
                    "Start Date": sim_idx[period_start_idx].strftime("%Y-%m-%d"),
                    "End Date": sim_idx[i].strftime("%Y-%m-%d"),
                    "Days": int((sim_idx[i] - sim_idx[period_start_idx]).days),
                    "Regime": f"Risk {w_prev[risk_tickers].sum() * 100.0:.0f}%",
                    "Holdings": _format_holdings_str(w_prev.to_dict()),
                    "Period Return (%)": round(period_ret * 100.0, 2),
                }
            )
            period_start_idx = i

    unit_nav_s = pd.Series(unit_nav, index=sim_idx, name="Strategy")
    port_val_s = pd.Series(port_val, index=sim_idx, name="Portfolio Value")
    risk_on_s = w_df[risk_tickers].sum(axis=1) * 100.0
    regime_s = pd.Series(np.where(risk_on_s > 25.0, "Calm Bull", "Safe Assets"), index=sim_idx, name="Regime")

    bench_nav, bench_ticker = _build_benchmark_nav(sim_prices, bench_raw)
    strat_stats = compute_performance_stats(unit_nav_s, bench_nav, rf_annual)
    bench_stats = compute_performance_stats(bench_nav, bench_nav, rf_annual) if bench_nav is not None else {}

    years = max((sim_idx[-1] - sim_idx[0]).days / 365.25, 1.0 / 252.0)
    dd_series = ((unit_nav_s / unit_nav_s.cummax()) - 1.0) * 100.0

    equity_df = pd.DataFrame(
        {
            "Portfolio Value": port_val_s,
            "Unit NAV": unit_nav_s * start_val,
            "Total Contributed": pd.Series(total_contrib, index=sim_idx),
            "Drawdown (%)": dd_series,
            "Regime": regime_s,
            "Risk-On Weight (%)": risk_on_s,
        },
        index=sim_idx,
    )
    if bench_nav is not None:
        equity_df[f"Benchmark ({bench_ticker})"] = bench_nav * start_val

    annual_df = (
        compute_annual_returns_table(unit_nav_s, bench_nav, {}, f"Benchmark ({bench_ticker})")
        if include_sleeves
        else pd.DataFrame()
    )

    return {
        "error": None,
        "clamped_note": (
            f"CIV-RBE Backtest: {sim_idx[0].date()} to {sim_idx[-1].date()} | "
            f"Target Vol: {c['target_vol']:.1f}% | Max Gross: {c['max_gross_leverage']:.2f}x | "
            f"Drift Band: {c['drift_band_pct']:.1f}%."
        ),
        "equity_df": equity_df,
        "signals_df": sig_df,
        "diagnostics": diagnostics,
        "strategy_stats": strat_stats,
        "benchmark_stats": bench_stats,
        "benchmark_ticker": bench_ticker,
        "sleeve_stats": {},
        "annual_df": annual_df,
        "trade_log": pd.DataFrame(trade_records).iloc[::-1].reset_index(drop=True),
        "total_switches": total_switches,
        "switches_per_year": total_switches / years,
        "total_rebalances": total_switches,
        "crisis_trade_events": crisis_trade_events,
        "effective_avg_slippage_bps": (total_cost_paid / total_turnover) * 10000.0 if total_turnover > 0 else base_cost_rate * 10000.0,
        "annual_turnover_pct": (total_turnover / years) * 100.0,
        "time_in_regime": {"Calm Bull": float((risk_on_s > 25.0).mean() * 100.0), "Safe Assets": float((risk_on_s <= 25.0).mean() * 100.0)},
        "avg_risk_on_pct": float(risk_on_s.mean()),
        "ending_value": float(port_val_s.iloc[-1]),
        "total_contributed": float(start_val),
    }


def evaluate_signals(
    prices_df: pd.DataFrame, strat_cfg: Dict
) -> Tuple[pd.DataFrame, Dict]:
    """Compute signal histories, regimes/weights, VIX term structure, and live diagnostics."""
    engine_mode = strat_cfg.get("engine_mode", ENGINE_MODES[0])
    if is_haa_mode(engine_mode):
        return evaluate_haa_signals(prices_df, strat_cfg)
    if is_hgsa_mode(engine_mode):
        return evaluate_hgsa_signals(prices_df, strat_cfg)
    if is_civ_rbe_mode(engine_mode):
        return evaluate_civ_rbe_signals(prices_df, strat_cfg)
    if is_disc172_mode(engine_mode):
        from disc172_engine import evaluate_disc172_signals
        return evaluate_disc172_signals(prices_df, strat_cfg)
    if is_v106_mode(engine_mode):
        from config_data import get_cached_volumes_for_tickers
        from v106_engine import V106_ALL_39_TICKERS, evaluate_v106_signals
        vol_df = get_cached_volumes_for_tickers(
            V106_ALL_39_TICKERS,
            index=prices_df.index,
            use_total_return=bool(strat_cfg.get("use_total_return", True)),
        )
        return evaluate_v106_signals(prices_df, strat_cfg, volume_df=vol_df)

    px, basis_label, err = build_signal_series(prices_df, strat_cfg)
    if err or px.empty:
        return pd.DataFrame(), {"error": err or "Empty signal series."}

    sig_cfg = strat_cfg["signals"]
    vol_estimator = strat_cfg.get("vol_estimator", VOL_ESTIMATOR_OPTIONS[0])
    active_regs = get_active_regimes(engine_mode)
    daily_ret = px.pct_change()

    s0_days = max(5, int(sig_cfg.get("s0_vol_days", 20)))
    s1_days = max(10, int(sig_cfg.get("s1_ema_days", 100)))
    s2_days = max(5, int(sig_cfg.get("s2_vol_days", 20)))
    s4_days = max(5, int(sig_cfg.get("s4_vol_days", 20)))
    s5_days = max(2, int(sig_cfg.get("s5_vol_days", 5)))
    mm_days = max(5, int(sig_cfg.get("mm_vol_days", 22)))

    ema_series = px.ewm(span=s1_days, adjust=False, min_periods=s1_days).mean()
    sma_fast_days = max(5, int(sig_cfg.get("sma_fast_days", 50)))
    sma_slow_days = max(10, int(sig_cfg.get("sma_slow_days", 200)))
    sma_mode = str(sig_cfg.get("sma_mode", SMA_MODE_OPTIONS[0]))
    sma_fast_series = px.rolling(sma_fast_days, min_periods=sma_fast_days).mean()
    sma_slow_series = px.rolling(sma_slow_days, min_periods=sma_slow_days).mean()
    sma_tol_pct = float(sig_cfg.get("sma_tolerance_pct", 1.0))
    sma_lhs = sma_fast_series if sma_mode.startswith("Dual SMA") else px
    sma_raw = compute_hysteresis_ema_signal(sma_lhs, sma_slow_series, sma_tol_pct)
    sma_del = sma_raw.shift(max(0, int(sig_cfg.get("sma_delay_days", 1))))

    vol_s0 = compute_volatility_series(daily_ret, s0_days, vol_estimator, sig_cfg)
    vol_s2 = compute_volatility_series(daily_ret, s2_days, vol_estimator, sig_cfg)
    vol_s4 = compute_volatility_series(daily_ret, s4_days, vol_estimator, sig_cfg)
    vol_mm = compute_volatility_series(daily_ret, mm_days, vol_estimator, sig_cfg)
    vol_s5 = daily_ret.rolling(s5_days).std(ddof=1) * np.sqrt(252.0) * 100.0

    # Defensive-sleeve rate momentum router: total-return IEF / SHY vs SMA_N
    use_ief_shy_router = bool(sig_cfg.get("use_ief_shy_router", False))
    ief_shy_sma_days = max(20, int(sig_cfg.get("ief_shy_sma_days", 126)))
    ief_shy_delay = max(0, int(sig_cfg.get("ief_shy_delay_days", 1)))
    if use_ief_shy_router:
        ief_shy_ratio = compute_ratio_series(prices_df, "IEF", "SHY", px.index)
        ief_shy_sma = ief_shy_ratio.rolling(ief_shy_sma_days, min_periods=ief_shy_sma_days).mean()
        ief_shy_pass_raw = pd.Series(
            np.where(ief_shy_ratio.notna() & ief_shy_sma.notna(), (ief_shy_ratio > ief_shy_sma).astype(float), np.nan),
            index=px.index,
        ).astype("boolean")
        ief_shy_pass_del = ief_shy_pass_raw.shift(ief_shy_delay)
    else:
        ief_shy_ratio = pd.Series(np.nan, index=px.index, dtype=float)
        ief_shy_sma = pd.Series(np.nan, index=px.index, dtype=float)
        ief_shy_pass_raw = pd.Series(pd.NA, index=px.index, dtype="boolean")
        ief_shy_pass_del = pd.Series(pd.NA, index=px.index, dtype="boolean")

    use_vix = bool(sig_cfg.get("use_vix_overlay", False))
    vix_s = (
        prices_df["^VIX"].reindex(px.index).ffill(limit=3)
        if "^VIX" in prices_df.columns
        else pd.Series(np.nan, index=px.index)
    )
    vix3m_s = (
        prices_df["^VIX3M"].reindex(px.index).ffill(limit=3)
        if "^VIX3M" in prices_df.columns
        else pd.Series(np.nan, index=px.index)
    )
    vix_ratio_raw = (vix_s / vix3m_s.replace(0.0, np.nan)).rename("vix_ratio")
    vix_delay = max(0, int(sig_cfg.get("vix_delay_days", 1)))
    vix_ratio_del = vix_ratio_raw.shift(vix_delay)
    vix_valid = vix_ratio_raw.dropna()
    vix_coverage_note = (
        f"^VIX/^VIX3M active from {vix_valid.index[0].strftime('%Y-%m-%d')} to {vix_valid.index[-1].strftime('%Y-%m-%d')}"
        if not vix_valid.empty
        else "^VIX/^VIX3M unavailable (running realized vol only)"
    )

    s0_raw = compute_hysteresis_vol_signal(
        vol_s0, sig_cfg.get("s0_vol_threshold", 19.0), sig_cfg.get("s0_tolerance_pct", 1.5)
    )
    s1_raw = compute_hysteresis_ema_signal(
        px, ema_series, sig_cfg.get("s1_tolerance_pct", 1.0)
    )
    s2_raw = compute_hysteresis_vol_signal(
        vol_s2, sig_cfg.get("s2_vol_threshold", 28.0), sig_cfg.get("s2_tolerance_pct", 2.0)
    )
    s4_raw = compute_hysteresis_vol_signal(
        vol_s4, sig_cfg.get("s4_vol_threshold", 32.0), sig_cfg.get("s4_tolerance_pct", 2.0)
    )
    s5_raw = compute_hysteresis_vol_signal(
        vol_s5, sig_cfg.get("s5_vol_threshold", 28.0), sig_cfg.get("s5_tolerance_pct", 0.0)
    )

    s0_del = s0_raw.shift(int(sig_cfg.get("s0_delay_days", 1)))
    s1_del = s1_raw.shift(int(sig_cfg.get("s1_delay_days", 1)))
    s2_del = s2_raw.shift(int(sig_cfg.get("s2_delay_days", 1)))
    s4_del = s4_raw.shift(int(sig_cfg.get("s4_delay_days", 1)))
    s5_del = s5_raw.shift(int(sig_cfg.get("s5_delay_days", 1)))

    mm_unfilt, mm_raw_w = compute_continuous_mm_weights(
        vol=vol_mm,
        target_vol=float(sig_cfg.get("mm_target_vol", 20.0)),
        deadband_pct=float(sig_cfg.get("mm_deadband_pct", 15.0)),
        scaling_formula=sig_cfg.get("mm_scaling_formula", "1/RV (Inverse Volatility)"),
        use_crisis_cutoff=bool(sig_cfg.get("mm_use_crisis_cutoff", False)),
        crisis_vol=float(sig_cfg.get("mm_crisis_vol", 40.0)),
        vix_ratio=vix_ratio_raw,
        use_vix_overlay=use_vix,
        vix_inversion_exit=float(sig_cfg.get("vix_inversion_exit", 1.00)),
        vix_inversion_cap_pct=float(sig_cfg.get("vix_inversion_cap_pct", 50.0)),
        vix_enable_fast_reentry=bool(sig_cfg.get("vix_enable_fast_reentry", True)),
        vix_contango_reentry=float(sig_cfg.get("vix_contango_reentry", 0.95)),
        vix_reentry_max_vol=float(sig_cfg.get("vix_reentry_max_vol", 45.0)),
    )
    mm_del_w = mm_raw_w.shift(int(sig_cfg.get("mm_delay_days", 1)))

    use_s5 = bool(sig_cfg.get("use_s5", False))

    def classify_base(
        s0_s: pd.Series,
        s1_s: pd.Series,
        s2_s: pd.Series,
        s4_s: pd.Series,
        s5_s: pd.Series,
        w_s: pd.Series,
        sma_s: pd.Series,
    ) -> pd.Series:
        out: List[Optional[str]] = []
        if engine_mode == "Trend-Only SMA / Dual-SMA Switch":
            for sm in sma_s:
                if pd.isna(sm):
                    out.append(None)
                else:
                    out.append("Calm Bull" if bool(sm) else "Safe Assets")
        elif engine_mode == "Binary S4 (Single Vol Gate)":
            for c in s4_s:
                if pd.isna(c):
                    out.append(None)
                else:
                    out.append("Calm Bull" if bool(c) else "Safe Assets")
        elif engine_mode == "2-Tier Pure Volatility (Full / Half / Safe)":
            for b, c in zip(s2_s, s4_s):
                if pd.isna(b) or pd.isna(c):
                    out.append(None)
                elif bool(b):
                    out.append("Calm Bull")
                elif bool(c):
                    out.append("Volatile Bull")
                else:
                    out.append("Safe Assets")
        elif engine_mode == "4-Tier Unified Volatility (M&M Quintiles)":
            for z, b, c in zip(s0_s, s2_s, s4_s):
                if pd.isna(z) or pd.isna(b) or pd.isna(c):
                    out.append(None)
                elif bool(z):
                    out.append("Ultra-Calm")
                elif bool(b):
                    out.append("Calm Bull")
                elif bool(c):
                    out.append("Volatile Bull")
                else:
                    out.append("Safe Assets")
        elif engine_mode == "Continuous Inverse-Vol (Moreira & Muir)":
            for w in w_s:
                out.append(_continuous_weight_bucket(w))
        else:
            for a, b, c, d in zip(s1_s, s2_s, s4_s, s5_s):
                if pd.isna(a) or pd.isna(b) or pd.isna(c) or (use_s5 and pd.isna(d)):
                    out.append(None)
                    continue
                c1 = bool(a) and bool(b) and (bool(d) if use_s5 else True)
                if c1:
                    out.append("Calm Bull")
                elif bool(c):
                    out.append("Volatile Bull")
                else:
                    out.append("Safe Assets")
        return pd.Series(out, index=px.index, dtype="object")

    raw_regime = classify_base(s0_raw, s1_raw, s2_raw, s4_raw, s5_raw, mm_raw_w, sma_raw)
    delayed_regime = classify_base(s0_del, s1_del, s2_del, s4_del, s5_del, mm_del_w, sma_del)

    if use_vix and engine_mode != "Continuous Inverse-Vol (Moreira & Muir)":
        vol_s4_del = vol_s4.shift(int(sig_cfg.get("s4_delay_days", 1)))
        raw_regime = _apply_vix_discrete_overlay(
            base_regimes=raw_regime,
            vol_series=vol_s4,
            vix_ratio_series=vix_ratio_raw,
            active_regs=active_regs,
            vix_inversion_exit=float(sig_cfg.get("vix_inversion_exit", 1.00)),
            vix_exit_action=sig_cfg.get("vix_exit_action", "Step Down One Tier"),
            vix_enable_fast_reentry=bool(sig_cfg.get("vix_enable_fast_reentry", True)),
            vix_contango_reentry=float(sig_cfg.get("vix_contango_reentry", 0.95)),
            vix_reentry_max_vol=float(sig_cfg.get("vix_reentry_max_vol", 45.0)),
        )
        delayed_regime = _apply_vix_discrete_overlay(
            base_regimes=delayed_regime,
            vol_series=vol_s4_del,
            vix_ratio_series=vix_ratio_del,
            active_regs=active_regs,
            vix_inversion_exit=float(sig_cfg.get("vix_inversion_exit", 1.00)),
            vix_exit_action=sig_cfg.get("vix_exit_action", "Step Down One Tier"),
            vix_enable_fast_reentry=bool(sig_cfg.get("vix_enable_fast_reentry", True)),
            vix_contango_reentry=float(sig_cfg.get("vix_contango_reentry", 0.95)),
            vix_reentry_max_vol=float(sig_cfg.get("vix_reentry_max_vol", 45.0)),
        )

    sig_df = pd.DataFrame(
        {
            "price": px,
            "ema": ema_series,
            "sma_fast": sma_fast_series,
            "sma_slow": sma_slow_series,
            "sma_raw": sma_raw,
            "ief_shy_ratio": ief_shy_ratio,
            "ief_shy_sma": ief_shy_sma,
            "ief_shy_pass_raw": ief_shy_pass_raw,
            "ief_shy_pass_del": ief_shy_pass_del,
            "vol_s0": vol_s0,
            "vol_s2": vol_s2,
            "vol_s4": vol_s4,
            "vol_s5": vol_s5,
            "vol_mm": vol_mm,
            "vix": vix_s,
            "vix3m": vix3m_s,
            "vix_ratio": vix_ratio_raw,
            "s0_raw": s0_raw,
            "s1_raw": s1_raw,
            "s2_raw": s2_raw,
            "s4_raw": s4_raw,
            "s5_raw": s5_raw,
            "mm_unfiltered_w": mm_unfilt,
            "mm_raw_w": mm_raw_w,
            "mm_delayed_w": mm_del_w,
            "raw_regime": raw_regime,
            "delayed_regime": delayed_regime,
        },
        index=px.index,
    )

    valid = sig_df.dropna(subset=["raw_regime"])
    diagnostics: Dict = {
        "error": None,
        "basis_label": basis_label,
        "engine_mode": engine_mode,
        "vol_estimator": vol_estimator,
        "use_vix_overlay": use_vix,
        "vix_coverage_note": vix_coverage_note,
    }

    if not valid.empty:
        latest = valid.iloc[-1]
        prev = valid.iloc[-2] if len(valid) >= 2 else latest
        latest_date = valid.index[-1]
        prev_date = valid.index[-2] if len(valid) >= 2 else latest_date

        s0_state = bool(latest["s0_raw"]) if pd.notna(latest["s0_raw"]) else False
        s0_flip = (
            float(sig_cfg.get("s0_vol_threshold", 19.0)) + float(sig_cfg.get("s0_tolerance_pct", 1.5))
            if s0_state
            else float(sig_cfg.get("s0_vol_threshold", 19.0)) - float(sig_cfg.get("s0_tolerance_pct", 1.5))
        )
        s0_buf = s0_flip - float(latest["vol_s0"]) if pd.notna(latest["vol_s0"]) else np.nan

        s1_state = bool(latest["s1_raw"]) if pd.notna(latest["s1_raw"]) else True
        s1_tol = float(sig_cfg.get("s1_tolerance_pct", 1.0)) / 100.0
        if pd.notna(latest["ema"]):
            s1_flip = float(latest["ema"]) * (1.0 - s1_tol) if s1_state else float(latest["ema"]) * (1.0 + s1_tol)
            s1_dist = ((float(latest["price"]) / s1_flip) - 1.0) * 100.0
        else:
            s1_flip, s1_dist = np.nan, np.nan

        s2_state = bool(latest["s2_raw"]) if pd.notna(latest["s2_raw"]) else True
        s2_flip = (
            float(sig_cfg.get("s2_vol_threshold", 28.0)) + float(sig_cfg.get("s2_tolerance_pct", 2.0))
            if s2_state
            else float(sig_cfg.get("s2_vol_threshold", 28.0)) - float(sig_cfg.get("s2_tolerance_pct", 2.0))
        )
        s2_buf = s2_flip - float(latest["vol_s2"]) if pd.notna(latest["vol_s2"]) else np.nan

        s4_state = bool(latest["s4_raw"]) if pd.notna(latest["s4_raw"]) else True
        s4_flip = (
            float(sig_cfg.get("s4_vol_threshold", 32.0)) + float(sig_cfg.get("s4_tolerance_pct", 2.0))
            if s4_state
            else float(sig_cfg.get("s4_vol_threshold", 32.0)) - float(sig_cfg.get("s4_tolerance_pct", 2.0))
        )
        s4_buf = s4_flip - float(latest["vol_s4"]) if pd.notna(latest["vol_s4"]) else np.nan

        s5_state = bool(latest["s5_raw"]) if pd.notna(latest["s5_raw"]) else True
        s5_flip = (
            float(sig_cfg.get("s5_vol_threshold", 28.0)) + float(sig_cfg.get("s5_tolerance_pct", 0.0))
            if s5_state
            else float(sig_cfg.get("s5_vol_threshold", 28.0)) - float(sig_cfg.get("s5_tolerance_pct", 0.0))
        )
        s5_buf = s5_flip - float(latest["vol_s5"]) if pd.notna(latest["vol_s5"]) else np.nan

        del_valid = sig_df.dropna(subset=["delayed_regime"])
        curr_del_reg = (
            str(del_valid["delayed_regime"].iloc[-1])
            if not del_valid.empty
            else str(latest["raw_regime"])
        )

        regime_start_date = del_valid.index[-1] if not del_valid.empty else latest_date
        if not del_valid.empty:
            if engine_mode == "Continuous Inverse-Vol (Moreira & Muir)":
                curr_w_val = float(del_valid["mm_delayed_w"].iloc[-1])
                for idx_pos in range(len(del_valid) - 1, -1, -1):
                    if abs(float(del_valid["mm_delayed_w"].iloc[idx_pos]) - curr_w_val) < 1e-6:
                        regime_start_date = del_valid.index[idx_pos]
                    else:
                        break
            else:
                for idx_pos in range(len(del_valid) - 1, -1, -1):
                    if del_valid["delayed_regime"].iloc[idx_pos] == curr_del_reg:
                        regime_start_date = del_valid.index[idx_pos]
                    else:
                        break

        days_in_regime = int((latest_date - regime_start_date).days)
        mm_del_latest = (
            float(del_valid["mm_delayed_w"].iloc[-1])
            if (not del_valid.empty and pd.notna(del_valid["mm_delayed_w"].iloc[-1]))
            else (float(latest["mm_raw_w"]) if pd.notna(latest["mm_raw_w"]) else 1.0)
        )

        sma_state = bool(latest["sma_raw"]) if pd.notna(latest["sma_raw"]) else True
        sma_tol_f = sma_tol_pct / 100.0
        sma_lhs_val = float(latest["sma_fast"]) if sma_mode.startswith("Dual SMA") else float(latest["price"])
        if pd.notna(latest["sma_slow"]) and pd.notna(sma_lhs_val):
            sma_flip = float(latest["sma_slow"]) * (1.0 - sma_tol_f) if sma_state else float(latest["sma_slow"]) * (1.0 + sma_tol_f)
            sma_dist = ((sma_lhs_val / sma_flip) - 1.0) * 100.0 if sma_flip > 0 else np.nan
        else:
            sma_flip, sma_dist = np.nan, np.nan

        dur_raw_ok = bool(latest["ief_shy_pass_raw"]) if pd.notna(latest["ief_shy_pass_raw"]) else None
        dur_del_ok = (
            bool(del_valid["ief_shy_pass_del"].iloc[-1])
            if (not del_valid.empty and pd.notna(del_valid["ief_shy_pass_del"].iloc[-1]))
            else dur_raw_ok
        )

        # Compute today's routed target weights for Live Monitor & Order Ticket
        alloc_map_diag = normalize_allocations(strat_cfg["allocations"])
        if engine_mode == "Continuous Inverse-Vol (Moreira & Muir)":
            safe_routed = apply_ief_shy_routing_to_weights(
                alloc_map_diag.get("Safe Assets", {}), "Safe Assets", dur_del_ok, sig_cfg
            )
            calm_routed = apply_ief_shy_routing_to_weights(
                alloc_map_diag.get("Calm Bull", {}), "Calm Bull", dur_del_ok, sig_cfg
            )
            routed_today = blend_weights(calm_routed, safe_routed, mm_del_latest)
        else:
            routed_today = apply_ief_shy_routing_to_weights(
                alloc_map_diag.get(curr_del_reg, {}), curr_del_reg, dur_del_ok, sig_cfg
            )

        diagnostics.update(
            {
                "latest_date": latest_date,
                "sma_mode": sma_mode,
                "sma_fast_latest": float(latest["sma_fast"]) if pd.notna(latest["sma_fast"]) else np.nan,
                "sma_slow_latest": float(latest["sma_slow"]) if pd.notna(latest["sma_slow"]) else np.nan,
                "sma_state": sma_state,
                "sma_flip_price": float(sma_flip) if pd.notna(sma_flip) else np.nan,
                "sma_dist_pct": float(sma_dist) if pd.notna(sma_dist) else np.nan,
                "use_ief_shy_router": use_ief_shy_router,
                "latest_ief_shy_ratio": float(latest["ief_shy_ratio"]) if pd.notna(latest["ief_shy_ratio"]) else np.nan,
                "latest_ief_shy_sma": float(latest["ief_shy_sma"]) if pd.notna(latest["ief_shy_sma"]) else np.nan,
                "ief_shy_pass_raw": dur_raw_ok,
                "ief_shy_pass_delayed": dur_del_ok,
                "target_weights_today": routed_today,
                "prev_date": prev_date,
                "latest_price": float(latest["price"]),
                "latest_ema": float(latest["ema"]) if pd.notna(latest["ema"]) else np.nan,
                "latest_vol_s0": float(latest["vol_s0"]) if pd.notna(latest["vol_s0"]) else np.nan,
                "latest_vol_s2": float(latest["vol_s2"]) if pd.notna(latest["vol_s2"]) else np.nan,
                "latest_vol_s4": float(latest["vol_s4"]) if pd.notna(latest["vol_s4"]) else np.nan,
                "latest_vol_s5": float(latest["vol_s5"]) if pd.notna(latest["vol_s5"]) else np.nan,
                "latest_vol_mm": float(latest["vol_mm"]) if pd.notna(latest["vol_mm"]) else np.nan,
                "latest_vix": float(latest["vix"]) if pd.notna(latest["vix"]) else np.nan,
                "latest_vix3m": float(latest["vix3m"]) if pd.notna(latest["vix3m"]) else np.nan,
                "latest_vix_ratio": float(latest["vix_ratio"]) if pd.notna(latest["vix_ratio"]) else np.nan,
                "s0_state": s0_state,
                "s0_flip_vol": float(s0_flip),
                "s0_buffer": float(s0_buf) if pd.notna(s0_buf) else np.nan,
                "s1_state": s1_state,
                "s1_flip_price": float(s1_flip) if pd.notna(s1_flip) else np.nan,
                "s1_dist_pct": float(s1_dist) if pd.notna(s1_dist) else np.nan,
                "s2_state": s2_state,
                "s2_flip_vol": float(s2_flip),
                "s2_buffer": float(s2_buf) if pd.notna(s2_buf) else np.nan,
                "s4_state": s4_state,
                "s4_flip_vol": float(s4_flip),
                "s4_buffer": float(s4_buf) if pd.notna(s4_buf) else np.nan,
                "use_s5": use_s5,
                "s5_state": s5_state,
                "s5_flip_vol": float(s5_flip),
                "s5_buffer": float(s5_buf) if pd.notna(s5_buf) else np.nan,
                "mm_unfiltered_w_latest": float(latest["mm_unfiltered_w"]) if pd.notna(latest["mm_unfiltered_w"]) else 1.0,
                "mm_raw_w_latest": float(latest["mm_raw_w"]) if pd.notna(latest["mm_raw_w"]) else 1.0,
                "mm_delayed_w_latest": mm_del_latest,
                "raw_regime_latest": str(latest["raw_regime"]),
                "raw_regime_prev": str(prev["raw_regime"]),
                "delayed_regime_latest": curr_del_reg,
                "regime_start_date": regime_start_date,
                "days_in_regime": days_in_regime,
            }
        )

    return sig_df, diagnostics


# =============================================================================
# PERFORMANCE METRICS, ANNUAL RETURNS & BACKTEST SIMULATOR
# =============================================================================
def compute_performance_stats(
    nav: pd.Series,
    bench_nav: Optional[pd.Series] = None,
    rf_annual: float = 0.03,
) -> Dict[str, float]:
    """Compute CAGR, Drawdowns, Volatility, Sharpe, Sortino, Calmar, Ulcer Index, UPI, and Beta."""
    nav = nav.dropna()
    if len(nav) < 2:
        return {}

    total_days = (nav.index[-1] - nav.index[0]).days
    years = max(total_days / 365.25, 1.0 / 252.0)

    cum_ret = (nav.iloc[-1] / nav.iloc[0]) - 1.0
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1.0 / years) - 1.0

    daily_ret = nav.pct_change().dropna()
    std_d = float(daily_ret.std(ddof=1))
    ann_vol = std_d * np.sqrt(252.0)

    rf_daily = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0
    excess_ret = daily_ret - rf_daily
    sharpe = float((excess_ret.mean() / std_d) * np.sqrt(252.0)) if std_d > 0 else 0.0

    downside = np.minimum(excess_ret, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(252.0))
    sortino = float((cagr - rf_annual) / downside_dev) if downside_dev > 0 else 0.0

    running_max = nav.cummax()
    dd_series = (nav / running_max) - 1.0
    max_dd = float(dd_series.min())
    avg_dd = float(dd_series.mean())

    longest_dd_days = 0
    peak_date = nav.index[0]
    peak_val = float(nav.iloc[0])
    for date_ts, val in nav.items():
        v = float(val)
        if v >= peak_val:
            peak_val = v
            peak_date = date_ts
        else:
            span = (date_ts - peak_date).days
            if span > longest_dd_days:
                longest_dd_days = span
    longest_dd_years = longest_dd_days / 365.25

    dd_pct = dd_series * 100.0
    ulcer_index = float(np.sqrt(np.mean(dd_pct ** 2)))
    upi = float(((cagr - rf_annual) * 100.0) / ulcer_index) if ulcer_index > 0 else 0.0
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0

    beta = np.nan
    if bench_nav is not None and not bench_nav.empty:
        aligned = pd.concat([nav.pct_change(), bench_nav.pct_change()], axis=1).dropna()
        if len(aligned) > 5 and aligned.iloc[:, 1].var(ddof=1) > 0:
            cov = aligned.iloc[:, 0].cov(aligned.iloc[:, 1])
            beta = float(cov / aligned.iloc[:, 1].var(ddof=1))

    return {
        "cumulative_return": float(cum_ret),
        "cagr": float(cagr),
        "max_drawdown": max_dd,
        "avg_drawdown": avg_dd,
        "longest_dd_years": float(longest_dd_years),
        "volatility": float(ann_vol),
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "ulcer_index": ulcer_index,
        "upi": upi,
        "beta": beta,
    }


def _is_recurring_cashflow_day(
    prev_ts: pd.Timestamp, curr_ts: pd.Timestamp, freq: str
) -> bool:
    if freq == "Weekly":
        return curr_ts.isocalendar().week != prev_ts.isocalendar().week
    if freq == "Monthly":
        return (curr_ts.month != prev_ts.month) or (curr_ts.year != prev_ts.year)
    if freq == "Quarterly":
        return (curr_ts.quarter != prev_ts.quarter) or (curr_ts.year != prev_ts.year)
    if freq == "Yearly":
        return curr_ts.year != prev_ts.year
    return False


def _simulate_static_sleeve(
    asset_rets: pd.DataFrame,
    target_w: Dict[str, float],
    rebalance_policy: str,
    drift_band_pct: float,
    annual_drag_pct: float,
    trading_cost_pct: float,
) -> pd.Series:
    dates = asset_rets.index
    nav = np.ones(len(dates), dtype=float)
    daily_drag_factor = (1.0 - max(0.0, annual_drag_pct) / 100.0) ** (1.0 / 252.0)
    cost_rate = max(0.0, trading_cost_pct) / 100.0
    drift_thresh = max(0.5, float(drift_band_pct)) / 100.0

    tickers = list(target_w.keys())
    weights = target_w.copy()
    last_reb_date = dates[0]

    for i in range(1, len(dates)):
        dt_curr = dates[i]
        row_ret = asset_rets.iloc[i]
        port_ret = sum(weights.get(t, 0.0) * float(row_ret.get(t, 0.0)) for t in tickers)
        nav[i] = nav[i - 1] * (1.0 + port_ret) * daily_drag_factor

        denom = 1.0 + port_ret
        if denom > 0:
            weights = {
                t: weights[t] * (1.0 + float(row_ret.get(t, 0.0))) / denom for t in tickers
            }

        do_reb = False
        if rebalance_policy == "Daily":
            do_reb = True
        elif rebalance_policy == "Switch + 90-Day Quarterly":
            if (dt_curr - last_reb_date).days >= 90:
                do_reb = True
        elif rebalance_policy in ("Custom Drift Band", "5% Drift Band"):
            max_drift = max(abs(weights[t] - target_w[t]) for t in tickers)
            if max_drift >= drift_thresh:
                do_reb = True

        if do_reb:
            turnover = sum(abs(target_w[t] - weights[t]) for t in tickers)
            nav[i] *= max(0.0, 1.0 - turnover * cost_rate)
            weights = target_w.copy()
            last_reb_date = dt_curr

    return pd.Series(nav, index=dates)


def _build_benchmark_nav(
    sim_prices: pd.DataFrame,
    bench_spec: str,
) -> Tuple[Optional[pd.Series], str]:
    """
    Build a normalized total-return NAV series for either a single benchmark ticker
    or a weighted multi-ticker benchmark (quarterly rebalanced, zero extra drag).
    """
    bench_weights, bench_label = parse_benchmark_spec(bench_spec)
    avail_weights = {t: w for t, w in bench_weights.items() if t in sim_prices.columns}
    if not avail_weights:
        return None, bench_label

    tot_w = sum(avail_weights.values())
    if tot_w <= 0:
        return None, bench_label
    norm_w = {t: w / tot_w for t, w in avail_weights.items()}

    if len(norm_w) == 1:
        only_t = next(iter(norm_w.keys()))
        b_px = sim_prices[only_t]
        return (b_px / b_px.iloc[0]).rename(only_t), only_t

    b_rets = sim_prices[list(norm_w.keys())].pct_change().fillna(0.0)
    b_nav = _simulate_static_sleeve(
        asset_rets=b_rets,
        target_w=norm_w,
        rebalance_policy="Switch + 90-Day Quarterly",
        drift_band_pct=5.0,
        annual_drag_pct=0.0,
        trading_cost_pct=0.0,
    )
    # Rebuild label if a ticker was unavailable and dropped
    if len(norm_w) != len(bench_weights):
        parts = []
        for t, w in norm_w.items():
            pct = w * 100.0
            pct_s = f"{pct:.0f}%" if abs(pct - round(pct)) < 0.05 else f"{pct:.1f}%"
            parts.append(f"{pct_s} {t}")
        bench_label = " / ".join(parts)
    return b_nav.rename(bench_label), bench_label


def compute_annual_returns_table(
    unit_nav: pd.Series,
    bench_nav: Optional[pd.Series],
    sleeve_navs: Dict[str, pd.Series],
    bench_label: str,
) -> pd.DataFrame:
    """Build a calendar-year returns comparison table."""
    series_dict = {"Strategy": unit_nav}
    if bench_nav is not None and not bench_nav.empty:
        series_dict[bench_label] = bench_nav
    for s_name, s_nav in sleeve_navs.items():
        series_dict[s_name] = s_nav

    years = sorted(unit_nav.index.year.unique(), reverse=True)
    rows = []
    for yr in years:
        row: Dict = {"Year": int(yr)}
        for col_name, s in series_dict.items():
            yr_slice = s[s.index.year == yr]
            if yr_slice.empty:
                row[col_name] = np.nan
                continue
            prev_slice = s[s.index.year < yr]
            start_v = float(prev_slice.iloc[-1]) if not prev_slice.empty else float(yr_slice.iloc[0])
            end_v = float(yr_slice.iloc[-1])
            row[col_name] = ((end_v / start_v) - 1.0) * 100.0 if start_v > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def run_backtest(
    prices_df: pd.DataFrame,
    strat_cfg: Dict,
    rf_annual: float = 0.03,
    include_sleeves: bool = True,
) -> Dict:
    """Run full historical simulation for either Volatility-Gated Ladders or HAA."""
    engine_mode = strat_cfg.get("engine_mode", ENGINE_MODES[0])
    if is_haa_mode(engine_mode):
        return run_haa_backtest(
            prices_df=prices_df,
            strat_cfg=strat_cfg,
            rf_annual=rf_annual,
            include_sleeves=include_sleeves,
        )
    if is_hgsa_mode(engine_mode):
        return run_hgsa_backtest(
            prices_df=prices_df,
            strat_cfg=strat_cfg,
            rf_annual=rf_annual,
            include_sleeves=include_sleeves,
        )
    if is_civ_rbe_mode(engine_mode):
        return run_civ_rbe_backtest(
            prices_df=prices_df,
            strat_cfg=strat_cfg,
            rf_annual=rf_annual,
            include_sleeves=include_sleeves,
        )
    if is_disc172_mode(engine_mode):
        from disc172_engine import run_disc172_backtest
        return run_disc172_backtest(
            prices_df=prices_df,
            strat_cfg=strat_cfg,
            rf_annual=rf_annual,
            include_sleeves=include_sleeves,
        )
    if is_v106_mode(engine_mode):
        from config_data import get_cached_volumes_for_tickers
        from v106_engine import V106_ALL_39_TICKERS, run_v106_backtest
        vol_df = get_cached_volumes_for_tickers(
            V106_ALL_39_TICKERS,
            index=prices_df.index,
            use_total_return=bool(strat_cfg.get("use_total_return", True)),
        )
        return run_v106_backtest(
            prices_df=prices_df,
            strat_cfg=strat_cfg,
            rf_annual=rf_annual,
            include_sleeves=include_sleeves,
            volume_df=vol_df,
        )

    sig_df, diagnostics = evaluate_signals(prices_df, strat_cfg)
    if diagnostics.get("error"):
        return {"error": diagnostics["error"]}

    is_continuous = engine_mode == "Continuous Inverse-Vol (Moreira & Muir)"
    active_regs = get_active_regimes(engine_mode)

    alloc_map = normalize_allocations(strat_cfg["allocations"])
    sig_cfg_bt = strat_cfg.get("signals", {})
    use_dur_router = bool(sig_cfg_bt.get("use_ief_shy_router", False))
    dur_fb_tickers: set = set()
    if use_dur_router:
        fb_w_map, _ = parse_benchmark_spec(str(sig_cfg_bt.get("ief_shy_fallback_spec", "PULS")))
        dur_fb_tickers = set(fb_w_map.keys())
    active_tickers = sorted(
        {t for reg in active_regs for t in alloc_map.get(reg, {}).keys()} | dur_fb_tickers
    )
    missing = [t for t in active_tickers if t not in prices_df.columns]
    if missing:
        return {"error": f"Missing real price data for: {', '.join(missing)}"}

    bt_cfg = strat_cfg["backtest"]
    bench_raw = bt_cfg.get("benchmark_ticker", "SPY")
    bench_weights, bench_label = parse_benchmark_spec(bench_raw)
    cols_needed = list(active_tickers)
    for bt_tkr in bench_weights.keys():
        if bt_tkr in prices_df.columns and bt_tkr not in cols_needed:
            cols_needed.append(bt_tkr)

    valid_prices = prices_df[cols_needed].dropna()
    req_sig_col = "mm_delayed_w" if is_continuous else "delayed_regime"
    valid_signals = sig_df.dropna(subset=[req_sig_col])
    common_idx = valid_prices.index.intersection(valid_signals.index)

    if len(common_idx) < 5:
        return {
            "error": (
                "Not enough overlapping trading days across selected ETFs and warmed-up signal history. "
                "Check ETF inception dates or local database coverage."
            )
        }

    req_start = pd.Timestamp(bt_cfg["start_date"])
    req_end = pd.Timestamp(bt_cfg["end_date"])
    sim_idx = common_idx[(common_idx >= req_start) & (common_idx <= req_end)]

    vix_note = f" | {diagnostics['vix_coverage_note']}" if diagnostics.get("use_vix_overlay") else ""
    if use_dur_router:
        vix_note += f" | IEF/SHY Router (SMA {int(sig_cfg_bt.get('ief_shy_sma_days', 126))}d -> {sig_cfg_bt.get('ief_shy_fallback_spec', 'PULS')})"
    if len(sim_idx) < 5:
        sim_idx = common_idx
        clamped_note = (
            f"Adjusted window to {sim_idx[0].date()} through {sim_idx[-1].date()} "
            f"(basis: {diagnostics['basis_label']}; estimator: {diagnostics['vol_estimator']}{vix_note})."
        )
    else:
        clamped_note = (
            f"Backtest: {sim_idx[0].date()} to {sim_idx[-1].date()} "
            f"(earliest overlap: {common_idx[0].date()}; basis: {diagnostics['basis_label']}; "
            f"estimator: {diagnostics['vol_estimator']}{vix_note})."
        )

    sim_prices = valid_prices.loc[sim_idx]
    asset_rets = sim_prices.pct_change().fillna(0.0)
    sig_slice = valid_signals.loc[sim_idx]

    trading_freq = bt_cfg.get("trading_frequency", "Daily")
    weekly_offset = int(bt_cfg.get("weekly_offset", 4))
    rebalance_policy = bt_cfg.get("rebalance_policy", "Switch + 90-Day Quarterly")
    drift_band_pct = float(bt_cfg.get("drift_band_pct", 5.0))
    drift_thresh = max(0.5, drift_band_pct) / 100.0

    daily_drag_factor = (
        1.0 - max(0.0, float(bt_cfg.get("annual_drag_pct", 0.05))) / 100.0
    ) ** (1.0 / 252.0)
    base_cost_rate = max(0.0, float(bt_cfg.get("trading_cost_pct", 0.05))) / 100.0
    use_crisis_slip = bool(bt_cfg.get("use_crisis_slippage", False))
    crisis_extra_rate = max(0.0, float(bt_cfg.get("crisis_slippage_extra_pct", 0.15))) / 100.0
    crisis_vol_trigger = float(bt_cfg.get("crisis_vol_trigger_pct", 30.0))

    start_val = float(bt_cfg.get("starting_value", 10000.0))
    rec_cf = float(bt_cfg.get("recurring_cashflow", 0.0))
    rec_freq = bt_cfg.get("recurring_frequency", "Monthly")

    one_time_map: Dict[pd.Timestamp, float] = {}
    for cf_item in bt_cfg.get("one_time_cashflows", []):
        try:
            cf_dt = pd.Timestamp(cf_item["date"])
            cf_amt = float(cf_item["amount"])
            later = sim_idx[sim_idx >= cf_dt]
            if len(later) > 0 and abs(cf_amt) > 0:
                target_ts = later[0]
                one_time_map[target_ts] = one_time_map.get(target_ts, 0.0) + cf_amt
        except Exception:
            continue

    n = len(sim_idx)
    unit_nav = np.ones(n, dtype=float)
    port_val = np.zeros(n, dtype=float)
    total_contrib = np.zeros(n, dtype=float)
    active_regimes: List[str] = [""] * n
    risk_on_weights_hist = np.ones(n, dtype=float)

    def _routed_target_w(reg_name: str, risk_on_w_val: float, dur_ok_val: Optional[bool]) -> Dict[str, float]:
        if is_continuous:
            c_w = apply_ief_shy_routing_to_weights(alloc_map["Calm Bull"], "Calm Bull", dur_ok_val, sig_cfg_bt)
            s_w = apply_ief_shy_routing_to_weights(alloc_map["Safe Assets"], "Safe Assets", dur_ok_val, sig_cfg_bt)
            return blend_weights(c_w, s_w, risk_on_w_val)
        return apply_ief_shy_routing_to_weights(alloc_map[reg_name], reg_name, dur_ok_val, sig_cfg_bt)

    def _get_dur_ok_at(pos_i: int) -> Optional[bool]:
        if not use_dur_router or "ief_shy_pass_del" not in sig_slice.columns:
            return None
        val = sig_slice["ief_shy_pass_del"].iloc[pos_i]
        return None if pd.isna(val) else bool(val)

    curr_dur_ok = _get_dur_ok_at(0)
    if is_continuous:
        curr_risk_on_w = float(sig_slice["mm_delayed_w"].iloc[0])
        current_regime = _continuous_weight_bucket(curr_risk_on_w) or "Calm Bull"
        weights = _routed_target_w(current_regime, curr_risk_on_w, curr_dur_ok)
        risk_on_weights_hist[0] = curr_risk_on_w
    else:
        curr_risk_on_w = 1.0
        current_regime = str(sig_slice["delayed_regime"].iloc[0])
        weights = _routed_target_w(current_regime, 1.0, curr_dur_ok)
        risk_on_weights_hist[0] = 0.0 if current_regime == "Safe Assets" else 1.0
    curr_target_w_ref = dict(weights)

    port_val[0] = start_val
    total_contrib[0] = start_val
    active_regimes[0] = current_regime
    last_reb_date = sim_idx[0]

    weekly_trade_flags = np.zeros(n, dtype=bool)
    if trading_freq == "Weekly":
        for i in range(n):
            curr_d = sim_idx[i]
            if curr_d.weekday() == weekly_offset:
                weekly_trade_flags[i] = True
            elif i < n - 1:
                next_d = sim_idx[i + 1]
                if (
                    next_d.isocalendar().week != curr_d.isocalendar().week
                    and curr_d.weekday() < weekly_offset
                ):
                    weekly_trade_flags[i] = True

    vol_col_name = "vol_mm" if is_continuous else "vol_s4"
    vol_arr = sig_slice[vol_col_name].values
    vix_arr = sig_slice["vix"].values if "vix" in sig_slice.columns else np.full(n, np.nan)

    def _day_cost_rate(idx_i: int) -> Tuple[float, bool]:
        if not use_crisis_slip:
            return base_cost_rate, False
        v_i = vol_arr[idx_i]
        vix_i = vix_arr[idx_i]
        in_crisis = (not np.isnan(v_i) and v_i > crisis_vol_trigger) or (
            not np.isnan(vix_i) and vix_i > 25.0
        )
        return (base_cost_rate + crisis_extra_rate, True) if in_crisis else (base_cost_rate, False)

    trade_records: List[Dict] = []
    period_start_idx = 0
    total_switches = 0
    total_rebalances = 0
    crisis_trade_events = 0
    total_turnover = 0.0
    total_cost_paid_turnover = 0.0

    for i in range(1, n):
        prev_ts = sim_idx[i - 1]
        curr_ts = sim_idx[i]
        row_ret = asset_rets.iloc[i]

        day_ret = sum(weights.get(t, 0.0) * float(row_ret.get(t, 0.0)) for t in weights)
        unit_nav[i] = unit_nav[i - 1] * (1.0 + day_ret) * daily_drag_factor
        port_val[i] = port_val[i - 1] * (1.0 + day_ret) * daily_drag_factor
        total_contrib[i] = total_contrib[i - 1]

        denom = 1.0 + day_ret
        if denom > 0:
            weights = {
                t: w * (1.0 + float(row_ret.get(t, 0.0))) / denom for t, w in weights.items()
            }

        cf_today = 0.0
        if rec_cf != 0.0 and _is_recurring_cashflow_day(prev_ts, curr_ts, rec_freq):
            cf_today += rec_cf
        if curr_ts in one_time_map:
            cf_today += one_time_map[curr_ts]
        if cf_today != 0.0:
            port_val[i] = max(0.0, port_val[i] + cf_today)
            total_contrib[i] += cf_today

        can_switch = (trading_freq == "Daily") or bool(weekly_trade_flags[i])
        eff_cost, is_crisis_day = _day_cost_rate(i)

        dur_ok_i = _get_dur_ok_at(i)
        if is_continuous:
            desired_w = float(sig_slice["mm_delayed_w"].iloc[i])
            cand_target_w = _routed_target_w(current_regime, desired_w, dur_ok_i)
            dur_routed_change = (
                use_dur_router
                and (dur_ok_i != curr_dur_ok)
                and any(
                    abs(cand_target_w.get(t, 0.0) - curr_target_w_ref.get(t, 0.0)) > 1e-4
                    for t in (set(cand_target_w.keys()) | set(curr_target_w_ref.keys()))
                )
            )
            switched = can_switch and ((abs(desired_w - curr_risk_on_w) > 1e-6) or dur_routed_change)
            if switched:
                period_ret = (unit_nav[i] / unit_nav[period_start_idx]) - 1.0
                trade_records.append(
                    {
                        "Start Date": sim_idx[period_start_idx].strftime("%Y-%m-%d"),
                        "End Date": curr_ts.strftime("%Y-%m-%d"),
                        "Days": int((curr_ts - sim_idx[period_start_idx]).days),
                        "Regime": f"Risk-On {curr_risk_on_w * 100.0:.0f}%",
                        "Period Return (%)": round(period_ret * 100.0, 2),
                    }
                )
                period_start_idx = i
                target_w = cand_target_w
                all_t = set(weights.keys()) | set(target_w.keys())
                turnover = sum(abs(target_w.get(t, 0.0) - weights.get(t, 0.0)) for t in all_t)
                total_turnover += turnover
                total_cost_paid_turnover += turnover * eff_cost
                if is_crisis_day:
                    crisis_trade_events += 1
                slip_factor = max(0.0, 1.0 - turnover * eff_cost)
                unit_nav[i] *= slip_factor
                port_val[i] *= slip_factor

                curr_risk_on_w = desired_w
                curr_dur_ok = dur_ok_i
                current_regime = _continuous_weight_bucket(curr_risk_on_w) or "Calm Bull"
                weights = target_w.copy()
                curr_target_w_ref = target_w.copy()
                last_reb_date = curr_ts
                total_switches += 1
            else:
                target_w = curr_target_w_ref
                do_reb = False
                if rebalance_policy == "Daily":
                    do_reb = True
                elif rebalance_policy == "Switch + 90-Day Quarterly":
                    do_reb = (curr_ts - last_reb_date).days >= 90
                elif rebalance_policy in ("Custom Drift Band", "5% Drift Band"):
                    all_t = set(weights.keys()) | set(target_w.keys())
                    do_reb = max(abs(weights.get(t, 0.0) - target_w.get(t, 0.0)) for t in all_t) >= drift_thresh
                if do_reb:
                    all_t = set(weights.keys()) | set(target_w.keys())
                    turnover = sum(abs(target_w.get(t, 0.0) - weights.get(t, 0.0)) for t in all_t)
                    total_turnover += turnover
                    total_cost_paid_turnover += turnover * eff_cost
                    if is_crisis_day:
                        crisis_trade_events += 1
                    slip_factor = max(0.0, 1.0 - turnover * eff_cost)
                    unit_nav[i] *= slip_factor
                    port_val[i] *= slip_factor
                    weights = target_w.copy()
                    last_reb_date = curr_ts
                    total_rebalances += 1

            risk_on_weights_hist[i] = curr_risk_on_w
            active_regimes[i] = current_regime
        else:
            desired_regime = str(sig_slice["delayed_regime"].iloc[i])
            cand_target_w = _routed_target_w(desired_regime, 1.0, dur_ok_i)
            dur_routed_change = (
                use_dur_router
                and (dur_ok_i != curr_dur_ok)
                and any(
                    abs(cand_target_w.get(t, 0.0) - curr_target_w_ref.get(t, 0.0)) > 1e-4
                    for t in (set(cand_target_w.keys()) | set(curr_target_w_ref.keys()))
                )
            )
            switched = can_switch and ((desired_regime != current_regime) or dur_routed_change)

            if switched:
                period_ret = (unit_nav[i] / unit_nav[period_start_idx]) - 1.0
                reg_log_lbl = (
                    f"{current_regime} (IEF/SHY -> {sig_cfg_bt.get('ief_shy_fallback_spec', 'PULS')})"
                    if (use_dur_router and curr_dur_ok is False and current_regime == "Safe Assets")
                    else current_regime
                )
                trade_records.append(
                    {
                        "Start Date": sim_idx[period_start_idx].strftime("%Y-%m-%d"),
                        "End Date": curr_ts.strftime("%Y-%m-%d"),
                        "Days": int((curr_ts - sim_idx[period_start_idx]).days),
                        "Regime": reg_log_lbl,
                        "Period Return (%)": round(period_ret * 100.0, 2),
                    }
                )
                period_start_idx = i

                target_w = cand_target_w
                all_t = set(weights.keys()) | set(target_w.keys())
                turnover = sum(abs(target_w.get(t, 0.0) - weights.get(t, 0.0)) for t in all_t)
                total_turnover += turnover
                total_cost_paid_turnover += turnover * eff_cost
                if is_crisis_day:
                    crisis_trade_events += 1
                slip_factor = max(0.0, 1.0 - turnover * eff_cost)
                unit_nav[i] *= slip_factor
                port_val[i] *= slip_factor

                current_regime = desired_regime
                curr_dur_ok = dur_ok_i
                weights = target_w.copy()
                curr_target_w_ref = target_w.copy()
                last_reb_date = curr_ts
                total_switches += 1
            else:
                target_w = curr_target_w_ref
                do_reb = False
                if rebalance_policy == "Daily":
                    do_reb = True
                elif rebalance_policy == "Switch + 90-Day Quarterly":
                    do_reb = (curr_ts - last_reb_date).days >= 90
                elif rebalance_policy in ("Custom Drift Band", "5% Drift Band"):
                    all_t = set(weights.keys()) | set(target_w.keys())
                    do_reb = max(
                        abs(weights.get(t, 0.0) - target_w.get(t, 0.0)) for t in all_t
                    ) >= drift_thresh

                if do_reb:
                    all_t = set(weights.keys()) | set(target_w.keys())
                    turnover = sum(abs(target_w.get(t, 0.0) - weights.get(t, 0.0)) for t in all_t)
                    total_turnover += turnover
                    total_cost_paid_turnover += turnover * eff_cost
                    if is_crisis_day:
                        crisis_trade_events += 1
                    slip_factor = max(0.0, 1.0 - turnover * eff_cost)
                    unit_nav[i] *= slip_factor
                    port_val[i] *= slip_factor
                    weights = target_w.copy()
                    last_reb_date = curr_ts
                    total_rebalances += 1

            risk_on_weights_hist[i] = 0.0 if current_regime == "Safe Assets" else 1.0
            active_regimes[i] = current_regime

    period_ret = (unit_nav[-1] / unit_nav[period_start_idx]) - 1.0
    final_label = f"Risk-On {curr_risk_on_w * 100.0:.0f}%" if is_continuous else current_regime
    trade_records.append(
        {
            "Start Date": sim_idx[period_start_idx].strftime("%Y-%m-%d"),
            "End Date": sim_idx[-1].strftime("%Y-%m-%d"),
            "Days": int((sim_idx[-1] - sim_idx[period_start_idx]).days),
            "Regime": final_label,
            "Period Return (%)": round(period_ret * 100.0, 2),
        }
    )

    unit_nav_series = pd.Series(unit_nav, index=sim_idx, name="Strategy")
    port_val_series = pd.Series(port_val, index=sim_idx, name="Portfolio Value")
    contrib_series = pd.Series(total_contrib, index=sim_idx, name="Total Contributed")
    regime_series = pd.Series(active_regimes, index=sim_idx, name="Regime")
    risk_on_series = pd.Series(risk_on_weights_hist * 100.0, index=sim_idx, name="Risk-On Weight (%)")

    bench_nav, bench_ticker = _build_benchmark_nav(sim_prices, bench_raw)
    bench_val = (bench_nav * start_val) if bench_nav is not None else None

    sleeve_navs: Dict[str, pd.Series] = {}
    sleeve_stats: Dict[str, Dict] = {}
    if include_sleeves:
        for reg_name in active_regs:
            if reg_name in alloc_map and alloc_map[reg_name]:
                s_nav = _simulate_static_sleeve(
                    asset_rets,
                    alloc_map[reg_name],
                    rebalance_policy,
                    drift_band_pct,
                    float(bt_cfg.get("annual_drag_pct", 0.05)),
                    float(bt_cfg.get("trading_cost_pct", 0.05)),
                )
                sleeve_navs[reg_name] = s_nav
                sleeve_stats[reg_name] = compute_performance_stats(s_nav, bench_nav, rf_annual)

    strat_stats = compute_performance_stats(unit_nav_series, bench_nav, rf_annual)
    bench_stats = (
        compute_performance_stats(bench_nav, bench_nav, rf_annual)
        if bench_nav is not None
        else {}
    )

    years = max((sim_idx[-1] - sim_idx[0]).days / 365.25, 1.0 / 252.0)
    dd_series = ((unit_nav_series / unit_nav_series.cummax()) - 1.0) * 100.0

    equity_df = pd.DataFrame(
        {
            "Portfolio Value": port_val_series,
            "Unit NAV": unit_nav_series * start_val,
            "Total Contributed": contrib_series,
            "Drawdown (%)": dd_series,
            "Regime": regime_series,
            "Risk-On Weight (%)": risk_on_series,
        },
        index=sim_idx,
    )
    if bench_val is not None:
        equity_df[f"Benchmark ({bench_ticker})"] = bench_val
    for reg_name, s_nav in sleeve_navs.items():
        equity_df[reg_name] = s_nav * start_val

    annual_df = (
        compute_annual_returns_table(
            unit_nav_series, bench_nav, sleeve_navs, f"Benchmark ({bench_ticker})"
        )
        if include_sleeves
        else pd.DataFrame()
    )

    reg_counts = regime_series.value_counts(normalize=True) * 100.0
    time_in_regime = {r: float(reg_counts.get(r, 0.0)) for r in active_regs}
    eff_avg_bps = (
        (total_cost_paid_turnover / total_turnover) * 10000.0
        if total_turnover > 0
        else base_cost_rate * 10000.0
    )

    return {
        "error": None,
        "clamped_note": clamped_note,
        "equity_df": equity_df,
        "signals_df": sig_df,
        "diagnostics": diagnostics,
        "strategy_stats": strat_stats,
        "benchmark_stats": bench_stats,
        "benchmark_ticker": bench_ticker,
        "sleeve_stats": sleeve_stats,
        "annual_df": annual_df,
        "trade_log": pd.DataFrame(trade_records).iloc[::-1].reset_index(drop=True),
        "total_switches": total_switches,
        "switches_per_year": total_switches / years,
        "total_rebalances": total_rebalances,
        "crisis_trade_events": crisis_trade_events,
        "effective_avg_slippage_bps": eff_avg_bps,
        "annual_turnover_pct": (total_turnover / years) * 100.0,
        "time_in_regime": time_in_regime,
        "avg_risk_on_pct": float(risk_on_series.mean()),
        "ending_value": float(port_val_series.iloc[-1]),
        "total_contributed": float(contrib_series.iloc[-1]),
    }


# =============================================================================
# FREE LOCAL 2D PARAMETER GRID SEARCH (VOLATILITY LADDERS + HAA)
# =============================================================================
def run_2d_grid_search(
    prices_df: pd.DataFrame,
    base_strat_cfg: Dict,
    x_param: str,
    x_values: List[float],
    y_param: str,
    y_values: List[float],
) -> Dict[str, pd.DataFrame]:
    """Sweep any two signal, HAA, or backtest parameters locally."""
    backtest_keys = {"drift_band_pct", "trading_cost_pct"}
    haa_keys = {
        "haa_top_n": "top_n",
        "haa_def_top_n": "def_top_n",
        "haa_target_leverage": "target_leverage",
        "haa_rebalance_delay_days": "rebalance_delay_days",
        "haa_financing_spread_pct": "financing_spread_pct",
        "haa_swap_er_pct": "swap_er_pct",
        "haa_cov_lookback_days": "cov_lookback_days",
        "haa_credit_canary_sma_days": "credit_canary_sma_days",
        "haa_ief_shy_sma_days": "ief_shy_sma_days",
    }
    hgsa_keys = {
        "hgsa_sleeve2_vol_threshold": "sleeve2_vol_threshold",
        "hgsa_inv_vol_days": "inv_vol_days",
        "hgsa_def_valve_sma_days": "def_valve_sma_days",
    }

    def _apply_param(cfg_obj: Dict, p_name: str, p_val: float) -> None:
        if p_name in backtest_keys:
            cfg_obj["backtest"][p_name] = p_val
        elif p_name in haa_keys:
            k_real = haa_keys[p_name]
            cfg_obj["haa"][k_real] = int(round(p_val)) if k_real in ("top_n", "def_top_n", "rebalance_delay_days", "cov_lookback_days", "credit_canary_sma_days", "ief_shy_sma_days") else float(p_val)
            if k_real == "target_leverage" and float(p_val) != 1.0:
                cfg_obj["haa"]["leverage_mode"] = "Synthetic Target Leverage (Daily Reset - Financing)"
        elif p_name in hgsa_keys:
            k_real = hgsa_keys[p_name]
            cfg_obj.setdefault("hgsa", _base_hgsa_defaults())[k_real] = (
                int(round(p_val)) if k_real in ("inv_vol_days", "def_valve_sma_days") else float(p_val)
            )
        else:
            cfg_obj["signals"][p_name] = p_val
            if p_name == "s4_vol_days" and is_hgsa_mode(cfg_obj.get("engine_mode", "")):
                cfg_obj.setdefault("hgsa", _base_hgsa_defaults())["sleeve2_vol_days"] = int(round(p_val))
            if p_name == "s4_delay_days":
                for k in ["s0_delay_days", "s1_delay_days", "s2_delay_days", "s5_delay_days", "mm_delay_days", "vix_delay_days", "sma_delay_days", "ief_shy_delay_days"]:
                    cfg_obj["signals"][k] = p_val
                if is_hgsa_mode(cfg_obj.get("engine_mode", "")):
                    cfg_obj.setdefault("hgsa", _base_hgsa_defaults())["def_valve_delay_days"] = int(round(p_val))

    records = []
    for y_val in y_values:
        for x_val in x_values:
            test_cfg = copy.deepcopy(base_strat_cfg)
            _apply_param(test_cfg, x_param, x_val)
            _apply_param(test_cfg, y_param, y_val)

            res = run_backtest(prices_df, test_cfg, include_sleeves=False)
            if res.get("error"):
                records.append(
                    {
                        "X": x_val, "Y": y_val,
                        "UPI": np.nan, "CAGR (%)": np.nan,
                        "Max DD (%)": np.nan, "Sharpe": np.nan, "Switches/Yr": np.nan,
                    }
                )
            else:
                st_m = res["strategy_stats"]
                records.append(
                    {
                        "X": x_val,
                        "Y": y_val,
                        "UPI": round(st_m["upi"], 2),
                        "CAGR (%)": round(st_m["cagr"] * 100.0, 2),
                        "Max DD (%)": round(st_m["max_drawdown"] * 100.0, 2),
                        "Sharpe": round(st_m["sharpe"], 2),
                        "Switches/Yr": round(res["switches_per_year"], 2),
                    }
                )

    df = pd.DataFrame(records)
    grids: Dict[str, pd.DataFrame] = {}
    for metric in ["UPI", "CAGR (%)", "Max DD (%)", "Sharpe", "Switches/Yr"]:
        grids[metric] = df.pivot(index="Y", columns="X", values=metric)
    return grids




def compute_rolling_returns_tables(
    equity_df: pd.DataFrame,
    bench_ticker: str,
    window_years: int = 5,
    sample_freq: str = "Year-End Periods",
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[str]]:
    """
    Compute rolling X-year annualized returns (CAGR %) across Strategy, Benchmark,
    and active static sleeves.

    Returns:
      summary_df: Portfolio-level stats across all daily rolling X-year windows
                  (Average, Median, Best, Worst, % Positive, % Beat Benchmark).
      periods_df: Color-codable period-by-period rolling X-year CAGR table sampled
                  at calendar Year-End or Month-End dates (newest first).
      note:       Optional info/warning message if the backtest is shorter than X years.
    """
    win_yrs = max(1, int(window_years))
    if equity_df is None or equity_df.empty or "Unit NAV" not in equity_df.columns:
        return pd.DataFrame(), pd.DataFrame(), "No backtest equity curve available."

    idx = equity_df.index
    total_span_yrs = float((idx[-1] - idx[0]).days) / 365.25
    cutoff_dt = idx[0] + pd.DateOffset(years=win_yrs)
    if idx[-1] < cutoff_dt:
        return (
            pd.DataFrame(),
            pd.DataFrame(),
            (
                f"Backtest span ({total_span_yrs:.2f} years: {idx[0].strftime('%Y-%m-%d')} to "
                f"{idx[-1].strftime('%Y-%m-%d')}) is shorter than {win_yrs} years. "
                f"Lower the rolling window to {max(1, int(total_span_yrs))} year(s) or expand Start Date."
            ),
        )

    bench_col = f"Benchmark ({bench_ticker})" if bench_ticker else ""
    series_map: Dict[str, pd.Series] = {"Strategy": equity_df["Unit NAV"].astype(float)}
    if bench_col and bench_col in equity_df.columns:
        series_map[bench_col] = equity_df[bench_col].astype(float)
    for reg_name in ["Ultra-Calm", "Calm Bull", "Volatile Bull", "Safe Assets"]:
        if reg_name in equity_df.columns:
            series_map[reg_name] = equity_df[reg_name].astype(float)

    # Precompute exact start index and exact elapsed years for every valid end date
    valid_end_positions = np.where(idx >= cutoff_dt)[0]
    if len(valid_end_positions) == 0:
        return pd.DataFrame(), pd.DataFrame(), f"Not enough trading days for {win_yrs}-year rolling windows."

    start_positions = np.empty(len(valid_end_positions), dtype=np.int64)
    elapsed_years = np.empty(len(valid_end_positions), dtype=np.float64)
    for k_i, end_pos in enumerate(valid_end_positions):
        target_start = idx[end_pos] - pd.DateOffset(years=win_yrs)
        st_pos = int(idx.searchsorted(target_start, side="right")) - 1
        if st_pos < 0:
            st_pos = 0
        start_positions[k_i] = st_pos
        elapsed_years[k_i] = max(float((idx[end_pos] - idx[st_pos]).days) / 365.25, 0.25)

    end_dates = idx[valid_end_positions]
    start_dates = idx[start_positions]

    # Compute daily rolling CAGR (%) for every series
    rolling_cagrs: Dict[str, np.ndarray] = {}
    for col_name, s in series_map.items():
        vals = s.to_numpy(dtype=np.float64)
        v_end = vals[valid_end_positions]
        v_start = vals[start_positions]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where((v_start > 0.0) & (v_end > 0.0), v_end / v_start, np.nan)
            cagr_arr = (np.power(ratio, 1.0 / elapsed_years) - 1.0) * 100.0
        rolling_cagrs[col_name] = cagr_arr

    # 1. Summary table across all daily rolling X-year windows
    has_bench = bool(bench_col and bench_col in rolling_cagrs)
    bench_arr = rolling_cagrs[bench_col] if has_bench else None

    summary_rows: List[Dict] = []
    for col_name, arr in rolling_cagrs.items():
        finite_mask = np.isfinite(arr)
        clean = arr[finite_mask]
        if len(clean) == 0:
            continue
        best_i = int(np.nanargmax(arr))
        worst_i = int(np.nanargmin(arr))
        best_span = f"{start_dates[best_i].strftime('%Y-%m')} to {end_dates[best_i].strftime('%Y-%m')}"
        worst_span = f"{start_dates[worst_i].strftime('%Y-%m')} to {end_dates[worst_i].strftime('%Y-%m')}"
        pos_pct = float(np.mean(clean > 0.0) * 100.0)

        row_d: Dict = {
            "Portfolio": col_name,
            "Daily Windows": int(len(clean)),
            f"Avg {win_yrs}Y CAGR": f"{float(np.mean(clean)):+.2f}%",
            f"Median {win_yrs}Y CAGR": f"{float(np.median(clean)):+.2f}%",
            f"Best {win_yrs}Y CAGR": f"{float(arr[best_i]):+.2f}% ({best_span})",
            f"Worst {win_yrs}Y CAGR": f"{float(arr[worst_i]):+.2f}% ({worst_span})",
            "Positive (%)": f"{pos_pct:.1f}%",
        }
        if has_bench:
            if col_name == bench_col:
                row_d["Beat Benchmark (%)"] = "-"
            else:
                both_ok = np.isfinite(arr) & np.isfinite(bench_arr)
                beat_pct = float(np.mean(arr[both_ok] > bench_arr[both_ok]) * 100.0) if np.any(both_ok) else np.nan
                row_d["Beat Benchmark (%)"] = f"{beat_pct:.1f}%" if pd.notna(beat_pct) else "-"
        summary_rows.append(row_d)

    summary_df = pd.DataFrame(summary_rows)

    # 2. Period-by-period rolling table sampled at Year-End or Month-End (newest first)
    roll_df = pd.DataFrame(rolling_cagrs, index=end_dates)
    roll_df["_start_dt"] = start_dates

    if sample_freq == "Month-End Periods":
        grp_keys = [end_dates.year, end_dates.month]
    else:
        grp_keys = [end_dates.year]

    sampled = roll_df.groupby(grp_keys, sort=True).last()
    # Recover exact end date per group
    sampled_end_dts = pd.Series(end_dates, index=end_dates).groupby(grp_keys, sort=True).last()
    sampled = sampled.iloc[::-1]
    sampled_end_dts = sampled_end_dts.iloc[::-1]

    period_rows: List[Dict] = []
    for (_, row_s), e_dt in zip(sampled.iterrows(), sampled_end_dts.values):
        s_dt = pd.Timestamp(row_s["_start_dt"])
        e_ts = pd.Timestamp(e_dt)
        p_row: Dict = {
            f"Rolling {win_yrs}Y Period": f"{s_dt.strftime('%Y-%m')} to {e_ts.strftime('%Y-%m')}",
            "Strategy": float(row_s["Strategy"]),
        }
        if has_bench:
            p_row[bench_col] = float(row_s[bench_col])
            p_row["vs. Benchmark"] = float(row_s["Strategy"] - row_s[bench_col])
        for col_name in series_map.keys():
            if col_name not in ("Strategy", bench_col):
                p_row[col_name] = float(row_s[col_name])
        period_rows.append(p_row)

    periods_df = pd.DataFrame(period_rows)
    return summary_df, periods_df, None


# =============================================================================
# TABLE COLOR STYLING
# =============================================================================
def _color_return_cell(val: float) -> str:
    if pd.isna(val):
        return ""
    v = float(val)
    if v > 0:
        t = min(v / 25.0, 1.0)
        # Opaque emerald ramp (#14532d -> #15803d) with crisp near-white text (>= 5.0:1 WCAG AA on dark & light)
        r = int(round(20 + (21 - 20) * t))
        g = int(round(83 + (128 - 83) * t))
        b = int(round(45 + (61 - 45) * t))
        return f"background-color: #{r:02x}{g:02x}{b:02x}; color: #f0fdf4; font-weight: 600;"
    if v < 0:
        t = min(abs(v) / 12.0, 1.0)
        # Opaque crimson ramp (#7f1d1d -> #b91c1c) with crisp near-white text (>= 6.4:1 WCAG AA on dark & light)
        r = int(round(127 + (185 - 127) * t))
        g = int(round(29 + (28 - 29) * t))
        b = int(round(29 + (28 - 29) * t))
        return f"background-color: #{r:02x}{g:02x}{b:02x}; color: #fef2f2; font-weight: 600;"
    return "background-color: #334155; color: #f8fafc; font-weight: 500;"


def _color_action_cell(val: str) -> str:
    if val == "BUY":
        return "background-color: #15803d; color: #ffffff; font-weight: 700;"
    if val == "SELL":
        return "background-color: #b91c1c; color: #ffffff; font-weight: 700;"
    if str(val).startswith("SKIP"):
        return "background-color: #475569; color: #f8fafc; font-weight: 600;"
    return "background-color: #334155; color: #e2e8f0; font-weight: 600;"


def style_trade_log(df: pd.DataFrame):
    styler = df.style.format({"Period Return (%)": "{:+.2f}%"})
    if hasattr(styler, "map"):
        return styler.map(_color_return_cell, subset=["Period Return (%)"])
    return styler.applymap(_color_return_cell, subset=["Period Return (%)"])


def style_annual_returns(df: pd.DataFrame):
    pct_cols = [c for c in df.columns if c != "Year"]
    fmt = {c: "{:+.2f}%" for c in pct_cols}
    styler = df.style.format(fmt, na_rep="-")
    if hasattr(styler, "map"):
        return styler.map(_color_return_cell, subset=pct_cols)
    return styler.applymap(_color_return_cell, subset=pct_cols)


def style_rolling_returns(df: pd.DataFrame):
    pct_cols = [c for c in df.columns if not c.startswith("Rolling ")]
    fmt = {c: "{:+.2f}%" for c in pct_cols}
    styler = df.style.format(fmt, na_rep="-")
    if hasattr(styler, "map"):
        return styler.map(_color_return_cell, subset=pct_cols)
    return styler.applymap(_color_return_cell, subset=pct_cols)


def style_order_ticket(df: pd.DataFrame):
    styler = df.style.format(
        {
            "Target Weight (%)": "{:.1f}%",
            "Ref Price ($)": "${:,.2f}",
            "Target Value ($)": "${:,.2f}",
            "Target Shares": "{:,.3f}",
            "Current Shares": "{:,.3f}",
            "Share Delta": "{:+,.3f}",
            "Est. Trade ($)": "${:+,.2f}",
        },
        na_rep="-",
    )
    if hasattr(styler, "map"):
        return styler.map(_color_action_cell, subset=["Trade Action"])
    return styler.applymap(_color_action_cell, subset=["Trade Action"])


# =============================================================================
# META-PORTFOLIO BLENDER & STRATEGY CORRELATION ENGINE (UPGRADE 3)
# =============================================================================
def resolve_meta_sleeve_spec(
    source_str: str, cfg_strategies: Dict
) -> Tuple[str, str, Optional[str], Optional[Dict[str, float]]]:
    """
    Resolve a Meta-Portfolio sleeve source string into:
      (kind, display_label, strat_key_or_none, static_weights_or_none)
    Supports:
      - Strategy key (e.g., 'lv_ladder', 'baa_g12', 'aaa_mv')
      - Strategy name (exact match)
      - Static ticker/blend prefixed with 'STATIC:' (e.g., 'STATIC:SPY', 'STATIC:RSSB', 'STATIC:60% SPY, 40% IEF')
    """
    raw = str(source_str or "").strip()
    if not raw:
        return "invalid", "", None, None
    if raw in cfg_strategies:
        return "strategy", str(cfg_strategies[raw]["name"]), raw, None
    for sk, sc in cfg_strategies.items():
        if str(sc.get("name", "")).strip().lower() == raw.lower():
            return "strategy", str(sc["name"]), sk, None
    if raw.upper().startswith("STATIC:"):
        spec = raw[7:].strip()
        w_map, lbl = parse_benchmark_spec(spec)
        return "static", f"Static: {lbl}", None, w_map
    # Fallback: treat raw text as a static ticker/blend expression
    w_map, lbl = parse_benchmark_spec(raw)
    return "static", f"Static: {lbl}", None, w_map


def collect_meta_portfolio_tickers(cfg: Dict, meta_cfg: Dict) -> List[str]:
    """Collect every ticker needed to backtest and price a Meta-Portfolio blend."""
    from config_data import collect_required_tickers

    req = {"SPY"}
    bench_w, _ = parse_benchmark_spec(str(meta_cfg.get("benchmark_ticker", "SPY")))
    req.update(bench_w.keys())

    strategies = cfg.get("strategies", {})
    for row in meta_cfg.get("sleeves", []):
        w_val = float(row.get("weight", 0.0))
        if w_val <= 1e-6:
            continue
        kind, _, sk, static_w = resolve_meta_sleeve_spec(row.get("source", ""), strategies)
        if kind == "strategy" and sk and sk in strategies:
            req.update(collect_required_tickers(strategies[sk]))
        elif kind == "static" and static_w:
            req.update(static_w.keys())

    for t in meta_cfg.get("current_shares", {}).keys():
        tu = str(t).strip().upper()
        if tu:
            req.add(tu)
    return sorted(t for t in req if t)


def run_meta_portfolio_backtest(
    prices_df: pd.DataFrame,
    cfg: Dict,
    meta_cfg: Dict,
    rf_annual: float = 0.03,
) -> Dict:
    """
    Combine multiple tactical strategies and/or static ETF sleeves into a single
    blended portfolio with honest sleeve-level rebalancing, All-Days vs. Stress-Days
    correlation matrices, and a consolidated netted ETF order map.
    """
    if prices_df is None or prices_df.empty:
        return {"error": "No price data loaded for Meta-Portfolio Blender."}

    strategies = cfg.get("strategies", {})
    raw_sleeves = meta_cfg.get("sleeves", [])
    parsed_sleeves: List[Dict] = []
    tot_w_pct = 0.0

    for row in raw_sleeves:
        try:
            w_pct = float(row.get("weight", 0.0))
        except Exception:
            continue
        if w_pct <= 1e-6:
            continue
        kind, lbl, sk, static_w = resolve_meta_sleeve_spec(row.get("source", ""), strategies)
        if kind == "invalid":
            continue
        parsed_sleeves.append(
            {
                "source": str(row.get("source", "")),
                "kind": kind,
                "label": lbl,
                "strat_key": sk,
                "static_weights": static_w,
                "weight_pct": w_pct,
            }
        )
        tot_w_pct += w_pct

    if not parsed_sleeves or tot_w_pct <= 0:
        return {"error": "Add at least one sleeve with a positive weight (%) to build a Meta-Portfolio."}
    if abs(tot_w_pct - 100.0) > 0.15:
        return {"error": f"Sleeve weights currently total {tot_w_pct:.1f}% (must equal 100.0%)."}

    # Normalize weights cleanly to 1.0 and merge duplicate sleeves if user listed same source twice
    merged_sleeves: List[Dict] = []
    by_label_idx: Dict[str, int] = {}
    for s in parsed_sleeves:
        w_dec = s["weight_pct"] / tot_w_pct
        if s["label"] in by_label_idx:
            merged_sleeves[by_label_idx[s["label"]]]["weight"] += w_dec
        else:
            by_label_idx[s["label"]] = len(merged_sleeves)
            merged_sleeves.append({**s, "weight": w_dec})

    # Run each component on the full available price frame first to preserve full warmup
    comp_navs: Dict[str, pd.Series] = {}
    comp_live_weights: Dict[str, Dict[str, float]] = {}
    comp_live_status: Dict[str, str] = {}
    comp_switches_yr: Dict[str, float] = {}
    skipped: List[str] = []

    for sl in merged_sleeves:
        lbl = sl["label"]
        if sl["kind"] == "strategy":
            sk = sl["strat_key"]
            sc = copy.deepcopy(strategies[sk])
            # Run unit-NAV simulation from earliest available date so common intersection is maximized
            sc["backtest"]["starting_value"] = 10000.0
            sc["backtest"]["start_date"] = "1985-01-01"
            sc["backtest"]["end_date"] = meta_cfg.get("end_date", sc["backtest"].get("end_date"))
            sc["backtest"]["recurring_cashflow"] = 0.0
            sc["backtest"]["one_time_cashflows"] = []
            res = run_backtest(prices_df, sc, rf_annual=rf_annual, include_sleeves=False)
            if res.get("error"):
                skipped.append(f"{lbl}: {res['error']}")
                continue
            eq = res["equity_df"]
            s_nav = (eq["Unit NAV"] / float(eq["Unit NAV"].iloc[0])).dropna().astype(float)
            comp_navs[lbl] = s_nav
            diag = res["diagnostics"]
            em = sc.get("engine_mode", ENGINE_MODES[0])
            tgt_w = dict(diag.get("target_weights_today", {}))
            if not tgt_w:
                alloc_m = normalize_allocations(sc["allocations"])
                if em == "Continuous Inverse-Vol (Moreira & Muir)":
                    tgt_w = blend_weights(
                        alloc_m.get("Calm Bull", {}),
                        alloc_m.get("Safe Assets", {}),
                        float(diag.get("mm_delayed_w_latest", 1.0)),
                    )
                else:
                    tgt_w = alloc_m.get(diag.get("delayed_regime_latest", "Calm Bull"), {})
            comp_live_weights[lbl] = tgt_w
            if is_haa_mode(em) or is_hgsa_mode(em) or is_v106_mode(em):
                comp_live_status[lbl] = diag.get("active_holdings_str", "-")
            elif em == "Continuous Inverse-Vol (Moreira & Muir)":
                comp_live_status[lbl] = f"{float(diag.get('mm_delayed_w_latest', 1.0)) * 100.0:.0f}% Risk-On"
            else:
                comp_live_status[lbl] = str(diag.get("delayed_regime_latest", "-"))
            comp_switches_yr[lbl] = float(res.get("switches_per_year", 0.0))
        else:
            st_w = sl["static_weights"] or {}
            avail_t = [t for t in st_w.keys() if t in prices_df.columns and not prices_df[t].dropna().empty]
            if not avail_t:
                skipped.append(f"{lbl}: missing price data")
                continue
            sub_p = prices_df[avail_t].dropna().sort_index()
            norm_st = {t: st_w[t] / sum(st_w[x] for x in avail_t) for t in avail_t}
            if len(norm_st) == 1:
                only_t = avail_t[0]
                s_nav = (sub_p[only_t] / float(sub_p[only_t].iloc[0])).astype(float)
            else:
                s_rets = sub_p.pct_change().fillna(0.0)
                s_nav = _simulate_static_sleeve(
                    s_rets, norm_st, "Switch + 90-Day Quarterly", 5.0, 0.0, 0.0
                )
            comp_navs[lbl] = s_nav
            comp_live_weights[lbl] = norm_st
            comp_live_status[lbl] = "Static Buy & Hold"
            comp_switches_yr[lbl] = 0.0

    if skipped:
        return {"error": "Unable to evaluate sleeve(s): " + " | ".join(skipped)}
    if not comp_navs:
        return {"error": "No valid component sleeves available."}

    # Align exact common daily window
    common_idx = None
    for s_nav in comp_navs.values():
        common_idx = s_nav.index if common_idx is None else common_idx.intersection(s_nav.index)

    if common_idx is None or len(common_idx) < 20:
        return {"error": "Selected sleeves do not share enough overlapping trading days (need >= 20)."}

    req_start = pd.Timestamp(meta_cfg.get("start_date", "2001-01-01"))
    req_end = pd.Timestamp(meta_cfg.get("end_date", common_idx[-1].strftime("%Y-%m-%d")))
    sim_idx = common_idx[(common_idx >= req_start) & (common_idx <= req_end)]
    if len(sim_idx) < 20:
        sim_idx = common_idx

    labels = [sl["label"] for sl in merged_sleeves]
    target_w_map = {sl["label"]: float(sl["weight"]) for sl in merged_sleeves}
    comp_aligned_nav = pd.DataFrame(
        {lbl: comp_navs[lbl].loc[sim_idx] / float(comp_navs[lbl].loc[sim_idx].iloc[0]) for lbl in labels},
        index=sim_idx,
    )
    comp_daily_rets = comp_aligned_nav.pct_change().fillna(0.0)

    # Honest Meta-Sleeve Rebalance simulation (never fakes daily rebalancing)
    reb_policy = str(meta_cfg.get("rebalance_policy", "Quarterly (90-Day)"))
    meta_cost_rate = max(0.0, float(meta_cfg.get("trading_cost_pct", 0.05))) / 100.0
    start_val = float(meta_cfg.get("starting_value", 10000.0))

    n = len(sim_idx)
    blend_nav = np.ones(n, dtype=float)
    cur_w = dict(target_w_map)
    last_reb_dt = sim_idx[0]
    meta_rebal_events = 0
    meta_turnover = 0.0

    pending_reb = False
    for i in range(1, n):
        prev_ts = sim_idx[i - 1]
        curr_ts = sim_idx[i]
        r_row = comp_daily_rets.iloc[i]

        day_ret = sum(cur_w[lbl] * float(r_row[lbl]) for lbl in labels)
        blend_nav[i] = max(1e-9, blend_nav[i - 1] * (1.0 + day_ret))

        denom = 1.0 + day_ret
        if denom > 0:
            cur_w = {lbl: cur_w[lbl] * (1.0 + float(r_row[lbl])) / denom for lbl in labels}

        # v5.1: Execute any meta rebalance triggered at prior close (t+1 execution matches live SOP)
        if pending_reb:
            t_over = sum(abs(target_w_map[lbl] - cur_w[lbl]) for lbl in labels)
            if t_over > 1e-4:
                meta_turnover += t_over
                blend_nav[i] *= max(0.0, 1.0 - t_over * meta_cost_rate)
                cur_w = dict(target_w_map)
                last_reb_dt = curr_ts
                meta_rebal_events += 1
            pending_reb = False

        trigger_reb = False
        if reb_policy == "Quarterly (90-Day)":
            trigger_reb = (curr_ts - last_reb_dt).days >= 90
        elif reb_policy == "Monthly (Month-End)":
            if i < n - 1:
                next_ts = sim_idx[i + 1]
                trigger_reb = (next_ts.month != curr_ts.month) or (next_ts.year != curr_ts.year)
        elif reb_policy == "Monthly (Month-End, 5% Drift Band)":
            if i < n - 1:
                next_ts = sim_idx[i + 1]
                is_me_day = (next_ts.month != curr_ts.month) or (next_ts.year != curr_ts.year)
                trigger_reb = is_me_day and (max(abs(cur_w[lbl] - target_w_map[lbl]) for lbl in labels) >= 0.05)
        elif reb_policy == "5% Sleeve Drift Band":
            trigger_reb = max(abs(cur_w[lbl] - target_w_map[lbl]) for lbl in labels) >= 0.05
        elif reb_policy == "10% Sleeve Drift Band":
            trigger_reb = max(abs(cur_w[lbl] - target_w_map[lbl]) for lbl in labels) >= 0.10

        if trigger_reb:
            pending_reb = True

    blend_nav_s = pd.Series(blend_nav, index=sim_idx, name="Blended Meta-Portfolio")
    blend_dd_s = ((blend_nav_s / blend_nav_s.cummax()) - 1.0) * 100.0

    # Benchmark on same sim_idx
    bench_spec = str(meta_cfg.get("benchmark_ticker", "SPY"))
    bench_nav, bench_label = _build_benchmark_nav(prices_df.reindex(sim_idx).ffill(), bench_spec)

    blend_stats = compute_performance_stats(blend_nav_s, bench_nav, rf_annual)
    bench_stats = compute_performance_stats(bench_nav, bench_nav, rf_annual) if bench_nav is not None else {}
    comp_stats: Dict[str, Dict] = {}
    for lbl in labels:
        comp_stats[lbl] = compute_performance_stats(comp_aligned_nav[lbl], bench_nav, rf_annual)

    # Diversification benefit metrics (Blended vs. weighted-average standalone sleeve metrics)
    w_avg_dd = sum(target_w_map[lbl] * abs(comp_stats[lbl]["max_drawdown"]) for lbl in labels) * 100.0
    w_avg_vol = sum(target_w_map[lbl] * comp_stats[lbl]["volatility"] for lbl in labels) * 100.0
    w_avg_upi = sum(target_w_map[lbl] * comp_stats[lbl]["upi"] for lbl in labels)
    dd_saved_pts = w_avg_dd - abs(blend_stats["max_drawdown"]) * 100.0
    vol_saved_pts = w_avg_vol - blend_stats["volatility"] * 100.0
    upi_lift = blend_stats["upi"] - w_avg_upi

    # Build All-Days vs. Stress-Days (SPY down > 1%) Correlation Matrices
    corr_rets_df = comp_daily_rets.copy()
    spy_stress_mask = None
    if "SPY" in prices_df.columns and not prices_df["SPY"].dropna().empty:
        spy_s = prices_df["SPY"].reindex(sim_idx).ffill()
        spy_ret = spy_s.pct_change().fillna(0.0)
        if "Static: SPY" not in corr_rets_df.columns:
            corr_rets_df["SPY (Market)"] = spy_ret
        spy_stress_mask = spy_ret < -0.01

    corr_all = corr_rets_df.iloc[1:].corr()
    stress_day_count = 0
    if spy_stress_mask is not None:
        stress_sub = corr_rets_df.loc[spy_stress_mask]
        stress_day_count = int(len(stress_sub))
        corr_stress = stress_sub.corr() if stress_day_count >= 10 else pd.DataFrame()
    else:
        corr_stress = pd.DataFrame()

    # Average pairwise correlation among blended sleeves (excluding SPY market column)
    def _avg_off_diag(cmat: pd.DataFrame, cols: List[str]) -> float:
        if cmat.empty or len(cols) < 2:
            return np.nan
        sub_m = cmat.loc[cols, cols].to_numpy(dtype=np.float64)
        vals = [sub_m[a, b] for a in range(len(cols)) for b in range(a + 1, len(cols)) if np.isfinite(sub_m[a, b])]
        return float(np.mean(vals)) if vals else np.nan

    avg_corr_all = _avg_off_diag(corr_all, labels)
    avg_corr_stress = _avg_off_diag(corr_stress, labels) if not corr_stress.empty else np.nan

    # Consolidated & Netted Live Target ETF Weights across all sleeves
    netted_weights: Dict[str, float] = {}
    etf_sleeve_contrib: Dict[str, Dict[str, float]] = {}
    for sl in merged_sleeves:
        lbl = sl["label"]
        sw = float(sl["weight"])
        for tkr, ew in comp_live_weights[lbl].items():
            c_w = sw * ew
            if abs(c_w) > 1e-6:
                netted_weights[tkr] = netted_weights.get(tkr, 0.0) + c_w
                etf_sleeve_contrib.setdefault(tkr, {})[lbl] = c_w

    overlapping_etfs = sorted(t for t, m in etf_sleeve_contrib.items() if len(m) >= 2)

    sleeve_live_rows = []
    for sl in merged_sleeves:
        lbl = sl["label"]
        sleeve_live_rows.append(
            {
                "Sleeve": lbl,
                "Target Weight (%)": round(sl["weight"] * 100.0, 1),
                "Live Status / Holdings": comp_live_status[lbl],
                "Live ETF Mix": _format_holdings_str(comp_live_weights[lbl]),
                "Standalone CAGR": f"{comp_stats[lbl]['cagr'] * 100.0:.2f}%",
                "Standalone Max DD": f"{comp_stats[lbl]['max_drawdown'] * 100.0:.2f}%",
                "Standalone UPI": f"{comp_stats[lbl]['upi']:.2f}",
            }
        )

    # ETF contribution matrix table
    contrib_rows = []
    for tkr, tot_w in sorted(netted_weights.items(), key=lambda kv: (-kv[1], kv[0])):
        r_d: Dict = {"Ticker": tkr, "Consolidated Weight (%)": round(tot_w * 100.0, 2)}
        for lbl in labels:
            r_d[lbl] = round(etf_sleeve_contrib.get(tkr, {}).get(lbl, 0.0) * 100.0, 2)
        r_d["Shared Across Sleeves?"] = "Yes (Netted)" if tkr in overlapping_etfs else "No"
        contrib_rows.append(r_d)

    # Equity curve DataFrame
    eq_df = pd.DataFrame(
        {
            "Blended Meta-Portfolio": blend_nav_s * start_val,
            "Unit NAV": blend_nav_s * start_val,
            "Drawdown (%)": blend_dd_s,
        },
        index=sim_idx,
    )
    if bench_nav is not None:
        eq_df[f"Benchmark ({bench_label})"] = bench_nav * start_val
    for lbl in labels:
        eq_df[lbl] = comp_aligned_nav[lbl] * start_val

    annual_df = compute_annual_returns_table(
        blend_nav_s,
        bench_nav,
        {lbl: comp_aligned_nav[lbl] for lbl in labels},
        f"Benchmark ({bench_label})",
    )

    years = max((sim_idx[-1] - sim_idx[0]).days / 365.25, 1.0 / 252.0)

    return {
        "error": None,
        "clamped_note": (
            f"Meta-Portfolio Daily-Close Backtest: {sim_idx[0].date()} to {sim_idx[-1].date()} "
            f"({years:.1f} yrs | {len(labels)} sleeves | Meta-Rebalance: {reb_policy} | "
            f"{meta_rebal_events} meta-rebalances, {(meta_turnover / years) * 100.0:.1f}%/yr meta-turnover)."
        ),
        "equity_df": eq_df,
        "annual_df": annual_df,
        "labels": labels,
        "target_weights_sleeves": target_w_map,
        "blended_stats": blend_stats,
        "benchmark_stats": bench_stats,
        "benchmark_label": bench_label,
        "component_stats": comp_stats,
        "component_switches_yr": comp_switches_yr,
        "diversification": {
            "weighted_avg_dd_pct": -w_avg_dd,
            "dd_saved_pts": dd_saved_pts,
            "weighted_avg_vol_pct": w_avg_vol,
            "vol_saved_pts": vol_saved_pts,
            "weighted_avg_upi": w_avg_upi,
            "upi_lift": upi_lift,
            "avg_corr_all": avg_corr_all,
            "avg_corr_stress": avg_corr_stress,
            "stress_day_count": stress_day_count,
        },
        "corr_all": corr_all,
        "corr_stress": corr_stress,
        "netted_target_weights": netted_weights,
        "overlapping_etfs": overlapping_etfs,
        "sleeve_live_df": pd.DataFrame(sleeve_live_rows),
        "etf_contrib_df": pd.DataFrame(contrib_rows),
        "meta_rebal_events": meta_rebal_events,
        "meta_turnover_yr_pct": (meta_turnover / years) * 100.0,
        "ending_value": float(blend_nav_s.iloc[-1] * start_val),
    }


def _color_corr_cell(val: float) -> str:
    if pd.isna(val):
        return ""
    v = float(np.clip(val, -1.0, 1.0))
    if v >= 0.75:
        return "background-color: #991b1b; color: #ffffff; font-weight: 700;"
    if v >= 0.45:
        return "background-color: #92400e; color: #fef3c7; font-weight: 600;"
    if v <= 0.15:
        return "background-color: #166534; color: #ffffff; font-weight: 700;"
    return "background-color: #1e40af; color: #eff6ff; font-weight: 500;"


def style_corr_matrix(df: pd.DataFrame):
    styler = df.style.format("{:.2f}", na_rep="-")
    if hasattr(styler, "map"):
        return styler.map(_color_corr_cell)
    return styler.applymap(_color_corr_cell)
