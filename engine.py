import copy
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config_data import (
    ENGINE_MODES,
    HAA_LEVERAGE_MODES,
    VOL_ESTIMATOR_OPTIONS,
    get_active_regimes,
    is_haa_mode,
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
# HYBRID ASSET ALLOCATION (HAA) & LEVERAGED / RETURN-STACKED HAA ENGINE
# =============================================================================
def _clean_haa_config(strat_cfg: Dict) -> Dict:
    haa = strat_cfg.get("haa", {}) or {}
    canary = str(haa.get("canary_ticker", "TIP")).strip().upper() or "TIP"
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

    return {
        "canary_ticker": canary,
        "lookback_months": lookbacks,
        "top_n": max(1, min(int(haa.get("top_n", 4)), len(off_rows))),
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
    }


def _get_month_end_positions(idx: pd.DatetimeIndex) -> Tuple[List[int], bool]:
    """Return integer indices of completed month-end trading days and whether idx[-1] is month-end."""
    n = len(idx)
    if n == 0:
        return [], False
    months = idx.month.to_numpy()
    years = idx.year.to_numpy()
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


def _compute_haa_slot_allocation(
    scores_row: Dict[str, float],
    haa_cfg: Dict,
    available_cols: set,
) -> Tuple[str, Dict[Tuple[str, bool], float], Dict[str, float], float, str, List[Dict]]:
    """
    Evaluate HAA rules on a single snapshot of 13612U scores.
    Returns:
      regime_label ("Calm Bull" or "Safe Assets"),
      slot_weights {(exec_ticker, is_offensive_slot): weight},
      display_weights {exec_ticker: total_weight},
      risk_on_fraction (0.0 to 1.0),
      best_defensive_ticker,
      ranked_breakdown_rows
    """
    canary_t = haa_cfg["canary_ticker"]
    canary_sc = float(scores_row.get(canary_t, np.nan))
    canary_on = bool(np.isfinite(canary_sc) and canary_sc > 0.0)

    def_rows = haa_cfg["defensive_universe"]
    def_scored = [
        (r["ticker"], float(scores_row.get(r["ticker"], -1e9)), r["label"])
        for r in def_rows
    ]
    def_scored.sort(key=lambda x: x[1], reverse=True)
    best_def = def_scored[0][0]

    off_rows = haa_cfg["offensive_universe"]
    top_n = haa_cfg["top_n"]
    use_2x_swap = haa_cfg["leverage_mode"] == "2x Leveraged ETF Mapping (Auto-Swap)"
    apply_def_lev = haa_cfg["apply_leverage_to_defensive"]
    off_2x_lookup = {r["ticker"]: r["lev2x_ticker"] for r in off_rows}

    def _resolve_exec_ticker(base_t: str, is_off_slot: bool) -> str:
        if not use_2x_swap:
            return base_t
        if is_off_slot or (apply_def_lev and base_t != "BIL"):
            cand = off_2x_lookup.get(base_t, base_t)
            if cand in available_cols:
                return cand
        return base_t

    off_scored = [
        (r["ticker"], float(scores_row.get(r["ticker"], -1e9)), r["label"], r["lev2x_ticker"])
        for r in off_rows
    ]
    off_scored.sort(key=lambda x: x[1], reverse=True)

    floor_frac = float(np.clip(haa_cfg.get("cash_floor_pct", 0.0), 0.0, 90.0)) / 100.0
    active_frac = 1.0 - floor_frac
    cash_floor_t = str(haa_cfg.get("cash_floor_ticker", "BIL")).strip().upper() or "BIL"

    slot_weights: Dict[Tuple[str, bool], float] = {}
    selected_off_weights: Dict[str, float] = {}
    def_fallback_weight = 0.0

    if not canary_on:
        regime = "Safe Assets"
        exec_def = _resolve_exec_ticker(best_def, is_off_slot=False)
        slot_weights[(exec_def, False)] = active_frac
        def_fallback_weight = active_frac
        risk_on_frac = 0.0
    else:
        regime = "Calm Bull"
        slot_w = active_frac / float(top_n)
        kept_slots = 0
        for rank_i, (tkr, sc, _, _) in enumerate(off_scored[:top_n]):
            if np.isfinite(sc) and sc > 0.0:
                exec_t = _resolve_exec_ticker(tkr, is_off_slot=True)
                slot_weights[(exec_t, True)] = slot_weights.get((exec_t, True), 0.0) + slot_w
                selected_off_weights[tkr] = selected_off_weights.get(tkr, 0.0) + slot_w
                kept_slots += 1
            else:
                exec_def = _resolve_exec_ticker(best_def, is_off_slot=False)
                slot_weights[(exec_def, False)] = slot_weights.get((exec_def, False), 0.0) + slot_w
                def_fallback_weight += slot_w
        risk_on_frac = active_frac * (float(kept_slots) / float(top_n))
        if kept_slots == 0:
            regime = "Safe Assets"

    if floor_frac > 1e-6:
        slot_weights[(cash_floor_t, False)] = slot_weights.get((cash_floor_t, False), 0.0) + floor_frac

    display_weights: Dict[str, float] = {}
    for (tkr, _), w in slot_weights.items():
        if abs(w) > 1e-9:
            display_weights[tkr] = display_weights.get(tkr, 0.0) + w

    breakdown: List[Dict] = []
    # Canary row
    breakdown.append(
        {
            "Role": "Canary",
            "Signal Ticker": canary_t,
            "Exec Ticker": "-",
            "Asset Class": "Inflation-Protected Bonds",
            "13612U Score (%)": round(canary_sc * 100.0, 2) if np.isfinite(canary_sc) else np.nan,
            "Status": "RISK-ON (> 0%)" if canary_on else "RISK-OFF (<= 0%)",
            "Target Weight (%)": 0.0,
        }
    )
    # Offensive universe ranked
    for rank_i, (tkr, sc, lbl, lev2x) in enumerate(off_scored, start=1):
        exec_t = _resolve_exec_ticker(tkr, is_off_slot=True)
        w_pct = selected_off_weights.get(tkr, 0.0) * 100.0
        if not canary_on:
            status = f"Rank #{rank_i} (Blocked by Canary)"
        elif rank_i <= top_n and np.isfinite(sc) and sc > 0.0:
            status = f"SELECTED (Rank #{rank_i})"
        elif rank_i <= top_n:
            status = f"Rank #{rank_i} (Neg -> {best_def})"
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
    for rank_i, (tkr, sc, lbl) in enumerate(def_scored, start=1):
        exec_t = _resolve_exec_ticker(tkr, is_off_slot=False)
        is_best = tkr == best_def
        w_pct = (def_fallback_weight * 100.0) if is_best else 0.0
        if floor_frac > 1e-6 and tkr == cash_floor_t:
            w_pct += floor_frac * 100.0
            floor_shown = True
        if floor_frac > 1e-6 and tkr == cash_floor_t:
            status = (
                f"ACTIVE DEFENSIVE + {floor_frac * 100.0:.0f}% Cash Floor"
                if (is_best and def_fallback_weight > 0)
                else f"PERMANENT CASH FLOOR ({floor_frac * 100.0:.0f}%)"
            )
        else:
            status = (
                ("ACTIVE DEFENSIVE" if def_fallback_weight > 0 else "Best Defensive (Standby)")
                if is_best
                else f"Defensive #{rank_i}"
            )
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

    if floor_frac > 1e-6 and not floor_shown:
        breakdown.append(
            {
                "Role": "Cash Floor",
                "Signal Ticker": cash_floor_t,
                "Exec Ticker": cash_floor_t,
                "Asset Class": "Permanent Cash / T-Bill Anchor",
                "13612U Score (%)": np.nan,
                "Status": f"PERMANENT CASH FLOOR ({floor_frac * 100.0:.0f}%)",
                "Target Weight (%)": round(floor_frac * 100.0, 2),
            }
        )

    return regime, slot_weights, display_weights, risk_on_frac, best_def, breakdown


def _format_holdings_str(weights_map: Dict[str, float]) -> str:
    items = sorted(weights_map.items(), key=lambda kv: (-kv[1], kv[0]))
    return ", ".join(f"{t} {w * 100.0:.0f}%" for t, w in items if w > 1e-6)


def evaluate_haa_signals(
    prices_df: pd.DataFrame, strat_cfg: Dict
) -> Tuple[pd.DataFrame, Dict]:
    """
    Evaluate monthly HAA 13612U signals on daily price data, preserving exact
    month-end rebalance dates and providing a live mid-month provisional snapshot.
    """
    haa_cfg = _clean_haa_config(strat_cfg)
    canary = haa_cfg["canary_ticker"]
    lookbacks = haa_cfg["lookback_months"]
    max_lb = max(lookbacks)

    sig_tickers = sorted(
        {canary}
        | {r["ticker"] for r in haa_cfg["offensive_universe"]}
        | {r["ticker"] for r in haa_cfg["defensive_universe"]}
    )
    missing = [t for t in sig_tickers if t not in prices_df.columns or prices_df[t].dropna().empty]
    if missing:
        return pd.DataFrame(), {
            "error": (
                f"Missing HAA price data for: {', '.join(missing)}. "
                "Check internet access or run `python build_sim_csvs.py --haa-only` to generate extended backfills."
            )
        }

    sub_px = prices_df[sig_tickers].dropna().sort_index()
    if len(sub_px) < 40:
        return pd.DataFrame(), {"error": "Not enough overlapping trading days across HAA universe."}

    idx = sub_px.index
    me_pos, last_is_completed = _get_month_end_positions(idx)
    if len(me_pos) <= max_lb:
        return pd.DataFrame(), {
            "error": (
                f"HAA requires at least {max_lb + 1} completed months of overlapping history "
                f"(currently {len(me_pos)} months starting {idx[0].strftime('%Y-%m-%d')}). "
                "Run `python build_sim_csvs.py --haa-only` to backfill TIP/IEF/BIL/RSST."
            )
        }

    m_px = sub_px.iloc[me_pos]
    m_scores = sum(m_px.pct_change(m) for m in lookbacks) / float(len(lookbacks))

    avail_cols = set(prices_df.columns)
    delay_days = haa_cfg["rebalance_delay_days"]
    n_days = len(idx)

    # Evaluate every completed month-end with warmed-up scores
    me_decisions: List[Dict] = []
    for k in range(max_lb, len(me_pos)):
        day_pos = me_pos[k]
        dt_me = idx[day_pos]
        scores_row = {t: float(m_scores.iloc[k][t]) for t in sig_tickers}
        regime, slot_w, disp_w, risk_on_f, best_def, breakdown = _compute_haa_slot_allocation(
            scores_row, haa_cfg, avail_cols
        )
        # Execution date index in sub_px
        exec_pos = day_pos + delay_days
        me_decisions.append(
            {
                "me_pos": day_pos,
                "me_date": dt_me,
                "exec_pos": exec_pos,
                "canary_score": scores_row[canary],
                "regime": regime,
                "slot_weights": slot_w,
                "display_weights": disp_w,
                "risk_on_frac": risk_on_f,
                "best_def": best_def,
                "breakdown": breakdown,
                "scores_row": scores_row,
            }
        )

    # Map completed month-end decisions onto daily index
    raw_regime_arr = np.full(n_days, None, dtype=object)
    delayed_regime_arr = np.full(n_days, None, dtype=object)
    risk_on_arr = np.full(n_days, np.nan, dtype=float)
    holdings_arr = np.full(n_days, "", dtype=object)
    canary_daily_score = pd.Series(np.nan, index=idx, dtype=float)

    # Compute smooth daily 13612U reading on canary for chart visualization
    for m in lookbacks:
        approx_d = int(round(m * 21.0))
        if m == lookbacks[0]:
            c_acc = sub_px[canary].pct_change(approx_d)
        else:
            c_acc = c_acc + sub_px[canary].pct_change(approx_d)
    canary_daily_score = (c_acc / float(len(lookbacks))) * 100.0

    # Stamp exact month-end scores & decisions forward until next month-end
    for dec_i, dec in enumerate(me_decisions):
        start_raw = dec["me_pos"]
        end_raw = me_decisions[dec_i + 1]["me_pos"] if dec_i + 1 < len(me_decisions) else n_days
        raw_regime_arr[start_raw:end_raw] = dec["regime"]
        canary_daily_score.iloc[start_raw] = dec["canary_score"] * 100.0

        start_del = dec["exec_pos"]
        end_del = me_decisions[dec_i + 1]["exec_pos"] if dec_i + 1 < len(me_decisions) else n_days
        if start_del < n_days:
            clipped_end = min(end_del, n_days)
            delayed_regime_arr[start_del:clipped_end] = dec["regime"]
            risk_on_arr[start_del:clipped_end] = dec["risk_on_frac"] * 100.0
            holdings_arr[start_del:clipped_end] = _format_holdings_str(dec["display_weights"])

    # Compute live provisional snapshot on idx[-1] (whether mid-month or month-end)
    if not last_is_completed:
        ext_m_px = pd.concat([m_px, sub_px.iloc[[-1]]])
        prov_scores: Dict[str, float] = {}
        prov_components: Dict[str, Dict[int, float]] = {t: {} for t in sig_tickers}
        for t in sig_tickers:
            cur_p = float(ext_m_px[t].iloc[-1])
            vals = []
            for m in lookbacks:
                prev_p = float(ext_m_px[t].iloc[-1 - m])
                r_m = (cur_p / prev_p) - 1.0 if prev_p > 0 else np.nan
                prov_components[t][m] = r_m
                vals.append(r_m)
            prov_scores[t] = float(np.mean(vals))
    else:
        prov_scores = dict(me_decisions[-1]["scores_row"])
        prov_components = {t: {} for t in sig_tickers}
        for t in sig_tickers:
            cur_p = float(m_px[t].iloc[-1])
            for m in lookbacks:
                prev_p = float(m_px[t].iloc[-1 - m])
                prov_components[t][m] = (cur_p / prev_p) - 1.0 if prev_p > 0 else np.nan

    prov_regime, prov_slot_w, prov_disp_w, prov_risk_on, prov_best_def, prov_breakdown = (
        _compute_haa_slot_allocation(prov_scores, haa_cfg, avail_cols)
    )
    # Attach individual lookback returns (1M, 3M, 6M, 12M) to provisional table
    for row in prov_breakdown:
        tkr = row["Signal Ticker"]
        for m in lookbacks:
            r_val = prov_components.get(tkr, {}).get(m, np.nan)
            row[f"{m}M (%)"] = round(r_val * 100.0, 2) if np.isfinite(r_val) else np.nan

    # Determine the currently active executed decision (honoring rebalance_delay_days)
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
            "price": sub_px[canary],
            "canary_score": canary_daily_score,
            "raw_regime": pd.Series(raw_regime_arr, index=idx, dtype="object"),
            "delayed_regime": pd.Series(delayed_regime_arr, index=idx, dtype="object"),
            "risk_on_pct": pd.Series(risk_on_arr, index=idx, dtype=float),
            "holdings": pd.Series(holdings_arr, index=idx, dtype="object"),
        },
        index=idx,
    )

    # Regime streak since last regime change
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

    # Compute effective gross leverage for display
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

    diagnostics: Dict = {
        "error": None,
        "basis_label": f"HAA Canary ({canary}) + {len(haa_cfg['offensive_universe'])} Offensive / {len(haa_cfg['defensive_universe'])} Defensive",
        "engine_mode": "Hybrid Asset Allocation (HAA)",
        "vol_estimator": f"13612U Monthly Momentum ({'/'.join(str(m) for m in lookbacks)}M)",
        "use_vix_overlay": False,
        "vix_coverage_note": "",
        "latest_date": latest_date,
        "prev_date": prev_date,
        "last_month_end_date": last_me_dec["me_date"],
        "is_provisional_mid_month": not last_is_completed,
        "pending_month_end_execution": pending_me_trade,
        "canary_ticker": canary,
        "canary_score_latest": round(prov_scores[canary] * 100.0, 2),
        "canary_score_month_end": round(last_me_dec["canary_score"] * 100.0, 2),
        "canary_risk_on_latest": bool(prov_scores[canary] > 0.0),
        "canary_risk_on_month_end": bool(last_me_dec["canary_score"] > 0.0),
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


def run_haa_backtest(
    prices_df: pd.DataFrame,
    strat_cfg: Dict,
    rf_annual: float = 0.03,
    include_sleeves: bool = True,
) -> Dict:
    """
    Simulate Hybrid Asset Allocation (1x, Return-Stacked, Synthetic Leverage, or 2x ETF Swaps)
    strictly on daily closes so Max Drawdown, Ulcer Index, and UPI compare apples-to-apples
    against daily volatility-gated strategies.
    """
    sig_df, diagnostics = evaluate_haa_signals(prices_df, strat_cfg)
    if diagnostics.get("error"):
        return {"error": diagnostics["error"]}

    haa_cfg = diagnostics["_haa_cfg"]
    decisions = diagnostics["_haa_decisions"]
    bt_cfg = strat_cfg["backtest"]
    bench_raw = bt_cfg.get("benchmark_ticker", "SPY")
    bench_weights, bench_label = parse_benchmark_spec(bench_raw)

    # Collect every execution ticker actually referenced in decisions
    exec_tickers = sorted({t for d in decisions for (t, _) in d["slot_weights"].keys()})
    missing_exec = [t for t in exec_tickers if t not in prices_df.columns]
    if missing_exec:
        return {"error": f"Missing execution price data for HAA tickers: {', '.join(missing_exec)}"}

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
                "Not enough overlapping trading days across HAA execution ETFs after 12-month warmup. "
                "Run `python build_sim_csvs.py --haa-only` to generate full 2000+ backfills."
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
    clamped_note = (
        f"HAA Daily-Close Backtest: {sim_idx[0].date()} to {sim_idx[-1].date()} "
        f"(earliest overlap: {common_idx[0].date()} | Canary: {haa_cfg['canary_ticker']} | "
        f"{floor_tag}Top {haa_cfg['top_n']} of {len(haa_cfg['offensive_universe'])} | {lev_desc} | "
        f"Delay: {haa_cfg['rebalance_delay_days']}d)."
    )

    sim_prices = valid_prices.loc[sim_idx]
    asset_rets = sim_prices.pct_change().fillna(0.0)

    # Smooth daily financing benchmark from BIL (fallback 3.0% annual if BIL unavailable)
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

    # Map each decision's execution timestamp onto sim_idx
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
        apply_l = is_off or (apply_def_lev and tkr not in ("BIL", haa_cfg["cash_floor_ticker"]))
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

        # Compute daily portfolio return with accurate slot-level leverage & financing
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

        # Drift weights naturally inside the month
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

        # Monthly HAA rebalance execution
        if curr_ts in rebal_schedule:
            next_dec = rebal_schedule[curr_ts]
            next_slots = dict(next_dec["slot_weights"])
            next_regime = next_dec["regime"]
            next_holdings_str = _format_holdings_str(next_dec["display_weights"])

            # Calculate ticker-level turnover (net across offensive/defensive slots)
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

            # Log completed holding period whenever composition or regime changes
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

    # Close final open holding period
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

    # Also compute month-end-only drawdown / Ulcer / UPI so user can see daily vs monthly distortion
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
# UNIFIED SIGNAL EVALUATION ENGINE (ALL 5 VOL MODES + HAA)
# =============================================================================
def evaluate_signals(
    prices_df: pd.DataFrame, strat_cfg: Dict
) -> Tuple[pd.DataFrame, Dict]:
    """Compute signal histories, regimes/weights, VIX term structure, and live diagnostics."""
    engine_mode = strat_cfg.get("engine_mode", ENGINE_MODES[0])
    if is_haa_mode(engine_mode):
        return evaluate_haa_signals(prices_df, strat_cfg)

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
    vol_s0 = compute_volatility_series(daily_ret, s0_days, vol_estimator, sig_cfg)
    vol_s2 = compute_volatility_series(daily_ret, s2_days, vol_estimator, sig_cfg)
    vol_s4 = compute_volatility_series(daily_ret, s4_days, vol_estimator, sig_cfg)
    vol_mm = compute_volatility_series(daily_ret, mm_days, vol_estimator, sig_cfg)
    vol_s5 = daily_ret.rolling(s5_days).std(ddof=1) * np.sqrt(252.0) * 100.0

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
    ) -> pd.Series:
        out: List[Optional[str]] = []
        if engine_mode == "Binary S4 (Single Vol Gate)":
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

    raw_regime = classify_base(s0_raw, s1_raw, s2_raw, s4_raw, s5_raw, mm_raw_w)
    delayed_regime = classify_base(s0_del, s1_del, s2_del, s4_del, s5_del, mm_del_w)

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

        diagnostics.update(
            {
                "latest_date": latest_date,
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

    sig_df, diagnostics = evaluate_signals(prices_df, strat_cfg)
    if diagnostics.get("error"):
        return {"error": diagnostics["error"]}

    is_continuous = engine_mode == "Continuous Inverse-Vol (Moreira & Muir)"
    active_regs = get_active_regimes(engine_mode)

    alloc_map = normalize_allocations(strat_cfg["allocations"])
    active_tickers = sorted(
        {t for reg in active_regs for t in alloc_map.get(reg, {}).keys()}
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

    if is_continuous:
        curr_risk_on_w = float(sig_slice["mm_delayed_w"].iloc[0])
        current_regime = _continuous_weight_bucket(curr_risk_on_w) or "Calm Bull"
        weights = blend_weights(alloc_map["Calm Bull"], alloc_map["Safe Assets"], curr_risk_on_w)
        risk_on_weights_hist[0] = curr_risk_on_w
    else:
        curr_risk_on_w = 1.0
        current_regime = str(sig_slice["delayed_regime"].iloc[0])
        weights = alloc_map[current_regime].copy()
        risk_on_weights_hist[0] = 0.0 if current_regime == "Safe Assets" else 1.0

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

        if is_continuous:
            desired_w = float(sig_slice["mm_delayed_w"].iloc[i])
            switched = can_switch and (abs(desired_w - curr_risk_on_w) > 1e-6)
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
                target_w = blend_weights(alloc_map["Calm Bull"], alloc_map["Safe Assets"], desired_w)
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
                current_regime = _continuous_weight_bucket(curr_risk_on_w) or "Calm Bull"
                weights = target_w.copy()
                last_reb_date = curr_ts
                total_switches += 1
            else:
                target_w = blend_weights(alloc_map["Calm Bull"], alloc_map["Safe Assets"], curr_risk_on_w)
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
            switched = can_switch and (desired_regime != current_regime)

            if switched:
                period_ret = (unit_nav[i] / unit_nav[period_start_idx]) - 1.0
                trade_records.append(
                    {
                        "Start Date": sim_idx[period_start_idx].strftime("%Y-%m-%d"),
                        "End Date": curr_ts.strftime("%Y-%m-%d"),
                        "Days": int((curr_ts - sim_idx[period_start_idx]).days),
                        "Regime": current_regime,
                        "Period Return (%)": round(period_ret * 100.0, 2),
                    }
                )
                period_start_idx = i

                target_w = alloc_map[desired_regime]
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
                weights = target_w.copy()
                last_reb_date = curr_ts
                total_switches += 1
            else:
                target_w = alloc_map[current_regime]
                do_reb = False
                if rebalance_policy == "Daily":
                    do_reb = True
                elif rebalance_policy == "Switch + 90-Day Quarterly":
                    do_reb = (curr_ts - last_reb_date).days >= 90
                elif rebalance_policy in ("Custom Drift Band", "5% Drift Band"):
                    do_reb = max(
                        abs(weights.get(t, 0.0) - target_w.get(t, 0.0)) for t in target_w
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
        "haa_target_leverage": "target_leverage",
        "haa_rebalance_delay_days": "rebalance_delay_days",
        "haa_financing_spread_pct": "financing_spread_pct",
        "haa_swap_er_pct": "swap_er_pct",
    }

    def _apply_param(cfg_obj: Dict, p_name: str, p_val: float) -> None:
        if p_name in backtest_keys:
            cfg_obj["backtest"][p_name] = p_val
        elif p_name in haa_keys:
            k_real = haa_keys[p_name]
            cfg_obj["haa"][k_real] = int(round(p_val)) if k_real in ("top_n", "rebalance_delay_days") else float(p_val)
            if k_real == "target_leverage" and float(p_val) != 1.0:
                cfg_obj["haa"]["leverage_mode"] = "Synthetic Target Leverage (Daily Reset - Financing)"
        else:
            cfg_obj["signals"][p_name] = p_val
            if p_name == "s4_delay_days":
                for k in ["s0_delay_days", "s1_delay_days", "s2_delay_days", "s5_delay_days", "mm_delay_days", "vix_delay_days"]:
                    cfg_obj["signals"][k] = p_val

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
        intensity = min(v / 25.0, 1.0)
        alpha = 0.14 + 0.42 * intensity
        return f"background-color: rgba(22, 163, 74, {alpha:.2f}); color: #052e16; font-weight: 600;"
    if v < 0:
        intensity = min(abs(v) / 12.0, 1.0)
        alpha = 0.16 + 0.44 * intensity
        return f"background-color: rgba(220, 38, 38, {alpha:.2f}); color: #450a0a; font-weight: 600;"
    return "background-color: rgba(156, 163, 175, 0.15); font-weight: 500;"


def _color_action_cell(val: str) -> str:
    if val == "BUY":
        return "background-color: rgba(22, 163, 74, 0.25); color: #052e16; font-weight: 700;"
    if val == "SELL":
        return "background-color: rgba(220, 38, 38, 0.25); color: #450a0a; font-weight: 700;"
    return "color: #4b5563; font-weight: 600;"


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