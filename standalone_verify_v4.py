"""
standalone_verify_v4.py
=======================
Canonical, zero-SciPy independent verification script for:
  "Complementary Regime Diversification: Architecture, Independent Verification,
   and Forward Lifecycle Projections of a Dual-Engine Systematic Meta-Portfolio" (v4.0)

External package dependencies: numpy, pandas ONLY (zero Tactical Portfolio Lab modules,
zero SciPy requirement, zero SQLite requirement).

Canonical v4.0 Specification:
  - HGS-A: Daily 20d QQQ downside semivariance (< 34.0% +/- 2.0% hysteresis, t+1 delay)
    evaluated on QQQ/SPY signal overlap; 70% TQQQ/UPRO via lagged 40d standard inverse vol
    (clamped 25%-75%) + 30% ballast (33.3% GLDM / 66.7% RSBT), 5% drift band; Safe = 20% GLDM
    + 80% RSBT; 0.05%/yr daily drag; +15 bps crisis surcharge when QQQ or SPY 20d down-vol > 30%.
  - FR9 2.0x (Mapped Execution MinVar): Completed month-end Strict AND dual canary
    (TIP 13612U > 0 AND HYG/IEF 13612U > 0); Top 4 of 9 by 13612U (> 0 filter);
    60d Minimum Variance (50% cap) solved directly on mapped execution returns
    (QLD, UWM, EFO, EET, UBT; SPMO, QUAL, GLDM, DBC at 1x) via restarted Nesterov PGD
    with explicit KKT projected-gradient convergence diagnostics; Safe = 1x top of TLT/IEF/PULS;
    t+1 execution; 0.05%/yr daily drag.
  - Meta-Portfolio: True last-trading-day month-end evaluation with explicit incomplete-final-month
    policy, 5.0% absolute drift band, two-way turnover cost accounting, and Day-0 deployment cost.

Usage:
  python standalone_verify_v4.py --prices prices_22_tickers.csv --ref engine_reference_nav.csv
  python standalone_verify_v4.py --prices prices_22_tickers.csv --ref "" --n-bootstrap 5000
"""

from __future__ import annotations

import argparse
import hashlib
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# =============================================================================
# 1. PURE-NUMPY MATH, SOLVER, AND SIGNAL PRIMITIVES
# =============================================================================

OFFENSIVE_UNIVERSE_2X: List[Tuple[str, str]] = [
    ("SPMO", "SPMO"),
    ("QUAL", "QUAL"),
    ("QQQ", "QLD"),
    ("IWM", "UWM"),
    ("EFA", "EFO"),
    ("EEM", "EET"),
    ("GLDM", "GLDM"),
    ("DBC", "DBC"),
    ("TLT", "UBT"),
]
OFFENSIVE_UNIVERSE_1X: List[Tuple[str, str]] = [(t, t) for t, _ in OFFENSIVE_UNIVERSE_2X]
DEFENSIVE_UNIVERSE: List[str] = ["TLT", "IEF", "PULS"]

REALISTIC_2026_SPREAD_BPS: Dict[str, float] = {
    "SPY": 5.0, "QQQ": 5.0, "IWM": 8.0, "EFA": 10.0, "EEM": 10.0,
    "TLT": 8.0, "IEF": 8.0, "PULS": 8.0, "GLDM": 10.0, "DBC": 12.0,
    "SPMO": 10.0, "QUAL": 10.0,
    "TQQQ": 15.0, "UPRO": 15.0, "QLD": 15.0, "UWM": 15.0,
    "RSBT": 20.0, "UBT": 30.0, "EFO": 50.0, "EET": 50.0,
}


def compute_file_sha256(path: str) -> str:
    if not path or not os.path.exists(path):
        return "unavailable"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_downside_semivar(daily_ret: pd.Series, window: int = 20) -> pd.Series:
    """Annualized rolling downside semivariance (%) scaled by sqrt(2)."""
    down = np.minimum(daily_ret, 0.0)
    return np.sqrt(2.0 * (down ** 2).rolling(int(window)).mean() * 252.0) * 100.0


def compute_hysteresis_vol_signal(
    vol: pd.Series, threshold: float = 34.0, tol_abs: float = 2.0
) -> pd.Series:
    """True when Annualized Volatility (%) < threshold with symmetric hysteresis buffer."""
    n = len(vol)
    out = np.full(n, np.nan, dtype=float)
    v_vals = vol.to_numpy(dtype=float)
    thresh = float(threshold)
    tol = max(0.0, float(tol_abs))

    state: Optional[bool] = None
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

    return pd.Series(out, index=vol.index, dtype="float64")


def project_capped_simplex(v: np.ndarray, cap: float = 1.0) -> np.ndarray:
    """Euclidean projection onto {w : sum(w) = 1, 0 <= w_i <= cap}."""
    n = len(v)
    if n == 0:
        return np.array([], dtype=float)
    eff_cap = max(float(cap), 1.0 / float(n) + 1e-12)
    if eff_cap >= 1.0 - 1e-12:
        u = np.sort(v)[::-1]
        cssv = np.cumsum(u) - 1.0
        ind = np.arange(1, n + 1, dtype=float)
        cond = u - cssv / ind > 0
        rho = int(np.nonzero(cond)[0][-1]) if np.any(cond) else 0
        theta = cssv[rho] / float(rho + 1)
        return np.maximum(v - theta, 0.0)

    lo = float(np.min(v) - eff_cap - 1.0)
    hi = float(np.max(v) + 1.0)
    for _ in range(70):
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
    daily_rets: pd.DataFrame,
    max_weight: float = 0.50,
    max_iters: int = 2500,
    tol: float = 1e-10,
    use_restart: bool = True,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Pure-NumPy long-only capped Minimum Variance solver using adaptive-restart
    Nesterov-accelerated projected gradient descent (O'Donoghue & Candes 2015).
    Returns (weights_dict, diagnostics_dict).
    """
    cols = list(daily_rets.columns)
    k = len(cols)
    empty_diag = {"iters": 0, "converged": 1.0, "pg_residual": 0.0, "objective": 0.0}
    if k == 0:
        return {}, empty_diag
    mat = daily_rets.dropna().to_numpy(dtype=np.float64)
    if k == 1 or mat.shape[0] < 10:
        return {c: 1.0 / float(k) for c in cols}, empty_diag

    cov = np.cov(mat, rowvar=False)
    if cov.ndim == 0:
        return {cols[0]: 1.0}, empty_diag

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
    converged = False
    iters_used = max_iters

    for it in range(1, max_iters + 1):
        grad = 2.0 * (cov_reg @ y)
        w_next = project_capped_simplex(y - step * grad, cap=cap)
        if float(np.max(np.abs(w_next - w))) < tol:
            w = w_next
            iters_used = it
            converged = True
            break
        if use_restart and float(np.dot(y - w_next, w_next - w)) > 0.0:
            t_acc = 1.0
            y = w_next.copy()
        else:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_acc * t_acc))
            y = w_next + ((t_acc - 1.0) / t_next) * (w_next - w)
            t_acc = t_next
        w = w_next

    w = np.maximum(w, 0.0)
    tot = float(np.sum(w))
    w = (w / tot) if tot > 0 else np.full(k, 1.0 / float(k))

    # KKT projected-gradient optimality residual at final solution
    pg_next = project_capped_simplex(w - step * (2.0 * (cov_reg @ w)), cap=cap)
    pg_res = float(np.max(np.abs(w - pg_next)))
    obj = float(w @ cov_reg @ w)
    diag = {
        "iters": float(iters_used),
        "converged": 1.0 if (converged or pg_res < 1e-7) else 0.0,
        "pg_residual": pg_res,
        "objective": obj,
    }
    return {c: float(wi) for c, wi in zip(cols, w)}, diag


def get_month_end_positions(
    idx: pd.DatetimeIndex, final_month_complete: bool = False
) -> Tuple[List[int], bool]:
    """
    Return integer positions of the true last trading day of each completed month.
    Uses actual trading-calendar month transitions for all internal months.
    The terminal observation is excluded by default (final_month_complete=False) to avoid
    holiday-vs-weekday ambiguity unless explicitly certified complete by an exchange calendar.
    """
    n = len(idx)
    if n == 0:
        return [], False
    months = idx.month.to_numpy()
    years = idx.year.to_numpy()
    pos: List[int] = []
    for i in range(n - 1):
        if months[i + 1] != months[i] or years[i + 1] != years[i]:
            pos.append(i)
    if final_month_complete:
        pos.append(n - 1)
    return pos, bool(final_month_complete)


def compute_13612u_table(m_px: pd.DataFrame, lookbacks: Tuple[int, ...] = (1, 3, 6, 12)) -> pd.DataFrame:
    """Unweighted average of 1-, 3-, 6-, and 12-month total returns on month-end prices."""
    return sum(m_px.pct_change(m) for m in lookbacks) / float(len(lookbacks))


# =============================================================================
# 2. SLEEVE 1: HIGH GROWTH SWITCH ADAPTIVE (HGS-A)
# =============================================================================

def run_standalone_hgsa(
    prices_df: pd.DataFrame,
    trading_cost_pct: float = 0.15,
    annual_drag_pct: float = 0.05,
    use_crisis_slippage: bool = True,
    crisis_slippage_extra_pct: float = 0.15,
    crisis_vol_trigger_pct: float = 30.0,
    drift_band_pct: float = 5.0,
    cost_map_bps: Optional[Dict[str, float]] = None,
    charge_initial_cost: bool = True,
    start_date: str = "1988-01-01",
    end_date: str = "2026-11-20",
) -> Tuple[pd.Series, Dict[str, float]]:
    """
    Independent implementation of HGS-A evaluating signals on QQQ/SPY overlap
    (matching engine.py exact holiday/signal alignment).
    """
    sig2 = prices_df[["QQQ", "SPY"]].dropna().sort_index()
    sig6 = prices_df[["QQQ", "SPY", "TQQQ", "UPRO", "GLDM", "RSBT"]].dropna().sort_index()

    r_qqq = sig2["QQQ"].pct_change()
    r_spy = sig2["SPY"].pct_change()

    vol_s1 = compute_downside_semivar(r_qqq, window=20)
    vol_s2 = compute_downside_semivar(r_spy, window=20)

    s1_calm_del = compute_hysteresis_vol_signal(vol_s1, threshold=34.0, tol_abs=2.0).shift(1)

    v1_iv = r_qqq.rolling(40).std(ddof=1) * np.sqrt(252.0)
    v2_iv = r_spy.rolling(40).std(ddof=1) * np.sqrt(252.0)
    inv1 = 1.0 / v1_iv.clip(lower=0.02)
    inv2 = 1.0 / v2_iv.clip(lower=0.02)
    static_share = 40.0 / 70.0
    s1_share_del = (inv1 / (inv1 + inv2)).clip(lower=0.25, upper=0.75).fillna(static_share).shift(1).fillna(static_share)

    valid_sig = sig2.index[s1_calm_del.notna()]
    sim_idx = sig6.index[
        sig6.index.isin(valid_sig)
        & (sig6.index >= pd.Timestamp(start_date))
        & (sig6.index <= pd.Timestamp(end_date))
    ]
    asset_rets = prices_df[["TQQQ", "UPRO", "GLDM", "RSBT"]].reindex(sim_idx).ffill().pct_change().fillna(0.0)

    s1_arr = s1_calm_del.reindex(sim_idx).to_numpy(dtype=float) > 0.5
    sh_arr = s1_share_del.reindex(sim_idx).to_numpy(dtype=float)
    vol1_arr = vol_s1.reindex(sim_idx).to_numpy(dtype=float)
    vol2_arr = vol_s2.reindex(sim_idx).to_numpy(dtype=float)

    ballast_gldm = 0.30 * (33.3 / 100.0)
    ballast_rsbt = 0.30 * (66.7 / 100.0)

    def _target_w(is_calm: bool, share: float) -> Dict[str, float]:
        if is_calm:
            s_c = float(np.clip(share, 0.0, 1.0))
            return {
                "TQQQ": 0.70 * s_c,
                "UPRO": 0.70 * (1.0 - s_c),
                "GLDM": ballast_gldm,
                "RSBT": ballast_rsbt,
            }
        return {"GLDM": 0.20, "RSBT": 0.80}

    daily_drag_factor = (1.0 - max(0.0, float(annual_drag_pct)) / 100.0) ** (1.0 / 252.0)
    base_cost = max(0.0, float(trading_cost_pct)) / 100.0
    crisis_extra = max(0.0, float(crisis_slippage_extra_pct)) / 100.0
    drift_thresh = max(0.5, float(drift_band_pct)) / 100.0

    def _cost_for_trade(old_w: Dict[str, float], new_w: Dict[str, float], in_crisis: bool) -> Tuple[float, float]:
        extra = crisis_extra if (use_crisis_slippage and in_crisis) else 0.0
        tot_to = 0.0
        tot_cost = 0.0
        for t in set(old_w.keys()) | set(new_w.keys()):
            d = abs(new_w.get(t, 0.0) - old_w.get(t, 0.0))
            tot_to += d
            rate = (cost_map_bps.get(t, trading_cost_pct * 100.0) / 10000.0) if cost_map_bps else base_cost
            tot_cost += d * (rate + extra)
        return tot_to, tot_cost

    n = len(sim_idx)
    nav = np.ones(n, dtype=float)
    curr_state = bool(s1_arr[0])
    weights = _target_w(curr_state, float(sh_arr[0]))
    curr_target_ref = dict(weights)

    if charge_initial_cost:
        init_crisis = bool(
            (np.isfinite(vol1_arr[0]) and vol1_arr[0] > crisis_vol_trigger_pct)
            or (np.isfinite(vol2_arr[0]) and vol2_arr[0] > crisis_vol_trigger_pct)
        )
        _, init_cost = _cost_for_trade({}, weights, init_crisis)
        nav[0] = max(1e-9, 1.0 - init_cost)

    switches = 0
    drift_rebal = 0
    crisis_events = 0
    total_turnover = 0.0

    r_mat = asset_rets.to_numpy(dtype=float)
    col_pos = {t: j for j, t in enumerate(asset_rets.columns)}

    for i in range(1, n):
        row = r_mat[i]
        day_ret = sum(w * float(row[col_pos[t]]) for t, w in weights.items())
        nav[i] = max(1e-9, nav[i - 1] * (1.0 + day_ret) * daily_drag_factor)

        denom = 1.0 + day_ret
        if denom > 0.0:
            weights = {t: w * (1.0 + float(row[col_pos[t]])) / denom for t, w in weights.items()}

        in_crisis = bool(
            (np.isfinite(vol1_arr[i]) and vol1_arr[i] > crisis_vol_trigger_pct)
            or (np.isfinite(vol2_arr[i]) and vol2_arr[i] > crisis_vol_trigger_pct)
        )

        next_state = bool(s1_arr[i])
        live_target = _target_w(next_state, float(sh_arr[i]))
        state_changed = next_state != curr_state
        mix_material = any(
            abs(live_target.get(t, 0.0) - curr_target_ref.get(t, 0.0)) > 0.015
            for t in (set(live_target.keys()) | set(curr_target_ref.keys()))
        )

        if state_changed and mix_material:
            to, cost = _cost_for_trade(weights, live_target, in_crisis)
            total_turnover += to
            if use_crisis_slippage and in_crisis:
                crisis_events += 1
            nav[i] *= max(0.0, 1.0 - cost)
            curr_state = next_state
            weights = dict(live_target)
            curr_target_ref = dict(live_target)
            switches += 1
        else:
            all_t = set(weights.keys()) | set(live_target.keys())
            if max(abs(weights.get(t, 0.0) - live_target.get(t, 0.0)) for t in all_t) >= drift_thresh:
                to, cost = _cost_for_trade(weights, live_target, in_crisis)
                if to > 1e-4:
                    total_turnover += to
                    if use_crisis_slippage and in_crisis:
                        crisis_events += 1
                    nav[i] *= max(0.0, 1.0 - cost)
                    weights = dict(live_target)
                    curr_target_ref = dict(live_target)
                    drift_rebal += 1

    years = max(n / 252.0, 1e-6)
    diag = {
        "switches_per_yr": switches / years,
        "drift_rebals_per_yr": drift_rebal / years,
        "crisis_trade_events": float(crisis_events),
        "two_way_turnover_per_yr_pct": (total_turnover / years) * 100.0,
    }
    return pd.Series(nav, index=sim_idx, name="HGS-A"), diag


# =============================================================================
# 3. SLEEVE 2: FACTORREAL9 2.0X SWAP MINVAR 50
# =============================================================================

def run_standalone_fr9(
    prices_df: pd.DataFrame,
    offensive_universe: Optional[List[Tuple[str, str]]] = None,
    cov_on_exec: bool = True,
    cov_lookback_days: int = 60,
    trading_cost_pct: float = 0.15,
    annual_drag_pct: float = 0.05,
    cost_map_bps: Optional[Dict[str, float]] = None,
    charge_initial_cost: bool = True,
    final_month_complete: bool = False,
    use_restart_solver: bool = True,
    max_solver_iters: int = 2500,
    start_date: str = "1988-01-01",
    end_date: str = "2026-11-20",
) -> Tuple[pd.Series, Dict[str, float]]:
    """
    Independent implementation of FactorReal9 2.0x Swap MinVar 50.
    Canonical v4.0 sets cov_on_exec=True so 60d Minimum Variance optimizes the
    covariance of the mapped execution instruments actually held.
    """
    univ = offensive_universe if offensive_universe is not None else OFFENSIVE_UNIVERSE_2X
    off_1x = [t for t, _ in univ]
    off_exec_map = dict(univ)
    sig_tickers = sorted(set(off_1x + DEFENSIVE_UNIVERSE + ["TIP", "HYG", "IEF"]))
    exec_tickers = sorted(set([t2 for _, t2 in univ] + DEFENSIVE_UNIVERSE))
    all_needed = sorted(set(sig_tickers + exec_tickers))

    sub_px = prices_df[all_needed].dropna().sort_index()
    idx = sub_px.index
    me_pos, _ = get_month_end_positions(idx, final_month_complete=final_month_complete)

    m_sig_px = sub_px[sig_tickers].iloc[me_pos]
    m_scores = compute_13612u_table(m_sig_px, (1, 3, 6, 12))

    credit_ratio_daily = sub_px["HYG"] / sub_px["IEF"].replace(0.0, np.nan)
    m_credit_px = credit_ratio_daily.iloc[me_pos]
    m_credit_scores = compute_13612u_table(m_credit_px.to_frame("CR"), (1, 3, 6, 12))["CR"]

    daily_rets_1x = sub_px[sig_tickers].pct_change()
    daily_rets_exec = sub_px[exec_tickers].pct_change()
    exec_rets_full = sub_px[exec_tickers].pct_change().fillna(0.0)

    decisions: List[Dict] = []
    warmup_m = 12
    total_solves = 0
    non_converged = 0
    max_iters_seen = 0
    max_pg_res = 0.0

    for k in range(warmup_m, len(me_pos)):
        day_pos = me_pos[k]
        s_row = m_scores.iloc[k]
        tip_sc = float(s_row["TIP"])
        cr_sc = float(m_credit_scores.iloc[k])

        tip_ok = bool(np.isfinite(tip_sc) and tip_sc > 0.0)
        cr_ok = bool(np.isfinite(cr_sc) and cr_sc > 0.0)
        offense_auth = 1.0 if (tip_ok and cr_ok) else 0.0

        def_ranked = sorted(
            [(t, float(s_row[t]) if np.isfinite(s_row[t]) else -1e9) for t in DEFENSIVE_UNIVERSE],
            key=lambda x: x[1],
            reverse=True,
        )
        best_def = def_ranked[0][0]

        target_w: Dict[str, float] = {}
        if offense_auth <= 0.0:
            target_w[best_def] = 1.0
        else:
            off_ranked = sorted(
                [(t, float(s_row[t]) if np.isfinite(s_row[t]) else -1e9) for t in off_1x],
                key=lambda x: x[1],
                reverse=True,
            )
            kept = [t for t, sc in off_ranked[:4] if np.isfinite(sc) and sc > 0.0]
            dropped = 4 - len(kept)

            if dropped > 0:
                target_w[best_def] = target_w.get(best_def, 0.0) + (dropped / 4.0)

            if kept:
                st_r = max(1, day_pos - cov_lookback_days + 1)
                off_cap = len(kept) / 4.0
                if cov_on_exec:
                    mapped_cols = [off_exec_map[t] for t in kept]
                    trail = daily_rets_exec[mapped_cols].iloc[st_r : day_pos + 1]
                    unit_w, sdiag = solve_min_variance_weights(
                        trail, max_weight=0.50, max_iters=max_solver_iters, use_restart=use_restart_solver
                    )
                    for t_exec, u_w in unit_w.items():
                        target_w[t_exec] = target_w.get(t_exec, 0.0) + off_cap * u_w
                else:
                    trail = daily_rets_1x[kept].iloc[st_r : day_pos + 1]
                    unit_w, sdiag = solve_min_variance_weights(
                        trail, max_weight=0.50, max_iters=max_solver_iters, use_restart=use_restart_solver
                    )
                    for t_base, u_w in unit_w.items():
                        t_exec = off_exec_map[t_base]
                        target_w[t_exec] = target_w.get(t_exec, 0.0) + off_cap * u_w

                if len(kept) >= 2:
                    total_solves += 1
                    if sdiag["converged"] < 0.5:
                        non_converged += 1
                    max_iters_seen = max(max_iters_seen, int(sdiag["iters"]))
                    max_pg_res = max(max_pg_res, float(sdiag["pg_residual"]))

        decisions.append({"exec_pos": day_pos + 1, "weights": target_w})

    first_exec_ts = idx[decisions[0]["exec_pos"]]
    eff_start = max(pd.Timestamp(start_date), first_exec_ts)
    sim_idx = idx[(idx >= eff_start) & (idx <= pd.Timestamp(end_date))]

    rebal_schedule: Dict[pd.Timestamp, Dict[str, float]] = {}
    initial_w = dict(decisions[0]["weights"])
    for dec in decisions:
        ep = dec["exec_pos"]
        if ep >= len(idx):
            continue
        exec_ts = idx[ep]
        if exec_ts <= sim_idx[0]:
            initial_w = dict(dec["weights"])
        elif exec_ts in sim_idx:
            rebal_schedule[exec_ts] = dict(dec["weights"])
        else:
            later = sim_idx[sim_idx >= exec_ts]
            if len(later) > 0 and exec_ts <= sim_idx[-1]:
                rebal_schedule[later[0]] = dict(dec["weights"])

    asset_rets = exec_rets_full.loc[sim_idx]
    r_mat = asset_rets.to_numpy(dtype=float)
    col_pos = {t: j for j, t in enumerate(asset_rets.columns)}

    daily_drag_factor = (1.0 - max(0.0, float(annual_drag_pct)) / 100.0) ** (1.0 / 252.0)
    base_cost = max(0.0, float(trading_cost_pct)) / 100.0

    def _cost_for_trade(old_w: Dict[str, float], new_w: Dict[str, float]) -> Tuple[float, float]:
        tot_to = 0.0
        tot_cost = 0.0
        for t in set(old_w.keys()) | set(new_w.keys()):
            d = abs(new_w.get(t, 0.0) - old_w.get(t, 0.0))
            tot_to += d
            rate = (cost_map_bps.get(t, trading_cost_pct * 100.0) / 10000.0) if cost_map_bps else base_cost
            tot_cost += d * rate
        return tot_to, tot_cost

    n = len(sim_idx)
    nav = np.ones(n, dtype=float)
    weights = dict(initial_w)
    if charge_initial_cost:
        _, init_cost = _cost_for_trade({}, weights)
        nav[0] = max(1e-9, 1.0 - init_cost)

    rebal_events = 0
    total_turnover = 0.0

    for i in range(1, n):
        curr_ts = sim_idx[i]
        row = r_mat[i]
        day_ret = sum(w * float(row[col_pos[t]]) for t, w in weights.items())
        nav[i] = max(1e-9, nav[i - 1] * (1.0 + day_ret) * daily_drag_factor)

        denom = 1.0 + day_ret
        if denom > 0.0:
            weights = {t: w * (1.0 + float(row[col_pos[t]])) / denom for t, w in weights.items()}

        if curr_ts in rebal_schedule:
            next_w = rebal_schedule[curr_ts]
            to, cost = _cost_for_trade(weights, next_w)
            total_turnover += to
            nav[i] *= max(0.0, 1.0 - cost)
            weights = dict(next_w)
            rebal_events += 1

    years = max(n / 252.0, 1e-6)
    diag = {
        "monthly_rebal_checks_per_yr": rebal_events / years,
        "two_way_turnover_per_yr_pct": (total_turnover / years) * 100.0,
        "solver_total_solves": float(total_solves),
        "solver_non_converged": float(non_converged),
        "solver_max_iters": float(max_iters_seen),
        "solver_max_pg_residual": float(max_pg_res),
    }
    return pd.Series(nav, index=sim_idx, name="FR9_2x"), diag


# =============================================================================
# 4. META-PORTFOLIO BLENDING, STATIC BENCHMARKS, AND METRICS
# =============================================================================

def nav_to_daily_returns(nav: pd.Series, include_day0_cost: bool = True) -> pd.Series:
    """Convert NAV series (relative to initial 1.0) to daily return series."""
    rets = nav.pct_change().fillna(0.0)
    if include_day0_cost and len(nav) > 0:
        rets.iloc[0] = float(nav.iloc[0]) - 1.0
    return rets


def simulate_true_month_end_meta(
    hgs_nav: pd.Series,
    fr9_nav: pd.Series,
    target_hgs_weight: float = 0.60,
    drift_band: float = 0.05,
    trading_cost_pct: float = 0.15,
    two_way_cost: bool = True,
    final_month_complete: bool = False,
) -> Tuple[pd.Series, float]:
    """
    True last-trading-day month-end drift-banded meta-portfolio blend.
    Preserves Day-0 deployment drag from sleeve NAVs if present at common[0].
    """
    common = hgs_nav.index.intersection(fr9_nav.index).sort_values()
    h_al = hgs_nav.loc[common]
    f_al = fr9_nav.loc[common]

    rh_s = h_al.pct_change()
    rf_s = f_al.pct_change()
    # If sleeves were initiated on common[0] with Day-0 cost (< 1.0), keep it; otherwise drop day 0
    has_day0_drag = (float(h_al.iloc[0]) < 1.0 - 1e-9) or (float(f_al.iloc[0]) < 1.0 - 1e-9)
    if has_day0_drag:
        rh_s.iloc[0] = float(h_al.iloc[0]) - 1.0 if hgs_nav.index[0] == common[0] else 0.0
        rf_s.iloc[0] = float(f_al.iloc[0]) - 1.0 if fr9_nav.index[0] == common[0] else 0.0
        dates = common
    else:
        rh_s = rh_s.dropna()
        rf_s = rf_s.dropna()
        dates = rh_s.index.intersection(rf_s.index)

    rh = rh_s.loc[dates].to_numpy(dtype=float, copy=True)
    rf = rf_s.loc[dates].to_numpy(dtype=float, copy=True)

    s_dates = pd.Series(dates)
    is_me = (
        s_dates.dt.to_period("M")
        .ne(s_dates.dt.to_period("M").shift(-1))
        .to_numpy(dtype=bool, copy=True)
    )
    if len(dates) > 0 and not final_month_complete:
        is_me[-1] = False

    n = len(dates)
    cur_wh = float(target_hgs_weight)
    port_rets = np.zeros(n, dtype=float)
    cost_rate = max(0.0, float(trading_cost_pct)) / 100.0
    mult = 2.0 if two_way_cost else 1.0
    rebal_events = 0

    for t in range(n):
        rp = cur_wh * rh[t] + (1.0 - cur_wh) * rf[t]
        denom = max(1e-9, 1.0 + rp)
        cur_wh = (cur_wh * (1.0 + rh[t])) / denom
        if is_me[t] and abs(cur_wh - target_hgs_weight) >= drift_band:
            drift = abs(cur_wh - target_hgs_weight)
            rp = (1.0 + rp) * max(0.0, 1.0 - mult * drift * cost_rate) - 1.0
            cur_wh = float(target_hgs_weight)
            rebal_events += 1
        port_rets[t] = rp

    years = max(n / 252.0, 1e-6)
    return pd.Series(port_rets, index=dates), float(rebal_events / years)


def sim_static_quarterly(
    prices_df: pd.DataFrame,
    weights_map: Dict[str, float],
    cost_map_bps: Optional[Dict[str, float]] = None,
    default_bps: float = 15.0,
    start_date: str = "1989-02-01",
    end_date: str = "2026-11-20",
) -> pd.Series:
    cols = list(weights_map.keys())
    sub = prices_df[cols].dropna().sort_index().loc[start_date:end_date]
    rets = sub.pct_change().fillna(0.0)
    idx = rets.index
    r_mat = rets.to_numpy(dtype=float)
    nav = np.ones(len(idx), dtype=float)
    cur_w = dict(weights_map)
    last_reb = idx[0]
    for i in range(1, len(idx)):
        dr = sum(cur_w[c] * float(r_mat[i, j]) for j, c in enumerate(cols))
        nav[i] = max(1e-9, nav[i - 1] * (1.0 + dr))
        if 1.0 + dr > 0.0:
            cur_w = {c: cur_w[c] * (1.0 + float(r_mat[i, j])) / (1.0 + dr) for j, c in enumerate(cols)}
        if (idx[i] - last_reb).days >= 90:
            cost = sum(
                abs(weights_map[c] - cur_w[c]) * ((cost_map_bps.get(c, default_bps) if cost_map_bps else default_bps) / 10000.0)
                for c in cols
            )
            nav[i] *= max(0.0, 1.0 - cost)
            cur_w = dict(weights_map)
            last_reb = idx[i]
    return pd.Series(nav, index=idx)


def compute_stats(rets: pd.Series, rf_annual: float = 0.03) -> Tuple[float, float, float, float]:
    arr = rets.to_numpy(dtype=float)
    if len(arr) < 2:
        return 0.0, 0.0, 0.0, 0.0
    yrs = len(arr) / 252.0
    cagr = (float(np.prod(1.0 + arr)) ** (1.0 / yrs) - 1.0) * 100.0
    nav = np.cumprod(1.0 + arr)
    peak = np.maximum.accumulate(nav)
    dd = (nav - peak) / np.maximum(peak, 1e-12)
    mdd = float(np.min(dd)) * 100.0

    rf_d = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0
    ex = arr - rf_d
    vol = float(np.std(ex, ddof=1)) * np.sqrt(252.0)
    sharpe = (float(np.mean(ex)) * 252.0 / vol) if vol > 1e-12 else 0.0

    ui = float(np.sqrt(np.mean((dd * 100.0) ** 2)))
    upi = ((cagr - rf_annual * 100.0) / ui) if ui > 1e-12 else 0.0
    return cagr, mdd, sharpe, upi


def max_dd_pct(arr: np.ndarray) -> float:
    if len(arr) == 0:
        return 0.0
    nav = np.cumprod(1.0 + arr)
    pk = np.maximum.accumulate(nav)
    return float(np.min((nav - pk) / np.maximum(pk, 1e-12))) * 100.0


def upper_95_failure_bound_pct(failures: int, n_trials: int) -> float:
    """Exact one-sided 95% upper bound for 0 failures; Wilson one-sided 95% fallback otherwise."""
    if n_trials <= 0:
        return 0.0
    if failures == 0:
        return float((1.0 - (0.05 ** (1.0 / n_trials))) * 100.0)
    z = 1.6448536
    p = failures / n_trials
    denom = 1.0 + (z ** 2) / n_trials
    center = p + (z ** 2) / (2.0 * n_trials)
    rad = z * np.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * n_trials)) / n_trials)
    return float(((center + rad) / denom) * 100.0)


def cross_check_against_reference(
    name: str, standalone_nav: pd.Series, ref_nav: pd.Series, rf_annual: float = 0.03
) -> None:
    common = standalone_nav.index.intersection(ref_nav.index).sort_values()
    if len(common) < 20:
        print(f"  {name}: insufficient overlap ({len(common)} days)")
        return
    r_st = standalone_nav.loc[common].pct_change().dropna()
    r_rf = ref_nav.loc[common].pct_change().dropna()
    diff_bps = (r_st - r_rf).abs() * 10_000.0

    c1, m1, s1, u1 = compute_stats(r_st, rf_annual)
    c2, m2, s2, u2 = compute_stats(r_rf, rf_annual)
    corr = float(r_st.corr(r_rf))
    max_diff = float(diff_bps.max())
    mean_diff = float(diff_bps.mean())
    gt1 = diff_bps[diff_bps > 1.0]

    print(f"  [{name}] Common days: {len(common)} ({common[0].strftime('%Y-%m-%d')} to {common[-1].strftime('%Y-%m-%d')})")
    print(f"    Standalone : CAGR {c1:6.2f}% | MaxDD {m1:7.2f}% | Sharpe {s1:5.2f} | UPI {u1:5.2f}")
    print(f"    engine.py  : CAGR {c2:6.2f}% | MaxDD {m2:7.2f}% | Sharpe {s2:5.2f} | UPI {u2:5.2f}")
    print(f"    Daily Ret  : Corr={corr:.6f} | Mean |Diff|={mean_diff:.4f} bps | Max |Diff|={max_diff:.2f} bps")
    if len(gt1) > 0:
        print(f"    Days >1 bp : {len(gt1)} (first on {gt1.index[0].strftime('%Y-%m-%d')}: {gt1.iloc[0]:.2f} bps)")
    else:
        print("    Days >1 bp : 0 (EXACT BASIS-POINT PARITY)")


# =============================================================================
# 5. MAIN CANONICAL VERIFICATION SUITE
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Canonical v4.0 zero-SciPy verifier for 60/40 HGS-A + FR9 2.0x")
    parser.add_argument("--prices", default="prices_22_tickers.csv", help="Path to 22-ticker CSV")
    parser.add_argument("--ref", default="engine_reference_nav.csv", help="Optional engine.py reference NAV CSV")
    parser.add_argument("--cost-bps", type=float, default=15.0, help="Baseline base trading cost in bps")
    parser.add_argument("--n-bootstrap", type=int, default=5000, help="Number of bootstrap paths")
    parser.add_argument("--seed", type=int, default=42, help="PRNG seed")
    parser.add_argument("--final-month-complete", action="store_true", help="Treat final date as completed month-end")
    args = parser.parse_args()

    print("=== CANONICAL VERIFIER METADATA ===")
    print(f"  Script      : {os.path.basename(__file__)}")
    print(f"  SHA-256     : {compute_file_sha256(__file__)}")
    print(f"  Prices CSV  : {args.prices} (SHA-256: {compute_file_sha256(args.prices)[:16]}...)")
    print(f"  Settings    : base_cost={args.cost_bps:.0f} bps (+15 bps HGS-A crisis surcharge) | n_boot={args.n_bootstrap} | seed={args.seed}")

    px = pd.read_csv(args.prices, index_col="Date", parse_dates=True).sort_index()
    base_cost_pct = args.cost_bps / 100.0
    fmc = bool(args.final_month_complete)

    # Canonical v4.0 runs: FR9 2.0x optimizes 60d MinVar on mapped execution returns with restarted solver + Day-0 cost
    hgs_nav, hgs_diag = run_standalone_hgsa(px, trading_cost_pct=base_cost_pct, charge_initial_cost=True)
    fr9_nav, fr9_diag = run_standalone_fr9(
        px, offensive_universe=OFFENSIVE_UNIVERSE_2X, cov_on_exec=True,
        trading_cost_pct=base_cost_pct, charge_initial_cost=True, final_month_complete=fmc
    )

    print("\n=== 0. INTERNAL TURNOVER & MINVAR CONVERGENCE DIAGNOSTICS (CANONICAL v4.0) ===")
    blended_to = 0.60 * hgs_diag["two_way_turnover_per_yr_pct"] + 0.40 * fr9_diag["two_way_turnover_per_yr_pct"]
    print(f"  HGS-A        : {hgs_diag['switches_per_yr']:.2f} switches/yr | {hgs_diag['drift_rebals_per_yr']:.2f} drift rebals/yr | {hgs_diag['two_way_turnover_per_yr_pct']:.1f}% two-way turnover/yr")
    print(f"  FR9 2x Mapped: {fr9_diag['monthly_rebal_checks_per_yr']:.2f} monthly checks/yr | {fr9_diag['two_way_turnover_per_yr_pct']:.1f}% two-way turnover/yr")
    print(f"  60/40 Blended: {blended_to:.1f}% two-way internal turnover/yr (~{blended_to/2.0:.1f}% one-way)")
    print(
        f"  MinVar Solver: solves={int(fr9_diag['solver_total_solves'])} | non_converged={int(fr9_diag['solver_non_converged'])} | "
        f"max_iters={int(fr9_diag['solver_max_iters'])} | max_pg_residual={fr9_diag['solver_max_pg_residual']:.3e}"
    )

    # Parity check against legacy engine.py export (no Day-0 cost, legacy 1x-signal cov, 250-iter no-restart, uncond monthly meta)
    if args.ref and os.path.exists(args.ref):
        print("\n=== 1. INDEPENDENT PARITY CROSS-CHECK VS. ENGINE.PY (LEGACY SPECIFICATION) ===")
        ref_df = pd.read_csv(args.ref, index_col="Date", parse_dates=True).sort_index()
        col_h = [c for c in ref_df.columns if "HGS" in c or "High Growth" in c][0]
        col_f = [c for c in ref_df.columns if "FactorReal9" in c][0]
        hgs_par, _ = run_standalone_hgsa(px, trading_cost_pct=base_cost_pct, charge_initial_cost=False)
        fr9_par, _ = run_standalone_fr9(
            px, offensive_universe=OFFENSIVE_UNIVERSE_2X, cov_on_exec=False,
            trading_cost_pct=base_cost_pct, charge_initial_cost=False, final_month_complete=fmc,
            use_restart_solver=False, max_solver_iters=250
        )
        b_par_uncond, _ = simulate_true_month_end_meta(hgs_par, fr9_par, 0.60, 0.0, base_cost_pct, True, fmc)
        nav_par_uncond = (1.0 + b_par_uncond).cumprod()
        cross_check_against_reference("HGS-A Sleeve", hgs_par, ref_df[col_h])
        cross_check_against_reference("FR9 2.0x (Legacy 1x-Cov)", fr9_par, ref_df[col_f])
        if "Blended Meta-Portfolio" in ref_df.columns:
            cross_check_against_reference("Blended Meta (Uncond Monthly)", nav_par_uncond, ref_df["Blended Meta-Portfolio"])

    # Canonical 60/40 and 40/60 series
    b60, reb60 = simulate_true_month_end_meta(hgs_nav, fr9_nav, 0.60, 0.05, base_cost_pct, True, fmc)
    b40, reb40 = simulate_true_month_end_meta(hgs_nav, fr9_nav, 0.40, 0.05, base_cost_pct, True, fmc)
    s_hgs = nav_to_daily_returns(hgs_nav, include_day0_cost=True)
    s_fr9 = nav_to_daily_returns(fr9_nav, include_day0_cost=True)
    spy_s = px["SPY"].reindex(b60.index).ffill().pct_change().fillna(0.0)

    # Liquid 1x FR9 comparison
    fr9_1x_nav, _ = run_standalone_fr9(
        px, offensive_universe=OFFENSIVE_UNIVERSE_1X, cov_on_exec=True,
        trading_cost_pct=base_cost_pct, charge_initial_cost=True, final_month_complete=fmc
    )
    b60_1x, _ = simulate_true_month_end_meta(hgs_nav, fr9_1x_nav, 0.60, 0.05, base_cost_pct, True, fmc)
    b40_1x, _ = simulate_true_month_end_meta(hgs_nav, fr9_1x_nav, 0.40, 0.05, base_cost_pct, True, fmc)

    print(f"\n=== 2. CANONICAL v4.0 SUB-PERIOD & MILESTONE METRICS ({args.cost_bps:.0f} BPS BASE + 15 BPS HGS-A CRISIS) ===")
    windows = [
        ("100% HGS-A (1989-02 to 2026-11)", s_hgs.loc["1989-02-01":"2026-11-20"]),
        ("100% FR9 2.0x Mapped (1989-2026)", s_fr9.loc["1989-02-01":"2026-11-20"]),
        ("60/40 Accum Canonical (1989-2026)", b60.loc["1989-02-01":"2026-11-20"]),
        ("40/60 Retire Canonical (1989-2026)", b40.loc["1989-02-01":"2026-11-20"]),
        ("60/40 Liquid 1x FR9 (1989-2026)", b60_1x.loc["1989-02-01":"2026-11-20"]),
        ("40/60 Liquid 1x FR9 (1989-2026)", b40_1x.loc["1989-02-01":"2026-11-20"]),
        ("100% SPY Benchmark (1989-2026)", spy_s.loc["1989-02-01":"2026-11-20"]),
        ("60/40 Tech Bust (2000-2005)", b60.loc["2000-01-01":"2005-12-31"]),
        ("60/40 Modern Proxy (2003-2026)", b60.loc["2003-01-01":"2026-11-20"]),
        ("60/40 Post-TQQQ/UPRO (2010-2026)", b60.loc["2010-02-11":"2026-11-20"]),
        ("60/40 Post-GLDM/PULS (2018-2026)", b60.loc["2018-07-01":"2026-11-20"]),
        ("60/40 All-ETF Live (2023-2026)", b60.loc["2023-02-08":"2026-11-20"]),
        ("40/60 All-ETF Live (2023-2026)", b40.loc["2023-02-08":"2026-11-20"]),
    ]
    for lbl, ser in windows:
        cg, md, sh, up = compute_stats(ser)
        print(f"  {lbl:36s} | CAGR: {cg:6.2f}% | MaxDD: {md:7.2f}% | Sharpe: {sh:5.2f} | UPI: {up:5.2f}")
    print(f"  True Month-End Meta Rebal/Yr -> 60/40: {reb60:.2f} | 40/60: {reb40:.2f}")

    print("\n=== 3. BASE TRADING-COST SWEEP (+15 BPS FIXED HGS-A CRISIS SURCHARGE) & REALISTIC SPREADS ===")
    for bps in (15, 25, 40, 60):
        hn, _ = run_standalone_hgsa(px, trading_cost_pct=bps / 100.0, charge_initial_cost=True)
        fn, _ = run_standalone_fr9(
            px, offensive_universe=OFFENSIVE_UNIVERSE_2X, cov_on_exec=True,
            trading_cost_pct=bps / 100.0, charge_initial_cost=True, final_month_complete=fmc
        )
        sc, _ = simulate_true_month_end_meta(hn, fn, 0.60, 0.05, bps / 100.0, True, fmc)
        c89, m89, _, u89 = compute_stats(sc.loc["1989-02-01":"2026-11-20"])
        c03, _, _, _ = compute_stats(sc.loc["2003-01-01":"2026-11-20"])
        print(f"  {bps:2d} bps base ({bps+15:2d} bps HGS crisis) | 89-26: {c89:6.2f}% (MDD {m89:6.2f}%, UPI {u89:4.2f}) | 03-26: {c03:6.2f}%")

    # Realistic 2026 ticker-specific spreads
    h_real, _ = run_standalone_hgsa(px, cost_map_bps=REALISTIC_2026_SPREAD_BPS, charge_initial_cost=True)
    f_real, _ = run_standalone_fr9(
        px, offensive_universe=OFFENSIVE_UNIVERSE_2X, cov_on_exec=True,
        cost_map_bps=REALISTIC_2026_SPREAD_BPS, charge_initial_cost=True, final_month_complete=fmc
    )
    b60_real, _ = simulate_true_month_end_meta(h_real, f_real, 0.60, 0.05, 0.15, True, fmc)
    b40_real, _ = simulate_true_month_end_meta(h_real, f_real, 0.40, 0.05, 0.15, True, fmc)
    c6r, m6r, s6r, u6r = compute_stats(b60_real.loc["1989-02-01":"2026-11-20"])
    c4r, m4r, s4r, u4r = compute_stats(b40_real.loc["1989-02-01":"2026-11-20"])
    c6l, m6l, _, _ = compute_stats(b60_real.loc["2023-02-08":"2026-11-20"])
    print(f"  Realistic 2026 Ticker Spreads   | 60/40: {c6r:5.2f}% (MDD {m6r:6.2f}%, Sh {s6r:4.2f}, UPI {u6r:4.2f}) | 23-26: {c6l:5.2f}% ({m6l:6.2f}%)")
    print(f"  Realistic 2026 Ticker Spreads   | 40/60: {c4r:5.2f}% (MDD {m4r:6.2f}%, Sh {s4r:4.2f}, UPI {u4r:4.2f})")

    print("\n=== 4. COMPETITIVE BENCHMARKS & ABLATION (REALISTIC 2026 SPREADS) ===")
    static_bal = sim_static_quarterly(px, {"RSBT": 0.50, "GLDM": 0.50}, REALISTIC_2026_SPREAD_BPS)
    b60_abl, _ = simulate_true_month_end_meta(h_real, static_bal, 0.60, 0.05, 0.15, True, fmc)
    c6040 = sim_static_quarterly(px, {"SPY": 0.60, "IEF": 0.40}, REALISTIC_2026_SPREAD_BPS).pct_change().dropna()
    lev_div = sim_static_quarterly(px, {"QLD": 0.40, "UBT": 0.30, "GLDM": 0.30}, REALISTIC_2026_SPREAD_BPS).pct_change().dropna()
    for lbl, ser in [
        ("Classic 60/40 (SPY/IEF)", c6040),
        ("Static Lev Diversified (40QLD/30UBT/30GLDM)", lev_div),
        ("Ablation: 60% HGS-A + 40% Static RSBT/GLDM", b60_abl),
    ]:
        c89, m89, sh89, u89 = compute_stats(ser.loc["1989-02-01":"2026-11-20"])
        c23, m23, _, _ = compute_stats(ser.loc["2023-02-08":"2026-11-20"])
        print(f"  {lbl:44s} | 89-26: {c89:5.2f}% (MDD {m89:6.2f}%, Sh {sh89:4.2f}, UPI {u89:4.2f}) | 23-26: {c23:5.2f}% ({m23:6.2f}%)")

    print("\n=== 5. QUARTERLY SPY RETURN-REGIME DECOMPOSITION (NON-OVERLAPPING 63D QUARTERS) ===")
    p_arr = b60.loc["1989-02-01":"2026-11-20"].to_numpy(dtype=float)
    s_arr = spy_s.loc["1989-02-01":"2026-11-20"].to_numpy(dtype=float)
    blk = 63
    reg_order = [
        "Deep Bear (< -5%)",
        "Grind / Chop (-5% to +8%)",
        "Average Bull (+8% to +18%)",
        "Strong Bull (> +18%)",
    ]
    regs: Dict[str, List[np.ndarray]] = {k: [] for k in reg_order}
    for i in range(0, len(p_arr) - blk + 1, blk):
        ann_spy = float(np.prod(1.0 + s_arr[i : i + blk]) ** (252.0 / blk) - 1.0)
        p_blk = p_arr[i : i + blk]
        if ann_spy < -0.05:
            regs[reg_order[0]].append(p_blk)
        elif ann_spy < 0.08:
            regs[reg_order[1]].append(p_blk)
        elif ann_spy < 0.18:
            regs[reg_order[2]].append(p_blk)
        else:
            regs[reg_order[3]].append(p_blk)

    tot_q = sum(len(v) for v in regs.values())
    med_by_reg: Dict[str, float] = {}
    for k in reg_order:
        rows = regs[k]
        if not rows:
            med_by_reg[k] = 0.0
            continue
        arr = np.array(rows, dtype=float)
        ann_r = np.prod(1.0 + arr, axis=1) ** (252.0 / blk) - 1.0
        med_by_reg[k] = float(np.median(ann_r)) * 100.0
        print(f"  {k:28s} | n={len(arr):3d} ({len(arr)/tot_q*100:5.1f}%) | Med={med_by_reg[k]:6.2f}% | P25={np.percentile(ann_r,25)*100:6.2f}%")

    print(f"\n=== 6. NON-OVERLAPPING 63-DAY BLOCK BOOTSTRAP ({args.n_bootstrap} PATHS, SEED={args.seed}) ===")
    rng = np.random.default_rng(args.seed)
    nb = len(p_arr) // blk
    hblk = p_arr[: nb * blk].reshape(nb, blk)
    for yrs in (5, 10, 20):
        days = yrs * 252
        need = int(np.ceil(days / blk))
        idx_b = rng.integers(0, nb, size=(args.n_bootstrap, need))
        sim = hblk[idx_b].reshape(args.n_bootstrap, need * blk)[:, :days]
        cagrs = (np.prod(1.0 + sim, axis=1) ** (1.0 / yrs) - 1.0) * 100.0
        nav_p = np.cumprod(1.0 + sim, axis=1)
        pks = np.maximum.accumulate(nav_p, axis=1)
        mdds = np.min((nav_p - pks) / np.maximum(pks, 1e-12), axis=1) * 100.0
        print(
            f"  {yrs:2d}Y | CAGR P10/P50/P75: {np.percentile(cagrs,10):5.2f}% / "
            f"{np.percentile(cagrs,50):5.2f}% / {np.percentile(cagrs,75):5.2f}% | "
            f"MDD P50/P10: {np.percentile(mdds,50):6.2f}% / {np.percentile(mdds,10):6.2f}%"
        )

    print(f"\n=== 7. TABLE 5.1 STRESSED REGIME SIMULATION (15/25/40/20 TILT + -4.0%/YR HAIRCUT, {args.n_bootstrap} PATHS) ===")
    stress_probs = np.array([0.15, 0.25, 0.40, 0.20], dtype=float)
    lin_pre = sum(p * med_by_reg[k] for p, k in zip(stress_probs, reg_order))
    print(f"  Linear regime-weighted quarterly median: {lin_pre:.2f}% pre-haircut | {lin_pre - 4.0:.2f}% post-4% linear")
    reg_arrays = [np.array(regs[k], dtype=float) if regs[k] else np.zeros((1, blk)) for k in reg_order]
    daily_hc = (1.0 - 0.04) ** (1.0 / 252.0)
    rng_st = np.random.default_rng(args.seed)
    for yrs in (5, 10, 20):
        n_q = yrs * 4
        reg_choices = rng_st.choice(4, size=(args.n_bootstrap, n_q), p=stress_probs)
        q_mults = np.ones((args.n_bootstrap, n_q), dtype=float)
        for r_idx in range(4):
            mask = reg_choices == r_idx
            cnt = int(np.sum(mask))
            if cnt == 0:
                continue
            pool = reg_arrays[r_idx]
            pick = rng_st.integers(0, len(pool), size=cnt)
            blk_mults = np.prod((1.0 + pool[pick]) * daily_hc, axis=1)
            q_mults[mask] = blk_mults
        end_w = 100_000.0 * np.prod(q_mults, axis=1)
        cagrs = ((end_w / 100_000.0) ** (1.0 / yrs) - 1.0) * 100.0
        pcts = [5, 10, 25, 50, 75, 90]
        parts = [f"P{p}: ${np.percentile(end_w, p):,.0f} ({np.percentile(cagrs, p):+.2f}%)" for p in pcts]
        print(f"  {yrs:2d}Y | " + " | ".join(parts))

    print(f"\n=== 8. DUAL-BASIS 60-YEAR LIFECYCLE (DETERMINISTIC & MULTI-YEAR BLOCK BOOTSTRAP) ===")
    infl = 0.025
    draw_real_at_60 = 60_000.0 * ((1.0 + infl) ** 35)
    print(f"  Base A: $60,000/yr Age-60 nominal | Base B: $60,000/yr 2026 real (${draw_real_at_60:,.0f}/yr nominal at Age 60)")
    for lbl_s, ra, rr in [
        ("Average Retail (7.5%/6.5%)", 0.075, 0.065),
        ("Disciplined Index (8.5%/7.5%)", 0.085, 0.075),
        ("HGS-A+FR9 Stress (10.0%/8.5%)", 0.100, 0.085),
        ("Elite Multi-Strat (13.5%/11.5%)", 0.135, 0.115),
        ("HGS-A+FR9 Central (15.0%/12.0%)", 0.150, 0.120),
    ]:
        rma = (1.0 + ra) ** (1.0 / 12.0) - 1.0
        rmr = (1.0 + rr) ** (1.0 / 12.0) - 1.0
        bal0 = 5_000.0
        for _ in range(420):
            bal0 = bal0 * (1.0 + rma) + 500.0
        res_strs = []
        for s_draw in (60_000.0, draw_real_at_60):
            b = bal0
            ruin_age = None
            for yr in range(25):
                md = (s_draw * ((1.0 + infl) ** yr)) / 12.0
                for m in range(12):
                    b = b * (1.0 + rmr) - md
                    if b <= 0.0:
                        b = 0.0
                        if ruin_age is None:
                            ruin_age = 60 + yr + (m + 1) / 12.0
            res_strs.append(f"Depleted Age {ruin_age:.1f}" if ruin_age else f"${b:,.0f} (${b/((1+infl)**60):,.0f} real)")
        print(f"  {lbl_s:32s} | Age60: ${bal0:>10,.0f} | BaseA: {res_strs[0]} | BaseB: {res_strs[1]}")

    def _to_21d(ser: pd.Series) -> np.ndarray:
        a = ser.loc["1989-02-01":"2026-11-20"].to_numpy(dtype=float)
        nm = len(a) // 21
        return np.prod(1.0 + a[: nm * 21].reshape(nm, 21), axis=1) - 1.0

    m_acc = _to_21d(b60)
    m_ret = _to_21d(b40)
    m_hc = (1.0 - 0.035) ** (1.0 / 12.0)
    for blk_m in (3, 12, 36):
        rng_l = np.random.default_rng(args.seed)
        n_draws = int(np.ceil(720 / blk_m))
        starts = rng_l.integers(0, len(m_acc) - blk_m + 1, size=(args.n_bootstrap, n_draws))
        idx60 = (starts[:, :, None] + np.arange(blk_m)[None, None, :]).reshape(args.n_bootstrap, n_draws * blk_m)[:, :720]
        for b_lbl, s_draw in [("Base A ($60k Nom)", 60_000.0), ("Base B ($60k Real)", draw_real_at_60)]:
            bal = np.full(args.n_bootstrap, 5_000.0, dtype=float)
            for m in range(420):
                bal = bal * (1.0 + (1.0 + m_acc[idx60[:, m]]) * m_hc - 1.0) + 500.0
            for m in range(420, 720):
                yr = (m - 420) // 12
                md = (s_draw * ((1.0 + infl) ** yr)) / 12.0
                bal = np.maximum(0.0, bal * (1.0 + (1.0 + m_ret[idx60[:, m]]) * m_hc - 1.0) - md)
            fails = int(np.sum(bal <= 0.0))
            ub95 = upper_95_failure_bound_pct(fails, args.n_bootstrap)
            p10r = np.percentile(bal, 10) / ((1.0 + infl) ** 60)
            p50r = np.percentile(bal, 50) / ((1.0 + infl) ** 60)
            print(f"  {blk_m:2d}m blocks | {b_lbl:18s} | Fails: {fails:2d}/{args.n_bootstrap} (<= {ub95:4.2f}%) | P10 Real: ${p10r:>11,.0f} | P50 Real: ${p50r:>12,.0f}")

    print("\n=== 9. CANONICAL v4.0 CALENDAR-YEAR TABLE (1989-2026, 15 BPS BASE) ===")
    print("  Year | 60/40 Ret | 60/40 MDD | 40/60 Ret | 40/60 MDD |  SPY Ret")
    print("  " + "-" * 60)
    for y in range(1989, 2027):
        a6 = b60[b60.index.year == y].to_numpy(dtype=float)
        a4 = b40[b40.index.year == y].to_numpy(dtype=float)
        aspy = spy_s[spy_s.index.year == y].to_numpy(dtype=float)
        if len(a6):
            print(f"  {y:4d} | {(np.prod(1+a6)-1)*100:8.2f}% | {max_dd_pct(a6):8.2f}% | {(np.prod(1+a4)-1)*100:8.2f}% | {max_dd_pct(a4):8.2f}% | {(np.prod(1+aspy)-1)*100:7.2f}%")


if __name__ == "__main__":
    main()
