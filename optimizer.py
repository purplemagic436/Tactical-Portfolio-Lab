import argparse
import copy
import datetime as dt
import itertools
import json
import os
import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config_data import (
    DEFAULT_CONFIG,
    ENGINE_MODES,
    MM_SCALING_OPTIONS,
    SIM_ARCHIVE_FILE,
    SIM_CSV_DIR,
    SIM_SQLITE_DB,
    STRATEGY_PRESETS,
    VOL_BASIS_OPTIONS,
    VOL_ESTIMATOR_OPTIONS,
    _sync_local_sources_into_sqlite,
    deep_merge_defaults,
    get_active_regimes,
    is_haa_mode,
    load_config,
)
from engine import (
    _apply_vix_discrete_overlay,
    _continuous_weight_bucket,
    blend_weights,
    build_signal_series,
    compute_continuous_mm_weights,
    compute_hysteresis_ema_signal,
    compute_hysteresis_vol_signal,
    compute_volatility_series,
    normalize_allocations,
    run_haa_backtest,
)


# =============================================================================
# FAST NUMPY SIMULATION CORE (EXACT MATCH TO engine.run_backtest)
# =============================================================================
def _fast_stats(nav: np.ndarray, dates_days: np.ndarray, rf_annual: float = 0.03) -> Dict[str, float]:
    n = len(nav)
    if n < 5 or nav[0] <= 0 or nav[-1] <= 0:
        return {
            "cagr": np.nan,
            "max_dd": np.nan,
            "ulcer": np.nan,
            "upi": np.nan,
            "sharpe": np.nan,
            "calmar": np.nan,
        }

    total_days = float(dates_days[-1] - dates_days[0])
    years = max(total_days / 365.25, 1.0 / 252.0)
    cagr = (float(nav[-1]) / float(nav[0])) ** (1.0 / years) - 1.0

    daily_ret = nav[1:] / nav[:-1] - 1.0
    std_d = float(np.std(daily_ret, ddof=1)) if len(daily_ret) > 1 else 0.0
    rf_daily = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0
    sharpe = float(((float(np.mean(daily_ret)) - rf_daily) / std_d) * np.sqrt(252.0)) if std_d > 0 else 0.0

    running_max = np.maximum.accumulate(nav)
    dd = (nav / running_max) - 1.0
    max_dd = float(np.min(dd))
    ulcer = float(np.sqrt(np.mean((dd * 100.0) ** 2)))
    upi = float(((cagr - rf_annual) * 100.0) / ulcer) if ulcer > 0 else 0.0
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0

    return {
        "cagr": cagr,
        "max_dd": max_dd,
        "ulcer": ulcer,
        "upi": upi,
        "sharpe": sharpe,
        "calmar": calmar,
    }


def _fast_simulate_discrete(
    rets_mat: np.ndarray,
    dates_days: np.ndarray,
    desired_ids: np.ndarray,
    weight_matrix: np.ndarray,
    can_switch_mask: np.ndarray,
    rebalance_code: int,
    drift_thresh: float,
    daily_drag_factor: float,
    cost_arr: np.ndarray,
) -> Tuple[np.ndarray, int, int]:
    """
    NumPy-accelerated discrete-regime simulation.
    rebalance_code: 0=Switch+90d, 1=CustomDriftBand, 2=SwitchOnly, 3=Daily
    """
    n, k = rets_mat.shape
    rets_list = rets_mat.tolist()
    w_mat_list = weight_matrix.tolist()
    des_list = desired_ids.tolist()
    days_list = dates_days.tolist()
    sw_list = can_switch_mask.tolist()
    cost_list = cost_arr.tolist()

    nav_list = [1.0] * n
    curr_id = des_list[0]
    weights = list(w_mat_list[curr_id])
    last_reb_day = days_list[0]
    switches = 0
    rebalances = 0
    nav_prev = 1.0
    rng_k = range(k)

    for i in range(1, n):
        r_row = rets_list[i]
        day_ret = 0.0
        for j in rng_k:
            day_ret += weights[j] * r_row[j]

        nav_i = nav_prev * (1.0 + day_ret) * daily_drag_factor
        denom = 1.0 + day_ret
        if denom > 0.0:
            inv_denom = 1.0 / denom
            for j in rng_k:
                weights[j] = weights[j] * (1.0 + r_row[j]) * inv_denom

        des_id = des_list[i]
        if sw_list[i] and des_id != curr_id:
            tgt = w_mat_list[des_id]
            turnover = 0.0
            for j in rng_k:
                diff = tgt[j] - weights[j]
                turnover += diff if diff >= 0.0 else -diff
            slip = 1.0 - turnover * cost_list[i]
            if slip < 0.0:
                slip = 0.0
            nav_i *= slip
            curr_id = des_id
            weights = list(tgt)
            last_reb_day = days_list[i]
            switches += 1
        elif rebalance_code != 2:
            tgt = w_mat_list[curr_id]
            do_reb = False
            if rebalance_code == 3:
                do_reb = True
            elif rebalance_code == 0:
                if (days_list[i] - last_reb_day) >= 90:
                    do_reb = True
            elif rebalance_code == 1:
                max_drift = 0.0
                for j in rng_k:
                    diff = tgt[j] - weights[j]
                    if diff < 0.0:
                        diff = -diff
                    if diff > max_drift:
                        max_drift = diff
                if max_drift >= drift_thresh:
                    do_reb = True

            if do_reb:
                turnover = 0.0
                for j in rng_k:
                    diff = tgt[j] - weights[j]
                    turnover += diff if diff >= 0.0 else -diff
                slip = 1.0 - turnover * cost_list[i]
                if slip < 0.0:
                    slip = 0.0
                nav_i *= slip
                weights = list(tgt)
                last_reb_day = days_list[i]
                rebalances += 1

        nav_list[i] = nav_i
        nav_prev = nav_i

    return np.array(nav_list, dtype=np.float64), switches, rebalances


def _fast_simulate_continuous(
    rets_mat: np.ndarray,
    dates_days: np.ndarray,
    desired_w_arr: np.ndarray,
    calm_vec: np.ndarray,
    safe_vec: np.ndarray,
    can_switch_mask: np.ndarray,
    rebalance_code: int,
    drift_thresh: float,
    daily_drag_factor: float,
    cost_arr: np.ndarray,
) -> Tuple[np.ndarray, int, int]:
    """NumPy-accelerated Continuous Inverse-Vol (Moreira & Muir) simulation."""
    n, k = rets_mat.shape
    rets_list = rets_mat.tolist()
    calm_l = calm_vec.tolist()
    safe_l = safe_vec.tolist()
    des_w_list = desired_w_arr.tolist()
    days_list = dates_days.tolist()
    sw_list = can_switch_mask.tolist()
    cost_list = cost_arr.tolist()

    nav_list = [1.0] * n
    curr_w = des_w_list[0]
    one_m = 1.0 - curr_w
    weights = [curr_w * calm_l[j] + one_m * safe_l[j] for j in range(k)]
    tgt = list(weights)
    last_reb_day = days_list[0]
    switches = 0
    rebalances = 0
    nav_prev = 1.0
    rng_k = range(k)

    for i in range(1, n):
        r_row = rets_list[i]
        day_ret = 0.0
        for j in rng_k:
            day_ret += weights[j] * r_row[j]

        nav_i = nav_prev * (1.0 + day_ret) * daily_drag_factor
        denom = 1.0 + day_ret
        if denom > 0.0:
            inv_denom = 1.0 / denom
            for j in rng_k:
                weights[j] = weights[j] * (1.0 + r_row[j]) * inv_denom

        des_w = des_w_list[i]
        if sw_list[i] and abs(des_w - curr_w) > 1e-6:
            one_m = 1.0 - des_w
            turnover = 0.0
            for j in rng_k:
                t_val = des_w * calm_l[j] + one_m * safe_l[j]
                tgt[j] = t_val
                diff = t_val - weights[j]
                turnover += diff if diff >= 0.0 else -diff
            slip = 1.0 - turnover * cost_list[i]
            if slip < 0.0:
                slip = 0.0
            nav_i *= slip
            curr_w = des_w
            weights = list(tgt)
            last_reb_day = days_list[i]
            switches += 1
        elif rebalance_code != 2:
            do_reb = False
            if rebalance_code == 3:
                do_reb = True
            elif rebalance_code == 0:
                if (days_list[i] - last_reb_day) >= 90:
                    do_reb = True
            elif rebalance_code == 1:
                max_drift = 0.0
                for j in rng_k:
                    diff = tgt[j] - weights[j]
                    if diff < 0.0:
                        diff = -diff
                    if diff > max_drift:
                        max_drift = diff
                if max_drift >= drift_thresh:
                    do_reb = True

            if do_reb:
                turnover = 0.0
                for j in rng_k:
                    diff = tgt[j] - weights[j]
                    turnover += diff if diff >= 0.0 else -diff
                slip = 1.0 - turnover * cost_list[i]
                if slip < 0.0:
                    slip = 0.0
                nav_i *= slip
                weights = list(tgt)
                last_reb_day = days_list[i]
                rebalances += 1

        nav_list[i] = nav_i
        nav_prev = nav_i

    return np.array(nav_list, dtype=np.float64), switches, rebalances


# =============================================================================
# HAA VARIANT BENCHMARK SWEEP (1X, SIMPLE, RETURN-STACKED, 1.5X, 2X, 2X SWAPS)
# =============================================================================
HAA_PRESET_NAMES = [
    "Light HAA-Balanced (50% HAA / 50% T-Bills)",
    "Light HAA-Balanced (50% HAA / 50% PULS Ultra-Short Bond)",
    "HAA-Balanced (1x Classic Keller & Keuning)",
    "HAA-Simple (1x SPY / IEF-BIL)",
    "Return-Stacked HAA-Simple (RSST / IEF-BIL)",
    "Return-Stacked HAA-Max (RSST / RSBT-BIL)",
    "Leveraged HAA-Balanced 1.5x (Synthetic Financing)",
    "Leveraged HAA-Balanced 2.0x (Synthetic Financing)",
    "Leveraged HAA-Balanced 2x (Live 2x ETF Swaps)",
]


def run_haa_variant_comparison(
    prices_df: pd.DataFrame,
    base_haa_cfg: Dict,
    split_date: Optional[str] = "2016-01-01",
    rf_annual: float = 0.03,
) -> pd.DataFrame:
    """
    Evaluate all built-in HAA, Return-Stacked HAA, and Leveraged HAA presets
    on daily closes with Train/OOS splits and monthly-vs-daily UPI metrics.
    """
    rows: List[Dict] = []
    for preset_name in HAA_PRESET_NAMES:
        if preset_name not in STRATEGY_PRESETS:
            continue
        p = STRATEGY_PRESETS[preset_name]
        cfg_try = copy.deepcopy(base_haa_cfg)
        cfg_try["engine_mode"] = "Hybrid Asset Allocation (HAA)"
        cfg_try["haa"] = deep_merge_defaults(cfg_try["haa"], p["haa"])
        for bt_k, bt_v in p.get("backtest", {}).items():
            cfg_try["backtest"][bt_k] = bt_v

        res = run_haa_backtest(prices_df, cfg_try, rf_annual=rf_annual, include_sleeves=False)
        if res.get("error"):
            rows.append(
                {
                    "Variant": preset_name,
                    "Window": "Error",
                    "Daily CAGR (%)": np.nan,
                    "Daily Max DD (%)": np.nan,
                    "Monthly Max DD (%)": np.nan,
                    "Daily Ulcer": np.nan,
                    "Daily UPI": np.nan,
                    "Monthly UPI": np.nan,
                    "Train UPI": np.nan,
                    "OOS UPI": np.nan,
                    "Robust UPI": np.nan,
                    "Sharpe": np.nan,
                    "Turnover (%/yr)": np.nan,
                    "Note": res["error"],
                }
            )
            continue

        eq = res["equity_df"]
        sim_idx = eq.index
        nav = eq["Unit NAV"].to_numpy(dtype=np.float64)
        days_arr = np.rint(
            ((sim_idx - sim_idx[0]) / pd.Timedelta(days=1)).to_numpy(dtype=np.float64)
        ).astype(np.int64)
        st_m = res["strategy_stats"]
        mo_m = res.get("monthly_stats", {})

        if split_date:
            split_pos = int((sim_idx < pd.Timestamp(split_date)).sum())
        else:
            split_pos = int(len(sim_idx) * 0.70)

        if 60 <= split_pos <= (len(sim_idx) - 60):
            tr_m = _fast_stats(nav[:split_pos], days_arr[:split_pos], rf_annual)
            oos_m = _fast_stats(nav[split_pos:], days_arr[split_pos:], rf_annual)
            robust_upi = min(tr_m["upi"], oos_m["upi"])
        else:
            tr_m = {"upi": st_m["upi"]}
            oos_m = {"upi": np.nan}
            robust_upi = st_m["upi"]

        rows.append(
            {
                "Variant": preset_name,
                "Window": f"{sim_idx[0].strftime('%Y-%m-%d')} to {sim_idx[-1].strftime('%Y-%m-%d')}",
                "Daily CAGR (%)": round(st_m["cagr"] * 100.0, 2),
                "Daily Max DD (%)": round(st_m["max_drawdown"] * 100.0, 2),
                "Monthly Max DD (%)": round(mo_m.get("monthly_max_dd", np.nan) * 100.0, 2)
                if pd.notna(mo_m.get("monthly_max_dd", np.nan))
                else np.nan,
                "Daily Ulcer": round(st_m["ulcer_index"], 2),
                "Daily UPI": round(st_m["upi"], 2),
                "Monthly UPI": round(mo_m.get("monthly_upi", np.nan), 2)
                if pd.notna(mo_m.get("monthly_upi", np.nan))
                else np.nan,
                "Train UPI": round(tr_m["upi"], 2) if pd.notna(tr_m["upi"]) else np.nan,
                "OOS UPI": round(oos_m["upi"], 2) if pd.notna(oos_m["upi"]) else np.nan,
                "Robust UPI": round(robust_upi, 2) if pd.notna(robust_upi) else np.nan,
                "Sharpe": round(st_m["sharpe"], 2),
                "Turnover (%/yr)": round(res["annual_turnover_pct"], 1),
                "Note": "OK",
            }
        )

    return pd.DataFrame(rows)


# =============================================================================
# SEARCH SPACE BUILDER & EXHAUSTIVE EVALUATOR (VOLATILITY LADDERS)
# =============================================================================
def default_search_space() -> Dict:
    """Balanced default search space covering all 5 volatility modes, estimators, VIX, and parameters."""
    return {
        "engine_modes": [
            "Binary S4 (Single Vol Gate)",
            "2-Tier Pure Volatility (Full / Half / Safe)",
            "4-Tier Unified Volatility (M&M Quintiles)",
            "Continuous Inverse-Vol (Moreira & Muir)",
            "Classic 3-Regime Ladder (EMA + Vol)",
        ],
        "vol_bases": [
            "Single Ticker",
            "50/50 Blended (Signal + Secondary)",
        ],
        "vol_estimators": [
            "Standard Rolling (Total)",
            "Zero-Mean Rolling (Total)",
            "Downside Semivariance (Rolling)",
            "Downside EWMA (Fast Decay)",
            "Dual-Speed Max(Fast, Slow)",
        ],
        "vix_modes": [False, True],
        "vix_inversion_exits": [1.00],
        "vix_exit_action": "Step Down One Tier",
        "vix_enable_fast_reentry": True,
        "vix_contango_reentry": 0.95,
        "vix_reentry_max_vol": 45.0,
        "rebalance_policies": ["Switch + 90-Day Quarterly", "Custom Drift Band"],
        "drift_band_pct": 5.0,
        "delay_days": 1,
        "rolling_windows": [15, 20, 22, 30],
        "ewma_spans": [10, 12, 16],
        "dual_pairs": [(10, 22), (10, 30)],
        "vol_tolerances": [1.0, 2.0, 3.0],
        "s0_thresholds": [17.0, 19.0, 21.0],
        "s2_thresholds": [24.0, 26.0, 28.0, 30.0],
        "s4_thresholds": [28.0, 30.0, 32.0, 34.0, 36.0],
        "s1_ema_days": [80, 100, 130],
        "s1_tolerances": [1.0, 2.0],
        "classic_use_s5": [False],
        "mm_formulas": ["1/RV (Inverse Volatility)", "1/RV^2 (Inverse Variance)"],
        "mm_target_vols": [16.0, 18.0, 20.0, 22.0, 25.0],
        "mm_deadbands": [10.0, 15.0, 20.0],
        "mm_crisis_cutoffs": [False, True],
        "mm_crisis_vol": 40.0,
    }


def _estimator_window_specs(vol_estimator: str, space: Dict) -> List[Dict]:
    if vol_estimator in ("Downside EWMA (Fast Decay)", "Total EWMA"):
        return [{"vol_days": 20, "ewma_span_days": int(sp), "dual_fast_days": 10, "dual_slow_days": 22, "win_label": f"Span {int(sp)}d"} for sp in space["ewma_spans"]]
    if vol_estimator == "Dual-Speed Max(Fast, Slow)":
        return [{"vol_days": int(sl), "ewma_span_days": 12, "dual_fast_days": int(fa), "dual_slow_days": int(sl), "win_label": f"Max({int(fa)},{int(sl)})"} for fa, sl in space["dual_pairs"]]
    return [{"vol_days": int(w), "ewma_span_days": 12, "dual_fast_days": 10, "dual_slow_days": 22, "win_label": f"{int(w)}d"} for w in space["rolling_windows"]]


def build_candidate_specs(space: Dict) -> List[Dict]:
    """Enumerate all valid parameter specs across selected volatility modes, estimators, and thresholds."""
    specs: List[Dict] = []
    delay_d = max(1, int(space.get("delay_days", 1)))

    for em in space["engine_modes"]:
        if is_haa_mode(em):
            continue
        for vb in space["vol_bases"]:
            for ve in space["vol_estimators"]:
                win_specs = _estimator_window_specs(ve, space)
                for vix_on in space["vix_modes"]:
                    vix_exits = space["vix_inversion_exits"] if vix_on else [1.00]
                    for vix_ex in vix_exits:
                        for reb_pol in space["rebalance_policies"]:
                            for ws in win_specs:
                                base_item = {
                                    "engine_mode": em,
                                    "vol_basis": vb,
                                    "vol_estimator": ve,
                                    "win_label": ws["win_label"],
                                    "vol_days": ws["vol_days"],
                                    "ewma_span_days": ws["ewma_span_days"],
                                    "dual_fast_days": ws["dual_fast_days"],
                                    "dual_slow_days": ws["dual_slow_days"],
                                    "use_vix_overlay": bool(vix_on),
                                    "vix_inversion_exit": float(vix_ex),
                                    "vix_exit_action": space.get("vix_exit_action", "Step Down One Tier"),
                                    "vix_enable_fast_reentry": bool(space.get("vix_enable_fast_reentry", True)),
                                    "vix_contango_reentry": float(space.get("vix_contango_reentry", 0.95)),
                                    "vix_reentry_max_vol": float(space.get("vix_reentry_max_vol", 45.0)),
                                    "rebalance_policy": reb_pol,
                                    "drift_band_pct": float(space.get("drift_band_pct", 5.0)),
                                    "delay_days": delay_d,
                                }

                                if em == "Binary S4 (Single Vol Gate)":
                                    for s4, tol in itertools.product(space["s4_thresholds"], space["vol_tolerances"]):
                                        item = dict(base_item)
                                        item.update({"s4_vol_threshold": float(s4), "vol_tol": float(tol)})
                                        specs.append(item)

                                elif em == "2-Tier Pure Volatility (Full / Half / Safe)":
                                    for s2, s4, tol in itertools.product(
                                        space["s2_thresholds"], space["s4_thresholds"], space["vol_tolerances"]
                                    ):
                                        if float(s2) + 2.0 > float(s4):
                                            continue
                                        item = dict(base_item)
                                        item.update({
                                            "s2_vol_threshold": float(s2),
                                            "s4_vol_threshold": float(s4),
                                            "vol_tol": float(tol),
                                        })
                                        specs.append(item)

                                elif em == "4-Tier Unified Volatility (M&M Quintiles)":
                                    for s0, s2, s4, tol in itertools.product(
                                        space["s0_thresholds"],
                                        space["s2_thresholds"],
                                        space["s4_thresholds"],
                                        space["vol_tolerances"],
                                    ):
                                        if not (float(s0) + 2.0 <= float(s2) and float(s2) + 2.0 <= float(s4)):
                                            continue
                                        item = dict(base_item)
                                        item.update({
                                            "s0_vol_threshold": float(s0),
                                            "s2_vol_threshold": float(s2),
                                            "s4_vol_threshold": float(s4),
                                            "vol_tol": float(tol),
                                        })
                                        specs.append(item)

                                elif em == "Continuous Inverse-Vol (Moreira & Muir)":
                                    for form, tgt, db, cut in itertools.product(
                                        space["mm_formulas"],
                                        space["mm_target_vols"],
                                        space["mm_deadbands"],
                                        space["mm_crisis_cutoffs"],
                                    ):
                                        item = dict(base_item)
                                        item.update({
                                            "mm_scaling_formula": form,
                                            "mm_target_vol": float(tgt),
                                            "mm_deadband_pct": float(db),
                                            "mm_use_crisis_cutoff": bool(cut),
                                            "mm_crisis_vol": float(space.get("mm_crisis_vol", 40.0)),
                                        })
                                        specs.append(item)

                                else:
                                    for ema_d, ema_tol, s2, s4, v_tol, s5 in itertools.product(
                                        space["s1_ema_days"],
                                        space["s1_tolerances"],
                                        space["s2_thresholds"],
                                        space["s4_thresholds"],
                                        space["vol_tolerances"],
                                        space["classic_use_s5"],
                                    ):
                                        if float(s2) + 2.0 > float(s4):
                                            continue
                                        item = dict(base_item)
                                        item.update({
                                            "s1_ema_days": int(ema_d),
                                            "s1_tolerance_pct": float(ema_tol),
                                            "s2_vol_threshold": float(s2),
                                            "s4_vol_threshold": float(s4),
                                            "vol_tol": float(v_tol),
                                            "use_s5": bool(s5),
                                        })
                                        specs.append(item)

    return specs


def _rebalance_code(policy: str) -> int:
    if policy == "Daily":
        return 3
    if policy == "Switch-Only":
        return 2
    if policy in ("Custom Drift Band", "5% Drift Band"):
        return 1
    return 0


def _evaluate_batch(
    prices_df: pd.DataFrame,
    base_strat_cfg: Dict,
    specs_batch: List[Dict],
    split_date: Optional[str],
    rf_annual: float = 0.03,
) -> List[Dict]:
    """Evaluate a batch of candidate specs with aggressive indicator caching."""
    alloc_map = normalize_allocations(base_strat_cfg["allocations"])
    bt_cfg = base_strat_cfg["backtest"]
    req_start = pd.Timestamp(bt_cfg["start_date"])
    req_end = pd.Timestamp(bt_cfg["end_date"])

    trading_freq = bt_cfg.get("trading_frequency", "Daily")
    weekly_offset = int(bt_cfg.get("weekly_offset", 4))
    daily_drag_factor = (
        1.0 - max(0.0, float(bt_cfg.get("annual_drag_pct", 0.05))) / 100.0
    ) ** (1.0 / 252.0)
    base_cost_rate = max(0.0, float(bt_cfg.get("trading_cost_pct", 0.05))) / 100.0
    use_crisis_slip = bool(bt_cfg.get("use_crisis_slippage", False))
    crisis_extra_rate = max(0.0, float(bt_cfg.get("crisis_slippage_extra_pct", 0.15))) / 100.0
    crisis_vol_trigger = float(bt_cfg.get("crisis_vol_trigger_pct", 30.0))

    basis_cache: Dict[str, Tuple[pd.Series, pd.Series, pd.Series, pd.Series]] = {}
    vol_cache: Dict[Tuple, pd.Series] = {}
    ema_cache: Dict[Tuple[str, int, float], pd.Series] = {}
    hyst_vol_cache: Dict[Tuple, pd.Series] = {}
    asset_cache: Dict[str, Tuple] = {}

    def get_basis_bundle(vol_basis: str):
        if vol_basis not in basis_cache:
            tmp_cfg = copy.deepcopy(base_strat_cfg)
            tmp_cfg["vol_basis"] = vol_basis
            px, _, err = build_signal_series(prices_df, tmp_cfg)
            if err or px.empty:
                basis_cache[vol_basis] = (pd.Series(dtype=float), pd.Series(dtype=float), pd.Series(dtype=float), pd.Series(dtype=float))
            else:
                daily_ret = px.pct_change()
                vix_s = prices_df["^VIX"].reindex(px.index).ffill(limit=3) if "^VIX" in prices_df.columns else pd.Series(np.nan, index=px.index)
                vix3m_s = prices_df["^VIX3M"].reindex(px.index).ffill(limit=3) if "^VIX3M" in prices_df.columns else pd.Series(np.nan, index=px.index)
                vix_ratio = vix_s / vix3m_s.replace(0.0, np.nan)
                basis_cache[vol_basis] = (px, daily_ret, vix_s, vix_ratio)
        return basis_cache[vol_basis]

    def get_asset_bundle(engine_mode: str):
        if engine_mode not in asset_cache:
            active_regs = get_active_regimes(engine_mode)
            tickers = sorted({t for r in active_regs for t in alloc_map.get(r, {}).keys()})
            if not tickers or any(t not in prices_df.columns for t in tickers):
                asset_cache[engine_mode] = None
            else:
                valid_px = prices_df[tickers].dropna()
                w_mat = np.zeros((len(active_regs), len(tickers)), dtype=np.float64)
                for r_i, r_name in enumerate(active_regs):
                    rm = alloc_map.get(r_name, {})
                    for t_i, tkr in enumerate(tickers):
                        w_mat[r_i, t_i] = rm.get(tkr, 0.0)
                asset_cache[engine_mode] = (active_regs, tickers, valid_px, w_mat)
        return asset_cache[engine_mode]

    results: List[Dict] = []

    for spec in specs_batch:
        em = spec["engine_mode"]
        vb = spec["vol_basis"]
        ve = spec["vol_estimator"]
        delay_d = spec["delay_days"]

        ab = get_asset_bundle(em)
        if ab is None:
            continue
        active_regs, tickers, valid_px, w_mat = ab

        px, daily_ret, vix_s, vix_ratio = get_basis_bundle(vb)
        if px.empty:
            continue

        v_key = (vb, ve, spec["vol_days"], spec["ewma_span_days"], spec["dual_fast_days"], spec["dual_slow_days"])
        if v_key not in vol_cache:
            sig_tmp = {
                "ewma_span_days": spec["ewma_span_days"],
                "dual_fast_days": spec["dual_fast_days"],
                "dual_slow_days": spec["dual_slow_days"],
                "dual_use_downside": True,
            }
            vol_cache[v_key] = compute_volatility_series(daily_ret, spec["vol_days"], ve, sig_tmp)
        vol_s = vol_cache[v_key]

        is_continuous = em == "Continuous Inverse-Vol (Moreira & Muir)"
        use_vix = spec["use_vix_overlay"]

        if is_continuous:
            _, mm_raw_w = compute_continuous_mm_weights(
                vol=vol_s,
                target_vol=spec["mm_target_vol"],
                deadband_pct=spec["mm_deadband_pct"],
                scaling_formula=spec["mm_scaling_formula"],
                use_crisis_cutoff=spec["mm_use_crisis_cutoff"],
                crisis_vol=spec["mm_crisis_vol"],
                vix_ratio=vix_ratio,
                use_vix_overlay=use_vix,
                vix_inversion_exit=spec["vix_inversion_exit"],
                vix_inversion_cap_pct=50.0,
                vix_enable_fast_reentry=spec["vix_enable_fast_reentry"],
                vix_contango_reentry=spec["vix_contango_reentry"],
                vix_reentry_max_vol=spec["vix_reentry_max_vol"],
            )
            sig_del = mm_raw_w.shift(delay_d).dropna()
        else:
            def _hvol(th: float, tol: float) -> pd.Series:
                hk = (v_key, th, tol)
                if hk not in hyst_vol_cache:
                    hyst_vol_cache[hk] = compute_hysteresis_vol_signal(vol_s, th, tol)
                return hyst_vol_cache[hk]

            if em == "Binary S4 (Single Vol Gate)":
                s4 = _hvol(spec["s4_vol_threshold"], spec["vol_tol"]).shift(delay_d)
                reg_arr = np.where(s4.isna(), None, np.where(s4.fillna(False).to_numpy(dtype=bool), "Calm Bull", "Safe Assets"))
                sig_del = pd.Series(reg_arr, index=px.index, dtype="object").dropna()

            elif em == "2-Tier Pure Volatility (Full / Half / Safe)":
                s2 = _hvol(spec["s2_vol_threshold"], spec["vol_tol"]).shift(delay_d)
                s4 = _hvol(spec["s4_vol_threshold"], spec["vol_tol"]).shift(delay_d)
                valid_m = s2.notna() & s4.notna()
                s2_b = s2.fillna(False).to_numpy(dtype=bool)
                s4_b = s4.fillna(False).to_numpy(dtype=bool)
                reg_arr = np.where(~valid_m, None, np.where(s2_b, "Calm Bull", np.where(s4_b, "Volatile Bull", "Safe Assets")))
                sig_del = pd.Series(reg_arr, index=px.index, dtype="object").dropna()

            elif em == "4-Tier Unified Volatility (M&M Quintiles)":
                s0 = _hvol(spec["s0_vol_threshold"], min(spec["vol_tol"], 1.5)).shift(delay_d)
                s2 = _hvol(spec["s2_vol_threshold"], spec["vol_tol"]).shift(delay_d)
                s4 = _hvol(spec["s4_vol_threshold"], spec["vol_tol"]).shift(delay_d)
                valid_m = s0.notna() & s2.notna() & s4.notna()
                s0_b = s0.fillna(False).to_numpy(dtype=bool)
                s2_b = s2.fillna(False).to_numpy(dtype=bool)
                s4_b = s4.fillna(False).to_numpy(dtype=bool)
                reg_arr = np.where(
                    ~valid_m, None,
                    np.where(s0_b, "Ultra-Calm", np.where(s2_b, "Calm Bull", np.where(s4_b, "Volatile Bull", "Safe Assets")))
                )
                sig_del = pd.Series(reg_arr, index=px.index, dtype="object").dropna()

            else:
                ek = (vb, spec["s1_ema_days"], spec["s1_tolerance_pct"])
                if ek not in ema_cache:
                    ema_s = px.ewm(span=spec["s1_ema_days"], adjust=False, min_periods=spec["s1_ema_days"]).mean()
                    ema_cache[ek] = compute_hysteresis_ema_signal(px, ema_s, spec["s1_tolerance_pct"])
                s1 = ema_cache[ek].shift(delay_d)
                s2 = _hvol(spec["s2_vol_threshold"], spec["vol_tol"]).shift(delay_d)
                s4 = _hvol(spec["s4_vol_threshold"], spec["vol_tol"]).shift(delay_d)
                valid_m = s1.notna() & s2.notna() & s4.notna()
                c1_b = s1.fillna(False).to_numpy(dtype=bool) & s2.fillna(False).to_numpy(dtype=bool)
                if spec.get("use_s5", False):
                    s5_v = daily_ret.rolling(5).std(ddof=1) * np.sqrt(252.0) * 100.0
                    s5 = compute_hysteresis_vol_signal(s5_v, 28.0, 0.0).shift(delay_d)
                    valid_m = valid_m & s5.notna()
                    c1_b = c1_b & s5.fillna(False).to_numpy(dtype=bool)
                s4_b = s4.fillna(False).to_numpy(dtype=bool)
                reg_arr = np.where(~valid_m, None, np.where(c1_b, "Calm Bull", np.where(s4_b, "Volatile Bull", "Safe Assets")))
                sig_del = pd.Series(reg_arr, index=px.index, dtype="object").dropna()

            if use_vix:
                sig_del = _apply_vix_discrete_overlay(
                    base_regimes=sig_del,
                    vol_series=vol_s.shift(delay_d),
                    vix_ratio_series=vix_ratio.shift(delay_d),
                    active_regs=active_regs,
                    vix_inversion_exit=spec["vix_inversion_exit"],
                    vix_exit_action=spec["vix_exit_action"],
                    vix_enable_fast_reentry=spec["vix_enable_fast_reentry"],
                    vix_contango_reentry=spec["vix_contango_reentry"],
                    vix_reentry_max_vol=spec["vix_reentry_max_vol"],
                )

        common_idx = valid_px.index.intersection(sig_del.index)
        sim_idx = common_idx[(common_idx >= req_start) & (common_idx <= req_end)]
        if len(sim_idx) < 30:
            sim_idx = common_idx
        if len(sim_idx) < 30:
            continue

        sim_px = valid_px.loc[sim_idx]
        rets_mat = sim_px.pct_change().fillna(0.0).to_numpy(dtype=np.float64)
        dates_days = np.rint(
            ((sim_idx - sim_idx[0]) / pd.Timedelta(days=1)).to_numpy(dtype=np.float64)
        ).astype(np.int64)

        n = len(sim_idx)
        if trading_freq == "Weekly":
            can_sw = np.zeros(n, dtype=bool)
            wd = sim_idx.weekday.to_numpy()
            wks = sim_idx.isocalendar().week.to_numpy()
            for idx_i in range(n):
                if wd[idx_i] == weekly_offset:
                    can_sw[idx_i] = True
                elif idx_i < n - 1 and wks[idx_i + 1] != wks[idx_i] and wd[idx_i] < weekly_offset:
                    can_sw[idx_i] = True
        else:
            can_sw = np.ones(n, dtype=bool)

        if use_crisis_slip:
            v_arr = vol_s.reindex(sim_idx).to_numpy(dtype=np.float64)
            vix_arr = vix_s.reindex(sim_idx).to_numpy(dtype=np.float64)
            in_cr = (np.isfinite(v_arr) & (v_arr > crisis_vol_trigger)) | (np.isfinite(vix_arr) & (vix_arr > 25.0))
            cost_arr = np.where(in_cr, base_cost_rate + crisis_extra_rate, base_cost_rate)
        else:
            cost_arr = np.full(n, base_cost_rate, dtype=np.float64)

        reb_code = _rebalance_code(spec["rebalance_policy"])
        drift_th = max(0.5, float(spec["drift_band_pct"])) / 100.0

        if is_continuous:
            des_w = sig_del.loc[sim_idx].to_numpy(dtype=np.float64)
            nav, switches, rebalances = _fast_simulate_continuous(
                rets_mat, dates_days, des_w, w_mat[0], w_mat[1],
                can_sw, reb_code, drift_th, daily_drag_factor, cost_arr,
            )
        else:
            reg_to_id = {r: i for i, r in enumerate(active_regs)}
            des_ids = np.array([reg_to_id[r] for r in sig_del.loc[sim_idx].values], dtype=np.int64)
            nav, switches, rebalances = _fast_simulate_discrete(
                rets_mat, dates_days, des_ids, w_mat,
                can_sw, reb_code, drift_th, daily_drag_factor, cost_arr,
            )

        years = max(float(dates_days[-1] - dates_days[0]) / 365.25, 1.0 / 252.0)
        full_m = _fast_stats(nav, dates_days, rf_annual)

        if split_date:
            sp_ts = pd.Timestamp(split_date)
            split_pos = int((sim_idx < sp_ts).sum())
        else:
            split_pos = int(n * 0.70)

        if 60 <= split_pos <= (n - 60):
            tr_m = _fast_stats(nav[:split_pos], dates_days[:split_pos], rf_annual)
            oos_m = _fast_stats(nav[split_pos:], dates_days[split_pos:], rf_annual)
            robust_upi = min(tr_m["upi"], oos_m["upi"])
            oos_retention = (oos_m["upi"] / tr_m["upi"]) if (tr_m["upi"] > 0.1) else np.nan
        else:
            tr_m = full_m
            oos_m = {"cagr": np.nan, "max_dd": np.nan, "upi": np.nan}
            robust_upi = full_m["upi"]
            oos_retention = np.nan

        if is_continuous:
            f_tag = "1/RV^2" if "RV^2" in spec["mm_scaling_formula"] else "1/RV"
            cut_tag = f" Cut>{spec['mm_crisis_vol']:.0f}%" if spec["mm_use_crisis_cutoff"] else ""
            param_summary = f"{f_tag} Tgt={spec['mm_target_vol']:.0f}% DB={spec['mm_deadband_pct']:.0f}%{cut_tag}"
        elif em == "Binary S4 (Single Vol Gate)":
            param_summary = f"S4<{spec['s4_vol_threshold']:.0f}% +/-{spec['vol_tol']:.1f}"
        elif em == "2-Tier Pure Volatility (Full / Half / Safe)":
            param_summary = f"S2<{spec['s2_vol_threshold']:.0f}% / S4<{spec['s4_vol_threshold']:.0f}% +/-{spec['vol_tol']:.1f}"
        elif em == "4-Tier Unified Volatility (M&M Quintiles)":
            param_summary = f"S0<{spec['s0_vol_threshold']:.0f}% / S2<{spec['s2_vol_threshold']:.0f}% / S4<{spec['s4_vol_threshold']:.0f}% +/-{spec['vol_tol']:.1f}"
        else:
            s5_tag = " +S5" if spec.get("use_s5") else ""
            param_summary = f"EMA={spec['s1_ema_days']}d (+/-{spec['s1_tolerance_pct']:.1f}%) S2<{spec['s2_vol_threshold']:.0f}% S4<{spec['s4_vol_threshold']:.0f}%{s5_tag}"

        results.append(
            {
                "Engine Mode": em,
                "Vol Basis": vb,
                "Estimator": ve,
                "Window": spec["win_label"],
                "VIX Assist": f"ON (>{spec['vix_inversion_exit']:.2f})" if use_vix else "OFF",
                "Rebalance": spec["rebalance_policy"],
                "Parameters": param_summary,
                "Full CAGR (%)": round(full_m["cagr"] * 100.0, 2),
                "Full Max DD (%)": round(full_m["max_dd"] * 100.0, 2),
                "Full UPI": round(full_m["upi"], 2),
                "Full Sharpe": round(full_m["sharpe"], 2),
                "Train UPI": round(tr_m["upi"], 2) if pd.notna(tr_m["upi"]) else np.nan,
                "OOS CAGR (%)": round(oos_m["cagr"] * 100.0, 2) if pd.notna(oos_m["cagr"]) else np.nan,
                "OOS Max DD (%)": round(oos_m["max_dd"] * 100.0, 2) if pd.notna(oos_m["max_dd"]) else np.nan,
                "OOS UPI": round(oos_m["upi"], 2) if pd.notna(oos_m["upi"]) else np.nan,
                "Robust UPI": round(robust_upi, 2) if pd.notna(robust_upi) else np.nan,
                "OOS Retention": round(oos_retention, 2) if pd.notna(oos_retention) else np.nan,
                "Switches/Yr": round(switches / years, 2),
                "Rebalances": int(rebalances),
                "_spec": spec,
            }
        )

    return results


def _worker_eval(args):
    return _evaluate_batch(*args)


def run_exhaustive_analysis(
    prices_df: pd.DataFrame,
    base_strat_cfg: Dict,
    space: Dict,
    split_date: Optional[str] = "2016-01-01",
    max_switches_yr: float = 8.0,
    max_dd_floor_pct: float = -65.0,
    rf_annual: float = 0.03,
    n_workers: int = 1,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Tuple[pd.DataFrame, Dict]:
    """Execute an exhaustive sweep across all configured volatility-ladder dimensions."""
    t0 = time.time()
    specs = build_candidate_specs(space)
    total = len(specs)
    if total == 0:
        return pd.DataFrame(), {"total_tested": 0, "passed_guardrails": 0, "elapsed_sec": 0.0}

    all_rows: List[Dict] = []
    chunk_size = max(50, min(250, total // max(1, n_workers * 4)))
    chunks = [specs[i:i + chunk_size] for i in range(0, total, chunk_size)]

    done = 0
    if n_workers > 1 and len(chunks) > 1:
        tasks = [(prices_df, base_strat_cfg, ch, split_date, rf_annual) for ch in chunks]
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(_worker_eval, t) for t in tasks]
            for fut in as_completed(futs):
                batch_res = fut.result()
                all_rows.extend(batch_res)
                done += chunk_size
                if progress_cb:
                    progress_cb(min(done, total), total)
    else:
        for ch in chunks:
            all_rows.extend(_evaluate_batch(prices_df, base_strat_cfg, ch, split_date, rf_annual))
            done += len(ch)
            if progress_cb:
                progress_cb(min(done, total), total)

    df = pd.DataFrame(all_rows)
    elapsed = time.time() - t0
    if df.empty:
        return df, {"total_tested": total, "passed_guardrails": 0, "elapsed_sec": elapsed}

    mask = (df["Switches/Yr"] <= float(max_switches_yr)) & (df["Full Max DD (%)"] >= float(max_dd_floor_pct))
    filtered = df[mask].copy()
    if filtered.empty:
        filtered = df.copy()

    grp_median = filtered.groupby(["Engine Mode", "Vol Basis", "Estimator"])["Full UPI"].transform("median")
    filtered["Family Median UPI"] = grp_median.round(2)

    meta = {
        "total_tested": int(len(df)),
        "passed_guardrails": int(mask.sum()),
        "elapsed_sec": round(elapsed, 2),
        "split_date": split_date or "70/30 auto",
    }
    return filtered.reset_index(drop=True), meta


def apply_optimizer_spec_to_config(strat_cfg: Dict, spec: Dict) -> None:
    """Apply a winning optimizer spec dict directly into a strategy configuration."""
    strat_cfg["engine_mode"] = spec["engine_mode"]
    strat_cfg["vol_basis"] = spec["vol_basis"]
    strat_cfg["vol_estimator"] = spec["vol_estimator"]

    sig = strat_cfg["signals"]
    delay_d = int(spec["delay_days"])
    sig["ewma_span_days"] = int(spec["ewma_span_days"])
    sig["dual_fast_days"] = int(spec["dual_fast_days"])
    sig["dual_slow_days"] = int(spec["dual_slow_days"])
    sig["use_vix_overlay"] = bool(spec["use_vix_overlay"])
    sig["vix_inversion_exit"] = float(spec["vix_inversion_exit"])
    sig["vix_exit_action"] = spec["vix_exit_action"]
    sig["vix_enable_fast_reentry"] = bool(spec["vix_enable_fast_reentry"])
    sig["vix_contango_reentry"] = float(spec["vix_contango_reentry"])
    sig["vix_reentry_max_vol"] = float(spec["vix_reentry_max_vol"])
    sig["vix_delay_days"] = delay_d

    for dk in ["s0_delay_days", "s1_delay_days", "s2_delay_days", "s4_delay_days", "s5_delay_days", "mm_delay_days"]:
        sig[dk] = delay_d

    em = spec["engine_mode"]
    if em == "Continuous Inverse-Vol (Moreira & Muir)":
        sig["mm_vol_days"] = int(spec["vol_days"])
        sig["mm_scaling_formula"] = spec["mm_scaling_formula"]
        sig["mm_target_vol"] = float(spec["mm_target_vol"])
        sig["mm_deadband_pct"] = float(spec["mm_deadband_pct"])
        sig["mm_use_crisis_cutoff"] = bool(spec["mm_use_crisis_cutoff"])
        sig["mm_crisis_vol"] = float(spec["mm_crisis_vol"])
    else:
        v_days = int(spec["vol_days"])
        v_tol = float(spec.get("vol_tol", 2.0))
        sig["s0_vol_days"] = v_days
        sig["s2_vol_days"] = v_days
        sig["s4_vol_days"] = v_days
        sig["s0_tolerance_pct"] = min(v_tol, 1.5)
        sig["s2_tolerance_pct"] = v_tol
        sig["s4_tolerance_pct"] = v_tol
        if "s0_vol_threshold" in spec:
            sig["s0_vol_threshold"] = float(spec["s0_vol_threshold"])
        if "s2_vol_threshold" in spec:
            sig["s2_vol_threshold"] = float(spec["s2_vol_threshold"])
        if "s4_vol_threshold" in spec:
            sig["s4_vol_threshold"] = float(spec["s4_vol_threshold"])
        if "s1_ema_days" in spec:
            sig["s1_ema_days"] = int(spec["s1_ema_days"])
        if "s1_tolerance_pct" in spec:
            sig["s1_tolerance_pct"] = float(spec["s1_tolerance_pct"])
        if "use_s5" in spec:
            sig["use_s5"] = bool(spec["use_s5"])

    strat_cfg["backtest"]["rebalance_policy"] = spec["rebalance_policy"]
    strat_cfg["backtest"]["drift_band_pct"] = float(spec["drift_band_pct"])


# =============================================================================
# CLI DATABASE LOADER & MULTI-CORE ENTRYPOINT
# =============================================================================
def _load_permanent_db_cli(
    csv_dir: str = SIM_CSV_DIR,
    archive_path: str = SIM_ARCHIVE_FILE,
    db_path: str = SIM_SQLITE_DB,
) -> Dict[str, pd.Series]:
    """Sync sim_csvs.7z + sim_csvs/ into SQLite and read all stored ticker series cleanly without Streamlit."""
    notes = _sync_local_sources_into_sqlite(csv_dir=csv_dir, archive_path=archive_path, db_path=db_path)
    for note in notes:
        print(f"[DB] {note}")

    out: Dict[str, pd.Series] = {}
    if not os.path.exists(db_path):
        return out
    conn = sqlite3.connect(db_path)
    try:
        p_df = pd.read_sql_query("SELECT ticker, dt, close FROM prices ORDER BY ticker, dt", conn)
    finally:
        conn.close()

    if not p_df.empty:
        p_df["dt"] = pd.to_datetime(p_df["dt"])
        for tkr, grp in p_df.groupby("ticker", sort=False):
            s = pd.Series(grp["close"].to_numpy(dtype=float), index=grp["dt"], name=str(tkr))
            s = s[~s.index.duplicated(keep="last")].sort_index()
            if not s.empty:
                out[str(tkr)] = s
    return out


def cli_main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-Core Exhaustive Volatility Strategy Optimizer & HAA Variant Benchmark"
    )
    parser.add_argument(
        "--strategy",
        default="lv_ladder",
        choices=["lv_ladder", "mid_ladder", "aggressive_ladder", "haa_lab", "haa_light"],
    )
    parser.add_argument("--csv-dir", default=SIM_CSV_DIR, help="Folder with stitched ticker CSVs (e.g. sim_csvs)")
    parser.add_argument("--start", default="2001-01-01", help="Backtest start date YYYY-MM-DD")
    parser.add_argument("--split", default="2016-01-01", help="Out-of-sample split date YYYY-MM-DD")
    parser.add_argument("--metric", default="Robust UPI", choices=["Robust UPI", "OOS UPI", "Full UPI", "Full CAGR (%)", "OOS CAGR (%)", "Full Sharpe"])
    parser.add_argument("--max-switches", type=float, default=6.0, help="Maximum switches per year")
    parser.add_argument("--max-dd", type=float, default=-50.0, help="Max drawdown floor (e.g. -40)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    parser.add_argument("--out", default="exhaustive_results.csv")
    args = parser.parse_args()

    cfg = load_config()
    strat_cfg = copy.deepcopy(cfg["strategies"][args.strategy])
    strat_cfg["backtest"]["start_date"] = args.start

    csv_map = _load_permanent_db_cli(csv_dir=args.csv_dir)
    print(f"Permanent local database loaded {len(csv_map)} tickers: {', '.join(sorted(csv_map.keys())) or 'none'}")

    if args.strategy in ("haa_lab", "haa_light") or is_haa_mode(strat_cfg.get("engine_mode", "")):
        req = {
            "TIP", "SPY", "IWM", "EFA", "EEM", "VNQ", "DBC", "IEF", "TLT", "BIL", "PULS",
            "RSST", "RSSB", "RSBT", "GLDM", "SSO", "UWM", "EFO", "EET", "URE", "UST", "UBT",
        }
        needed = sorted(req - set(csv_map.keys()))
        if needed:
            import yfinance as yf
            print(f"Fetching missing HAA tickers from Yahoo Finance: {needed}")
            raw = yf.download(needed, period="max", interval="1d", auto_adjust=True, progress=False, group_by="ticker")
            if isinstance(raw.columns, pd.MultiIndex):
                for t in needed:
                    if t in raw.columns.get_level_values(0) and "Close" in raw[t].columns:
                        s = raw[t]["Close"].dropna()
                        s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
                        csv_map[t] = s
            elif raw is not None and not raw.empty and "Close" in raw.columns and len(needed) == 1:
                s = raw["Close"].dropna()
                s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
                csv_map[needed[0]] = s

        prices_df = pd.DataFrame(csv_map).sort_index()
        haa_cmp = run_haa_variant_comparison(prices_df, strat_cfg, split_date=args.split)
        haa_cmp.to_csv(args.out, index=False)
        print(f"\nHAA & Leveraged HAA Variant Comparison (Saved -> {args.out}):")
        print(haa_cmp.to_string(index=False))
        return

    strat_cfg["backtest"]["benchmark_ticker"] = "QQQ"
    if not csv_map:
        print(f"No datasets found in '{SIM_SQLITE_DB}', '{SIM_ARCHIVE_FILE}', or '{args.csv_dir}'.")
        return

    all_req = {
        strat_cfg["signal_ticker"].strip().upper(),
        strat_cfg.get("secondary_signal_ticker", "SPY").strip().upper(),
        "^VIX",
        "^VIX3M",
    }
    for rows in strat_cfg["allocations"].values():
        for r in rows:
            t = str(r["ticker"]).strip().upper()
            if t and abs(float(r["weight"])) > 1e-9:
                all_req.add(t)

    import yfinance as yf
    needed = sorted(all_req - set(csv_map.keys()))
    if needed:
        print(f"Fetching {needed} from Yahoo Finance...")
        raw = yf.download(needed, period="max", interval="1d", auto_adjust=True, progress=False, group_by="ticker")
        if isinstance(raw.columns, pd.MultiIndex):
            for t in needed:
                if t in raw.columns.get_level_values(0) and "Close" in raw[t].columns:
                    s = raw[t]["Close"].dropna()
                    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
                    csv_map[t] = s
        elif raw is not None and not raw.empty and "Close" in raw.columns and len(needed) == 1:
            s = raw["Close"].dropna()
            s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
            csv_map[needed[0]] = s

    prices_df = pd.DataFrame(csv_map).sort_index()
    space = default_search_space()
    total_specs = len(build_candidate_specs(space))
    print(f"Strategy: {strat_cfg['name']} | Evaluating {total_specs:,} combinations on {args.workers} CPU cores...")

    df, meta = run_exhaustive_analysis(
        prices_df=prices_df,
        base_strat_cfg=strat_cfg,
        space=space,
        split_date=args.split,
        max_switches_yr=args.max_switches,
        max_dd_floor_pct=args.max_dd,
        n_workers=args.workers,
    )

    if df.empty:
        print("No valid results returned.")
        return

    ranked = df.sort_values(by=args.metric, ascending=False).drop(columns=["_spec"])
    ranked.to_csv(args.out, index=False)
    print(
        f"Done in {meta['elapsed_sec']:.1f}s | Tested: {meta['total_tested']:,} | "
        f"Passed Guardrails: {meta['passed_guardrails']:,} | Saved -> {args.out}"
    )
    if meta["passed_guardrails"] == 0:
        print(
            f"NOTE: 0 configurations passed --max-switches {args.max_switches} and "
            f"--max-dd {args.max_dd}%; showing unfiltered results."
        )
    print("\nTop 15 Configurations Ranked by", args.metric)
    show_cols = [
        "Engine Mode", "Vol Basis", "Estimator", "Window", "VIX Assist",
        "Parameters", "Full CAGR (%)", "Full Max DD (%)", "Full UPI",
        "Train UPI", "OOS UPI", "Robust UPI", "Family Median UPI", "Switches/Yr",
    ]
    print(ranked[show_cols].head(15).to_string(index=False))


if __name__ == "__main__":
    cli_main()