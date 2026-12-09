import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import datetime as dt
import itertools
import json
import math
import os
import random
import sys
import time
from typing import Callable, Dict, List, Optional, Set, Tuple

if __name__ == "__main__":
    os.environ.setdefault("TPL_CLI_MODE", "1")

import numpy as np
import pandas as pd

from config_data import (
    DEFAULT_CONFIG,
    ENGINE_MODES,
    STRATEGY_PRESETS,
    VOL_BASIS_OPTIONS,
    VOL_ESTIMATOR_OPTIONS,
    _base_backtest_defaults,
    _base_haa_defaults,
    _base_hgsa_defaults,
    _base_signal_defaults,
    collect_required_tickers,
    deep_merge_defaults,
    get_merged_prices_for_tickers,
    is_cloud_mode,
    is_haa_mode,
    is_hgsa_mode,
    load_config,
    load_permanent_database,
)
from engine import compute_performance_stats, run_backtest

HAA_PRESET_NAMES: List[str] = [
    "Light HAA-Balanced (50% HAA / 50% T-Bills)",
    "Light HAA-Balanced (50% HAA / 50% PULS Ultra-Short Bond)",
    "HAA-Balanced (1x Classic Keller & Keuning)",
    "HAA-Simple (1x SPY / IEF-BIL)",
    "Return-Stacked HAA-Simple (RSST / IEF-BIL)",
    "Return-Stacked HAA-Max (RSST / RSBT-BIL)",
    "Leveraged HAA-Balanced 1.5x (Synthetic Financing)",
    "Leveraged HAA-Balanced 2.0x (Synthetic Financing)",
    "Leveraged HAA-Balanced 2x (Live 2x ETF Swaps)",
    "HAA-Balanced + HYG/IEF Strict AND + IEF/SHY Veto",
    "HAA-Balanced + HYG/IEF 50/50 Split + IEF/SHY Veto",
]

# Worker-process shared state (initialized once per CPU core to avoid Windows spawn re-pickling)
_WORKER_PRICES_DF: Optional[pd.DataFrame] = None
_WORKER_RF_ANNUAL: float = 0.03


def _init_pool_worker(prices_df: pd.DataFrame, rf_annual: float) -> None:
    """Initialize each worker process once with price data and single-thread BLAS flags."""
    global _WORKER_PRICES_DF, _WORKER_RF_ANNUAL
    for env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[env_k] = "1"
    _WORKER_PRICES_DF = prices_df
    _WORKER_RF_ANNUAL = float(rf_annual)


# =============================================================================
# PURE-PYTHON LIVE TERMINAL PROGRESS BAR (ZERO EXTERNAL DEPENDENCIES)
# =============================================================================
class _CliProgressBar:
    """Smooth in-place CLI progress bar with throughput, elapsed time, ETA, and live counters."""

    def __init__(
        self,
        total: int,
        label: str = "Progress",
        workers: int = 1,
        bar_width: int = 28,
        enabled: bool = True,
    ) -> None:
        self.total = max(1, int(total))
        self.label = str(label)
        self.workers = max(1, int(workers))
        self.bar_width = max(10, int(bar_width))
        self.enabled = bool(enabled)
        self.done = 0
        self.start_ts = time.time()
        self.last_draw_ts = 0.0
        self.is_tty = bool(getattr(sys.stdout, "isatty", lambda: False)())
        self._last_line_len = 0
        if self.enabled:
            self._render(extra="", force=True)

    @staticmethod
    def _fmt_sec(sec: float) -> str:
        s = max(0, int(round(sec)))
        m, s = divmod(s, 60)
        h, m = divmod(m, 60)
        return f"{h:d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"

    def update(self, step: int = 1, extra: str = "") -> None:
        self.done = min(self.total, self.done + int(step))
        if not self.enabled:
            return
        now = time.time()
        if self.done >= self.total or (now - self.last_draw_ts) >= 0.12:
            self._render(extra=extra, force=False)
            self.last_draw_ts = now

    def set_progress(self, done: int, extra: str = "") -> None:
        self.done = max(0, min(self.total, int(done)))
        if not self.enabled:
            return
        now = time.time()
        if self.done >= self.total or (now - self.last_draw_ts) >= 0.12:
            self._render(extra=extra, force=False)
            self.last_draw_ts = now

    def _render(self, extra: str = "", force: bool = False) -> None:
        frac = float(self.done) / float(self.total)
        filled = int(round(self.bar_width * frac))
        bar = "#" * filled + "-" * (self.bar_width - filled)
        elapsed = max(1e-6, time.time() - self.start_ts)
        rate = float(self.done) / elapsed
        eta_str = self._fmt_sec((self.total - self.done) / rate) if rate > 0.01 else "--:--"
        extra_s = f" | {extra}" if extra else ""
        line = (
            f"{self.label} [{bar}] {frac * 100.0:5.1f}% "
            f"({self.done}/{self.total}) | {self.workers}c | {rate:5.1f}/s | "
            f"elap {self._fmt_sec(elapsed)} | ETA {eta_str}{extra_s}"
        )
        if self.is_tty:
            pad = " " * max(0, self._last_line_len - len(line))
            sys.stdout.write("\r" + line + pad)
            sys.stdout.flush()
            self._last_line_len = len(line)
        elif force or self.done >= self.total or (self.done % max(1, self.total // 10) == 0):
            sys.stdout.write(line + "\n")
            sys.stdout.flush()

    def close(self, extra: str = "") -> None:
        if not self.enabled:
            return
        self._render(extra=extra, force=True)
        if self.is_tty:
            sys.stdout.write("\n")
            sys.stdout.flush()


# =============================================================================
# SHARED EXHAUSTIVE OPTIMIZER & HAA VARIANT BENCHMARK (UI + CLI)
# =============================================================================
def default_search_space() -> Dict:
    return {
        "engine_modes": [
            "Binary S4 (Single Vol Gate)",
            "2-Tier Pure Volatility (Full / Half / Safe)",
            "Continuous Inverse-Vol (Moreira & Muir)",
        ],
        "vol_bases": ["Single Ticker"],
        "vol_estimators": [
            "Standard Rolling (Total)",
            "Zero-Mean Rolling (Total)",
            "Downside Semivariance (Rolling)",
            "Downside EWMA (Fast Decay)",
        ],
        "vix_modes": [False, True],
        "rebalance_policies": ["Switch + 90-Day Quarterly"],
        "drift_band_pct": 5.0,
        "rolling_windows": [15, 20, 22, 30],
        "ewma_spans": [10, 12, 16],
        "vol_tolerances": [1.0, 2.0, 3.0],
        "s0_thresholds": [17.0, 19.0, 21.0],
        "s2_thresholds": [24.0, 26.0, 28.0, 30.0],
        "s4_thresholds": [28.0, 30.0, 32.0, 34.0, 36.0],
        "s1_ema_days": [80, 100, 130],
        "mm_target_vols": [16.0, 18.0, 20.0, 22.0, 25.0],
        "mm_deadbands": [10.0, 15.0, 20.0],
    }


def build_candidate_specs(space: Dict) -> List[Dict]:
    """Generate all valid candidate parameter specs from a user search space."""
    specs: List[Dict] = []
    modes = [m for m in space.get("engine_modes", []) if (not is_haa_mode(m)) and (not is_hgsa_mode(m))]
    bases = space.get("vol_bases", ["Single Ticker"])
    ests = space.get("vol_estimators", ["Standard Rolling (Total)"])
    vix_modes = space.get("vix_modes", [False])
    rebs = space.get("rebalance_policies", ["Switch + 90-Day Quarterly"])
    drift_pct = float(space.get("drift_band_pct", 5.0))

    wins = space.get("rolling_windows", [20]) or [20]
    ewmas = space.get("ewma_spans", [12]) or [12]
    tols = space.get("vol_tolerances", [2.0]) or [2.0]
    s0s = space.get("s0_thresholds", [19.0]) or [19.0]
    s2s = space.get("s2_thresholds", [28.0]) or [28.0]
    s4s = space.get("s4_thresholds", [32.0]) or [32.0]
    emas = space.get("s1_ema_days", [100]) or [100]
    mm_tgts = space.get("mm_target_vols", [20.0]) or [20.0]
    mm_dbs = space.get("mm_deadbands", [15.0]) or [15.0]

    for mode in modes:
        if mode == "Trend-Only SMA / Dual-SMA Switch":
            for basis, reb in itertools.product(bases, rebs):
                for slow_d in [150, 175, 200, 225]:
                    for tol in [0.5, 1.0, 1.5]:
                        specs.append(
                            {
                                "engine_mode": mode,
                                "vol_basis": basis,
                                "vol_estimator": "Standard Rolling (Total)",
                                "use_vix_overlay": False,
                                "rebalance_policy": reb,
                                "drift_band_pct": drift_pct,
                                "window": slow_d,
                                "sma_slow_days": int(slow_d),
                                "sma_tolerance_pct": float(tol),
                                "param_label": f"SMA={slow_d}d +/-{tol:.1f}%",
                            }
                        )
            continue

        for basis, est, vix_on, reb in itertools.product(bases, ests, vix_modes, rebs):
            is_ewma = est in ("Downside EWMA (Fast Decay)", "Total EWMA")
            win_list = ewmas if is_ewma else wins

            if mode == "Binary S4 (Single Vol Gate)":
                for w, s4, tol in itertools.product(win_list, s4s, tols):
                    specs.append(
                        {
                            "engine_mode": mode,
                            "vol_basis": basis,
                            "vol_estimator": est,
                            "use_vix_overlay": bool(vix_on),
                            "rebalance_policy": reb,
                            "drift_band_pct": drift_pct,
                            "window": int(w),
                            "s4_vol_threshold": float(s4),
                            "s4_tolerance_pct": float(tol),
                            "param_label": f"S4<{s4:.0f}% +/-{tol:.1f}",
                        }
                    )
            elif mode == "2-Tier Pure Volatility (Full / Half / Safe)":
                for w, s2, s4, tol in itertools.product(win_list, s2s, s4s, tols):
                    if float(s2) >= float(s4) - 1.5:
                        continue
                    specs.append(
                        {
                            "engine_mode": mode,
                            "vol_basis": basis,
                            "vol_estimator": est,
                            "use_vix_overlay": bool(vix_on),
                            "rebalance_policy": reb,
                            "drift_band_pct": drift_pct,
                            "window": int(w),
                            "s2_vol_threshold": float(s2),
                            "s4_vol_threshold": float(s4),
                            "vol_tolerance": float(tol),
                            "param_label": f"S2<{s2:.0f}% / S4<{s4:.0f}% +/-{tol:.1f}",
                        }
                    )
            elif mode == "4-Tier Unified Volatility (M&M Quintiles)":
                for w, s0, s2, s4, tol in itertools.product(win_list, s0s, s2s, s4s, tols):
                    if float(s0) >= float(s2) - 2.0 or float(s2) >= float(s4) - 1.5:
                        continue
                    specs.append(
                        {
                            "engine_mode": mode,
                            "vol_basis": basis,
                            "vol_estimator": est,
                            "use_vix_overlay": bool(vix_on),
                            "rebalance_policy": reb,
                            "drift_band_pct": drift_pct,
                            "window": int(w),
                            "s0_vol_threshold": float(s0),
                            "s2_vol_threshold": float(s2),
                            "s4_vol_threshold": float(s4),
                            "vol_tolerance": float(tol),
                            "param_label": f"S0<{s0:.0f}% / S2<{s2:.0f}% / S4<{s4:.0f}% +/-{tol:.1f}",
                        }
                    )
            elif mode == "Continuous Inverse-Vol (Moreira & Muir)":
                for w, tgt, db in itertools.product(win_list, mm_tgts, mm_dbs):
                    specs.append(
                        {
                            "engine_mode": mode,
                            "vol_basis": basis,
                            "vol_estimator": est,
                            "use_vix_overlay": bool(vix_on),
                            "rebalance_policy": reb,
                            "drift_band_pct": drift_pct,
                            "window": int(w),
                            "mm_target_vol": float(tgt),
                            "mm_deadband_pct": float(db),
                            "param_label": f"TargetVol={tgt:.0f}%, DB={db:.0f}%",
                        }
                    )
            else:
                for w, ema_d, s2, s4, tol in itertools.product(win_list, emas, s2s, s4s, tols):
                    if float(s2) >= float(s4) - 1.5:
                        continue
                    specs.append(
                        {
                            "engine_mode": mode,
                            "vol_basis": basis,
                            "vol_estimator": est,
                            "use_vix_overlay": bool(vix_on),
                            "rebalance_policy": reb,
                            "drift_band_pct": drift_pct,
                            "window": int(w),
                            "s1_ema_days": int(ema_d),
                            "s2_vol_threshold": float(s2),
                            "s4_vol_threshold": float(s4),
                            "vol_tolerance": float(tol),
                            "param_label": f"EMA{ema_d} / S2<{s2:.0f}% / S4<{s4:.0f}% +/-{tol:.1f}",
                        }
                    )
    return specs


def apply_optimizer_spec_to_config(strat_cfg: Dict, spec: Dict) -> Dict:
    """Mutate strat_cfg in place with the winning candidate spec (enforcing 1-day execution delay)."""
    strat_cfg["engine_mode"] = spec["engine_mode"]
    strat_cfg["vol_basis"] = spec.get("vol_basis", "Single Ticker")
    strat_cfg["vol_estimator"] = spec.get("vol_estimator", "Standard Rolling (Total)")
    sig = strat_cfg["signals"]
    sig["use_vix_overlay"] = bool(spec.get("use_vix_overlay", False))

    for dk in ("s0_delay_days", "s1_delay_days", "s2_delay_days", "s4_delay_days", "s5_delay_days", "mm_delay_days", "vix_delay_days", "sma_delay_days"):
        sig[dk] = max(1, int(sig.get(dk, 1)))

    w = int(spec.get("window", 20))
    if strat_cfg["vol_estimator"] in ("Downside EWMA (Fast Decay)", "Total EWMA"):
        sig["ewma_span_days"] = w
    elif strat_cfg["engine_mode"] == "Trend-Only SMA / Dual-SMA Switch":
        sig["sma_slow_days"] = int(spec.get("sma_slow_days", w))
        sig["sma_tolerance_pct"] = float(spec.get("sma_tolerance_pct", 1.0))
    else:
        sig["s0_vol_days"] = w
        sig["s2_vol_days"] = w
        sig["s4_vol_days"] = w
        sig["mm_vol_days"] = w

    if "s0_vol_threshold" in spec:
        sig["s0_vol_threshold"] = float(spec["s0_vol_threshold"])
    if "s1_ema_days" in spec:
        sig["s1_ema_days"] = int(spec["s1_ema_days"])
    if "s2_vol_threshold" in spec:
        sig["s2_vol_threshold"] = float(spec["s2_vol_threshold"])
    if "s4_vol_threshold" in spec:
        sig["s4_vol_threshold"] = float(spec["s4_vol_threshold"])
    if "s4_tolerance_pct" in spec:
        sig["s4_tolerance_pct"] = float(spec["s4_tolerance_pct"])
    if "vol_tolerance" in spec:
        tol_v = float(spec["vol_tolerance"])
        sig["s0_tolerance_pct"] = tol_v
        sig["s2_tolerance_pct"] = tol_v
        sig["s4_tolerance_pct"] = tol_v
    if "mm_target_vol" in spec:
        sig["mm_target_vol"] = float(spec["mm_target_vol"])
    if "mm_deadband_pct" in spec:
        sig["mm_deadband_pct"] = float(spec["mm_deadband_pct"])

    bt = strat_cfg["backtest"]
    if "rebalance_policy" in spec:
        bt["rebalance_policy"] = spec["rebalance_policy"]
    if "drift_band_pct" in spec:
        bt["drift_band_pct"] = float(spec["drift_band_pct"])
    return strat_cfg


def _evaluate_single_spec(
    prices_df: pd.DataFrame,
    base_strat_cfg: Dict,
    spec: Dict,
    split_ts: pd.Timestamp,
    rf_annual: float = 0.03,
) -> Optional[Dict]:
    test_cfg = copy.deepcopy(base_strat_cfg)
    apply_optimizer_spec_to_config(test_cfg, spec)
    res = run_backtest(prices_df, test_cfg, rf_annual=rf_annual, include_sleeves=False)
    if res.get("error"):
        return None
    eq = res["equity_df"]
    nav = eq["Unit NAV"].dropna().astype(float)
    if len(nav) < 60:
        return None

    full_st = res["strategy_stats"]
    train_nav = nav[nav.index < split_ts]
    oos_nav = nav[nav.index >= split_ts]
    train_st = compute_performance_stats(train_nav, bench_nav=None, rf_annual=rf_annual) if len(train_nav) >= 40 else {}
    oos_st = compute_performance_stats(oos_nav, bench_nav=None, rf_annual=rf_annual) if len(oos_nav) >= 40 else {}

    train_upi = float(train_st.get("upi", np.nan))
    oos_upi = float(oos_st.get("upi", np.nan))
    if np.isfinite(train_upi) and np.isfinite(oos_upi):
        robust_upi = min(train_upi, oos_upi) if (train_upi > 0 and oos_upi > 0) else 0.5 * (train_upi + oos_upi)
    else:
        robust_upi = float(full_st["upi"])

    return {
        "Engine Mode": spec["engine_mode"],
        "Vol Basis": spec["vol_basis"],
        "Estimator": spec["vol_estimator"],
        "Window": int(spec["window"]),
        "VIX Assist": "ON" if spec.get("use_vix_overlay") else "OFF",
        "Rebalance": spec["rebalance_policy"],
        "Parameters": spec["param_label"],
        "Full CAGR (%)": round(float(full_st["cagr"]) * 100.0, 2),
        "Full Max DD (%)": round(float(full_st["max_drawdown"]) * 100.0, 2),
        "Full UPI": round(float(full_st["upi"]), 2),
        "Full Sharpe": round(float(full_st["sharpe"]), 2),
        "Train UPI": round(train_upi, 2) if np.isfinite(train_upi) else np.nan,
        "OOS CAGR (%)": round(float(oos_st.get("cagr", np.nan)) * 100.0, 2) if oos_st else np.nan,
        "OOS Max DD (%)": round(float(oos_st.get("max_drawdown", np.nan)) * 100.0, 2) if oos_st else np.nan,
        "OOS UPI": round(oos_upi, 2) if np.isfinite(oos_upi) else np.nan,
        "Robust UPI": round(float(robust_upi), 2),
        "Switches/Yr": round(float(res["switches_per_year"]), 2),
        "_spec": spec,
    }


def _eval_spec_chunk_worker(args: Tuple) -> Tuple[int, List[Dict]]:
    base_strat_cfg, chunk_specs, split_iso = args
    split_ts = pd.Timestamp(split_iso)
    out: List[Dict] = []
    for sp in chunk_specs:
        r = _evaluate_single_spec(_WORKER_PRICES_DF, base_strat_cfg, sp, split_ts, _WORKER_RF_ANNUAL)
        if r is not None:
            out.append(r)
    return len(chunk_specs), out


def run_exhaustive_analysis(
    prices_df: pd.DataFrame,
    base_strat_cfg: Dict,
    space: Dict,
    split_date: str = "2016-01-01",
    max_switches_yr: float = 6.0,
    max_dd_floor_pct: float = -50.0,
    n_workers: int = 1,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    rf_annual: float = 0.03,
) -> Tuple[pd.DataFrame, Dict]:
    """Run exhaustive Train/OOS parameter sweep with worker-cached prices and family medians."""
    t0 = time.time()
    specs = build_candidate_specs(space)
    total = len(specs)
    split_ts = pd.Timestamp(split_date)
    rows: List[Dict] = []

    if total == 0:
        return pd.DataFrame(), {"total_tested": 0, "passed_guardrails": 0, "elapsed_sec": 0.0, "split_date": split_date}

    workers = max(1, min(int(n_workers), total))
    if workers > 1 and total >= 8:
        chunk_sz = max(2, min(12, total // (workers * 3) + 1))
        chunks = [specs[i : i + chunk_sz] for i in range(0, total, chunk_sz)]
        done = 0
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_pool_worker,
            initargs=(prices_df, rf_annual),
        ) as ex:
            futs = [
                ex.submit(_eval_spec_chunk_worker, (base_strat_cfg, ch, split_date))
                for ch in chunks
            ]
            for fut in as_completed(futs):
                n_ch, chunk_res = fut.result()
                rows.extend(chunk_res)
                done += n_ch
                if progress_cb:
                    progress_cb(min(total, done), total)
    else:
        for i, sp in enumerate(specs, start=1):
            r = _evaluate_single_spec(prices_df, base_strat_cfg, sp, split_ts, rf_annual)
            if r is not None:
                rows.append(r)
            if progress_cb and (i % 5 == 0 or i == total):
                progress_cb(i, total)

    elapsed = time.time() - t0
    if not rows:
        return pd.DataFrame(), {"total_tested": total, "passed_guardrails": 0, "elapsed_sec": elapsed, "split_date": split_date}

    df = pd.DataFrame(rows)
    fam_med = df.groupby(["Engine Mode", "Estimator", "VIX Assist"])["Full UPI"].transform("median")
    df["Family Median UPI"] = fam_med.round(2)

    passed = df[
        (df["Switches/Yr"] <= float(max_switches_yr) + 1e-9)
        & (df["Full Max DD (%)"] >= float(max_dd_floor_pct) - 1e-9)
    ].copy()

    return passed, {
        "total_tested": total,
        "passed_guardrails": int(len(passed)),
        "elapsed_sec": elapsed,
        "split_date": split_date,
    }


def run_haa_variant_comparison(
    prices_df: pd.DataFrame,
    base_haa_cfg: Dict,
    split_date: str = "2016-01-01",
    rf_annual: float = 0.03,
) -> pd.DataFrame:
    """Compare all built-in HAA, Return-Stacked HAA, and Leveraged HAA variants on daily closes."""
    split_ts = pd.Timestamp(split_date)
    rows: List[Dict] = []

    for name in HAA_PRESET_NAMES:
        preset = STRATEGY_PRESETS.get(name)
        if not preset:
            continue
        cfg_v = copy.deepcopy(base_haa_cfg)
        cfg_v["name"] = name
        cfg_v["engine_mode"] = preset.get("engine_mode", "Hybrid Asset Allocation (HAA)")
        cfg_v["haa"] = deep_merge_defaults(cfg_v.get("haa", {}), preset.get("haa", {}))
        for bk, bv in preset.get("backtest", {}).items():
            cfg_v["backtest"][bk] = bv
        cfg_v["backtest"]["starting_value"] = 10000.0
        cfg_v["backtest"]["recurring_cashflow"] = 0.0
        cfg_v["backtest"]["one_time_cashflows"] = []

        res = run_backtest(prices_df, cfg_v, rf_annual=rf_annual, include_sleeves=False)
        if res.get("error"):
            rows.append({"Variant": name, "Status": res["error"]})
            continue

        st_full = res["strategy_stats"]
        mo = res.get("monthly_stats") or {}
        nav = res["equity_df"]["Unit NAV"].dropna().astype(float)
        tr_nav = nav[nav.index < split_ts]
        oos_nav = nav[nav.index >= split_ts]
        tr_st = compute_performance_stats(tr_nav, rf_annual=rf_annual) if len(tr_nav) >= 40 else {}
        oos_st = compute_performance_stats(oos_nav, rf_annual=rf_annual) if len(oos_nav) >= 40 else {}

        rows.append(
            {
                "Variant": name,
                "Window": f"{nav.index[0].strftime('%Y-%m')} to {nav.index[-1].strftime('%Y-%m')}",
                "Daily CAGR (%)": round(float(st_full["cagr"]) * 100.0, 2),
                "Daily Max DD (%)": round(float(st_full["max_drawdown"]) * 100.0, 2),
                "Monthly Max DD (%)": round(float(mo.get("monthly_max_dd", np.nan)) * 100.0, 2) if mo else np.nan,
                "Daily UPI": round(float(st_full["upi"]), 2),
                "Monthly UPI": round(float(mo.get("monthly_upi", np.nan)), 2) if mo else np.nan,
                "Train UPI": round(float(tr_st.get("upi", np.nan)), 2) if tr_st else np.nan,
                "OOS UPI": round(float(oos_st.get("upi", np.nan)), 2) if oos_st else np.nan,
                "Sharpe": round(float(st_full["sharpe"]), 2),
                "Calmar": round(float(st_full["calmar"]), 2),
                "Rotations/Yr": round(float(res["switches_per_year"]), 2),
                "Avg Risk-On (%)": round(float(res["avg_risk_on_pct"]), 1),
            }
        )

    return pd.DataFrame(rows)


# =============================================================================
# UPGRADE 6 (ENHANCED): MULTI-CORE COMPOSITIONAL STRATEGY DISCOVERY &
# 4-GATE ROBUSTNESS AUDITOR (LOCAL CLI ONLY)
#   Gate 1: Rolling Walk-Forward Out-of-Sample (OOS) Consistency
#   Gate 2: Neighbor Plateau Stability (+/- 1 Step Parameter Perturbations)
#   Gate 3: Trading-Day Timing-Luck Dispersion (21-Day Offsets / Delay + 2x Slip)
#   Gate 4: Multiple-Testing Haircut (Bailey & Lopez de Prado Deflated Sharpe)
# =============================================================================
def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-float(x) / math.sqrt(2.0))


def _norm_ppf(p: float) -> float:
    """Acklam's rational approximation to the standard normal inverse CDF (zero SciPy)."""
    p = min(max(float(p), 1e-12), 1.0 - 1e-12)
    a = [
        -3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
        1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00,
    ]
    b = [
        -5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
        6.680131188771972e+01, -1.328068155288572e+01,
    ]
    c = [
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
        -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00,
    ]
    d = [
        7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
        3.754408661907416e+00,
    ]
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
    )


def compute_deflated_sharpe_ratio(
    daily_returns: pd.Series,
    n_trials: int,
    sr_trials_std: Optional[float] = None,
    rf_annual: float = 0.03,
) -> Tuple[float, float, float]:
    """
    Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR).
    Returns (dsr_probability, observed_ann_sr, benchmark_haircut_ann_sr).
    """
    r = daily_returns.dropna().to_numpy(dtype=np.float64)
    t_obs = len(r)
    if t_obs < 60:
        return 0.0, 0.0, 0.0

    rf_d = (1.0 + rf_annual) ** (1.0 / 252.0) - 1.0
    ex = r - rf_d
    std_ex = float(np.std(ex, ddof=1))
    if std_ex <= 1e-12:
        return 0.0, 0.0, 0.0

    sr_hat = float(np.mean(ex) / std_ex)
    z = (ex - float(np.mean(ex))) / std_ex
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))

    n_eff = max(1, int(n_trials))
    if sr_trials_std is None or not np.isfinite(sr_trials_std) or sr_trials_std <= 1e-9:
        sr_std_d = 0.35 / math.sqrt(252.0)
    else:
        sr_std_d = float(sr_trials_std)

    if n_eff <= 1:
        sr0 = 0.0
    else:
        euler_gamma = 0.5772156649015329
        z1 = _norm_ppf(1.0 - 1.0 / float(n_eff))
        z2 = _norm_ppf(1.0 - 1.0 / (float(n_eff) * math.e))
        sr0 = sr_std_d * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)

    denom_sq = 1.0 - skew * sr_hat + ((kurt - 1.0) / 4.0) * (sr_hat ** 2)
    denom = math.sqrt(max(denom_sq, 1e-9))
    z_stat = (sr_hat - sr0) * math.sqrt(max(1.0, float(t_obs - 1))) / denom
    dsr_prob = _norm_cdf(z_stat)
    return float(dsr_prob), float(sr_hat * math.sqrt(252.0)), float(sr0 * math.sqrt(252.0))


def _compute_dsr_from_moments(
    sr_hat: float,
    skew: float,
    kurt: float,
    t_obs: int,
    n_trials: int,
    sr_trials_std: Optional[float],
) -> Tuple[float, float, float]:
    """Fast moment-based DSR calculation (avoids shipping full daily return arrays across IPC)."""
    if t_obs < 60 or not np.isfinite(sr_hat):
        return 0.0, 0.0, 0.0
    n_eff = max(1, int(n_trials))
    sr_std_d = (
        float(sr_trials_std)
        if (sr_trials_std is not None and np.isfinite(sr_trials_std) and sr_trials_std > 1e-9)
        else (0.35 / math.sqrt(252.0))
    )
    if n_eff <= 1:
        sr0 = 0.0
    else:
        euler_gamma = 0.5772156649015329
        z1 = _norm_ppf(1.0 - 1.0 / float(n_eff))
        z2 = _norm_ppf(1.0 - 1.0 / (float(n_eff) * math.e))
        sr0 = sr_std_d * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)

    denom_sq = 1.0 - skew * sr_hat + ((kurt - 1.0) / 4.0) * (sr_hat ** 2)
    denom = math.sqrt(max(denom_sq, 1e-9))
    z_stat = (sr_hat - sr0) * math.sqrt(max(1.0, float(t_obs - 1))) / denom
    return float(_norm_cdf(z_stat)), float(sr_hat * math.sqrt(252.0)), float(sr0 * math.sqrt(252.0))


def _evaluate_rolling_walk_forward(
    nav: pd.Series,
    fold_years: int = 3,
    min_train_years: int = 5,
    rf_annual: float = 0.03,
) -> Dict:
    """Gate 1: Rolling Walk-Forward Out-of-Sample stability across consecutive 3-year folds."""
    clean = nav.dropna().astype(float)
    if len(clean) < 252 * (min_train_years + fold_years):
        return {"wf_folds": 0, "wf_oos_upi": np.nan, "wf_oos_cagr": np.nan, "wf_pos_excess_pct": 0.0}

    start_oos = clean.index[0] + pd.DateOffset(years=min_train_years)
    oos_slice = clean[clean.index >= start_oos]
    if len(oos_slice) < 252 * fold_years:
        return {"wf_folds": 0, "wf_oos_upi": np.nan, "wf_oos_cagr": np.nan, "wf_pos_excess_pct": 0.0}

    oos_stats = compute_performance_stats(oos_slice, rf_annual=rf_annual)
    fold_start = start_oos
    fold_upis: List[float] = []
    fold_pos_excess = 0

    while fold_start + pd.DateOffset(years=1) <= clean.index[-1]:
        fold_end = fold_start + pd.DateOffset(years=fold_years)
        sub = clean[(clean.index >= fold_start) & (clean.index < fold_end)]
        if len(sub) >= 180:
            st_f = compute_performance_stats(sub, rf_annual=rf_annual)
            if st_f:
                fold_upis.append(float(st_f["upi"]))
                if float(st_f["cagr"]) > rf_annual:
                    fold_pos_excess += 1
        fold_start = fold_end

    n_folds = len(fold_upis)
    pos_pct = (100.0 * fold_pos_excess / float(n_folds)) if n_folds > 0 else 0.0
    return {
        "wf_folds": n_folds,
        "wf_oos_upi": float(oos_stats.get("upi", np.nan)),
        "wf_oos_cagr": float(oos_stats.get("cagr", np.nan)) * 100.0,
        "wf_oos_max_dd": float(oos_stats.get("max_drawdown", np.nan)) * 100.0,
        "wf_median_fold_upi": float(np.median(fold_upis)) if fold_upis else np.nan,
        "wf_pos_excess_pct": float(pos_pct),
    }


def _generate_neighbor_cfgs(strat_cfg: Dict) -> List[Dict]:
    """
    Generate meaningful +/- 1 step parameter perturbations around ANY strategy config
    (used for Gate 2 Neighbor Plateau Stability on novel compositional strategies).
    """
    neighbors: List[Dict] = []
    em = strat_cfg.get("engine_mode", ENGINE_MODES[0])

    if is_hgsa_mode(em):
        sig = strat_cfg["signals"]
        h = strat_cfg.setdefault("hgsa", _base_hgsa_defaults())
        est = strat_cfg.get("vol_estimator", VOL_ESTIMATOR_OPTIONS[0])
        is_ewma = est in ("Downside EWMA (Fast Decay)", "Total EWMA")

        cur_s1 = float(sig.get("s4_vol_threshold", 34.0))
        for d1 in (-2.0, 2.0):
            c = copy.deepcopy(strat_cfg)
            c["signals"]["s4_vol_threshold"] = max(20.0, cur_s1 + d1)
            neighbors.append(c)

        if bool(h.get("use_dual_sleeve_gate", True)):
            cur_s2 = float(h.get("sleeve2_vol_threshold", 26.0))
            for d2 in (-2.0, 2.0):
                c = copy.deepcopy(strat_cfg)
                c["hgsa"]["sleeve2_vol_threshold"] = max(14.0, cur_s2 + d2)
                neighbors.append(c)

        if is_ewma:
            cur_sp = int(sig.get("ewma_span_days", 12))
            for dsp in (-2, 2):
                c = copy.deepcopy(strat_cfg)
                c["signals"]["ewma_span_days"] = max(5, cur_sp + dsp)
                neighbors.append(c)
        else:
            cur_w = int(sig.get("s4_vol_days", 20))
            for dw in (-5, 5):
                nw = max(8, cur_w + dw)
                c = copy.deepcopy(strat_cfg)
                c["signals"]["s4_vol_days"] = nw
                c["hgsa"]["sleeve2_vol_days"] = nw
                neighbors.append(c)

        if str(h.get("equity_weight_mode", "")) != "Static (Base Weights)":
            cur_iv = int(h.get("inv_vol_days", 40))
            for div in (-20, 20):
                c = copy.deepcopy(strat_cfg)
                c["hgsa"]["inv_vol_days"] = max(15, cur_iv + div)
                neighbors.append(c)

        if str(h.get("def_valve_mode", "Off")) == "IEF / SHY > SMA (Daily)":
            cur_vs = int(h.get("def_valve_sma_days", 126))
            for dvs in (-30, 30):
                c = copy.deepcopy(strat_cfg)
                c["hgsa"]["def_valve_sma_days"] = max(40, cur_vs + dvs)
                neighbors.append(c)

        return neighbors[:8]

    if is_haa_mode(em):
        haa = strat_cfg["haa"]
        n_off = len(haa.get("offensive_universe", []))
        cur_top = int(haa.get("top_n", 4))
        for dt_n in (-1, 1):
            nt = cur_top + dt_n
            if 1 <= nt <= n_off and nt != cur_top:
                c = copy.deepcopy(strat_cfg)
                c["haa"]["top_n"] = nt
                if c["haa"].get("use_corr_filter", False):
                    c["haa"]["corr_keep_n"] = min(int(c["haa"].get("corr_keep_n", nt)), nt)
                neighbors.append(c)

        # Perturb selection/canary scoring formula or lookback horizon
        cur_lbs = list(haa.get("lookback_months", [1, 3, 6, 12]))
        cur_ssm = haa.get("selection_score_method", "13612U")
        if cur_ssm == "13612U":
            c = copy.deepcopy(strat_cfg)
            c["haa"]["selection_score_method"] = "13612W"
            neighbors.append(c)
        elif cur_ssm == "13612W":
            c = copy.deepcopy(strat_cfg)
            c["haa"]["selection_score_method"] = "13612U"
            neighbors.append(c)
        elif cur_ssm == "Lookback Avg":
            for alt_lbs in ([3, 6], [6], [3, 6, 12], [1, 3, 6, 12]):
                if alt_lbs != cur_lbs:
                    c = copy.deepcopy(strat_cfg)
                    c["haa"]["lookback_months"] = alt_lbs
                    neighbors.append(c)
                    break

        if haa.get("weighting_method", "Equal Weight") != "Equal Weight":
            cur_cov = int(haa.get("cov_lookback_days", 60))
            for d_cov in (-20, 20):
                nc = max(20, min(180, cur_cov + d_cov))
                if nc != cur_cov:
                    c = copy.deepcopy(strat_cfg)
                    c["haa"]["cov_lookback_days"] = nc
                    neighbors.append(c)

        if haa.get("use_corr_filter", False):
            cur_clb = int(haa.get("corr_lookback_days", 252))
            for alt_clb in (126, 189, 252):
                if alt_clb != cur_clb:
                    c = copy.deepcopy(strat_cfg)
                    c["haa"]["corr_lookback_days"] = alt_clb
                    neighbors.append(c)
                    break

        if haa.get("use_ief_shy_veto", False) and haa.get("ief_shy_veto_method") == "Above 126d SMA":
            cur_vs = int(haa.get("ief_shy_sma_days", 126))
            for ds in (-30, 30):
                c = copy.deepcopy(strat_cfg)
                c["haa"]["ief_shy_sma_days"] = max(40, cur_vs + ds)
                neighbors.append(c)

        # Execution delay perturbation (1d -> 2d)
        c_del = copy.deepcopy(strat_cfg)
        c_del["haa"]["rebalance_delay_days"] = min(3, int(haa.get("rebalance_delay_days", 1)) + 1)
        neighbors.append(c_del)
        return neighbors[:6]

    sig = strat_cfg["signals"]
    est = strat_cfg.get("vol_estimator", VOL_ESTIMATOR_OPTIONS[0])
    is_ewma = est in ("Downside EWMA (Fast Decay)", "Total EWMA")

    if em == "Trend-Only SMA / Dual-SMA Switch":
        cur_slow = int(sig.get("sma_slow_days", 200))
        for ds in (-25, 25):
            c = copy.deepcopy(strat_cfg)
            c["signals"]["sma_slow_days"] = max(50, cur_slow + ds)
            neighbors.append(c)
        cur_tol = float(sig.get("sma_tolerance_pct", 1.0))
        for dt_p in (-0.5, 0.5):
            c = copy.deepcopy(strat_cfg)
            c["signals"]["sma_tolerance_pct"] = max(0.0, cur_tol + dt_p)
            neighbors.append(c)
        if str(sig.get("sma_mode", "")).startswith("Dual SMA"):
            cur_f = int(sig.get("sma_fast_days", 50))
            for df_d in (-10, 10):
                c = copy.deepcopy(strat_cfg)
                c["signals"]["sma_fast_days"] = max(10, cur_f + df_d)
                neighbors.append(c)
        return neighbors[:6]

    if em == "Continuous Inverse-Vol (Moreira & Muir)":
        cur_tgt = float(sig.get("mm_target_vol", 20.0))
        for d_t in (-2.0, 2.0):
            c = copy.deepcopy(strat_cfg)
            c["signals"]["mm_target_vol"] = max(8.0, cur_tgt + d_t)
            neighbors.append(c)
        cur_db = float(sig.get("mm_deadband_pct", 15.0))
        for d_b in (-5.0, 5.0):
            c = copy.deepcopy(strat_cfg)
            c["signals"]["mm_deadband_pct"] = max(0.0, cur_db + d_b)
            neighbors.append(c)
        if is_ewma:
            cur_sp = int(sig.get("ewma_span_days", 12))
            for dsp in (-2, 2):
                c = copy.deepcopy(strat_cfg)
                c["signals"]["ewma_span_days"] = max(5, cur_sp + dsp)
                neighbors.append(c)
        else:
            cur_w = int(sig.get("mm_vol_days", 22))
            for dw in (-5, 5):
                c = copy.deepcopy(strat_cfg)
                c["signals"]["mm_vol_days"] = max(8, cur_w + dw)
                neighbors.append(c)
        return neighbors[:6]

    # Discrete volatility-gated engines (Binary S4, 2-Tier, Classic 3-Regime)
    cur_s4 = float(sig.get("s4_vol_threshold", 34.0))
    for d4 in (-2.0, 2.0):
        c = copy.deepcopy(strat_cfg)
        c["signals"]["s4_vol_threshold"] = max(16.0, cur_s4 + d4)
        if em in ("2-Tier Pure Volatility (Full / Half / Safe)", "Classic 3-Regime Ladder (EMA + Vol)"):
            c["signals"]["s2_vol_threshold"] = max(12.0, float(sig.get("s2_vol_threshold", 26.0)) + d4)
        neighbors.append(c)

    if is_ewma:
        cur_sp = int(sig.get("ewma_span_days", 12))
        for dsp in (-2, 2):
            c = copy.deepcopy(strat_cfg)
            c["signals"]["ewma_span_days"] = max(5, cur_sp + dsp)
            neighbors.append(c)
    elif est == "Dual-Speed Max(Fast, Slow)":
        cur_f = int(sig.get("dual_fast_days", 10))
        cur_s = int(sig.get("dual_slow_days", 22))
        for df_d, ds_d in ((-2, -4), (2, 4)):
            c = copy.deepcopy(strat_cfg)
            c["signals"]["dual_fast_days"] = max(4, cur_f + df_d)
            c["signals"]["dual_slow_days"] = max(c["signals"]["dual_fast_days"] + 2, cur_s + ds_d)
            neighbors.append(c)
    else:
        cur_w = int(sig.get("s4_vol_days", 20))
        for dw in (-5, 5):
            c = copy.deepcopy(strat_cfg)
            nw = max(8, cur_w + dw)
            c["signals"]["s4_vol_days"] = nw
            c["signals"]["s2_vol_days"] = nw
            neighbors.append(c)

    cur_tol = float(sig.get("s4_tolerance_pct", 2.0))
    for dtol in (-1.0, 1.0):
        c = copy.deepcopy(strat_cfg)
        ntol = max(0.0, cur_tol + dtol)
        c["signals"]["s4_tolerance_pct"] = ntol
        c["signals"]["s2_tolerance_pct"] = ntol
        neighbors.append(c)

    return neighbors[:6]


# Top-level worker functions for parallel Phase 1, Phase 2 (Neighbors), and Phase 3 (Timing-Luck)
def _worker_eval_candidate(item: Tuple[int, str, str, int, Optional[Tuple], Dict]) -> Dict:
    idx, hyp_id, label, free_params, coord, strat_cfg = item
    res = run_backtest(_WORKER_PRICES_DF, strat_cfg, rf_annual=_WORKER_RF_ANNUAL, include_sleeves=False)
    if res.get("error"):
        return {
            "idx": idx,
            "hyp_id": hyp_id,
            "label": label,
            "free_params": free_params,
            "coord": coord,
            "error": res["error"],
        }

    nav = res["equity_df"]["Unit NAV"].dropna().astype(float)
    d_ret = nav.pct_change().dropna()
    st_full = res["strategy_stats"]
    wf = _evaluate_rolling_walk_forward(nav, fold_years=3, min_train_years=5, rf_annual=_WORKER_RF_ANNUAL)

    r_arr = d_ret.to_numpy(dtype=np.float64)
    rf_d = (1.0 + _WORKER_RF_ANNUAL) ** (1.0 / 252.0) - 1.0
    ex = r_arr - rf_d
    t_obs = len(ex)
    sd = float(np.std(ex, ddof=1)) if t_obs > 5 else 0.0
    if sd > 1e-12:
        sr_d = float(np.mean(ex) / sd)
        z = (ex - float(np.mean(ex))) / sd
        skew = float(np.mean(z ** 3))
        kurt = float(np.mean(z ** 4))
    else:
        sr_d, skew, kurt = 0.0, 0.0, 3.0

    return {
        "idx": idx,
        "hyp_id": hyp_id,
        "label": label,
        "free_params": free_params,
        "coord": coord,
        "error": None,
        "start_date": nav.index[0].strftime("%Y-%m-%d"),
        "end_date": nav.index[-1].strftime("%Y-%m-%d"),
        "t_obs": t_obs,
        "sr_d": sr_d,
        "skew": skew,
        "kurt": kurt,
        "stats": st_full,
        "switches_yr": float(res["switches_per_year"]),
        "upi": float(st_full["upi"]),
        "wf": wf,
    }


def _worker_eval_upi_probe(item: Tuple[int, str, Dict]) -> Tuple[int, str, float, float]:
    """Evaluate one neighbor or timing-luck probe; returns (cand_idx, tag, upi, cagr_pct)."""
    cand_idx, tag, probe_cfg = item
    res = run_backtest(_WORKER_PRICES_DF, probe_cfg, rf_annual=_WORKER_RF_ANNUAL, include_sleeves=False)
    if res.get("error"):
        return cand_idx, tag, np.nan, np.nan
    st_f = res["strategy_stats"]
    return cand_idx, tag, float(st_f["upi"]), float(st_f["cagr"]) * 100.0


def _build_research_hypotheses(cfg: Dict, selected_ids: Optional[List[str]] = None) -> List[Dict]:
    """Structured catalog of 6 constrained academic hypotheses (2-3 free params each)."""
    strategies = cfg["strategies"]
    catalog: List[Dict] = []

    # 1. FAA-Style Low-Correlation Subset Filter on HAA
    haa_base = copy.deepcopy(strategies["haa_lab"])
    haa_base["backtest"]["starting_value"] = 10000.0
    haa_base["backtest"]["start_date"] = "2001-01-01"
    cands_1 = []
    for i_m, m_val in enumerate([4, 5, 6]):
        for i_n, n_val in enumerate([3, 4]):
            if n_val >= m_val:
                continue
            for i_lb, lb_val in enumerate([126, 252]):
                sc = copy.deepcopy(haa_base)
                sc["haa"]["top_n"] = m_val
                sc["haa"]["use_corr_filter"] = True
                sc["haa"]["corr_keep_n"] = n_val
                sc["haa"]["corr_lookback_days"] = lb_val
                cands_1.append({
                    "label": f"HAA Top{m_val}->LowCorr{n_val} ({lb_val}d)",
                    "coord": (i_m, i_n, i_lb),
                    "cfg": sc,
                })
    catalog.append({"id": "low_corr_haa", "title": "Low-Correlation Subset Filter on HAA", "free_params": 3, "candidates": cands_1})

    # 2. Low-Correlation Subset Filter on BAA-G12
    baa_base = copy.deepcopy(strategies["baa_g12"])
    baa_base["backtest"]["starting_value"] = 10000.0
    baa_base["backtest"]["start_date"] = "2001-01-01"
    cands_2 = []
    for i_m, m_val in enumerate([6, 8, 9]):
        for i_n, n_val in enumerate([4, 5, 6]):
            if n_val >= m_val:
                continue
            sc = copy.deepcopy(baa_base)
            sc["haa"]["top_n"] = m_val
            sc["haa"]["use_corr_filter"] = True
            sc["haa"]["corr_keep_n"] = n_val
            sc["haa"]["corr_lookback_days"] = 252
            cands_2.append({
                "label": f"BAA-G12 Top{m_val}->LowCorr{n_val} (252d)",
                "coord": (i_m, i_n),
                "cfg": sc,
            })
    catalog.append({"id": "low_corr_baa", "title": "Low-Correlation Subset Filter on BAA-G12", "free_params": 2, "candidates": cands_2})

    # 3. Volatility-Parity & Min-Variance Sizing on HAA
    cands_3 = []
    for i_w, wm in enumerate(["Equal Weight", "Inverse Volatility", "Minimum Variance"]):
        for i_lb, lb in enumerate([40, 60, 90]):
            sc = copy.deepcopy(haa_base)
            sc["haa"]["weighting_method"] = wm
            sc["haa"]["cov_lookback_days"] = lb
            cands_3.append({"label": f"HAA {wm} ({lb}d)", "coord": (i_w, i_lb), "cfg": sc})
    catalog.append({"id": "vol_parity_haa", "title": "Volatility-Parity & Min-Variance Sizing on HAA", "free_params": 2, "candidates": cands_3})

    # 4. Macro Credit (HYG/IEF) x Rate Veto (IEF/SHY) on HAA
    cands_4 = []
    cc_opts = ["Off", "Strict AND Gate (Canary & HYG/IEF)", "50/50 Split Canary (Canary + HYG/IEF)"]
    veto_opts = [("Off", False, "Above 126d SMA"), ("SMA126", True, "Above 126d SMA"), ("6MEx", True, "6M Excess Return > 0")]
    for i_c, ccm in enumerate(cc_opts):
        for i_v, (vlbl, ven, vm) in enumerate(veto_opts):
            sc = copy.deepcopy(haa_base)
            sc["haa"]["credit_canary_mode"] = ccm
            sc["haa"]["credit_canary_signal"] = "13612U Momentum > 0"
            sc["haa"]["use_ief_shy_veto"] = ven
            sc["haa"]["ief_shy_veto_method"] = vm
            sc["haa"]["ief_shy_veto_fallback"] = "PULS"
            cands_4.append({"label": f"HAA CC={ccm.split(' ')[0]} / Veto={vlbl}", "coord": (i_c, i_v), "cfg": sc})
    catalog.append({"id": "macro_filter_haa", "title": "Macro Credit Canary x Duration Veto on HAA", "free_params": 2, "candidates": cands_4})

    # 5. Downside Semivariance & EWMA Plateau Audit on Balanced Factor Core Switch
    vol_base = copy.deepcopy(strategies["lv_ladder"])
    vol_base["backtest"]["starting_value"] = 10000.0
    vol_base["backtest"]["start_date"] = "1988-01-01"
    cands_5 = []
    for i_e, (est_name, win_grid) in enumerate([("Downside Semivariance (Rolling)", [15, 20, 25]), ("Downside EWMA (Fast Decay)", [10, 12, 16])]):
        for i_w, wv in enumerate(win_grid):
            for i_t, th in enumerate([30.0, 32.0, 34.0, 36.0]):
                sc = copy.deepcopy(vol_base)
                sc["vol_estimator"] = est_name
                if "EWMA" in est_name:
                    sc["signals"]["ewma_span_days"] = wv
                else:
                    sc["signals"]["s4_vol_days"] = wv
                sc["signals"]["s4_vol_threshold"] = th
                sc["signals"]["s4_tolerance_pct"] = 2.0
                cands_5.append({
                    "label": f"BalancedCore {'EWMA' if 'EWMA' in est_name else 'SemiVar'}({wv}d)<{th:.0f}%",
                    "coord": (i_e, i_w, i_t),
                    "cfg": sc,
                })
    catalog.append({"id": "vol_gate_switch", "title": "Downside Semivariance & EWMA Plateau Audit", "free_params": 3, "candidates": cands_5})

    # 6. 200d SMA Trend + IEF/SHY Duration Router
    sma_base = copy.deepcopy(strategies["sma_trend"])
    sma_base["backtest"]["starting_value"] = 10000.0
    sma_base["backtest"]["start_date"] = "1988-01-01"
    cands_6 = []
    for i_s, slow_d in enumerate([150, 175, 200, 225]):
        for i_r, rt_d in enumerate([63, 126, 189]):
            sc = copy.deepcopy(sma_base)
            sc["signals"]["sma_slow_days"] = slow_d
            sc["signals"]["use_ief_shy_router"] = True
            sc["signals"]["ief_shy_sma_days"] = rt_d
            cands_6.append({"label": f"SMA{slow_d}d + IEF/SHY SMA{rt_d}d", "coord": (i_s, i_r), "cfg": sc})
    catalog.append({"id": "sma_rate_router", "title": "SMA Trend + IEF/SHY Duration Router Audit", "free_params": 2, "candidates": cands_6})

    if selected_ids and "all" not in selected_ids:
        sel_set = set(selected_ids)
        catalog = [h for h in catalog if h["id"] in sel_set]
    return catalog


# =============================================================================
# UNCONSTRAINED COMPOSITIONAL STRATEGY DISCOVERY GRAMMAR (NOVEL COMBINATIONS)
# =============================================================================
DISCOVERY_ALL_TICKERS: List[str] = [
    "SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ", "DBC", "GLDM", "IEF", "TLT",
    "SHY", "BIL", "PULS", "TIP", "HYG", "LQD", "AGG", "VGK", "EWJ", "SCZ",
    "SPMO", "QUAL", "TQQQ", "UPRO", "QLD", "SSO", "UWM", "EFO", "EET",
    "URE", "UST", "UBT", "RSBT", "RSST", "RSSB", "^VIX", "^VIX3M",
]

_DAILY_RISK_ON_SLEEVES: List[Tuple[str, List[Dict]]] = [
    ("SSO_100", [{"ticker": "SSO", "weight": 100.0}]),
    ("QLD_100", [{"ticker": "QLD", "weight": 100.0}]),
    ("UPRO_70_RSBT_30", [{"ticker": "UPRO", "weight": 70.0}, {"ticker": "RSBT", "weight": 30.0}]),
    ("TQQQ_50_GLDM_50", [{"ticker": "TQQQ", "weight": 50.0}, {"ticker": "GLDM", "weight": 50.0}]),
    ("QLD_60_RSBT_40", [{"ticker": "QLD", "weight": 60.0}, {"ticker": "RSBT", "weight": 40.0}]),
    ("RSST_50_RSSB_50", [{"ticker": "RSST", "weight": 50.0}, {"ticker": "RSSB", "weight": 50.0}]),
    ("RSST_60_GLDM_20_SPMO_20", [{"ticker": "RSST", "weight": 60.0}, {"ticker": "GLDM", "weight": 20.0}, {"ticker": "SPMO", "weight": 20.0}]),
    ("SSO_50_RSBT_25_GLDM_25", [{"ticker": "SSO", "weight": 50.0}, {"ticker": "RSBT", "weight": 25.0}, {"ticker": "GLDM", "weight": 25.0}]),
    ("SPMO_40_QUAL_30_GLDM_30", [{"ticker": "SPMO", "weight": 40.0}, {"ticker": "QUAL", "weight": 30.0}, {"ticker": "GLDM", "weight": 30.0}]),
    ("TQQQ_35_SPMO_25_RSBT_25_GLDM_15", [{"ticker": "TQQQ", "weight": 35.0}, {"ticker": "SPMO", "weight": 25.0}, {"ticker": "RSBT", "weight": 25.0}, {"ticker": "GLDM", "weight": 15.0}]),
    ("SSO_50_RSST_50", [{"ticker": "SSO", "weight": 50.0}, {"ticker": "RSST", "weight": 50.0}]),
    ("TQQQ_40_UPRO_30_GLDM_10_RSBT_20", [{"ticker": "TQQQ", "weight": 40.0}, {"ticker": "UPRO", "weight": 30.0}, {"ticker": "GLDM", "weight": 10.0}, {"ticker": "RSBT", "weight": 20.0}]),
]

_DAILY_SAFE_SLEEVES: List[Tuple[str, List[Dict]]] = [
    ("RSBT_80_GLDM_20", [{"ticker": "RSBT", "weight": 80.0}, {"ticker": "GLDM", "weight": 20.0}]),
    ("RSBT_50_PULS_50", [{"ticker": "RSBT", "weight": 50.0}, {"ticker": "PULS", "weight": 50.0}]),
    ("RSBT_100", [{"ticker": "RSBT", "weight": 100.0}]),
    ("IEF_50_GLDM_50", [{"ticker": "IEF", "weight": 50.0}, {"ticker": "GLDM", "weight": 50.0}]),
    ("IEF_60_PULS_40", [{"ticker": "IEF", "weight": 60.0}, {"ticker": "PULS", "weight": 40.0}]),
    ("TLT_40_GLDM_30_PULS_30", [{"ticker": "TLT", "weight": 40.0}, {"ticker": "GLDM", "weight": 30.0}, {"ticker": "PULS", "weight": 30.0}]),
    ("RSBT_60_GLDM_20_PULS_20", [{"ticker": "RSBT", "weight": 60.0}, {"ticker": "GLDM", "weight": 20.0}, {"ticker": "PULS", "weight": 20.0}]),
    ("PULS_100", [{"ticker": "PULS", "weight": 100.0}]),
]

_MONTHLY_UNIVERSES: List[Tuple[str, List[Dict]]] = [
    (
        "StackedMacro7",
        [
            {"ticker": "RSST", "lev2x_ticker": "RSST", "label": "US+MF"},
            {"ticker": "RSSB", "lev2x_ticker": "RSSB", "label": "Global+Bonds"},
            {"ticker": "GLDM", "lev2x_ticker": "GLDM", "label": "Gold"},
            {"ticker": "DBC", "lev2x_ticker": "DBC", "label": "Commodities"},
            {"ticker": "TLT", "lev2x_ticker": "UBT", "label": "LongTsy"},
            {"ticker": "QQQ", "lev2x_ticker": "QLD", "label": "Nasdaq"},
            {"ticker": "SPMO", "lev2x_ticker": "SPMO", "label": "USMom"},
        ],
    ),
    (
        "FactorReal9",
        [
            {"ticker": "SPMO", "lev2x_ticker": "SPMO", "label": "USMom"},
            {"ticker": "QUAL", "lev2x_ticker": "QUAL", "label": "USQual"},
            {"ticker": "QQQ", "lev2x_ticker": "QLD", "label": "Nasdaq"},
            {"ticker": "IWM", "lev2x_ticker": "UWM", "label": "SmallCap"},
            {"ticker": "EFA", "lev2x_ticker": "EFO", "label": "IntlDev"},
            {"ticker": "EEM", "lev2x_ticker": "EET", "label": "EM"},
            {"ticker": "GLDM", "lev2x_ticker": "GLDM", "label": "Gold"},
            {"ticker": "DBC", "lev2x_ticker": "DBC", "label": "Commodities"},
            {"ticker": "TLT", "lev2x_ticker": "UBT", "label": "LongTsy"},
        ],
    ),
    (
        "CoreCross6",
        [
            {"ticker": "QQQ", "lev2x_ticker": "QLD", "label": "Nasdaq"},
            {"ticker": "SPY", "lev2x_ticker": "SSO", "label": "USLarge"},
            {"ticker": "EFA", "lev2x_ticker": "EFO", "label": "IntlDev"},
            {"ticker": "GLDM", "lev2x_ticker": "GLDM", "label": "Gold"},
            {"ticker": "TLT", "lev2x_ticker": "UBT", "label": "LongTsy"},
            {"ticker": "DBC", "lev2x_ticker": "DBC", "label": "Commodities"},
        ],
    ),
    (
        "Global10",
        [
            {"ticker": "SPY", "lev2x_ticker": "SSO", "label": "USLarge"},
            {"ticker": "QQQ", "lev2x_ticker": "QLD", "label": "Nasdaq"},
            {"ticker": "IWM", "lev2x_ticker": "UWM", "label": "SmallCap"},
            {"ticker": "VGK", "lev2x_ticker": "VGK", "label": "Europe"},
            {"ticker": "EWJ", "lev2x_ticker": "EWJ", "label": "Japan"},
            {"ticker": "EEM", "lev2x_ticker": "EET", "label": "EM"},
            {"ticker": "VNQ", "lev2x_ticker": "URE", "label": "REITs"},
            {"ticker": "GLDM", "lev2x_ticker": "GLDM", "label": "Gold"},
            {"ticker": "DBC", "lev2x_ticker": "DBC", "label": "Commodities"},
            {"ticker": "TLT", "lev2x_ticker": "UBT", "label": "LongTsy"},
        ],
    ),
    (
        "EquityBondGold5",
        [
            {"ticker": "SPY", "lev2x_ticker": "SSO", "label": "USLarge"},
            {"ticker": "QQQ", "lev2x_ticker": "QLD", "label": "Nasdaq"},
            {"ticker": "EFA", "lev2x_ticker": "EFO", "label": "IntlDev"},
            {"ticker": "GLDM", "lev2x_ticker": "GLDM", "label": "Gold"},
            {"ticker": "RSST", "lev2x_ticker": "RSST", "label": "US+MF"},
        ],
    ),
]

_MONTHLY_DEFENSIVES: List[Tuple[str, List[Dict]]] = [
    ("RSBT_PULS", [{"ticker": "RSBT", "label": "Bonds+MF"}, {"ticker": "PULS", "label": "UltraShort"}]),
    ("RSBT_GLDM_PULS", [{"ticker": "RSBT", "label": "Bonds+MF"}, {"ticker": "GLDM", "label": "Gold"}, {"ticker": "PULS", "label": "UltraShort"}]),
    ("IEF_BIL", [{"ticker": "IEF", "label": "IntermTsy"}, {"ticker": "BIL", "label": "TBills"}]),
    ("IEF_GLDM_PULS", [{"ticker": "IEF", "label": "IntermTsy"}, {"ticker": "GLDM", "label": "Gold"}, {"ticker": "PULS", "label": "UltraShort"}]),
    ("LQD_IEF_SHY", [{"ticker": "LQD", "label": "IGCorp"}, {"ticker": "IEF", "label": "IntermTsy"}, {"ticker": "SHY", "label": "ShortTsy"}]),
    ("TLT_IEF_PULS", [{"ticker": "TLT", "label": "LongTsy"}, {"ticker": "IEF", "label": "IntermTsy"}, {"ticker": "PULS", "label": "UltraShort"}]),
]


def _blend_half_sleeve(risk_on_rows: List[Dict], safe_rows: List[Dict]) -> List[Dict]:
    """Create a 50/50 mid-tier sleeve for 2-Tier and Classic 3-Regime novel strategies."""
    merged: Dict[str, float] = {}
    for r in risk_on_rows:
        merged[r["ticker"]] = merged.get(r["ticker"], 0.0) + 0.5 * float(r["weight"])
    for r in safe_rows:
        merged[r["ticker"]] = merged.get(r["ticker"], 0.0) + 0.5 * float(r["weight"])
    return [{"ticker": t, "weight": round(w, 2)} for t, w in sorted(merged.items(), key=lambda kv: -kv[1]) if w > 0.05]


def _build_compositional_candidates(
    available_tickers: Set[str],
    budget: int = 240,
    family: str = "all",
    seed: int = 42,
) -> List[Dict]:
    """
    Generate diverse, genuinely novel compositional strategies combining signal engines,
    signal bases, estimators, macro overlays, risk-on sleeves, defensive bunkers,
    weighting rules, and low-correlation filters -- NOT restricted to academic templates.
    Every generated strategy is directly compatible with run_backtest() and ladder_config.json.
    """
    rng = random.Random(int(seed))
    avail = {t.upper() for t in available_tickers}

    valid_ro = [(nm, rows) for nm, rows in _DAILY_RISK_ON_SLEEVES if all(r["ticker"] in avail for r in rows)]
    valid_sf = [(nm, rows) for nm, rows in _DAILY_SAFE_SLEEVES if all(r["ticker"] in avail for r in rows)]
    valid_m_univ = [
        (nm, [r for r in rows if r["ticker"] in avail])
        for nm, rows in _MONTHLY_UNIVERSES
    ]
    valid_m_univ = [(nm, rows) for nm, rows in valid_m_univ if len(rows) >= 3]
    valid_m_def = [
        (nm, [r for r in rows if r["ticker"] in avail])
        for nm, rows in _MONTHLY_DEFENSIVES
    ]
    valid_m_def = [(nm, rows) for nm, rows in valid_m_def if len(rows) >= 1]

    has_vix = ("^VIX" in avail) and ("^VIX3M" in avail)
    has_ief_shy = ("IEF" in avail) and ("SHY" in avail) and ("PULS" in avail)
    has_hyg_ief = ("HYG" in avail) and ("IEF" in avail)

    daily_sig_choices = [
        ("Single Ticker", t, "SPY")
        for t in ["QQQ", "SPY", "IWM", "EFA"]
        if t in avail
    ] + [
        ("50/50 Blended (Signal + Secondary)", a, b)
        for a, b in [("QQQ", "SPY"), ("SPY", "EFA"), ("QQQ", "IWM")]
        if (a in avail and b in avail)
    ] + [
        ("Risk-On Sleeve (Portfolio Vol)", "QQQ" if "QQQ" in avail else "SPY", "SPY")
    ]

    monthly_canary_choices: List[Tuple[str, List[str], str, str]] = [
        ("NoCanary", [], "Off", "13612U Momentum > 0"),
    ]
    if "TIP" in avail:
        monthly_canary_choices.append(("TIP", ["TIP"], "Off", "13612U Momentum > 0"))
    if has_hyg_ief:
        monthly_canary_choices.append(("HYG_IEF_Only", [], "Replace Canary with HYG/IEF", "13612U Momentum > 0"))
        monthly_canary_choices.append(("HYG_IEF_SMA126", [], "Replace Canary with HYG/IEF", "Above 126d SMA"))
    if "TIP" in avail and has_hyg_ief:
        monthly_canary_choices.append(("TIP+HYG_AND", ["TIP"], "Strict AND Gate (Canary & HYG/IEF)", "13612U Momentum > 0"))
        monthly_canary_choices.append(("TIP+HYG_Split", ["TIP"], "50/50 Split Canary (Canary + HYG/IEF)", "13612U Momentum > 0"))
    if all(t in avail for t in ("SPY", "EFA", "EEM", "AGG")):
        monthly_canary_choices.append(("Breadth4", ["SPY", "EFA", "EEM", "AGG"], "Off", "13612U Momentum > 0"))
    if all(t in avail for t in ("QQQ", "HYG", "TIP")):
        monthly_canary_choices.append(("Triple_QQQ_HYG_TIP", ["QQQ", "HYG", "TIP"], "Off", "13612U Momentum > 0"))

    candidates: List[Dict] = []
    seen_labels: Set[str] = set()
    target_n = max(12, int(budget))
    attempts = 0
    max_attempts = target_n * 18

    while len(candidates) < target_n and attempts < max_attempts:
        attempts += 1
        if family == "daily":
            kind = "daily"
        elif family == "monthly":
            kind = "monthly"
        else:
            kind = "daily" if (len(candidates) % 2 == 0) else "monthly"

        if kind == "daily" and valid_ro and valid_sf and daily_sig_choices:
            em = rng.choice([
                "Binary S4 (Single Vol Gate)",
                "2-Tier Pure Volatility (Full / Half / Safe)",
                "Continuous Inverse-Vol (Moreira & Muir)",
                "Trend-Only SMA / Dual-SMA Switch",
                "Classic 3-Regime Ladder (EMA + Vol)",
            ])
            v_basis, sig_t, sec_t = rng.choice(daily_sig_choices)
            ro_nm, ro_rows = rng.choice(valid_ro)
            sf_nm, sf_rows = rng.choice(valid_sf)
            vb_rows = _blend_half_sleeve(ro_rows, sf_rows)

            sig = _base_signal_defaults()
            est = rng.choice([
                "Downside Semivariance (Rolling)",
                "Downside EWMA (Fast Decay)",
                "Dual-Speed Max(Fast, Slow)",
                "Zero-Mean Rolling (Total)",
                "Standard Rolling (Total)",
            ])
            use_vix = has_vix and (em != "Trend-Only SMA / Dual-SMA Switch") and (rng.random() < 0.25)
            sig["use_vix_overlay"] = use_vix
            if use_vix:
                sig["vix_inversion_exit"] = rng.choice([0.98, 1.00, 1.03])
                sig["vix_exit_action"] = rng.choice(["Step Down One Tier", "Force Safe Assets"])

            has_ief_in_safe = any(r["ticker"] in ("IEF", "TLT") for r in sf_rows)
            use_rt = has_ief_shy and has_ief_in_safe and (rng.random() < 0.55)
            sig["use_ief_shy_router"] = use_rt
            if use_rt:
                sig["ief_shy_sma_days"] = rng.choice([90, 126, 160])
                sig["ief_shy_target_tickers"] = "IEF, TLT, UST, TYD"
                sig["ief_shy_fallback_spec"] = rng.choice(["PULS", "50% PULS, 50% GLDM"])

            basis_tag = f"{sig_t}+{sec_t}" if v_basis.startswith("50/50") else ("PortVol" if v_basis.startswith("Risk-On") else sig_t)
            est_short = {
                "Downside Semivariance (Rolling)": "DSemi",
                "Downside EWMA (Fast Decay)": "DEWMA",
                "Dual-Speed Max(Fast, Slow)": "DualSpd",
                "Zero-Mean Rolling (Total)": "ZMVol",
                "Standard Rolling (Total)": "StdVol",
            }[est]

            if em == "Binary S4 (Single Vol Gate)":
                th = rng.choice([26.0, 30.0, 34.0, 38.0])
                w = rng.choice([10, 12, 16] if "EWMA" in est else [15, 20, 25])
                if "EWMA" in est:
                    sig["ewma_span_days"] = w
                else:
                    sig["s4_vol_days"] = w
                sig["s4_vol_threshold"] = th
                sig["s4_tolerance_pct"] = rng.choice([1.5, 2.0, 3.0])
                p_tag = f"Bin({basis_tag},{est_short}{w}<{th:.0f})"
                fp = 3
            elif em == "2-Tier Pure Volatility (Full / Half / Safe)":
                s2 = rng.choice([22.0, 26.0, 28.0])
                s4 = s2 + rng.choice([6.0, 8.0, 10.0])
                w = rng.choice([10, 12, 16] if "EWMA" in est else [15, 20, 25])
                if "EWMA" in est:
                    sig["ewma_span_days"] = w
                else:
                    sig["s2_vol_days"] = w
                    sig["s4_vol_days"] = w
                sig["s2_vol_threshold"] = s2
                sig["s4_vol_threshold"] = s4
                p_tag = f"2Tier({basis_tag},{est_short}{w}<{s2:.0f}/{s4:.0f})"
                fp = 3
            elif em == "Continuous Inverse-Vol (Moreira & Muir)":
                tgt = rng.choice([16.0, 20.0, 24.0])
                db = rng.choice([10.0, 15.0, 20.0])
                w = rng.choice([10, 12, 16] if "EWMA" in est else [15, 22, 30])
                if "EWMA" in est:
                    sig["ewma_span_days"] = w
                else:
                    sig["mm_vol_days"] = w
                sig["mm_target_vol"] = tgt
                sig["mm_deadband_pct"] = db
                sig["mm_scaling_formula"] = rng.choice(["1/RV (Inverse Volatility)", "1/RV^2 (Inverse Variance)"])
                f_short = "1/RV2" if "RV^2" in sig["mm_scaling_formula"] else "1/RV"
                p_tag = f"MM({basis_tag},{est_short}{w},{f_short},T{tgt:.0f},DB{db:.0f})"
                fp = 3
            elif em == "Trend-Only SMA / Dual-SMA Switch":
                est = "Standard Rolling (Total)"
                if rng.random() < 0.55:
                    sig["sma_mode"] = "Single SMA (Price > SMA)"
                    slow_d = rng.choice([150, 175, 200, 225])
                    sig["sma_slow_days"] = slow_d
                    sig["sma_tolerance_pct"] = rng.choice([0.5, 1.0, 1.5])
                    p_tag = f"SMA({basis_tag},{slow_d}d)"
                    fp = 2
                else:
                    sig["sma_mode"] = "Dual SMA (Fast SMA > Slow SMA)"
                    fast_d = rng.choice([30, 50, 65])
                    slow_d = rng.choice([150, 200, 225])
                    sig["sma_fast_days"] = fast_d
                    sig["sma_slow_days"] = slow_d
                    sig["sma_tolerance_pct"] = rng.choice([0.5, 1.0])
                    p_tag = f"DualSMA({basis_tag},{fast_d}/{slow_d})"
                    fp = 3
            else:
                ema_d = rng.choice([80, 100, 130])
                s2 = rng.choice([22.0, 26.0])
                s4 = s2 + rng.choice([8.0, 10.0])
                sig["s1_ema_days"] = ema_d
                sig["s2_vol_threshold"] = s2
                sig["s4_vol_threshold"] = s4
                p_tag = f"Ladder({basis_tag},EMA{ema_d},{est_short}<{s2:.0f}/{s4:.0f})"
                fp = 3

            ov_tag = ("+VIX" if use_vix else "") + ("+DurRt" if use_rt else "")
            label = f"{p_tag}{ov_tag} | {ro_nm} -> {sf_nm}"
            if label in seen_labels:
                continue
            seen_labels.add(label)

            sc = {
                "name": label,
                "engine_mode": em,
                "vol_basis": v_basis,
                "vol_estimator": est,
                "signal_ticker": sig_t,
                "secondary_signal_ticker": sec_t,
                "use_total_return": True,
                "signals": sig,
                "haa": _base_haa_defaults(),
                "allocations": {
                    "Ultra-Calm": copy.deepcopy(ro_rows),
                    "Calm Bull": copy.deepcopy(ro_rows),
                    "Volatile Bull": copy.deepcopy(vb_rows),
                    "Safe Assets": copy.deepcopy(sf_rows),
                },
                "backtest": _base_backtest_defaults(
                    benchmark="SPY",
                    start_date="1988-01-01",
                    rebalance_policy=rng.choice(["Custom Drift Band", "Switch + 90-Day Quarterly"]),
                    use_crisis_slippage=True,
                    trading_cost_pct=0.10,
                ),
            }
            candidates.append({
                "hyp_id": f"discover_daily_{em.split(' ')[0].lower()}",
                "label": label,
                "free_params": fp,
                "coord": None,
                "cfg": sc,
            })

        elif valid_m_univ and valid_m_def:
            u_nm, u_rows = rng.choice(valid_m_univ)
            d_nm, d_rows = rng.choice(valid_m_def)
            c_nm, c_list, cc_mode, cc_sig = rng.choice(monthly_canary_choices)
            score_m = rng.choice(["13612U", "13612W", "SMA12 Ratio", "Lookback Avg"])
            lbs = rng.choice([[1, 3, 6], [3, 6], [6], [3, 6, 12], [1, 3, 6, 12]]) if score_m == "Lookback Avg" else [1, 3, 6, 12]
            top_n = rng.choice([k for k in [1, 2, 3, 4, 5, 6] if k <= len(u_rows)])
            wt_m = rng.choice(["Equal Weight", "Inverse Volatility", "Minimum Variance"])
            cov_lb = rng.choice([40, 60, 90]) if wt_m != "Equal Weight" else 60
            use_corr = (top_n >= 3) and (rng.random() < 0.35)
            corr_keep = max(2, top_n - rng.choice([1, 2])) if use_corr else top_n
            corr_lb = rng.choice([126, 252])
            use_veto = has_ief_shy and any(r["ticker"] in ("IEF", "TLT", "LQD") for r in d_rows) and (rng.random() < 0.45)
            veto_m = rng.choice(["Above 126d SMA", "6M Excess Return > 0"])
            req_pos = rng.choice([True, False]) if c_list or cc_mode != "Off" else True
            use_2x_swap = (
                any(r["lev2x_ticker"] != r["ticker"] and r["lev2x_ticker"] in avail for r in u_rows)
                and (rng.random() < 0.22)
            )
            lev_mode = "2x Leveraged ETF Mapping (Auto-Swap)" if use_2x_swap else "1x Native Tickers (or Return-Stacked ETFs)"
            cash_fl = rng.choice([0.0, 0.0, 0.0, 25.0]) if "PULS" in avail else 0.0

            haa_d = _base_haa_defaults(
                top_n=top_n,
                leverage_mode=lev_mode,
                target_leverage=2.0 if use_2x_swap else 1.0,
                offensive_universe=copy.deepcopy(u_rows),
                defensive_universe=copy.deepcopy(d_rows),
                cash_floor_pct=cash_fl,
                cash_floor_ticker="PULS" if "PULS" in avail else "BIL",
                canary_ticker=c_list[0] if c_list else "",
                canary_tickers=c_list,
                lookback_months=lbs,
                canary_score_method="13612W" if len(c_list) >= 3 else "13612U",
                selection_score_method=score_m,
                def_top_n=1 if len(d_rows) <= 2 else rng.choice([1, 2]),
                require_positive_off=req_pos,
                weighting_method=wt_m,
                cov_lookback_days=cov_lb,
                credit_canary_mode=cc_mode,
                credit_canary_signal=cc_sig,
                use_ief_shy_veto=use_veto,
                ief_shy_veto_method=veto_m,
                ief_shy_veto_fallback="PULS" if "PULS" in avail else "BIL",
            )
            haa_d["use_corr_filter"] = use_corr
            haa_d["corr_keep_n"] = corr_keep
            haa_d["corr_lookback_days"] = corr_lb

            sc_tag = f"Avg{'-'.join(str(x) for x in lbs)}" if score_m == "Lookback Avg" else score_m
            wt_tag = {"Equal Weight": "EW", "Inverse Volatility": f"InvV{cov_lb}", "Minimum Variance": f"MinV{cov_lb}"}[wt_m]
            c_tag = f"LowC{corr_keep}" if use_corr else f"Top{top_n}"
            ex_tag = ("+2x" if use_2x_swap else "") + ("+Veto" if use_veto else "") + (f"+Fl{cash_fl:.0f}" if cash_fl > 0 else "")
            label = f"Rot({u_nm},{c_tag},{sc_tag},{wt_tag},Can={c_nm}{ex_tag}) -> {d_nm}"
            if label in seen_labels:
                continue
            seen_labels.add(label)

            sc = {
                "name": label,
                "engine_mode": "Hybrid Asset Allocation (HAA)",
                "vol_basis": "Single Ticker",
                "vol_estimator": "Standard Rolling (Total)",
                "signal_ticker": c_list[0] if c_list else u_rows[0]["ticker"],
                "secondary_signal_ticker": "SPY",
                "use_total_return": True,
                "signals": _base_signal_defaults(),
                "haa": haa_d,
                "allocations": {"Calm Bull": [{"ticker": "SPY", "weight": 100.0}], "Safe Assets": [{"ticker": "BIL", "weight": 100.0}]},
                "backtest": _base_backtest_defaults(
                    benchmark="SPY",
                    start_date="2001-01-01",
                    rebalance_policy="Switch + 90-Day Quarterly",
                    use_crisis_slippage=use_2x_swap,
                    trading_cost_pct=0.08 if use_2x_swap else 0.05,
                ),
            }
            candidates.append({
                "hyp_id": f"discover_monthly_{u_nm.lower()}",
                "label": label,
                "free_params": 3,
                "coord": None,
                "cfg": sc,
            })

    return candidates


def _run_four_gate_parallel_audit(
    prices_df: pd.DataFrame,
    cand_items: List[Dict],
    n_workers: int = 1,
    min_dsr: float = 0.90,
    min_wf_upi: float = 0.75,
    min_neighbor_ratio: float = 0.85,
    max_switches_yr: float = 12.0,
    max_dd_floor_pct: float = -55.0,
    prior_trials: int = 0,
    run_all_gates: bool = False,
    show_progress: bool = True,
    rf_annual: float = 0.03,
) -> Tuple[pd.DataFrame, List[Dict]]:
    """
    Execute the 4-Gate Anti-Overfitting Audit across all CPU cores with live progress bars:
      Phase 1: Parallel candidate backtests + Gate 1 (Rolling Walk-Forward OOS) + Gate 4 (DSR)
      Phase 2: Parallel Gate 2 (Neighbor Plateau Stability via grid neighbors or +/-1 perturbations)
      Phase 3: Parallel Gate 3 (21-Day Timing-Luck Dispersion or 1-3d Delay + 2x Slippage Stress)
    Note: Gate 4 DSR ALWAYS penalizes by (len(cand_items) + prior_trials), never just survivors.
    Returns (report_df, winners_list_with_configs).
    """
    total_cands = len(cand_items)
    if total_cands == 0:
        return pd.DataFrame(), []

    workers = max(1, min(int(n_workers), os.cpu_count() or int(n_workers)))
    total_trials_for_dsr = total_cands + max(0, int(prior_trials))

    def _run_pool_map(fn, tasks: List, phase_label: str) -> List:
        if not tasks:
            return []
        eff_w = min(workers, len(tasks))
        pbar = _CliProgressBar(total=len(tasks), label=phase_label, workers=eff_w, enabled=show_progress)
        out_res = []
        if eff_w > 1 and len(tasks) >= 2:
            with ProcessPoolExecutor(
                max_workers=eff_w,
                initializer=_init_pool_worker,
                initargs=(prices_df, rf_annual),
            ) as ex:
                futs = [ex.submit(fn, t) for t in tasks]
                for fut in as_completed(futs):
                    out_res.append(fut.result())
                    pbar.update(1)
        else:
            _init_pool_worker(prices_df, rf_annual)
            for t in tasks:
                out_res.append(fn(t))
                pbar.update(1)
        pbar.close()
        return out_res

    # -------------------------------------------------------------------------
    # PHASE 1: Evaluate all candidates in parallel
    # -------------------------------------------------------------------------
    p1_tasks = [
        (i, c["hyp_id"], c["label"], c["free_params"], c.get("coord"), c["cfg"])
        for i, c in enumerate(cand_items)
    ]
    p1_raw = _run_pool_map(_worker_eval_candidate, p1_tasks, "[Phase 1/3: Candidate Backtests]")
    p1_by_idx = {r["idx"]: r for r in p1_raw}

    # Compute full-pool Sharpe variance for honest Gate 4 DSR accounting
    all_sr_d = [r["sr_d"] for r in p1_raw if not r.get("error") and np.isfinite(r.get("sr_d", np.nan))]
    sr_trials_std = float(np.std(all_sr_d, ddof=1)) if len(all_sr_d) >= 3 else None

    # Pre-check Gate 1 (WF-OOS + practical guardrails) and Gate 4 (DSR)
    g1_map: Dict[int, bool] = {}
    g4_map: Dict[int, Tuple[bool, float, float, float]] = {}
    coord_lookup_by_hyp: Dict[str, Dict[Tuple, float]] = {}

    for i, r in p1_by_idx.items():
        if r.get("error"):
            g1_map[i] = False
            g4_map[i] = (False, 0.0, 0.0, 0.0)
            continue
        if r.get("coord") is not None:
            coord_lookup_by_hyp.setdefault(r["hyp_id"], {})[r["coord"]] = r["upi"]

        wf = r["wf"]
        max_dd_pct = float(r["stats"]["max_drawdown"]) * 100.0
        g1_ok = bool(
            wf["wf_folds"] >= 3
            and np.isfinite(wf["wf_oos_upi"])
            and wf["wf_oos_upi"] >= float(min_wf_upi)
            and wf["wf_pos_excess_pct"] >= 60.0
            and r["switches_yr"] <= float(max_switches_yr) + 1e-9
            and max_dd_pct >= float(max_dd_floor_pct) - 1e-9
        )
        dsr_prob, obs_sr_ann, sr0_ann = _compute_dsr_from_moments(
            sr_hat=r["sr_d"],
            skew=r["skew"],
            kurt=r["kurt"],
            t_obs=r["t_obs"],
            n_trials=total_trials_for_dsr,
            sr_trials_std=sr_trials_std,
        )
        g4_ok = bool(dsr_prob >= float(min_dsr))
        g1_map[i] = g1_ok
        g4_map[i] = (g4_ok, dsr_prob, obs_sr_ann, sr0_ann)

    # -------------------------------------------------------------------------
    # PHASE 2: Gate 2 (Neighbor Plateau Stability) in parallel
    # -------------------------------------------------------------------------
    nbr_upis_map: Dict[int, List[float]] = {}
    p2_tasks: List[Tuple[int, str, Dict]] = []

    for i, r in p1_by_idx.items():
        if r.get("error"):
            continue
        c_coord = r.get("coord")
        if c_coord is not None and r["hyp_id"] in coord_lookup_by_hyp:
            # Structured grid neighbors already evaluated in Phase 1
            nbrs = []
            for o_coord, o_upi in coord_lookup_by_hyp[r["hyp_id"]].items():
                if o_coord == c_coord or len(o_coord) != len(c_coord):
                    continue
                diffs = [abs(a - b) for a, b in zip(c_coord, o_coord)]
                if max(diffs) <= 1 and sum(diffs) >= 1:
                    nbrs.append(o_upi)
            nbr_upis_map[i] = nbrs
        elif run_all_gates or (g1_map[i] and g4_map[i][0]):
            # Novel compositional strategy: generate explicit +/-1 step perturbations
            for j, n_cfg in enumerate(_generate_neighbor_cfgs(cand_items[i]["cfg"])):
                p2_tasks.append((i, f"nbr_{j}", n_cfg))

    if p2_tasks:
        p2_res = _run_pool_map(_worker_eval_upi_probe, p2_tasks, "[Phase 2/3: Neighbor Plateau Perturbations]")
        for cand_idx, _, u_val, _ in p2_res:
            if np.isfinite(u_val):
                nbr_upis_map.setdefault(cand_idx, []).append(u_val)

    g2_map: Dict[int, Tuple[bool, float, float]] = {}
    for i, r in p1_by_idx.items():
        if r.get("error"):
            g2_map[i] = (False, np.nan, np.nan)
            continue
        nbrs = nbr_upis_map.get(i, [])
        if nbrs and r["upi"] > 0:
            n_med = float(np.median(nbrs))
            n_min = float(np.min(nbrs))
            n_rat = n_med / r["upi"]
            g2_ok = bool(n_rat >= float(min_neighbor_ratio) and n_min >= 0.65 * r["upi"])
            g2_map[i] = (g2_ok, n_med, n_rat)
        else:
            g2_map[i] = (False, np.nan, np.nan)

    # -------------------------------------------------------------------------
    # PHASE 3: Gate 3 (21-Day Timing-Luck Dispersion / Delay + Slippage Stress)
    # -------------------------------------------------------------------------
    p3_tasks: List[Tuple[int, str, Dict]] = []
    p3_evaluated_set: Set[int] = set()

    for i, r in p1_by_idx.items():
        if r.get("error"):
            continue
        if not (run_all_gates or (g1_map[i] and g2_map[i][0] and g4_map[i][0])):
            continue
        p3_evaluated_set.add(i)
        s_cfg = cand_items[i]["cfg"]
        if is_haa_mode(s_cfg.get("engine_mode", ENGINE_MODES[0])):
            for off in range(0, 21):
                c_off = copy.deepcopy(s_cfg)
                c_off["haa"]["month_day_offset"] = off
                p3_tasks.append((i, f"off_{off}", c_off))
        else:
            for d_val in (1, 2, 3):
                c_d = copy.deepcopy(s_cfg)
                for dk in ("s0_delay_days", "s1_delay_days", "s2_delay_days", "s4_delay_days", "s5_delay_days", "mm_delay_days", "vix_delay_days", "sma_delay_days", "ief_shy_delay_days"):
                    c_d["signals"][dk] = d_val
                if is_hgsa_mode(c_d.get("engine_mode", "")):
                    c_d.setdefault("hgsa", _base_hgsa_defaults())["def_valve_delay_days"] = d_val
                p3_tasks.append((i, f"del_{d_val}", c_d))
            # 2x slippage friction stress probe for daily strategies
            c_sl = copy.deepcopy(s_cfg)
            c_sl["backtest"]["trading_cost_pct"] = float(s_cfg["backtest"].get("trading_cost_pct", 0.10)) * 2.0
            p3_tasks.append((i, "slip_2x", c_sl))

    p3_by_idx: Dict[int, Dict[str, float]] = {}
    if p3_tasks:
        p3_res = _run_pool_map(_worker_eval_upi_probe, p3_tasks, "[Phase 3/3: 21d Timing-Luck & Delay Stress]")
        for cand_idx, tag, u_val, _ in p3_res:
            if np.isfinite(u_val):
                p3_by_idx.setdefault(cand_idx, {})[tag] = u_val

    # Assemble final audit report and winners list
    report_rows: List[Dict] = []
    winners: List[Dict] = []

    for i in range(total_cands):
        r = p1_by_idx[i]
        if r.get("error"):
            report_rows.append({
                "Family": r["hyp_id"],
                "Candidate": r["label"],
                "Free Params": r["free_params"],
                "Verdict": "ERROR",
                "Failure Reasons": r["error"],
            })
            continue

        wf = r["wf"]
        st_f = r["stats"]
        g1_ok = g1_map[i]
        g2_ok, n_med, n_rat = g2_map[i]
        g4_ok, dsr_prob, obs_sr_ann, sr0_ann = g4_map[i]

        # Interpret Gate 3 results
        if i in p3_evaluated_set:
            t_map = p3_by_idx.get(i, {})
            is_monthly = is_haa_mode(cand_items[i]["cfg"].get("engine_mode", ENGINE_MODES[0]))
            if is_monthly:
                off_vals = [v for k, v in t_map.items() if k.startswith("off_")]
                me_u = t_map.get("off_0", r["upi"])
                if off_vals and np.isfinite(me_u) and me_u > 0:
                    tl_med = round(float(np.median(off_vals)), 2)
                    tl_min = round(float(np.min(off_vals)), 2)
                    tl_gap = round(float(me_u - tl_med), 2)
                    g3_ok = bool(tl_med >= 0.80 * me_u and tl_min >= 0.50)
                else:
                    tl_med, tl_min, tl_gap, g3_ok = np.nan, np.nan, np.nan, False
            else:
                u1 = t_map.get("del_1", r["upi"])
                u2 = t_map.get("del_2", np.nan)
                u3 = t_map.get("del_3", np.nan)
                u_sl = t_map.get("slip_2x", u1)
                tl_med = round(float(u2), 2) if np.isfinite(u2) else np.nan
                d_list = [v for v in (u1, u2, u3, u_sl) if np.isfinite(v)]
                tl_min = round(float(min(d_list)), 2) if d_list else np.nan
                tl_gap = round(float(u1 - u2), 2) if (np.isfinite(u1) and np.isfinite(u2)) else np.nan
                g3_ok = bool(
                    np.isfinite(u1) and u1 > 0.0
                    and np.isfinite(u2) and u2 >= 0.85 * u1
                    and np.isfinite(u3) and u3 >= 0.70 * u1
                    and np.isfinite(u_sl) and u_sl >= 0.80 * u1
                )
            g3_lbl = "PASS" if g3_ok else "FAIL"
        else:
            tl_med, tl_min, tl_gap = np.nan, np.nan, np.nan
            g3_ok = False
            g3_lbl = "SKIP"

        fails: List[str] = []
        if not g1_ok:
            fails.append(f"G1:WF-OOS(UPI={wf['wf_oos_upi']:.2f},Pos={wf['wf_pos_excess_pct']:.0f}%,Sw={r['switches_yr']:.1f},DD={st_f['max_drawdown']*100:.1f}%)")
        if not g4_ok:
            fails.append(f"G4:DSR({dsr_prob:.2f}<{min_dsr:.2f})")
        if not g2_ok and (run_all_gates or (g1_ok and g4_ok)):
            nr_s = f"{n_rat:.2f}" if np.isfinite(n_rat) else "N/A"
            fails.append(f"G2:Plateau(Ratio={nr_s})")
        if (i in p3_evaluated_set) and (not g3_ok):
            fails.append(f"G3:TimingLuck(Med={tl_med},Min={tl_min})")

        passed_all = bool(g1_ok and g2_ok and g3_ok and g4_ok)
        verdict = "WORTH INVESTIGATING" if passed_all else "REJECTED"

        row_out = {
            "Family": r["hyp_id"],
            "Candidate": r["label"],
            "Window": f"{r['start_date'][:4]}-{r['end_date'][:4]}",
            "Free Params": r["free_params"],
            "Full CAGR (%)": round(float(st_f["cagr"]) * 100.0, 2),
            "Full Max DD (%)": round(float(st_f["max_drawdown"]) * 100.0, 2),
            "Full UPI": round(r["upi"], 2),
            "WF OOS UPI": round(wf["wf_oos_upi"], 2) if np.isfinite(wf["wf_oos_upi"]) else np.nan,
            "WF Pos Folds (%)": round(wf["wf_pos_excess_pct"], 0),
            "Neighbor Med UPI": round(n_med, 2) if np.isfinite(n_med) else np.nan,
            "Plateau Ratio": round(n_rat, 2) if np.isfinite(n_rat) else np.nan,
            "Timing Med UPI": tl_med,
            "Timing Min UPI": tl_min,
            "Luck Gap": tl_gap,
            "Sharpe": round(obs_sr_ann, 2),
            "DSR Haircut SR": round(sr0_ann, 2),
            "DSR Prob": round(dsr_prob, 3),
            "Switches/Yr": round(r["switches_yr"], 2),
            "Gate1_WF": "PASS" if g1_ok else "FAIL",
            "Gate2_Plateau": "PASS" if g2_ok else ("SKIP" if (not run_all_gates and not (g1_ok and g4_ok) and r.get("coord") is None) else "FAIL"),
            "Gate3_Timing": g3_lbl,
            "Gate4_DSR": "PASS" if g4_ok else "FAIL",
            "Verdict": verdict,
            "Failure Reasons": "None (Passed All 4 Gates)" if passed_all else " | ".join(fails),
            "Trials Penalized": total_trials_for_dsr,
        }
        report_rows.append(row_out)

        if passed_all:
            winners.append({
                "label": r["label"],
                "family": r["hyp_id"],
                "metrics": {k: v for k, v in row_out.items() if k not in ("Failure Reasons",)},
                "strategy_config": cand_items[i]["cfg"],
            })

    out_df = pd.DataFrame(report_rows)
    if not out_df.empty and "Full UPI" in out_df.columns:
        out_df["_pass_rank"] = (out_df["Verdict"] == "WORTH INVESTIGATING").astype(int)
        out_df = (
            out_df.sort_values(by=["_pass_rank", "WF OOS UPI", "Full UPI"], ascending=[False, False, False])
            .drop(columns=["_pass_rank"])
            .reset_index(drop=True)
        )
    winners.sort(key=lambda w: (w["metrics"].get("WF OOS UPI", 0.0), w["metrics"].get("Full UPI", 0.0)), reverse=True)
    return out_df, winners


def run_hypothesis_robustness_audit(
    prices_df: pd.DataFrame,
    cfg: Dict,
    hypothesis_ids: Optional[List[str]] = None,
    min_dsr: float = 0.90,
    min_wf_upi: float = 0.75,
    min_neighbor_ratio: float = 0.85,
    n_workers: int = 1,
    show_progress: bool = True,
    run_all_gates: bool = False,
    prior_trials: int = 0,
    rf_annual: float = 0.03,
    allow_in_cloud_test: bool = False,
) -> pd.DataFrame:
    """Run the 4-gate audit across the 6 structured hypothesis families (multi-core + progress bar)."""
    if is_cloud_mode() and not allow_in_cloud_test:
        raise RuntimeError(
            "Hypothesis-Driven Robustness Auditor is strictly local-only and disabled on Streamlit Cloud. "
            "Run `python optimizer.py --mode audit` on your desktop."
        )
    hypotheses = _build_research_hypotheses(cfg, hypothesis_ids)
    flat_items: List[Dict] = []
    for h in hypotheses:
        for c in h["candidates"]:
            flat_items.append({
                "hyp_id": h["id"],
                "label": c["label"],
                "free_params": h["free_params"],
                "coord": c["coord"],
                "cfg": c["cfg"],
            })
    rep_df, _ = _run_four_gate_parallel_audit(
        prices_df=prices_df,
        cand_items=flat_items,
        n_workers=n_workers,
        min_dsr=min_dsr,
        min_wf_upi=min_wf_upi,
        min_neighbor_ratio=min_neighbor_ratio,
        prior_trials=prior_trials,
        run_all_gates=run_all_gates,
        show_progress=show_progress,
        rf_annual=rf_annual,
    )
    return rep_df


def run_compositional_discovery_audit(
    prices_df: pd.DataFrame,
    budget: int = 240,
    family: str = "all",
    seed: int = 42,
    n_workers: int = 1,
    min_dsr: float = 0.90,
    min_wf_upi: float = 0.75,
    min_neighbor_ratio: float = 0.85,
    max_switches_yr: float = 12.0,
    max_dd_floor_pct: float = -55.0,
    prior_trials: int = 0,
    run_all_gates: bool = False,
    show_progress: bool = True,
    rf_annual: float = 0.03,
    allow_in_cloud_test: bool = False,
) -> Tuple[pd.DataFrame, List[Dict]]:
    """
    Open-ended Compositional Strategy Discovery gated by all 4 mandatory anti-overfitting tests.
    Samples novel daily & monthly strategies from modular building blocks, runs across all CPU cores
    with a live progress bar, and penalizes Gate 4 DSR by total_trials + prior_trials.
    """
    if is_cloud_mode() and not allow_in_cloud_test:
        raise RuntimeError(
            "Compositional Strategy Discovery is strictly local-only and disabled on Streamlit Cloud. "
            "Run `python optimizer.py --mode discover` on your desktop."
        )
    avail_t = {c for c in prices_df.columns if not prices_df[c].dropna().empty}
    cand_items = _build_compositional_candidates(
        available_tickers=avail_t,
        budget=budget,
        family=family,
        seed=seed,
    )
    return _run_four_gate_parallel_audit(
        prices_df=prices_df,
        cand_items=cand_items,
        n_workers=n_workers,
        min_dsr=min_dsr,
        min_wf_upi=min_wf_upi,
        min_neighbor_ratio=min_neighbor_ratio,
        max_switches_yr=max_switches_yr,
        max_dd_floor_pct=max_dd_floor_pct,
        prior_trials=prior_trials,
        run_all_gates=run_all_gates,
        show_progress=show_progress,
        rf_annual=rf_annual,
    )


# =============================================================================
# UPGRADE 6B: LOCAL-ONLY MULTI-CORE META-PORTFOLIO SYNERGY & ROBUSTNESS AUDITOR
# Four Meta-Specific Anti-Overfitting Gates:
#   Meta-Gate 1: Walk-Forward OOS Synergy (Blended WF OOS UPI beats weighted sleeves)
#   Meta-Gate 2: Weight (+/-10%) & Meta-Rebalance (Quarterly/Monthly/Drift) Plateau
#   Meta-Gate 3: Stress-Day Diversification (Low SPY-Down >1% Corr + Max DD Reduction)
#   Meta-Gate 4: Cumulative Deflated Sharpe Ratio (Prior Discovery + All Meta Trials)
# =============================================================================
_WORKER_META_NAVS: Dict[str, pd.Series] = {}
_WORKER_META_SPY_RET: Optional[pd.Series] = None
_WORKER_META_DEF_ETFS: Dict[str, Set[str]] = {}


def _init_meta_blend_worker(
    navs_map: Dict[str, pd.Series],
    spy_ret: Optional[pd.Series],
    def_etfs_map: Dict[str, Set[str]],
    rf_annual: float,
) -> None:
    """Initialize meta-blend worker process once with precomputed sleeve NAVs."""
    global _WORKER_META_NAVS, _WORKER_META_SPY_RET, _WORKER_META_DEF_ETFS, _WORKER_RF_ANNUAL
    for env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[env_k] = "1"
    _WORKER_META_NAVS = navs_map
    _WORKER_META_SPY_RET = spy_ret
    _WORKER_META_DEF_ETFS = def_etfs_map
    _WORKER_RF_ANNUAL = float(rf_annual)


def _classify_sleeve_archetype(strat_cfg: Dict) -> str:
    em = str(strat_cfg.get("engine_mode", ENGINE_MODES[0]))
    if is_haa_mode(em):
        return "monthly_rotation"
    if em == "Trend-Only SMA / Dual-SMA Switch":
        return "trend_sma"
    return "vol_switch"


def _extract_defensive_etfs(strat_cfg: Dict) -> Set[str]:
    em = str(strat_cfg.get("engine_mode", ENGINE_MODES[0]))
    out: Set[str] = set()
    if is_hgsa_mode(em):
        h = strat_cfg.get("hgsa", {}) or {}
        for grp in ("safe_primary", "safe_rate_shock"):
            for r in h.get(grp, []):
                t = str(r.get("ticker", "")).strip().upper()
                if t and float(r.get("weight", 0.0)) > 0:
                    out.add(t)
        return out
    if is_haa_mode(em):
        haa = strat_cfg.get("haa", {}) or {}
        for r in haa.get("defensive_universe", []):
            t = str(r.get("ticker", "")).strip().upper()
            if t:
                out.add(t)
        if float(haa.get("cash_floor_pct", 0.0)) > 0.0:
            cf = str(haa.get("cash_floor_ticker", "")).strip().upper()
            if cf:
                out.add(cf)
        if bool(haa.get("use_ief_shy_veto", False)):
            fb = str(haa.get("ief_shy_veto_fallback", "")).strip().upper()
            if fb:
                out.add(fb)
        return out

    alloc = strat_cfg.get("allocations", {}) or {}
    for r in alloc.get("Safe Assets", []):
        t = str(r.get("ticker", "")).strip().upper()
        if t and float(r.get("weight", 0.0)) > 0:
            out.add(t)
    sig = strat_cfg.get("signals", {}) or {}
    if bool(sig.get("use_ief_shy_router", False)):
        fb = str(sig.get("ief_shy_fallback_spec", "")).strip().upper()
        for tok in fb.replace("%", " ").replace(",", " ").split():
            if tok.isalpha() and len(tok) <= 6:
                out.add(tok)
    return out


def _extract_winner_dedup_bucket(w_item: Dict) -> Tuple[str, str]:
    sc = w_item.get("strategy_config", {})
    arch = _classify_sleeve_archetype(sc)
    if arch == "monthly_rotation":
        fam = str(w_item.get("family", "monthly"))
        haa = sc.get("haa", {}) or {}
        cc = str(haa.get("credit_canary_mode", "Off")).split(" ")[0]
        return arch, f"{fam}|{cc}|{haa.get('weighting_method', 'EW')}"
    if is_hgsa_mode(str(sc.get("engine_mode", ""))):
        h = sc.get("hgsa", {}) or {}
        sh_tkrs = ",".join(sorted(str(r.get("ticker", "")).upper() for r in h.get("safe_rate_shock", [])))
        return arch, f"HGSA|{h.get('use_dual_sleeve_gate', True)}|{h.get('equity_weight_mode', '')}|{h.get('def_valve_mode', '')}|{sh_tkrs}"
    alloc = sc.get("allocations", {}) or {}
    ro_tkrs = ",".join(sorted(str(r.get("ticker", "")).upper() for r in alloc.get("Calm Bull", [])))
    return arch, f"{sc.get('engine_mode', '')}|{ro_tkrs}"


def _make_clean_custom_key(label: str, idx: int) -> str:
    clean = "".join(ch.lower() if ch.isalnum() else "_" for ch in str(label))
    clean = "_".join(tok for tok in clean.split("_") if tok)[:26]
    return f"disc_{idx:02d}_{clean}" if clean else f"disc_{idx:02d}"


def _build_meta_audit_pool(
    cfg: Dict,
    winners_file: str = "",
    max_winners: int = 15,
    include_static: bool = True,
) -> Tuple[List[Dict], int]:
    """
    Build a deduplicated, diverse sleeve pool combining:
      1. All built-in core strategies in cfg['strategies']
      2. Up to max_winners diverse 4-gate survivors from discovery_winners.json
      3. Optional static ETF anchors (RSSB, SPY, RSBT, GLDM)
    Returns (pool_list, auto_detected_prior_trials).
    """
    pool: List[Dict] = []
    used_keys: Set[str] = set()
    auto_prior_trials = 0

    # 1. Core strategies from config
    for sk, sc in cfg.get("strategies", {}).items():
        sc_copy = copy.deepcopy(sc)
        pool.append({
            "key": sk,
            "label": str(sc_copy.get("name", sk)),
            "is_core": True,
            "is_static": False,
            "archetype": _classify_sleeve_archetype(sc_copy),
            "def_etfs": _extract_defensive_etfs(sc_copy),
            "strategy_config": sc_copy,
        })
        used_keys.add(sk)

    # 2. Discovered winners from JSON (deduplicated across buckets & capped at max_winners)
    w_path = str(winners_file or "").strip()
    if w_path and os.path.exists(w_path) and int(max_winners) > 0:
        try:
            with open(w_path, "r", encoding="utf-8") as f:
                raw_winners = json.load(f)
            if isinstance(raw_winners, list):
                for item in raw_winners:
                    tp = item.get("metrics", {}).get("Trials Penalized", 0)
                    if isinstance(tp, (int, float)) and int(tp) > auto_prior_trials:
                        auto_prior_trials = int(tp)

                # Sort by WF OOS UPI then Full UPI descending
                sorted_w = sorted(
                    [w for w in raw_winners if isinstance(w, dict) and isinstance(w.get("strategy_config"), dict)],
                    key=lambda w: (
                        float(w.get("metrics", {}).get("WF OOS UPI", 0.0) or 0.0),
                        float(w.get("metrics", {}).get("Full UPI", 0.0) or 0.0),
                    ),
                    reverse=True,
                )

                # Two-pass selection: first take top 1 per structural bucket for diversity, then fill up to max_winners
                picked: List[Dict] = []
                bucket_counts: Dict[Tuple[str, str], int] = {}
                for max_per_bucket in (1, 2):
                    for w in sorted_w:
                        if len(picked) >= int(max_winners):
                            break
                        if w in picked:
                            continue
                        b_key = _extract_winner_dedup_bucket(w)
                        if bucket_counts.get(b_key, 0) < max_per_bucket:
                            picked.append(w)
                            bucket_counts[b_key] = bucket_counts.get(b_key, 0) + 1
                    if len(picked) >= int(max_winners):
                        break

                for idx_w, w in enumerate(picked, start=1):
                    sc_w = copy.deepcopy(w["strategy_config"])
                    lbl = str(w.get("label") or sc_w.get("name") or f"Discovered #{idx_w}")
                    sc_w["name"] = lbl
                    ck = _make_clean_custom_key(lbl, idx_w)
                    while ck in used_keys:
                        ck = ck + "_x"
                    used_keys.add(ck)
                    pool.append({
                        "key": ck,
                        "label": lbl,
                        "is_core": False,
                        "is_static": False,
                        "archetype": _classify_sleeve_archetype(sc_w),
                        "def_etfs": _extract_defensive_etfs(sc_w),
                        "strategy_config": sc_w,
                    })
        except Exception as exc:
            print(f"Warning: could not read winners file {w_path}: {exc}")

    # 3. Static ETF anchors
    if include_static:
        for st_tkr, def_set in [
            ("RSSB", {"RSSB", "IEF"}),
            ("SPY", {"SPY"}),
            ("RSBT", {"RSBT"}),
            ("GLDM", {"GLDM"}),
        ]:
            sk = f"STATIC:{st_tkr}"
            pool.append({
                "key": sk,
                "label": f"Static: {st_tkr}",
                "is_core": False,
                "is_static": True,
                "archetype": "static_etf",
                "def_etfs": set(def_set),
                "static_ticker": st_tkr,
                "strategy_config": None,
            })

    return pool, auto_prior_trials


def _worker_eval_meta_sleeve(sleeve: Dict) -> Dict:
    """Phase 1 worker: compute full-history daily Unit NAV once for a single sleeve."""
    key = sleeve["key"]
    lbl = sleeve["label"]
    if sleeve.get("is_static"):
        tkr = sleeve["static_ticker"]
        if _WORKER_PRICES_DF is None or tkr not in _WORKER_PRICES_DF.columns:
            return {"key": key, "label": lbl, "error": f"Missing static ticker {tkr}"}
        s = _WORKER_PRICES_DF[tkr].dropna().astype(float)
        if len(s) < 60:
            return {"key": key, "label": lbl, "error": f"Short history for {tkr}"}
        nav = (s / float(s.iloc[0])).rename(key)
        st_f = compute_performance_stats(nav, rf_annual=_WORKER_RF_ANNUAL)
        wf = _evaluate_rolling_walk_forward(nav, fold_years=3, min_train_years=5, rf_annual=_WORKER_RF_ANNUAL)
        return {
            "key": key,
            "label": lbl,
            "error": None,
            "nav": nav,
            "stats": st_f,
            "wf_upi": float(wf.get("wf_oos_upi", np.nan)),
            "switches_yr": 0.0,
        }

    sc = copy.deepcopy(sleeve["strategy_config"])
    sc["backtest"]["starting_value"] = 10000.0
    sc["backtest"]["start_date"] = "1985-01-01"
    sc["backtest"]["recurring_cashflow"] = 0.0
    sc["backtest"]["one_time_cashflows"] = []
    res = run_backtest(_WORKER_PRICES_DF, sc, rf_annual=_WORKER_RF_ANNUAL, include_sleeves=False)
    if res.get("error"):
        return {"key": key, "label": lbl, "error": res["error"]}

    eq = res["equity_df"]
    nav = (eq["Unit NAV"] / float(eq["Unit NAV"].iloc[0])).dropna().astype(float).rename(key)
    if len(nav) < 60:
        return {"key": key, "label": lbl, "error": "Insufficient overlapping NAV history"}
    wf = _evaluate_rolling_walk_forward(nav, fold_years=3, min_train_years=5, rf_annual=_WORKER_RF_ANNUAL)
    return {
        "key": key,
        "label": lbl,
        "error": None,
        "nav": nav,
        "stats": res["strategy_stats"],
        "wf_upi": float(wf.get("wf_oos_upi", np.nan)),
        "switches_yr": float(res.get("switches_per_year", 0.0)),
    }


def _simulate_meta_blend_fast(
    rets_mat: np.ndarray,
    day_deltas: np.ndarray,
    month_changes: np.ndarray,
    weights: np.ndarray,
    reb_policy: str,
    cost_rate: float = 0.0005,
) -> Tuple[np.ndarray, int]:
    """
    Fast pure-NumPy daily meta-portfolio simulator with realistic sleeve-level rebalancing.
    Matches engine.run_meta_portfolio_backtest() rebalancing and friction rules.
    """
    n, k = rets_mat.shape
    nav = np.ones(n, dtype=np.float64)
    cur_w = weights.astype(np.float64).copy()
    days_since = 0
    rebal_cnt = 0

    is_q = reb_policy == "Quarterly (90-Day)"
    is_m = reb_policy == "Monthly (Month-End)"
    is_d5 = reb_policy == "5% Sleeve Drift Band"
    is_d10 = reb_policy == "10% Sleeve Drift Band"

    for i in range(1, n):
        r_row = rets_mat[i]
        day_ret = float(np.dot(cur_w, r_row))
        nav[i] = max(1e-9, nav[i - 1] * (1.0 + day_ret))
        denom = 1.0 + day_ret
        if denom > 0.0:
            cur_w = (cur_w * (1.0 + r_row)) / denom

        days_since += int(day_deltas[i])
        do_reb = False
        if is_q:
            do_reb = days_since >= 90
        elif is_m:
            do_reb = bool(month_changes[i])
        elif is_d5:
            do_reb = float(np.max(np.abs(cur_w - weights))) >= 0.05
        elif is_d10:
            do_reb = float(np.max(np.abs(cur_w - weights))) >= 0.10

        if do_reb:
            t_over = float(np.sum(np.abs(weights - cur_w)))
            if t_over > 1e-4:
                nav[i] *= max(0.0, 1.0 - t_over * cost_rate)
                cur_w = weights.copy()
                days_since = 0
                rebal_cnt += 1

    return nav, rebal_cnt


def _generate_meta_blend_specs(
    pool: List[Dict],
    valid_keys: Set[str],
    sleeve_wf_map: Dict[str, float],
    anchor: str = "all-core",
    n_sleeves: int = 2,
    allow_same_family: bool = False,
    max_blends: int = 1500,
) -> List[Tuple[List[str], List[float], str]]:
    """
    Generate coarse, non-curve-fit 2-sleeve or 3-sleeve meta-blend candidates.
    Enforces cross-family diversity by default and caps combinatorial explosion.
    Returns list of (sleeve_keys, weights_pct, anchor_tag).
    """
    by_key = {p["key"]: p for p in pool if p["key"] in valid_keys}
    valid_pool = [p for p in pool if p["key"] in valid_keys]
    if len(valid_pool) < 2:
        return []

    k_sleeves = 3 if int(n_sleeves) >= 3 else 2

    # Resolve anchor keys
    anchor_str = str(anchor or "all-core").strip()
    if anchor_str.lower() == "none":
        anchor_keys: List[str] = []
    elif anchor_str.lower() == "all-core":
        anchor_keys = [p["key"] for p in valid_pool if p["is_core"]]
    else:
        matched = None
        for p in valid_pool:
            if p["key"].lower() == anchor_str.lower() or p["label"].lower() == anchor_str.lower():
                matched = p["key"]
                break
        if matched is None:
            raise ValueError(
                f"Anchor '{anchor_str}' not found in sleeve pool. Valid core keys: "
                + ", ".join(p["key"] for p in valid_pool if p["is_core"])
            )
        anchor_keys = [matched]

    specs: List[Tuple[List[str], List[float], str]] = []
    seen_canonical: Set[Tuple[Tuple[str, float], ...]] = set()

    def _add_spec(keys: List[str], wts: List[float], a_tag: str) -> None:
        if len(set(keys)) != len(keys):
            return
        if not allow_same_family:
            archs = {by_key[k]["archetype"] for k in keys}
            if len(archs) < 2:
                return
        canon = tuple(sorted((k, round(float(w), 1)) for k, w in zip(keys, wts)))
        if canon in seen_canonical:
            return
        seen_canonical.add(canon)
        specs.append((list(keys), list(wts), a_tag))

    # Rank companion sleeves by standalone WF OOS UPI for smart capping on 3-sleeve triples
    ranked_all = sorted(
        valid_pool,
        key=lambda p: (
            1 if p["is_core"] else 0,
            float(sleeve_wf_map.get(p["key"], -99.0)) if np.isfinite(sleeve_wf_map.get(p["key"], np.nan)) else -99.0,
        ),
        reverse=True,
    )

    if k_sleeves == 2:
        if anchor_keys:
            coarse_2 = [(70.0, 30.0), (60.0, 40.0), (50.0, 50.0), (40.0, 60.0)]
            for ak in anchor_keys:
                for comp in valid_pool:
                    if comp["key"] == ak:
                        continue
                    for w1, w2 in coarse_2:
                        _add_spec([ak, comp["key"]], [w1, w2], ak)
        else:
            coarse_2_sym = [(50.0, 50.0), (60.0, 40.0), (40.0, 60.0), (70.0, 30.0), (30.0, 70.0)]
            for p1, p2 in itertools.combinations(valid_pool, 2):
                for w1, w2 in coarse_2_sym:
                    _add_spec([p1["key"], p2["key"]], [w1, w2], "unanchored")
    else:
        # 3-sleeve coarse splits
        coarse_3 = [(50.0, 25.0, 25.0), (40.0, 30.0, 30.0), (34.0, 33.0, 33.0)]
        if anchor_keys:
            # Cap companion pool to top 16 diverse sleeves when testing multiple anchors
            comp_cap = 18 if len(anchor_keys) == 1 else 12
            top_comps = ranked_all[:comp_cap]
            for ak in anchor_keys:
                cands = [p["key"] for p in top_comps if p["key"] != ak]
                for c1, c2 in itertools.combinations(cands, 2):
                    for w1, w2, w3 in coarse_3:
                        _add_spec([ak, c1, c2], [w1, w2, w3], ak)
        else:
            top_pool = [p["key"] for p in ranked_all[:14]]
            for c1, c2, c3 in itertools.combinations(top_pool, 3):
                for w1, w2, w3 in coarse_3:
                    _add_spec([c1, c2, c3], [w1, w2, w3], "unanchored")

    if len(specs) > int(max_blends):
        # Deterministic subsample preserving anchor coverage
        rng = random.Random(42)
        specs = rng.sample(specs, int(max_blends))
    return specs


def _worker_eval_meta_blend(item: Tuple[int, List[str], List[float], str, float]) -> Dict:
    """
    Phase 2 worker: simulate one coarse meta-blend + Gate 1 (WF-OOS Synergy),
    Gate 2 (+/-10% weight & Quarterly/Monthly/5%-Drift rebalance plateau),
    Gate 3 (Stress-Day SPY<-1% correlation & defensive ETF overlap), and return moments for Gate 4 DSR.
    """
    idx, keys, weights_pct, anchor_tag, cost_rate = item
    navs = [_WORKER_META_NAVS[k] for k in keys]
    common_idx = navs[0].index
    for s in navs[1:]:
        common_idx = common_idx.intersection(s.index)

    if len(common_idx) < 252 * 8:
        return {"idx": idx, "error": "Overlap shorter than 8 years (need 5y warmup + 3y WF OOS)"}

    # Build aligned return matrix
    aligned_cols = []
    for s in navs:
        sub = s.loc[common_idx]
        aligned_cols.append((sub / float(sub.iloc[0])).to_numpy(dtype=np.float64))
    nav_mat = np.column_stack(aligned_cols)
    rets_mat = np.zeros_like(nav_mat)
    rets_mat[1:] = (nav_mat[1:] / nav_mat[:-1]) - 1.0

    # Precompute calendar-day deltas and month transitions once for all perturbations
    dt_ns = common_idx.asi8
    day_deltas = np.zeros(len(common_idx), dtype=np.int32)
    day_deltas[1:] = np.maximum(1, np.round((dt_ns[1:] - dt_ns[:-1]) / 86400e9).astype(np.int32))
    months = common_idx.month.to_numpy()
    years = common_idx.year.to_numpy()
    month_changes = np.zeros(len(common_idx), dtype=bool)
    month_changes[1:] = (months[1:] != months[:-1]) | (years[1:] != years[:-1])

    w_arr = np.asarray(weights_pct, dtype=np.float64)
    w_arr = w_arr / float(np.sum(w_arr))

    # Primary blend: Quarterly (90-Day) meta-rebalancing
    blend_nav_arr, reb_cnt = _simulate_meta_blend_fast(
        rets_mat, day_deltas, month_changes, w_arr, "Quarterly (90-Day)", cost_rate
    )
    blend_nav = pd.Series(blend_nav_arr, index=common_idx)
    st_blend = compute_performance_stats(blend_nav, rf_annual=_WORKER_RF_ANNUAL)
    wf_blend = _evaluate_rolling_walk_forward(blend_nav, fold_years=3, min_train_years=5, rf_annual=_WORKER_RF_ANNUAL)

    # Exact aligned standalone stats & WF OOS UPIs on the SAME common_idx
    w_avg_full_upi = 0.0
    w_avg_wf_upi = 0.0
    w_avg_dd_mag = 0.0
    best_standalone_wf = -1e9
    for j in range(len(keys)):
        s_nav_j = pd.Series(nav_mat[:, j], index=common_idx)
        st_j = compute_performance_stats(s_nav_j, rf_annual=_WORKER_RF_ANNUAL)
        wf_j = _evaluate_rolling_walk_forward(s_nav_j, fold_years=3, min_train_years=5, rf_annual=_WORKER_RF_ANNUAL)
        wj = float(w_arr[j])
        w_avg_full_upi += wj * float(st_j["upi"])
        wf_u_j = float(wf_j.get("wf_oos_upi", np.nan))
        if np.isfinite(wf_u_j):
            w_avg_wf_upi += wj * wf_u_j
            if wf_u_j > best_standalone_wf:
                best_standalone_wf = wf_u_j
        w_avg_dd_mag += wj * abs(float(st_j["max_drawdown"])) * 100.0

    blend_dd_mag = abs(float(st_blend["max_drawdown"])) * 100.0
    dd_saved_pts = w_avg_dd_mag - blend_dd_mag
    wf_upi_blend = float(wf_blend.get("wf_oos_upi", np.nan))
    wf_upi_lift = (wf_upi_blend - w_avg_wf_upi) if np.isfinite(wf_upi_blend) else np.nan
    full_upi_blend = float(st_blend["upi"])
    full_upi_lift = full_upi_blend - w_avg_full_upi

    # Gate 2: Weight (+/-10%) & Meta-Rebalance Policy Plateau Probes
    probe_upis: List[float] = []
    # (a) Alternative meta-rebalance policies at the same weights
    for alt_pol in ("Monthly (Month-End)", "5% Sleeve Drift Band"):
        p_nav, _ = _simulate_meta_blend_fast(rets_mat, day_deltas, month_changes, w_arr, alt_pol, cost_rate)
        p_st = compute_performance_stats(pd.Series(p_nav, index=common_idx), rf_annual=_WORKER_RF_ANNUAL)
        probe_upis.append(float(p_st["upi"]))

    # (b) +/-10% weight perturbations across every pair of sleeves (keeping each sleeve >= 10%)
    k_len = len(keys)
    for a_i in range(k_len):
        for b_i in range(a_i + 1, k_len):
            for delta in (-0.10, 0.10):
                wp = w_arr.copy()
                wp[a_i] += delta
                wp[b_i] -= delta
                if float(np.min(wp)) >= 0.099:
                    p_nav, _ = _simulate_meta_blend_fast(rets_mat, day_deltas, month_changes, wp, "Quarterly (90-Day)", cost_rate)
                    p_st = compute_performance_stats(pd.Series(p_nav, index=common_idx), rf_annual=_WORKER_RF_ANNUAL)
                    probe_upis.append(float(p_st["upi"]))

    if probe_upis and full_upi_blend > 0:
        nbr_med = float(np.median(probe_upis))
        nbr_min = float(np.min(probe_upis))
        plateau_ratio = nbr_med / full_upi_blend
        min_ratio = nbr_min / full_upi_blend
    else:
        nbr_med, nbr_min, plateau_ratio, min_ratio = np.nan, np.nan, np.nan, np.nan

    # Gate 3: Pairwise All-Days vs. Stress-Days (SPY down > 1%) Correlation + Defensive ETF Overlap
    r_valid = rets_mat[1:]
    c_all = np.corrcoef(r_valid, rowvar=False)
    off_all = [float(c_all[a, b]) for a in range(k_len) for b in range(a + 1, k_len) if np.isfinite(c_all[a, b])]
    avg_corr_all = float(np.mean(off_all)) if off_all else np.nan

    avg_corr_stress = np.nan
    stress_days = 0
    if _WORKER_META_SPY_RET is not None:
        spy_aligned = _WORKER_META_SPY_RET.reindex(common_idx).fillna(0.0).to_numpy(dtype=np.float64)[1:]
        s_mask = spy_aligned < -0.01
        stress_days = int(np.sum(s_mask))
        if stress_days >= 15:
            c_str = np.corrcoef(r_valid[s_mask], rowvar=False)
            off_str = [float(c_str[a, b]) for a in range(k_len) for b in range(a + 1, k_len) if np.isfinite(c_str[a, b])]
            avg_corr_stress = float(np.mean(off_str)) if off_str else np.nan

    # Defensive ETF Jaccard overlap across sleeves
    def_jaccards: List[float] = []
    for a in range(k_len):
        sa = _WORKER_META_DEF_ETFS.get(keys[a], set())
        for b in range(a + 1, k_len):
            sb = _WORKER_META_DEF_ETFS.get(keys[b], set())
            u_len = len(sa | sb)
            def_jaccards.append((len(sa & sb) / float(u_len)) * 100.0 if u_len > 0 else 0.0)
    def_overlap_pct = float(np.mean(def_jaccards)) if def_jaccards else 0.0

    # Daily excess return moments for Gate 4 Cumulative DSR
    b_rets = (blend_nav_arr[1:] / blend_nav_arr[:-1]) - 1.0
    rf_d = (1.0 + _WORKER_RF_ANNUAL) ** (1.0 / 252.0) - 1.0
    ex = b_rets - rf_d
    t_obs = len(ex)
    sd = float(np.std(ex, ddof=1)) if t_obs > 5 else 0.0
    if sd > 1e-12:
        sr_d = float(np.mean(ex) / sd)
        z = (ex - float(np.mean(ex))) / sd
        skew = float(np.mean(z ** 3))
        kurt = float(np.mean(z ** 4))
    else:
        sr_d, skew, kurt = 0.0, 0.0, 3.0

    return {
        "idx": idx,
        "error": None,
        "keys": keys,
        "weights_pct": weights_pct,
        "anchor_tag": anchor_tag,
        "start_date": common_idx[0].strftime("%Y-%m-%d"),
        "end_date": common_idx[-1].strftime("%Y-%m-%d"),
        "t_obs": t_obs,
        "sr_d": sr_d,
        "skew": skew,
        "kurt": kurt,
        "cagr_pct": float(st_blend["cagr"]) * 100.0,
        "max_dd_pct": float(st_blend["max_drawdown"]) * 100.0,
        "full_upi": full_upi_blend,
        "full_upi_lift": full_upi_lift,
        "wf_oos_upi": wf_upi_blend,
        "wf_upi_lift": wf_upi_lift,
        "wf_vs_best_sleeve": (wf_upi_blend - best_standalone_wf) if (np.isfinite(wf_upi_blend) and best_standalone_wf > -1e8) else np.nan,
        "wf_pos_folds_pct": float(wf_blend.get("wf_pos_excess_pct", 0.0)),
        "wf_folds": int(wf_blend.get("wf_folds", 0)),
        "dd_saved_pts": dd_saved_pts,
        "nbr_med_upi": nbr_med,
        "nbr_min_upi": nbr_min,
        "plateau_ratio": plateau_ratio,
        "min_ratio": min_ratio,
        "avg_corr_all": avg_corr_all,
        "avg_corr_stress": avg_corr_stress,
        "stress_days": stress_days,
        "def_overlap_pct": def_overlap_pct,
        "meta_rebal_events": reb_cnt,
    }


def run_meta_portfolio_robustness_audit(
    prices_df: pd.DataFrame,
    cfg: Dict,
    winners_file: str = "",
    anchor: str = "all-core",
    n_sleeves: int = 2,
    max_winners: int = 15,
    include_static: bool = True,
    allow_same_family: bool = False,
    max_blends: int = 1500,
    n_workers: int = 1,
    min_wf_upi: float = 1.00,
    min_synergy: float = 0.05,
    min_plateau: float = 0.90,
    max_stress_corr: float = 0.65,
    min_dd_saved: float = 1.0,
    min_dsr: float = 0.95,
    max_dd_floor_pct: float = -45.0,
    prior_trials: int = 0,
    trading_cost_pct: float = 0.05,
    show_progress: bool = True,
    rf_annual: float = 0.03,
    allow_in_cloud_test: bool = False,
) -> Tuple[pd.DataFrame, List[Dict]]:
    """
    Upgrade 6B: Local-Only Multi-Core Meta-Portfolio Synergy & Robustness Auditor.
    Evaluates all sleeves once across all CPU cores, then audits coarse non-curve-fit blends
    through 4 meta-specific anti-overfitting gates with cumulative DSR multiple-testing accounting.
    """
    if is_cloud_mode() and not allow_in_cloud_test:
        raise RuntimeError(
            "Meta-Portfolio Robustness Auditor is strictly local-only and disabled on Streamlit Cloud. "
            "Run `python optimizer.py --mode meta-audit` on your desktop."
        )

    pool, auto_prior = _build_meta_audit_pool(
        cfg=cfg,
        winners_file=winners_file,
        max_winners=max_winners,
        include_static=include_static,
    )
    if len(pool) < 2:
        return pd.DataFrame(), []

    workers = max(1, min(int(n_workers), os.cpu_count() or int(n_workers)))
    by_key = {p["key"]: p for p in pool}

    # -------------------------------------------------------------------------
    # PHASE 1: Evaluate every unique sleeve's daily NAV once across all CPU cores
    # -------------------------------------------------------------------------
    eff_w1 = min(workers, len(pool))
    pbar1 = _CliProgressBar(total=len(pool), label="[Meta Phase 1/2: Sleeve NAVs]", workers=eff_w1, enabled=show_progress)
    sleeve_results: List[Dict] = []
    if eff_w1 > 1 and len(pool) >= 2:
        with ProcessPoolExecutor(
            max_workers=eff_w1,
            initializer=_init_pool_worker,
            initargs=(prices_df, rf_annual),
        ) as ex:
            futs = [ex.submit(_worker_eval_meta_sleeve, sl) for sl in pool]
            for fut in as_completed(futs):
                sleeve_results.append(fut.result())
                pbar1.update(1)
    else:
        _init_pool_worker(prices_df, rf_annual)
        for sl in pool:
            sleeve_results.append(_worker_eval_meta_sleeve(sl))
            pbar1.update(1)
    pbar1.close()

    navs_map: Dict[str, pd.Series] = {}
    sleeve_wf_map: Dict[str, float] = {}
    def_etfs_map: Dict[str, Set[str]] = {}
    for sr in sleeve_results:
        if not sr.get("error") and "nav" in sr:
            k = sr["key"]
            navs_map[k] = sr["nav"]
            sleeve_wf_map[k] = float(sr.get("wf_upi", np.nan))
            def_etfs_map[k] = by_key[k]["def_etfs"]

    if len(navs_map) < 2:
        return pd.DataFrame(), []

    # Generate coarse meta-blend specifications
    blend_specs = _generate_meta_blend_specs(
        pool=pool,
        valid_keys=set(navs_map.keys()),
        sleeve_wf_map=sleeve_wf_map,
        anchor=anchor,
        n_sleeves=n_sleeves,
        allow_same_family=allow_same_family,
        max_blends=max_blends,
    )
    if not blend_specs:
        return pd.DataFrame(), []

    spy_ret = (
        prices_df["SPY"].dropna().astype(float).pct_change().fillna(0.0)
        if ("SPY" in prices_df.columns and not prices_df["SPY"].dropna().empty)
        else None
    )

    # -------------------------------------------------------------------------
    # PHASE 2: Multi-core Meta-Blend + 4-Gate Synergy & Plateau Evaluation
    # -------------------------------------------------------------------------
    cost_rate = max(0.0, float(trading_cost_pct)) / 100.0
    p2_tasks = [
        (i, keys, wts, a_tag, cost_rate)
        for i, (keys, wts, a_tag) in enumerate(blend_specs)
    ]
    eff_w2 = min(workers, len(p2_tasks))
    pbar2 = _CliProgressBar(total=len(p2_tasks), label="[Meta Phase 2/2: 4-Gate Blends]", workers=eff_w2, enabled=show_progress)
    p2_raw: List[Dict] = []

    if eff_w2 > 1 and len(p2_tasks) >= 4:
        with ProcessPoolExecutor(
            max_workers=eff_w2,
            initializer=_init_meta_blend_worker,
            initargs=(navs_map, spy_ret, def_etfs_map, rf_annual),
        ) as ex:
            futs = [ex.submit(_worker_eval_meta_blend, t) for t in p2_tasks]
            for fut in as_completed(futs):
                p2_raw.append(fut.result())
                pbar2.update(1)
    else:
        _init_meta_blend_worker(navs_map, spy_ret, def_etfs_map, rf_annual)
        for t in p2_tasks:
            p2_raw.append(_worker_eval_meta_blend(t))
            pbar2.update(1)
    pbar2.close()

    # Honest cumulative trials accounting: prior discovery trials + all meta-blends tested
    eff_prior = int(prior_trials) if int(prior_trials) > 0 else int(auto_prior)
    total_trials_dsr = eff_prior + len(p2_tasks)

    all_sr_d = [r["sr_d"] for r in p2_raw if not r.get("error") and np.isfinite(r.get("sr_d", np.nan))]
    sr_trials_std = float(np.std(all_sr_d, ddof=1)) if len(all_sr_d) >= 3 else None

    report_rows: List[Dict] = []
    meta_winners: List[Dict] = []

    for r in p2_raw:
        if r.get("error"):
            continue
        keys = r["keys"]
        wts = r["weights_pct"]
        blend_lbl = " + ".join(f"{w:.0f}% {by_key[k]['label']}" for k, w in zip(keys, wts))
        archs_lbl = " + ".join(by_key[k]["archetype"] for k in keys)

        # Gate 1: Walk-Forward OOS Synergy
        g1_ok = bool(
            r["wf_folds"] >= 3
            and np.isfinite(r["wf_oos_upi"])
            and r["wf_oos_upi"] >= float(min_wf_upi)
            and r["wf_pos_folds_pct"] >= 75.0
            and np.isfinite(r["wf_upi_lift"])
            and r["wf_upi_lift"] >= float(min_synergy)
            and r["max_dd_pct"] >= float(max_dd_floor_pct) - 1e-9
        )

        # Gate 2: Weight (+/-10%) & Meta-Rebalance Plateau Stability
        g2_ok = bool(
            np.isfinite(r["plateau_ratio"])
            and r["plateau_ratio"] >= float(min_plateau)
            and np.isfinite(r["min_ratio"])
            and r["min_ratio"] >= 0.80
        )

        # Gate 3: Stress-Day Diversification & Crisis Correlation
        sc_ok = (not np.isfinite(r["avg_corr_stress"])) or (r["avg_corr_stress"] <= float(max_stress_corr) + 1e-9)
        g3_ok = bool(sc_ok and r["dd_saved_pts"] >= float(min_dd_saved))

        # Gate 4: Cumulative Deflated Sharpe Ratio
        dsr_prob, obs_sr_ann, sr0_ann = _compute_dsr_from_moments(
            sr_hat=r["sr_d"],
            skew=r["skew"],
            kurt=r["kurt"],
            t_obs=r["t_obs"],
            n_trials=total_trials_dsr,
            sr_trials_std=sr_trials_std,
        )
        g4_ok = bool(dsr_prob >= float(min_dsr))

        fails: List[str] = []
        if not g1_ok:
            fails.append(f"MG1:WF-Synergy(UPI={r['wf_oos_upi']:.2f},Lift={r['wf_upi_lift']:+.2f},Pos={r['wf_pos_folds_pct']:.0f}%,DD={r['max_dd_pct']:.1f}%)")
        if not g2_ok:
            pr_s = f"{r['plateau_ratio']:.2f}" if np.isfinite(r["plateau_ratio"]) else "N/A"
            fails.append(f"MG2:WtPlateau(Ratio={pr_s})")
        if not g3_ok:
            sc_s = f"{r['avg_corr_stress']:.2f}" if np.isfinite(r["avg_corr_stress"]) else "N/A"
            fails.append(f"MG3:StressDiv(Corr={sc_s},DDSaved={r['dd_saved_pts']:+.1f}pt)")
        if not g4_ok:
            fails.append(f"MG4:CumDSR({dsr_prob:.3f}<{min_dsr:.2f})")

        passed_all = bool(g1_ok and g2_ok and g3_ok and g4_ok)
        verdict = "WORTH INVESTIGATING" if passed_all else "REJECTED"

        row_out = {
            "Anchor": r["anchor_tag"],
            "Archetypes": archs_lbl,
            "Blend": blend_lbl,
            "Window": f"{r['start_date'][:4]}-{r['end_date'][:4]}",
            "Full CAGR (%)": round(r["cagr_pct"], 2),
            "Full Max DD (%)": round(r["max_dd_pct"], 2),
            "DD Saved (pts)": round(r["dd_saved_pts"], 2),
            "Full UPI": round(r["full_upi"], 2),
            "WF OOS UPI": round(r["wf_oos_upi"], 2) if np.isfinite(r["wf_oos_upi"]) else np.nan,
            "WF UPI Lift": round(r["wf_upi_lift"], 2) if np.isfinite(r["wf_upi_lift"]) else np.nan,
            "WF vs Best Sleeve": round(r["wf_vs_best_sleeve"], 2) if np.isfinite(r["wf_vs_best_sleeve"]) else np.nan,
            "WF Pos Folds (%)": round(r["wf_pos_folds_pct"], 0),
            "Plateau Ratio": round(r["plateau_ratio"], 2) if np.isfinite(r["plateau_ratio"]) else np.nan,
            "Stress Corr": round(r["avg_corr_stress"], 2) if np.isfinite(r["avg_corr_stress"]) else np.nan,
            "All-Days Corr": round(r["avg_corr_all"], 2) if np.isfinite(r["avg_corr_all"]) else np.nan,
            "Def ETF Overlap (%)": round(r["def_overlap_pct"], 0),
            "Sharpe": round(obs_sr_ann, 2),
            "DSR Haircut SR": round(sr0_ann, 2),
            "DSR Prob": round(dsr_prob, 3),
            "Gate1_Synergy": "PASS" if g1_ok else "FAIL",
            "Gate2_Plateau": "PASS" if g2_ok else "FAIL",
            "Gate3_StressDiv": "PASS" if g3_ok else "FAIL",
            "Gate4_CumDSR": "PASS" if g4_ok else "FAIL",
            "Verdict": verdict,
            "Failure Reasons": "None (Passed All 4 Meta-Gates)" if passed_all else " | ".join(fails),
            "Trials Penalized": total_trials_dsr,
        }
        report_rows.append(row_out)

        if passed_all:
            custom_strats: Dict[str, Dict] = {}
            for k in keys:
                info_k = by_key[k]
                if (not info_k["is_core"]) and (not info_k["is_static"]) and info_k.get("strategy_config"):
                    custom_strats[k] = info_k["strategy_config"]
            meta_winners.append({
                "label": blend_lbl,
                "anchor": r["anchor_tag"],
                "archetypes": archs_lbl,
                "metrics": {k: v for k, v in row_out.items() if k not in ("Failure Reasons",)},
                "meta_portfolio": {
                    "sleeves": [
                        {"source": k, "weight": round(float(w), 1)}
                        for k, w in zip(keys, wts)
                    ],
                    "rebalance_policy": "Quarterly (90-Day)",
                    "start_date": r["start_date"],
                    "benchmark_ticker": "SPY",
                    "trading_cost_pct": float(trading_cost_pct),
                },
                "custom_strategies": custom_strats,
            })

    out_df = pd.DataFrame(report_rows)
    if not out_df.empty and "WF OOS UPI" in out_df.columns:
        out_df["_pass_rank"] = (out_df["Verdict"] == "WORTH INVESTIGATING").astype(int)
        out_df = (
            out_df.sort_values(
                by=["_pass_rank", "WF OOS UPI", "WF UPI Lift", "Full UPI"],
                ascending=[False, False, False, False],
            )
            .drop(columns=["_pass_rank"])
            .reset_index(drop=True)
        )
    meta_winners.sort(
        key=lambda m: (
            float(m["metrics"].get("WF OOS UPI", 0.0) or 0.0),
            float(m["metrics"].get("WF UPI Lift", 0.0) or 0.0),
        ),
        reverse=True,
    )
    return out_df, meta_winners


def _print_meta_audit_summary(rep_df: pd.DataFrame, elapsed: float, args) -> None:
    if rep_df.empty:
        print("No valid meta-blends evaluated.")
        return
    passed_df = rep_df[rep_df["Verdict"] == "WORTH INVESTIGATING"]
    rejected_df = rep_df[rep_df["Verdict"] != "WORTH INVESTIGATING"]
    trials_pen = int(rep_df["Trials Penalized"].iloc[0]) if "Trials Penalized" in rep_df.columns else len(rep_df)

    print(
        f"\nCompleted Meta-Portfolio Audit in {elapsed:.1f}s using {args.workers} CPU core(s) | "
        f"Blends Tested: {len(rep_df)} | Cumulative Trials Penalized in DSR: {trials_pen}"
    )
    print(
        f"Meta-Gates: MG1 WF-UPI >= {args.min_wf_upi:.2f} & Lift >= {args.min_synergy:+.2f} | "
        f"MG2 Wt/Rebal Plateau >= {args.min_plateau:.2f} | MG3 Stress Corr <= {args.max_stress_corr:.2f} & DD Saved >= {args.min_dd_saved:.1f}pt | "
        f"MG4 CumDSR >= {args.min_dsr:.2f}"
    )
    print(f"\n=== PASSED ALL 4 META-GATES: WORTH INVESTIGATING ({len(passed_df)}) ===")
    cols_show = [
        "Anchor", "Blend", "Window", "Full CAGR (%)", "Full Max DD (%)",
        "DD Saved (pts)", "WF OOS UPI", "WF UPI Lift", "Stress Corr", "Def ETF Overlap (%)", "DSR Prob",
    ]
    if not passed_df.empty:
        print(passed_df[cols_show].head(25).to_string(index=False))
    else:
        print("None passed all 4 strict Meta-Portfolio anti-overfitting gates.")

    print(f"\n=== TOP REJECTED META NEAR-MISSES ({len(rejected_df)} total rejected) ===")
    if not rejected_df.empty:
        print(
            rejected_df[["Anchor", "Blend", "WF OOS UPI", "WF UPI Lift", "Stress Corr", "DSR Prob", "Failure Reasons"]]
            .head(15)
            .to_string(index=False)
        )


def _load_cli_prices(cfg: Dict, tickers: List[str], offline: bool = False) -> pd.DataFrame:
    perm_db, _ = load_permanent_database()
    merge_mode = "Override (Use uploaded CSV only)" if offline else cfg.get("csv_merge_mode", "Stitch (Backfill older CSV + live Yahoo)")
    px_df, errs, _, _ = get_merged_prices_for_tickers(
        tickers=sorted(set(tickers)),
        use_total_return=True,
        csv_overrides=perm_db,
        csv_merge_mode=merge_mode,
        finnhub_key="",
        include_intraday_preview=False,
    )
    if errs:
        print("Data notices:", "; ".join(f"{k}: {v}" for k, v in errs.items()))
    return px_df


def _print_audit_summary(rep_df: pd.DataFrame, elapsed: float, args) -> None:
    if rep_df.empty:
        print("No valid candidates evaluated.")
        return
    passed_df = rep_df[rep_df["Verdict"] == "WORTH INVESTIGATING"]
    rejected_df = rep_df[rep_df["Verdict"] != "WORTH INVESTIGATING"]
    trials_pen = int(rep_df["Trials Penalized"].iloc[0]) if "Trials Penalized" in rep_df.columns else len(rep_df)

    print(
        f"\nCompleted in {elapsed:.1f}s using {args.workers} CPU core(s) | "
        f"Candidates: {len(rep_df)} | Total Trials Penalized in DSR: {trials_pen}"
    )
    print(
        f"Gates: G1 WF-OOS UPI >= {args.min_wf_upi:.2f} | G2 Plateau >= {args.min_plateau:.2f} | "
        f"G3 Timing-Luck / Delay >= 0.80 | G4 DSR >= {args.min_dsr:.2f}"
    )
    print(f"\n=== PASSED ALL 4 GATES: WORTH INVESTIGATING ({len(passed_df)}) ===")
    cols_show = [
        "Family", "Candidate", "Window", "Full CAGR (%)", "Full Max DD (%)",
        "Full UPI", "WF OOS UPI", "Plateau Ratio", "Timing Med UPI", "DSR Prob", "Switches/Yr",
    ]
    if not passed_df.empty:
        print(passed_df[cols_show].head(30).to_string(index=False))
    else:
        print("None passed all 4 strict anti-overfitting gates.")

    print(f"\n=== TOP REJECTED NEAR-MISSES ({len(rejected_df)} total rejected) ===")
    if not rejected_df.empty:
        print(
            rejected_df[["Family", "Candidate", "Full UPI", "WF OOS UPI", "DSR Prob", "Failure Reasons"]]
            .head(20)
            .to_string(index=False)
        )


# =============================================================================
# UPGRADE 6C: HGS-ADAPTIVE PERMUTATION SEARCH + 5-GATE ANTI-OVERFITTING AUDITOR
#   Gates 1-4: WF-OOS, Neighbor Plateau, 1-3d Delay & 2x Slippage Stress, DSR
#   Gate 5:    Meta-Blend Synergy vs. Baseline 50% High Growth Switch + 50% FactorReal9
# =============================================================================
HGSA_SEARCH_TICKERS: List[str] = [
    "QQQ", "SPY", "TQQQ", "UPRO", "QLD", "SSO",
    "GLDM", "RSBT", "KMLM", "DBMF", "CTA", "PULS", "GDE",
    "IEF", "SHY", "BIL", "HYG", "TIP",
    "SPMO", "QUAL", "IWM", "EFA", "EEM", "DBC", "TLT",
]


def build_hgsa_permutations(
    base_cfg: Dict,
    available_tickers: Set[str],
    ablation_only: bool = False,
    budget: int = 200,
    seed: int = 42,
) -> List[Dict]:
    """
    Build structured ablations (single-pillar upgrades) and multi-pillar permutations
    of High Growth Switch Adaptive (HGS-A). Index 0 is always the untouched baseline
    High Growth Switch (mid_ladder) for direct apples-to-apples comparison.
    """
    avail = {t.upper() for t in available_tickers}
    mid_base = copy.deepcopy(base_cfg["strategies"]["mid_ladder"])
    mid_base["backtest"]["starting_value"] = 10000.0
    mid_base["backtest"]["start_date"] = "1988-01-01"
    mid_base["backtest"]["recurring_cashflow"] = 0.0
    mid_base["backtest"]["one_time_cashflows"] = []

    shock_catalog: List[Tuple[str, List[Dict]]] = [
        ("GLDM20_KMLM40_PULS40", [{"ticker": "GLDM", "weight": 20.0}, {"ticker": "KMLM", "weight": 40.0}, {"ticker": "PULS", "weight": 40.0}]),
        ("GLDM20_DBMF40_PULS40", [{"ticker": "GLDM", "weight": 20.0}, {"ticker": "DBMF", "weight": 40.0}, {"ticker": "PULS", "weight": 40.0}]),
        ("GLDM20_CTA40_PULS40", [{"ticker": "GLDM", "weight": 20.0}, {"ticker": "CTA", "weight": 40.0}, {"ticker": "PULS", "weight": 40.0}]),
        ("GLDM20_KMLM60_PULS20", [{"ticker": "GLDM", "weight": 20.0}, {"ticker": "KMLM", "weight": 60.0}, {"ticker": "PULS", "weight": 20.0}]),
        ("GLDM20_PULS80", [{"ticker": "GLDM", "weight": 20.0}, {"ticker": "PULS", "weight": 80.0}]),
        ("GLDM20_RSBT40_PULS40", [{"ticker": "GLDM", "weight": 20.0}, {"ticker": "RSBT", "weight": 40.0}, {"ticker": "PULS", "weight": 40.0}]),
    ]
    valid_shocks = [(nm, rows) for nm, rows in shock_catalog if all(r["ticker"] in avail for r in rows)]
    if not valid_shocks:
        valid_shocks = [("GLDM20_RSBT80", [{"ticker": "GLDM", "weight": 20.0}, {"ticker": "RSBT", "weight": 80.0}])]

    def _make_hgsa_cfg(
        label: str,
        use_dual: bool,
        est: str,
        win: int,
        q_th: float,
        s_th: float,
        eq_mode: str,
        iv_days: int,
        valve_mode: str,
        valve_sma: int,
        valve_scope: str,
        shock_rows: List[Dict],
        credit_mode: str = "Off",
        drift_pct: float = 5.0,
    ) -> Dict:
        sc = copy.deepcopy(base_cfg["strategies"]["mid_ladder_adaptive"])
        sc["name"] = label
        sc["engine_mode"] = "Adaptive Dual-Sleeve Vol Switch (HGS-A)"
        sc["vol_estimator"] = est
        sig = sc["signals"]
        if est in ("Downside EWMA (Fast Decay)", "Total EWMA"):
            sig["ewma_span_days"] = int(win)
        else:
            sig["s4_vol_days"] = int(win)
        sig["s4_vol_threshold"] = float(q_th)
        sig["s4_tolerance_pct"] = 2.0
        sig["s4_delay_days"] = 1
        sc["hgsa"] = _base_hgsa_defaults(
            use_dual_sleeve_gate=use_dual,
            sleeve2_vol_days=int(win),
            sleeve2_vol_threshold=float(s_th),
            sleeve2_tolerance_pct=2.0,
            equity_weight_mode=eq_mode,
            inv_vol_days=int(iv_days),
            def_valve_mode=valve_mode,
            def_valve_sma_days=int(valve_sma),
            def_valve_scope=valve_scope,
            credit_throttle_mode=credit_mode,
            safe_rate_shock=copy.deepcopy(shock_rows),
        )
        sc["backtest"]["starting_value"] = 10000.0
        sc["backtest"]["start_date"] = "1988-01-01"
        sc["backtest"]["drift_band_pct"] = float(drift_pct)
        sc["backtest"]["recurring_cashflow"] = 0.0
        sc["backtest"]["one_time_cashflows"] = []
        return sc

    items: List[Dict] = [
        {
            "hyp_id": "baseline",
            "label": "BASELINE: High Growth Switch (Binary S4 QQQ<34%)",
            "free_params": 2,
            "coord": None,
            "cfg": mid_base,
        }
    ]
    seen: Set[str] = {items[0]["label"]}

    def _add(hyp_id: str, label: str, fp: int, cfg_obj: Dict) -> None:
        if label in seen:
            return
        seen.add(label)
        items.append({"hyp_id": hyp_id, "label": label, "free_params": fp, "coord": None, "cfg": cfg_obj})

    # 1. Clean single-pillar ablations (always included first)
    for s_th in (24.0, 26.0, 28.0, 30.0):
        lbl = f"Ablate-DualGate: QQQ<34 / SPY<{s_th:.0f} (Static 40/30, No Valve)"
        _add(
            "ablation_dual_gate",
            lbl,
            3,
            _make_hgsa_cfg(
                lbl, True, "Downside Semivariance (Rolling)", 20, 34.0, s_th,
                "Static (Base Weights)", 40, "Off", 126, "Safe Assets & Partial Defense", valid_shocks[0][1],
            ),
        )

    for eq_m, iv_d in itertools.product(["Inverse Vol (QQQ/SPY)", "Downside Inverse Vol (QQQ/SPY)"], [20, 40, 60]):
        tag = "DInvV" if "Downside" in eq_m else "InvV"
        lbl = f"Ablate-InvVol: Mono QQQ<34 + {tag}{iv_d} (No Valve)"
        _add(
            "ablation_inv_vol",
            lbl,
            3,
            _make_hgsa_cfg(
                lbl, False, "Downside Semivariance (Rolling)", 20, 34.0, 26.0,
                eq_m, iv_d, "Off", 126, "Safe Assets & Partial Defense", valid_shocks[0][1],
            ),
        )

    for vm, vsma in [("IEF / SHY > SMA (Daily)", 126), ("IEF vs BIL 13612U > 0 (Monthly)", 126)]:
        vtag = "IEF/SHY126" if "SMA" in vm else "IEF13612U"
        for sh_nm, sh_rows in valid_shocks:
            lbl = f"Ablate-Valve: Mono QQQ<34 + {vtag} -> {sh_nm}"
            _add(
                "ablation_valve",
                lbl,
                3,
                _make_hgsa_cfg(
                    lbl, False, "Downside Semivariance (Rolling)", 20, 34.0, 26.0,
                    "Static (Base Weights)", 40, vm, vsma, "Safe Assets & Partial Defense", sh_rows,
                ),
            )

    if ablation_only:
        return items

    # 2. Full multi-pillar permutation grid (sampled cleanly to budget if budget > 0)
    full_pool: List[Tuple[str, str, int, Dict]] = []
    est_win_pairs = [
        ("Downside Semivariance (Rolling)", 20, "DSemi20"),
        ("Downside Semivariance (Rolling)", 15, "DSemi15"),
        ("Downside Semivariance (Rolling)", 25, "DSemi25"),
        ("Downside EWMA (Fast Decay)", 12, "DEWMA12"),
        ("Downside EWMA (Fast Decay)", 16, "DEWMA16"),
    ]
    gate_specs = [
        (False, 34.0, 26.0, "MonoQ34"),
        (True, 34.0, 24.0, "DualQ34_S24"),
        (True, 34.0, 26.0, "DualQ34_S26"),
        (True, 34.0, 28.0, "DualQ34_S28"),
        (True, 32.0, 26.0, "DualQ32_S26"),
        (True, 36.0, 28.0, "DualQ36_S28"),
    ]
    eq_specs = [
        ("Static (Base Weights)", 40, "Stat40_30"),
        ("Inverse Vol (QQQ/SPY)", 40, "InvV40"),
        ("Inverse Vol (QQQ/SPY)", 60, "InvV60"),
        ("Downside Inverse Vol (QQQ/SPY)", 40, "DInvV40"),
    ]
    valve_specs = [
        ("Off", 126, "Safe Assets & Partial Defense", "NoValve"),
        ("IEF / SHY > SMA (Daily)", 126, "Safe Assets & Partial Defense", "DurSMA126"),
        ("IEF / SHY > SMA (Daily)", 189, "Safe Assets & Partial Defense", "DurSMA189"),
        ("IEF vs BIL 13612U > 0 (Monthly)", 126, "Safe Assets & Partial Defense", "Dur13612U"),
        ("IEF / SHY > SMA (Daily)", 126, "Safe Assets Only", "DurSMA126_SafeOnly"),
    ]
    credit_opts = ["Off"]
    if all(t in avail for t in ("HYG", "IEF", "QLD", "SSO")):
        credit_opts.append("HYG/IEF 13612U -> 2x (QLD/SSO)")

    for (est, win, etag), (use_dual, q_th, s_th, gtag), (eq_m, iv_d, wtag), (vm, vsma, vsc, vtag), c_m in itertools.product(
        est_win_pairs, gate_specs, eq_specs, valve_specs, credit_opts
    ):
        shock_list = [valid_shocks[0]] if vm == "Off" else valid_shocks
        for sh_nm, sh_rows in shock_list:
            sh_tag = "" if vm == "Off" else f"->{sh_nm}"
            ctag = "+HYG2x" if c_m != "Off" else ""
            lbl = f"HGSA({etag},{gtag},{wtag},{vtag}{sh_tag}{ctag})"
            fp = (
                2
                + (1 if use_dual else 0)
                + (1 if eq_m != "Static (Base Weights)" else 0)
                + (1 if vm != "Off" else 0)
                + (1 if c_m != "Off" else 0)
            )
            cfg_obj = _make_hgsa_cfg(
                lbl, use_dual, est, win, q_th, s_th, eq_m, iv_d, vm, vsma, vsc, sh_rows, credit_mode=c_m
            )
            full_pool.append(("hgsa_perm", lbl, fp, cfg_obj))

    if int(budget) > 0 and len(items) + len(full_pool) > int(budget):
        rng = random.Random(int(seed))
        need = max(0, int(budget) - len(items))
        full_pool = rng.sample(full_pool, min(need, len(full_pool)))

    for hyp_id, lbl, fp, cfg_obj in full_pool:
        _add(hyp_id, lbl, fp, cfg_obj)
    return items


def _eval_5050_factorreal9_blend(
    cand_nav: pd.Series,
    fr9_nav: pd.Series,
    spy_ret: Optional[pd.Series],
    rf_annual: float = 0.03,
) -> Dict:
    """Compute exact 50/50 monthly-rebalanced blend metrics with FactorReal9."""
    common_idx = cand_nav.index.intersection(fr9_nav.index)
    if len(common_idx) < 252 * 5:
        return {"blend_upi": np.nan, "blend_cagr": np.nan, "blend_dd": np.nan, "stress_corr": np.nan}

    n1 = cand_nav.loc[common_idx] / float(cand_nav.loc[common_idx].iloc[0])
    n2 = fr9_nav.loc[common_idx] / float(fr9_nav.loc[common_idx].iloc[0])
    nav_mat = np.column_stack([n1.to_numpy(dtype=np.float64), n2.to_numpy(dtype=np.float64)])
    rets_mat = np.zeros_like(nav_mat)
    rets_mat[1:] = (nav_mat[1:] / nav_mat[:-1]) - 1.0

    dt_ns = common_idx.asi8
    day_deltas = np.zeros(len(common_idx), dtype=np.int32)
    day_deltas[1:] = np.maximum(1, np.round((dt_ns[1:] - dt_ns[:-1]) / 86400e9).astype(np.int32))
    months = common_idx.month.to_numpy()
    years = common_idx.year.to_numpy()
    month_changes = np.zeros(len(common_idx), dtype=bool)
    month_changes[1:] = (months[1:] != months[:-1]) | (years[1:] != years[:-1])

    b_arr, _ = _simulate_meta_blend_fast(
        rets_mat, day_deltas, month_changes, np.array([0.5, 0.5]), "Monthly (Month-End)", 0.0005
    )
    b_st = compute_performance_stats(pd.Series(b_arr, index=common_idx), rf_annual=rf_annual)

    stress_corr = np.nan
    if spy_ret is not None:
        sr_al = spy_ret.reindex(common_idx).fillna(0.0).to_numpy(dtype=np.float64)[1:]
        s_mask = sr_al < -0.01
        if int(np.sum(s_mask)) >= 15:
            c_m = np.corrcoef(rets_mat[1:][s_mask], rowvar=False)
            if np.isfinite(c_m[0, 1]):
                stress_corr = float(c_m[0, 1])

    return {
        "blend_upi": float(b_st["upi"]),
        "blend_cagr": float(b_st["cagr"]) * 100.0,
        "blend_dd": float(b_st["max_drawdown"]) * 100.0,
        "stress_corr": stress_corr,
    }


def run_hgsa_upgrade_search(
    prices_df: pd.DataFrame,
    cfg: Dict,
    budget: int = 200,
    ablation_only: bool = False,
    seed: int = 42,
    n_workers: int = 1,
    min_dsr: float = 0.90,
    min_wf_upi: float = 0.90,
    min_neighbor_ratio: float = 0.85,
    max_switches_yr: float = 8.0,
    max_dd_floor_pct: float = -50.0,
    require_meta_lift: bool = False,
    prior_trials: int = 0,
    run_all_gates: bool = False,
    show_progress: bool = True,
    rf_annual: float = 0.03,
) -> Tuple[pd.DataFrame, List[Dict]]:
    """
    Search HGS-Adaptive permutations through all 4 mandatory anti-overfitting gates
    plus Gate 5 (50/50 Meta-Blend Synergy vs. FactorReal9 compared to baseline High Growth Switch).
    """
    avail_t = {c for c in prices_df.columns if not prices_df[c].dropna().empty}
    cand_items = build_hgsa_permutations(
        base_cfg=cfg,
        available_tickers=avail_t,
        ablation_only=ablation_only,
        budget=budget,
        seed=seed,
    )
    cfg_by_label = {c["label"]: c["cfg"] for c in cand_items}

    rep_df, winners = _run_four_gate_parallel_audit(
        prices_df=prices_df,
        cand_items=cand_items,
        n_workers=n_workers,
        min_dsr=min_dsr,
        min_wf_upi=min_wf_upi,
        min_neighbor_ratio=min_neighbor_ratio,
        max_switches_yr=max_switches_yr,
        max_dd_floor_pct=max_dd_floor_pct,
        prior_trials=prior_trials,
        run_all_gates=run_all_gates,
        show_progress=show_progress,
        rf_annual=rf_annual,
    )
    if rep_df.empty:
        return rep_df, []

    # Gate 5: Evaluate 50/50 blend with FactorReal9 against baseline High Growth Switch + FactorReal9
    fr9_cfg = copy.deepcopy(cfg["strategies"]["factor_real9"])
    fr9_cfg["backtest"]["starting_value"] = 10000.0
    fr9_cfg["backtest"]["start_date"] = "2001-01-01"
    fr9_res = run_backtest(prices_df, fr9_cfg, rf_annual=rf_annual, include_sleeves=False)
    fr9_nav = (
        fr9_res["equity_df"]["Unit NAV"].dropna().astype(float)
        if not fr9_res.get("error")
        else None
    )
    spy_ret = (
        prices_df["SPY"].dropna().astype(float).pct_change().fillna(0.0)
        if "SPY" in prices_df.columns
        else None
    )

    base_lbl = cand_items[0]["label"]
    base_blend_upi = np.nan
    base_stress_corr = np.nan
    if fr9_nav is not None:
        base_bt = run_backtest(prices_df, cand_items[0]["cfg"], rf_annual=rf_annual, include_sleeves=False)
        if not base_bt.get("error"):
            bm = _eval_5050_factorreal9_blend(base_bt["equity_df"]["Unit NAV"], fr9_nav, spy_ret, rf_annual)
            base_blend_upi = bm["blend_upi"]
            base_stress_corr = bm["stress_corr"]

    b_upis, b_cagrs, b_dds, b_scorr, b_lift, g5_col = [], [], [], [], [], []
    final_winners: List[Dict] = []
    winner_by_lbl = {w["label"]: w for w in winners}

    for _, row in rep_df.iterrows():
        lbl = str(row["Candidate"])
        passed_4 = str(row["Verdict"]) == "WORTH INVESTIGATING"
        if fr9_nav is not None and (passed_4 or lbl == base_lbl or run_all_gates) and lbl in cfg_by_label:
            bt = run_backtest(prices_df, cfg_by_label[lbl], rf_annual=rf_annual, include_sleeves=False)
            if not bt.get("error"):
                m5 = _eval_5050_factorreal9_blend(bt["equity_df"]["Unit NAV"], fr9_nav, spy_ret, rf_annual)
                lift = (m5["blend_upi"] - base_blend_upi) if np.isfinite(base_blend_upi) else np.nan
                corr_ok = (
                    (not np.isfinite(base_stress_corr))
                    or (not np.isfinite(m5["stress_corr"]))
                    or (m5["stress_corr"] <= base_stress_corr + 0.08)
                )
                g5_ok = bool(np.isfinite(lift) and lift >= -0.02 and corr_ok)
                b_upis.append(round(m5["blend_upi"], 2))
                b_cagrs.append(round(m5["blend_cagr"], 2))
                b_dds.append(round(m5["blend_dd"], 2))
                b_scorr.append(round(m5["stress_corr"], 2) if np.isfinite(m5["stress_corr"]) else np.nan)
                b_lift.append(round(lift, 2) if np.isfinite(lift) else np.nan)
                g5_col.append("PASS" if g5_ok else "FAIL")
                if passed_4 and ((not require_meta_lift) or g5_ok) and lbl in winner_by_lbl and lbl != base_lbl:
                    w_obj = copy.deepcopy(winner_by_lbl[lbl])
                    w_obj["metrics"]["Blend50_FR9_UPI"] = round(m5["blend_upi"], 2)
                    w_obj["metrics"]["Blend50_FR9_MaxDD"] = round(m5["blend_dd"], 2)
                    w_obj["metrics"]["Blend50_StressCorr"] = round(m5["stress_corr"], 2) if np.isfinite(m5["stress_corr"]) else np.nan
                    w_obj["metrics"]["Blend50_UPI_vs_Base"] = round(lift, 2) if np.isfinite(lift) else np.nan
                    final_winners.append(w_obj)
                continue
        b_upis.append(np.nan)
        b_cagrs.append(np.nan)
        b_dds.append(np.nan)
        b_scorr.append(np.nan)
        b_lift.append(np.nan)
        g5_col.append("SKIP")

    rep_df["Blend50_FR9_UPI"] = b_upis
    rep_df["Blend50_FR9_CAGR (%)"] = b_cagrs
    rep_df["Blend50_FR9_DD (%)"] = b_dds
    rep_df["Blend50_StressCorr"] = b_scorr
    rep_df["Blend_UPI_vs_Base"] = b_lift
    rep_df["Gate5_MetaBlend"] = g5_col

    if require_meta_lift:
        fail_g5 = (rep_df["Verdict"] == "WORTH INVESTIGATING") & (rep_df["Gate5_MetaBlend"] == "FAIL")
        rep_df.loc[fail_g5, "Verdict"] = "REJECTED"
        rep_df.loc[fail_g5, "Failure Reasons"] = "G5:MetaBlend(Did not improve or preserve 50/50 FactorReal9 blend)"

    final_winners.sort(
        key=lambda w: (
            float(w["metrics"].get("Blend50_FR9_UPI", 0.0) or 0.0),
            float(w["metrics"].get("WF OOS UPI", 0.0) or 0.0),
        ),
        reverse=True,
    )
    return rep_df, final_winners


def run_multiwindow_hgsa_experiment(
    prices_df: pd.DataFrame,
    base_strat_cfg: Dict,
    thresholds: Optional[List[float]] = None,
    reentry_offsets: Optional[List[float]] = None,
    rf_annual: float = 0.03,
) -> pd.DataFrame:
    """
    Test multi-window (15d/20d/25d average) downside semivariance + optional
    asymmetric re-entry offset (tighter re-entry threshold to avoid dead-cat
    bounce whipsaws) with 40d inverse-vol TQQQ/UPRO weighting.
    """
    from engine import compute_hysteresis_vol_signal, compute_volatility_series

    ths = thresholds or [32.0, 33.0, 34.0, 35.0]
    re_offs = reentry_offsets or [0.0, -1.5, -3.0]
    sig_t = base_strat_cfg.get("signal_ticker", "QQQ").strip().upper()
    if sig_t not in prices_df.columns:
        return pd.DataFrame()

    px = prices_df[sig_t].dropna().sort_index().astype(float)
    r = px.pct_change()
    sig_cfg = copy.deepcopy(base_strat_cfg.get("signals", {}))
    v15 = compute_volatility_series(r, 15, "Downside Semivariance (Rolling)", sig_cfg)
    v20 = compute_volatility_series(r, 20, "Downside Semivariance (Rolling)", sig_cfg)
    v25 = compute_volatility_series(r, 25, "Downside Semivariance (Rolling)", sig_cfg)
    v_ens = (v15 + v20 + v25) / 3.0

    rows = []
    # 1. Pure 15/20/25 ensemble across thresholds (symmetric tol = 2.0)
    for th in ths:
        calm_raw = compute_hysteresis_vol_signal(v_ens, float(th), 2.0)
        sc = copy.deepcopy(base_strat_cfg)
        sc["engine_mode"] = "Binary S4 (Single Vol Gate)"
        sc["signals"]["s4_delay_days"] = 1
        # Evaluate via custom override series by feeding a synthetic signal ticker
        syn_px = pd.DataFrame(index=px.index)
        # Map calm_raw to a synthetic price where rolling 20d downside vol tracks v_ens
        # Simpler & exact: run via run_backtest after injecting synthetic signal ticker
        del_calm = calm_raw.shift(1).fillna(False).astype(bool)
        h = copy.deepcopy(base_strat_cfg.get("hgsa", {}))
        iv_d = int(h.get("inv_vol_days", 40))
        s2_t = base_strat_cfg.get("secondary_signal_ticker", "SPY").strip().upper()
        r2 = prices_df[s2_t].reindex(px.index).pct_change()
        iv1 = 1.0 / (r.rolling(iv_d).std(ddof=1) * np.sqrt(252.0)).clip(lower=0.02)
        iv2 = 1.0 / (r2.rolling(iv_d).std(ddof=1) * np.sqrt(252.0)).clip(lower=0.02)
        sh1 = (iv1 / (iv1 + iv2)).clip(0.25, 0.75).shift(1).fillna(4.0 / 7.0)

        # Simulate daily NAV on common tickers with 5% drift band and 0.10% slippage + 0.15% crisis slip
        req_t = ["TQQQ", "UPRO", "GLDM", "RSBT"]
        if not all(t in prices_df.columns for t in req_t):
            continue
        sub_p = prices_df[req_t].reindex(px.index).dropna()
        c_idx = sub_p.index[sub_p.index >= pd.Timestamp("1988-01-01")]
        if len(c_idx) < 60:
            continue
        rets = sub_p.loc[c_idx].pct_change().fillna(0.0)
        cal_s = del_calm.reindex(c_idx).fillna(False).to_numpy(dtype=bool)
        sh1_s = sh1.reindex(c_idx).fillna(4.0 / 7.0).to_numpy(dtype=float)
        v_s = v_ens.reindex(c_idx).fillna(0.0).to_numpy(dtype=float)

        nav = np.ones(len(c_idx), dtype=float)
        cur_w = {"GLDM": 0.20, "RSBT": 0.80}
        cur_reg = "Calm Bull" if cal_s[0] else "Safe Assets"
        last_reb = c_idx[0]
        switches = 0
        for i in range(1, len(c_idx)):
            dt_i = c_idx[i]
            rr = rets.iloc[i]
            d_ret = sum(cur_w.get(t, 0.0) * float(rr[t]) for t in req_t)
            nav[i] = max(1e-9, nav[i - 1] * (1.0 + d_ret) * ((1.0 - 0.0005) ** (1.0 / 252.0)))
            denom = 1.0 + d_ret
            if denom > 0:
                cur_w = {t: cur_w.get(t, 0.0) * (1.0 + float(rr[t])) / denom for t in req_t}

            nxt_reg = "Calm Bull" if cal_s[i] else "Safe Assets"
            if nxt_reg == "Calm Bull":
                w1 = 0.70 * float(sh1_s[i])
                w2 = 0.70 * (1.0 - float(sh1_s[i]))
                tgt_w = {"TQQQ": w1, "UPRO": w2, "GLDM": 0.10, "RSBT": 0.20}
            else:
                tgt_w = {"TQQQ": 0.0, "UPRO": 0.0, "GLDM": 0.20, "RSBT": 0.80}

            cost_r = 0.0025 if v_s[i] > 30.0 else 0.0010
            if nxt_reg != cur_reg:
                turn = sum(abs(tgt_w[t] - cur_w.get(t, 0.0)) for t in req_t)
                nav[i] *= max(0.0, 1.0 - turn * cost_r)
                cur_w = dict(tgt_w)
                cur_reg = nxt_reg
                last_reb = dt_i
                switches += 1
            elif max(abs(cur_w.get(t, 0.0) - tgt_w[t]) for t in req_t) >= 0.05:
                turn = sum(abs(tgt_w[t] - cur_w.get(t, 0.0)) for t in req_t)
                nav[i] *= max(0.0, 1.0 - turn * cost_r)
                cur_w = dict(tgt_w)
                last_reb = dt_i

        nav_s = pd.Series(nav, index=c_idx)
        st_m = compute_performance_stats(nav_s, rf_annual=rf_annual)
        yrs = max((c_idx[-1] - c_idx[0]).days / 365.25, 1.0 / 252.0)
        rows.append({
            "Mode": f"15/20/25d Avg Gate < {th:.0f}% (+/-2.0) + InvV40",
            "CAGR (%)": round(float(st_m["cagr"]) * 100.0, 2),
            "Max DD (%)": round(float(st_m["max_drawdown"]) * 100.0, 2),
            "UPI": round(float(st_m["upi"]), 2),
            "Sharpe": round(float(st_m["sharpe"]), 2),
            "Switches/Yr": round(switches / yrs, 2),
        })

    # 2. Asymmetric re-entry test around 34.0% exit gate (re-entry at 34.0 + offset)
    for off in re_offs:
        exit_th = 34.0
        reentry_th = exit_th + float(off)
        v_arr = v_ens.to_numpy(dtype=float)
        st_arr = np.full(len(v_arr), np.nan)
        cur_s = None
        for i, vv in enumerate(v_arr):
            if not np.isfinite(vv):
                continue
            if cur_s is None:
                cur_s = bool(vv < exit_th)
            elif cur_s:
                if vv > exit_th:
                    cur_s = False
            else:
                if vv < reentry_th:
                    cur_s = True
            st_arr[i] = 1.0 if cur_s else 0.0

        del_calm = pd.Series(st_arr, index=px.index).shift(1).fillna(False).astype(bool)
        h = copy.deepcopy(base_strat_cfg.get("hgsa", {}))
        iv_d = int(h.get("inv_vol_days", 40))
        s2_t = base_strat_cfg.get("secondary_signal_ticker", "SPY").strip().upper()
        r2 = prices_df[s2_t].reindex(px.index).pct_change()
        iv1 = 1.0 / (r.rolling(iv_d).std(ddof=1) * np.sqrt(252.0)).clip(lower=0.02)
        iv2 = 1.0 / (r2.rolling(iv_d).std(ddof=1) * np.sqrt(252.0)).clip(lower=0.02)
        sh1 = (iv1 / (iv1 + iv2)).clip(0.25, 0.75).shift(1).fillna(4.0 / 7.0)

        req_t = ["TQQQ", "UPRO", "GLDM", "RSBT"]
        sub_p = prices_df[req_t].reindex(px.index).dropna()
        c_idx = sub_p.index[sub_p.index >= pd.Timestamp("1988-01-01")]
        rets = sub_p.loc[c_idx].pct_change().fillna(0.0)
        cal_s = del_calm.reindex(c_idx).fillna(False).to_numpy(dtype=bool)
        sh1_s = sh1.reindex(c_idx).fillna(4.0 / 7.0).to_numpy(dtype=float)
        v_s = v_ens.reindex(c_idx).fillna(0.0).to_numpy(dtype=float)

        nav = np.ones(len(c_idx), dtype=float)
        cur_w = {"GLDM": 0.20, "RSBT": 0.80}
        cur_reg = "Calm Bull" if cal_s[0] else "Safe Assets"
        last_reb = c_idx[0]
        switches = 0
        for i in range(1, len(c_idx)):
            dt_i = c_idx[i]
            rr = rets.iloc[i]
            d_ret = sum(cur_w.get(t, 0.0) * float(rr[t]) for t in req_t)
            nav[i] = max(1e-9, nav[i - 1] * (1.0 + d_ret) * ((1.0 - 0.0005) ** (1.0 / 252.0)))
            denom = 1.0 + d_ret
            if denom > 0:
                cur_w = {t: cur_w.get(t, 0.0) * (1.0 + float(rr[t])) / denom for t in req_t}

            nxt_reg = "Calm Bull" if cal_s[i] else "Safe Assets"
            if nxt_reg == "Calm Bull":
                w1 = 0.70 * float(sh1_s[i])
                w2 = 0.70 * (1.0 - float(sh1_s[i]))
                tgt_w = {"TQQQ": w1, "UPRO": w2, "GLDM": 0.10, "RSBT": 0.20}
            else:
                tgt_w = {"TQQQ": 0.0, "UPRO": 0.0, "GLDM": 0.20, "RSBT": 0.80}

            cost_r = 0.0025 if v_s[i] > 30.0 else 0.0010
            if nxt_reg != cur_reg:
                turn = sum(abs(tgt_w[t] - cur_w.get(t, 0.0)) for t in req_t)
                nav[i] *= max(0.0, 1.0 - turn * cost_r)
                cur_w = dict(tgt_w)
                cur_reg = nxt_reg
                last_reb = dt_i
                switches += 1
            elif max(abs(cur_w.get(t, 0.0) - tgt_w[t]) for t in req_t) >= 0.05:
                turn = sum(abs(tgt_w[t] - cur_w.get(t, 0.0)) for t in req_t)
                nav[i] *= max(0.0, 1.0 - turn * cost_r)
                cur_w = dict(tgt_w)
                last_reb = dt_i

        nav_s = pd.Series(nav, index=c_idx)
        st_m = compute_performance_stats(nav_s, rf_annual=rf_annual)
        yrs = max((c_idx[-1] - c_idx[0]).days / 365.25, 1.0 / 252.0)
        rows.append({
            "Mode": f"15/20/25d Exit>34% / Re-Enter<{reentry_th:.1f}% + InvV40",
            "CAGR (%)": round(float(st_m["cagr"]) * 100.0, 2),
            "Max DD (%)": round(float(st_m["max_drawdown"]) * 100.0, 2),
            "UPI": round(float(st_m["upi"]), 2),
            "Sharpe": round(float(st_m["sharpe"]), 2),
            "Switches/Yr": round(switches / yrs, 2),
        })

    return pd.DataFrame(rows)


def _sim_daily_hgs_custom(prices_df, sig_series, calm_weights_fn, safe_weights, drift_band_pct=5.0, base_cost_pct=0.10, crisis_extra_pct=0.15, crisis_vol_trigger_pct=30.0, annual_drag_pct=0.05, rf_annual=0.03):
    all_t = sorted(set(safe_weights.keys()) | {"TQQQ", "UPRO", "SPMO", "QUAL", "RSST", "GLDM", "RSBT", "PULS"})
    avail_t = [t for t in all_t if t in prices_df.columns]
    sub_px = prices_df[avail_t].dropna().sort_index().astype(float)
    sim_idx = sub_px.index.intersection(sig_series.dropna().index)
    sim_idx = sim_idx[sim_idx >= pd.Timestamp("1988-01-01")]
    if len(sim_idx) < 60:
        return {}
    rets_df = sub_px.loc[sim_idx].pct_change().fillna(0.0)
    sig_s = sig_series.reindex(sim_idx).ffill().fillna(0.0).to_numpy(dtype=np.float64)
    base_cost = float(base_cost_pct) / 100.0
    crisis_ex = float(crisis_extra_pct) / 100.0
    drag_f = (1.0 - float(annual_drag_pct) / 100.0) ** (1.0 / 252.0)
    drift_th = float(drift_band_pct) / 100.0
    nav = np.ones(len(sim_idx), dtype=np.float64)
    cur_w = dict(safe_weights)
    cur_reg = "Safe Assets"
    last_reb_dt = sim_idx[0]
    switches = 0
    for i in range(1, len(sim_idx)):
        dt_i = sim_idx[i]
        rr = rets_df.iloc[i]
        d_ret = sum(cur_w.get(t, 0.0) * float(rr.get(t, 0.0)) for t in cur_w)
        nav[i] = max(1e-9, nav[i - 1] * (1.0 + d_ret) * drag_f)
        denom = 1.0 + d_ret
        if denom > 0.0:
            cur_w = {t: w * (1.0 + float(rr.get(t, 0.0))) / denom for t, w in cur_w.items() if abs(w) > 1e-9}
        v_prev = float(sig_s[i - 1])
        is_calm = bool(v_prev < 34.0)
        nxt_reg = "Calm Bull" if is_calm else "Safe Assets"
        tgt_w = calm_weights_fn(i - 1, v_prev) if is_calm else dict(safe_weights)
        eff_c = base_cost + (crisis_ex if v_prev > float(crisis_vol_trigger_pct) else 0.0)
        if nxt_reg != cur_reg:
            turn = sum(abs(tgt_w.get(t, 0.0) - cur_w.get(t, 0.0)) for t in set(cur_w) | set(tgt_w))
            nav[i] *= max(0.0, 1.0 - turn * eff_c)
            cur_w = {t: w for t, w in tgt_w.items() if abs(w) > 1e-9}
            cur_reg = nxt_reg
            last_reb_dt = dt_i
            switches += 1
        else:
            max_d = max((abs(cur_w.get(t, 0.0) - tgt_w.get(t, 0.0)) for t in set(cur_w) | set(tgt_w)), default=0.0)
            if max_d >= drift_th or (dt_i - last_reb_dt).days >= 90:
                turn = sum(abs(tgt_w.get(t, 0.0) - cur_w.get(t, 0.0)) for t in set(cur_w) | set(tgt_w))
                if turn > 1e-4:
                    nav[i] *= max(0.0, 1.0 - turn * eff_c)
                    cur_w = {t: w for t, w in tgt_w.items() if abs(w) > 1e-9}
                    last_reb_dt = dt_i
    nav_s = pd.Series(nav, index=sim_idx)
    st_m = compute_performance_stats(nav_s, rf_annual=rf_annual)
    yrs = max((sim_idx[-1] - sim_idx[0]).days / 365.25, 1.0 / 252.0)
    return {"nav": nav_s, "cagr_pct": round(float(st_m["cagr"]) * 100.0, 2), "max_dd_pct": round(float(st_m["max_drawdown"]) * 100.0, 2), "upi": round(float(st_m["upi"]), 2), "sharpe": round(float(st_m["sharpe"]), 2), "switches_yr": round(switches / yrs, 2)}


def run_hgs_sleeve_and_budget_experiments(prices_df, base_strat_cfg, rf_annual=0.03):
    from config_data import DEFAULT_CONFIG
    from engine import compute_volatility_series
    px_qqq = prices_df["QQQ"].dropna().sort_index().astype(float)
    px_spy = prices_df["SPY"].dropna().sort_index().astype(float)
    r_qqq, r_spy = px_qqq.pct_change(), px_spy.pct_change()
    v20 = compute_volatility_series(r_qqq, 20, "Downside Semivariance (Rolling)", copy.deepcopy(base_strat_cfg.get("signals", {})))
    iv1 = 1.0 / (r_qqq.rolling(40).std(ddof=1) * np.sqrt(252.0)).clip(lower=0.02)
    iv2 = 1.0 / (r_spy.rolling(40).std(ddof=1) * np.sqrt(252.0)).clip(lower=0.02)
    sh1_s = (iv1 / (iv1 + iv2)).clip(0.25, 0.75).fillna(4.0 / 7.0)
    fr9_nav = None
    spy_ret = r_spy.fillna(0.0)
    try:
        fr9_cfg = copy.deepcopy(DEFAULT_CONFIG["strategies"]["factor_real9"])
        fr9_cfg["backtest"].update({"starting_value": 10000.0, "start_date": "2001-01-01"})
        fr9_res = run_backtest(prices_df, fr9_cfg, rf_annual=rf_annual, include_sleeves=False)
        if not fr9_res.get("error"):
            fr9_nav = fr9_res["equity_df"]["Unit NAV"].dropna().astype(float)
    except Exception:
        fr9_nav = None
    def _row(lbl, sim_d):
        if not sim_d:
            return None
        b_upi = b_dd = b_sc = np.nan
        if fr9_nav is not None and "nav" in sim_d:
            m5 = _eval_5050_factorreal9_blend(sim_d["nav"], fr9_nav, spy_ret, rf_annual)
            b_upi = round(m5["blend_upi"], 2) if np.isfinite(m5["blend_upi"]) else np.nan
            b_dd = round(m5["blend_dd"], 2) if np.isfinite(m5["blend_dd"]) else np.nan
            b_sc = round(m5["stress_corr"], 2) if np.isfinite(m5["stress_corr"]) else np.nan
        return {"Variant": lbl, "CAGR (%)": sim_d["cagr_pct"], "Max DD (%)": sim_d["max_dd_pct"], "UPI": sim_d["upi"], "Sharpe": sim_d["sharpe"], "Switches/Yr": sim_d["switches_yr"], "50/50 FR9 UPI": b_upi, "50/50 FR9 DD (%)": b_dd, "Stress Corr": b_sc}
    base_safe = {"GLDM": 0.20, "RSBT": 0.80}
    avail = set(prices_df.columns)
    idx_ref = v20.dropna().index
    sh_a = sh1_s.reindex(idx_ref).fillna(4.0 / 7.0).to_numpy(dtype=np.float64)
    eq_specs = [("Ref: 70% InvV40(TQQQ/UPRO) + 10% GLDM + 20% RSBT", lambda i, _v: {"TQQQ": 0.70 * float(sh_a[i]), "UPRO": 0.70 * (1.0 - float(sh_a[i])), "GLDM": 0.10, "RSBT": 0.20})]
    if {"SPMO", "QUAL"}.issubset(avail):
        eq_specs += [
            ("50% InvV40(TQQQ/UPRO) + 10% SPMO + 10% QUAL + 10% GLDM + 20% RSBT", lambda i, _v: {"TQQQ": 0.50 * float(sh_a[i]), "UPRO": 0.50 * (1.0 - float(sh_a[i])), "SPMO": 0.10, "QUAL": 0.10, "GLDM": 0.10, "RSBT": 0.20}),
            ("40% InvV40(TQQQ/UPRO) + 20% SPMO + 10% QUAL + 10% GLDM + 20% RSBT", lambda i, _v: {"TQQQ": 0.40 * float(sh_a[i]), "UPRO": 0.40 * (1.0 - float(sh_a[i])), "SPMO": 0.20, "QUAL": 0.10, "GLDM": 0.10, "RSBT": 0.20}),
        ]
    if "RSST" in avail:
        eq_specs += [
            ("45% InvV40(TQQQ/UPRO) + 25% RSST + 10% GLDM + 20% RSBT", lambda i, _v: {"TQQQ": 0.45 * float(sh_a[i]), "UPRO": 0.45 * (1.0 - float(sh_a[i])), "RSST": 0.25, "GLDM": 0.10, "RSBT": 0.20}),
            ("35% InvV40(TQQQ/UPRO) + 35% RSST + 10% GLDM + 20% RSBT", lambda i, _v: {"TQQQ": 0.35 * float(sh_a[i]), "UPRO": 0.35 * (1.0 - float(sh_a[i])), "RSST": 0.35, "GLDM": 0.10, "RSBT": 0.20}),
        ]
    r1 = [x for x in (_row(l, _sim_daily_hgs_custom(prices_df, v20, f, base_safe, rf_annual=rf_annual)) for l, f in eq_specs) if x]
    def _b_fn(lv, hv, fl):
        sp = max(1e-6, hv - lv)
        def _f(i, vv):
            eq_t = 0.70 if vv <= lv else (fl if vv >= hv else 0.70 - ((vv - lv) / sp) * (0.70 - fl))
            return {"TQQQ": eq_t * float(sh_a[i]), "UPRO": eq_t * (1.0 - float(sh_a[i])), "GLDM": 0.10, "RSBT": max(0.0, 0.90 - eq_t)}
        return _f
    bud_specs = [("Fixed 70% Equity (< 34%)", _b_fn(34.0, 34.0, 0.70)), ("Step 70% -> 50% Eq across Vol 24%..34%", _b_fn(24.0, 34.0, 0.50)), ("Step 70% -> 40% Eq across Vol 24%..34%", _b_fn(24.0, 34.0, 0.40)), ("Step 70% -> 50% Eq across Vol 26%..34%", _b_fn(26.0, 34.0, 0.50)), ("Step 70% -> 35% Eq across Vol 26%..34%", _b_fn(26.0, 34.0, 0.35))]
    r2 = [x for x in (_row(l, _sim_daily_hgs_custom(prices_df, v20, f, base_safe, rf_annual=rf_annual)) for l, f in bud_specs) if x]
    calm_f = lambda i, _v: {"TQQQ": 0.70 * float(sh_a[i]), "UPRO": 0.70 * (1.0 - float(sh_a[i])), "GLDM": 0.10, "RSBT": 0.20}
    def_specs = [("20% GLDM / 80% RSBT (Baseline)", {"GLDM": 0.20, "RSBT": 0.80}), ("25% GLDM / 75% RSBT", {"GLDM": 0.25, "RSBT": 0.75}), ("30% GLDM / 70% RSBT", {"GLDM": 0.30, "RSBT": 0.70})] + ([("15% GLDM / 65% RSBT / 20% PULS", {"GLDM": 0.15, "RSBT": 0.65, "PULS": 0.20}), ("20% GLDM / 60% RSBT / 20% PULS", {"GLDM": 0.20, "RSBT": 0.60, "PULS": 0.20})] if "PULS" in avail else [])
    r3 = [x for x in (_row(l, _sim_daily_hgs_custom(prices_df, v20, calm_f, m, rf_annual=rf_annual)) for l, m in def_specs) if x]
    return {"equity_mix": pd.DataFrame(r1), "vol_budget": pd.DataFrame(r2), "defensive_mix": pd.DataFrame(r3)}



# =============================================================================
# CIV-RBE CONTINUOUS VOLATILITY TARGETING SEARCH (MAXIMIZE CAGR OR UPI)
# =============================================================================
CIV_RBE_SEARCH_TICKERS: List[str] = [
    "RSSB", "RSST", "GDE", "KMLM", "DBMF", "CTA", "RSBT",
    "QQQ", "SPY", "GLDM", "IEF", "BIL", "PULS",
]

_CIV_SLEEVE_PRIORS: List[Tuple[str, List[Dict]]] = [
    (
        "StackedCore4",
        [
            {"ticker": "RSSB", "prior_weight": 35.0},
            {"ticker": "RSST", "prior_weight": 30.0},
            {"ticker": "GDE", "prior_weight": 20.0},
            {"ticker": "KMLM", "prior_weight": 15.0},
        ],
    ),
    (
        "BalancedStack4",
        [
            {"ticker": "RSSB", "prior_weight": 25.0},
            {"ticker": "RSST", "prior_weight": 25.0},
            {"ticker": "GDE", "prior_weight": 25.0},
            {"ticker": "KMLM", "prior_weight": 25.0},
        ],
    ),
    (
        "TrendHeavy4",
        [
            {"ticker": "RSSB", "prior_weight": 25.0},
            {"ticker": "RSST", "prior_weight": 20.0},
            {"ticker": "GDE", "prior_weight": 15.0},
            {"ticker": "KMLM", "prior_weight": 40.0},
        ],
    ),
    (
        "GrowthStack3",
        [
            {"ticker": "RSSB", "prior_weight": 40.0},
            {"ticker": "RSST", "prior_weight": 40.0},
            {"ticker": "GDE", "prior_weight": 20.0},
        ],
    ),
]


def _build_civ_rbe_candidates(
    base_cfg: Dict,
    available_tickers: Set[str],
    objective: str = "upi",
    budget: int = 300,
    seed: int = 42,
) -> List[Dict]:
    """
    Generate valid CIV-RBE parameter sets that preserve genuine continuous inverse-volatility
    targeting across sleeves (never zero-vol static locks or degenerate constants).
    """
    avail = {t.upper() for t in available_tickers}
    valid_priors = [
        (nm, rows)
        for nm, rows in _CIV_SLEEVE_PRIORS
        if all(r["ticker"] in avail for r in rows)
    ]
    if not valid_priors:
        fallback_rows = [
            {"ticker": t, "prior_weight": 100.0 / len([x for x in ("RSSB", "RSST", "GDE", "KMLM", "SPY") if x in avail])}
            for t in ("RSSB", "RSST", "GDE", "KMLM", "SPY")
            if t in avail
        ]
        if not fallback_rows:
            return []
        valid_priors = [("AvailMix", fallback_rows)]

    def_tkr = "PULS" if "PULS" in avail else ("BIL" if "BIL" in avail else "IEF")

    if objective == "cagr":
        target_vols = [14.0, 18.0, 22.0, 26.0, 30.0]
        max_levs = [1.50, 1.75, 2.00, 2.25]
        drift_bands = [3.0, 5.0, 8.0]
        min_cash_pcts = [0.0, 5.0]
    else:
        target_vols = [8.0, 10.0, 12.0, 14.0, 16.0]
        max_levs = [1.00, 1.25, 1.50, 1.75]
        drift_bands = [1.5, 3.0, 5.0]
        min_cash_pcts = [5.0, 10.0, 15.0]

    fast_wins = [7, 10, 14]
    slow_wins = [30, 42, 63]
    fast_mults = [1.00, 1.15, 1.30]
    vol_floors = [3.0, 5.0]

    all_combos: List[Tuple] = list(
        itertools.product(
            valid_priors,
            target_vols,
            max_levs,
            drift_bands,
            min_cash_pcts,
            fast_wins,
            slow_wins,
            fast_mults,
            vol_floors,
        )
    )

    if int(budget) > 0 and len(all_combos) > int(budget):
        rng = random.Random(int(seed))
        all_combos = rng.sample(all_combos, int(budget))

    base_strat = copy.deepcopy(base_cfg.get("strategies", {}).get("civ_rbe", {}))
    items: List[Dict] = []
    for idx_c, (
        (p_nm, p_rows),
        tv,
        m_lev,
        db_p,
        mc_p,
        fw,
        sw,
        fm,
        vf,
    ) in enumerate(all_combos, start=1):
        if sw <= fw + 5:
            continue
        lbl = f"CIV({p_nm},TV={tv:.0f}%,MaxL={m_lev:.2f}x,F{fw}/S{sw}*M{fm:.2f},DB={db_p:.1f}%,Fl={mc_p:.0f}%)"
        sc = copy.deepcopy(base_strat) if base_strat else {}
        sc["name"] = lbl
        sc["description"] = f"CIV-RBE continuous vol-targeting candidate ({objective.upper()}-oriented)."
        sc["engine_mode"] = "Continuous Inverse-Vol Risk Budgeter (CIV-RBE)"
        sc["vol_basis"] = "Single Ticker"
        sc["vol_estimator"] = "Dual-Speed Max(Fast, Slow)"
        sc["signal_ticker"] = p_rows[0]["ticker"]
        sc["secondary_signal_ticker"] = "SPY"
        sc["use_total_return"] = True
        sc["signals"] = _base_signal_defaults()
        sc["haa"] = _base_haa_defaults()
        sc["hgsa"] = _base_hgsa_defaults()
        sc["civ_rbe"] = {
            "target_vol": float(tv),
            "fast_window": int(fw),
            "slow_window": int(sw),
            "fast_multiplier": float(fm),
            "vol_floor": float(vf),
            "max_gross_leverage": float(m_lev),
            "min_cash_weight_pct": float(mc_p),
            "drift_band_pct": float(db_p),
            "defensive_ticker": def_tkr,
            "risk_sleeves": copy.deepcopy(p_rows),
        }
        sc["allocations"] = {
            "Calm Bull": [{"ticker": r["ticker"], "weight": float(r["prior_weight"])} for r in p_rows],
            "Safe Assets": [{"ticker": def_tkr, "weight": 100.0}],
        }
        sc["backtest"] = _base_backtest_defaults(
            benchmark="60% SPY, 40% IEF",
            start_date="1990-01-01",
            rebalance_policy="Custom Drift Band",
            use_crisis_slippage=True,
            trading_cost_pct=0.08,
        )
        sc["backtest"]["drift_band_pct"] = float(db_p)
        sc["backtest"]["starting_value"] = 10000.0
        sc["backtest"]["recurring_cashflow"] = 0.0
        sc["backtest"]["one_time_cashflows"] = []

        items.append(
            {
                "hyp_id": f"civ_rbe_{objective}",
                "label": lbl,
                "free_params": 5,
                "coord": None,
                "cfg": sc,
            }
        )
    return items


def _worker_eval_civ_rbe_cand(item: Tuple[int, Dict, str, float]) -> Dict:
    idx, cand, split_iso, rf_annual = item
    res = run_backtest(_WORKER_PRICES_DF, cand["cfg"], rf_annual=rf_annual, include_sleeves=False)
    if res.get("error"):
        return {"idx": idx, "label": cand["label"], "error": res["error"]}

    nav = res["equity_df"]["Unit NAV"].dropna().astype(float)
    if len(nav) < 60:
        return {"idx": idx, "label": cand["label"], "error": "Insufficient history"}

    st_full = res["strategy_stats"]
    split_ts = pd.Timestamp(split_iso)
    tr_nav = nav[nav.index < split_ts]
    oos_nav = nav[nav.index >= split_ts]
    tr_st = compute_performance_stats(tr_nav, rf_annual=rf_annual) if len(tr_nav) >= 40 else {}
    oos_st = compute_performance_stats(oos_nav, rf_annual=rf_annual) if len(oos_nav) >= 40 else {}

    c_cfg = cand["cfg"].get("civ_rbe", {})
    return {
        "idx": idx,
        "label": cand["label"],
        "error": None,
        "Window": f"{nav.index[0].strftime('%Y-%m')}-{nav.index[-1].strftime('%Y-%m')}",
        "Target Vol (%)": float(c_cfg.get("target_vol", 12.0)),
        "Max Lev (x)": float(c_cfg.get("max_gross_leverage", 1.5)),
        "Fast/Slow": f"{int(c_cfg.get('fast_window', 10))}/{int(c_cfg.get('slow_window', 42))}",
        "Fast Mult": float(c_cfg.get("fast_multiplier", 1.15)),
        "Drift (%)": float(c_cfg.get("drift_band_pct", 3.0)),
        "Cash Floor (%)": float(c_cfg.get("min_cash_weight_pct", 5.0)),
        "Full CAGR (%)": round(float(st_full["cagr"]) * 100.0, 2),
        "Full Max DD (%)": round(float(st_full["max_drawdown"]) * 100.0, 2),
        "Full UPI": round(float(st_full["upi"]), 2),
        "Sharpe": round(float(st_full["sharpe"]), 2),
        "Sortino": round(float(st_full["sortino"]), 2),
        "OOS CAGR (%)": round(float(oos_st.get("cagr", np.nan)) * 100.0, 2) if oos_st else np.nan,
        "OOS Max DD (%)": round(float(oos_st.get("max_drawdown", np.nan)) * 100.0, 2) if oos_st else np.nan,
        "OOS UPI": round(float(oos_st.get("upi", np.nan)), 2) if oos_st else np.nan,
        "Train UPI": round(float(tr_st.get("upi", np.nan)), 2) if tr_st else np.nan,
        "Avg Risk-On (%)": round(float(res.get("avg_risk_on_pct", 0.0)), 1),
        "Rebal/Yr": round(float(res.get("switches_per_year", 0.0)), 2),
        "_cfg": cand["cfg"],
    }


def run_civ_rbe_optimization(
    prices_df: pd.DataFrame,
    cfg: Dict,
    objective: str = "upi",
    budget: int = 300,
    split_date: str = "2016-01-01",
    max_switches_yr: float = 40.0,
    max_dd_floor_pct: float = -65.0,
    n_workers: int = 1,
    seed: int = 42,
    show_progress: bool = True,
    rf_annual: float = 0.03,
) -> Tuple[pd.DataFrame, List[Dict]]:
    """
    Search CIV-RBE continuous volatility-targeting configurations to maximize either
    UPI or CAGR across parallel CPU workers, returning (leaderboard_df, import_ready_winners).
    """
    avail_t = {c for c in prices_df.columns if not prices_df[c].dropna().empty}
    cands = _build_civ_rbe_candidates(cfg, avail_t, objective=objective, budget=budget, seed=seed)
    if not cands:
        return pd.DataFrame(), []

    workers = max(1, min(int(n_workers), os.cpu_count() or int(n_workers), len(cands)))
    tasks = [(i, c, split_date, rf_annual) for i, c in enumerate(cands)]
    pbar = _CliProgressBar(total=len(tasks), label=f"[CIV-RBE {objective.upper()} Search]", workers=workers, enabled=show_progress)
    raw_rows: List[Dict] = []

    if workers > 1 and len(tasks) >= 2:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_pool_worker,
            initargs=(prices_df, rf_annual),
        ) as ex:
            futs = [ex.submit(_worker_eval_civ_rbe_cand, t) for t in tasks]
            for fut in as_completed(futs):
                raw_rows.append(fut.result())
                pbar.update(1)
    else:
        _init_pool_worker(prices_df, rf_annual)
        for t in tasks:
            raw_rows.append(_worker_eval_civ_rbe_cand(t))
            pbar.update(1)
    pbar.close()

    valid = [r for r in raw_rows if not r.get("error")]
    if not valid:
        return pd.DataFrame(), []

    df = pd.DataFrame(valid)
    passed_mask = (df["Rebal/Yr"] <= float(max_switches_yr) + 1e-9) & (df["Full Max DD (%)"] >= float(max_dd_floor_pct) - 1e-9)
    df["Guardrails"] = np.where(passed_mask, "PASS", "FAIL")

    sort_col = "Full CAGR (%)" if objective.lower() == "cagr" else "Full UPI"
    df["_pass_rank"] = passed_mask.astype(int)
    df = df.sort_values(by=["_pass_rank", sort_col, "OOS UPI"], ascending=[False, False, False]).drop(columns=["_pass_rank"]).reset_index(drop=True)

    winners: List[Dict] = []
    for _, row in df[df["Guardrails"] == "PASS"].head(15).iterrows():
        m_dict = {k: v for k, v in row.items() if k != "_cfg"}
        winners.append(
            {
                "label": str(row["label"]),
                "family": f"civ_rbe_{objective.lower()}",
                "metrics": m_dict,
                "strategy_config": row["_cfg"],
            }
        )

    return df.drop(columns=["_cfg"]), winners


def main_cli() -> None:
    if is_cloud_mode():
        raise SystemExit("CLI optimizer and Robustness Auditor are disabled in Cloud Mode.")

    default_cores = max(1, os.cpu_count() or 4)
    parser = argparse.ArgumentParser(
        description="Tactical Portfolio Lab Local CLI: Multi-Core Compositional Strategy Discovery & 4-Gate Robustness Auditor"
    )
    parser.add_argument(
        "--mode",
        choices=["discover", "audit", "meta-audit", "hgsa-search", "civ-rbe-search", "exhaustive", "haa-variants"],
        default="discover",
        help=(
            "discover = Novel compositional strategy discovery gated by all 4 tests (default); "
            "audit = 6 curated academic hypotheses; meta-audit = Multi-core Meta-Portfolio synergy & 4-gate blender; "
            "hgsa-search = High Growth Switch Adaptive (HGS-A) ablation/permutation search + 5-gate audit; "
            "exhaustive = single-strategy parameter sweep; haa-variants = HAA preset benchmark."
        ),
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=240,
        help="Number of novel compositional strategies to sample and test in --mode discover (default: 240).",
    )
    parser.add_argument(
        "--family",
        choices=["all", "daily", "monthly"],
        default="all",
        help="Strategy family for --mode discover (all, daily, monthly).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible discovery sampling.")
    parser.add_argument(
        "--hypotheses",
        nargs="+",
        default=["all"],
        help="Hypothesis IDs for --mode audit (all, low_corr_haa, low_corr_baa, vol_parity_haa, macro_filter_haa, vol_gate_switch, sma_rate_router).",
    )
    parser.add_argument(
        "--objective",
        choices=["upi", "cagr"],
        default="upi",
        help="Optimization target for --mode civ-rbe-search (upi or cagr; default: upi).",
    )
    parser.add_argument("--strategy", default="mid_ladder", help="Strategy key for --mode exhaustive.")
    parser.add_argument("--split-date", default="2016-01-01", help="Train/OOS split date for exhaustive/haa-variants.")
    parser.add_argument(
        "--workers",
        type=int,
        default=default_cores,
        help=f"Number of CPU cores to use in parallel (default: all {default_cores} detected cores).",
    )
    parser.add_argument("--min-dsr", type=float, default=0.90, help="Gate 4 minimum Deflated Sharpe Ratio probability.")
    parser.add_argument("--min-wf-upi", type=float, default=0.75, help="Gate 1 minimum Walk-Forward OOS UPI.")
    parser.add_argument("--min-plateau", type=float, default=0.85, help="Gate 2 minimum Neighbor Plateau UPI ratio.")
    parser.add_argument("--max-switches", type=float, default=12.0, help="Max switches/rotations per year guardrail.")
    parser.add_argument("--max-dd", type=float, default=-55.0, help="Worst allowed Full Max DD (%) guardrail.")
    parser.add_argument(
        "--prior-trials",
        type=int,
        default=0,
        help="Extra prior trials from earlier runs to add into Gate 4 DSR penalty (honest cumulative multiple-testing accounting).",
    )
    parser.add_argument(
        "--all-gates",
        action="store_true",
        help="Force running Gate 2 & Gate 3 even on candidates that already failed Gate 1 or Gate 4 (slower, full diagnostic table).",
    )
    parser.add_argument("--no-progress", action="store_true", help="Disable live CLI progress bar.")
    parser.add_argument("--offline", action="store_true", help="Use local sim_database.sqlite only (no Yahoo download).")
    parser.add_argument("--export", default="", help="Optional CSV output path for the full report.")
    parser.add_argument(
        "--save-winners",
        default="",
        help="Optional JSON output path to save ready-to-load strategy configs that pass all 4 gates.",
    )
    parser.add_argument(
        "--anchor",
        default="all-core",
        help="Anchor strategy for --mode meta-audit (e.g., mid_ladder, lv_ladder, haa_lab, baa_g12, all-core, or none).",
    )
    parser.add_argument(
        "--winners-file",
        default="discovery_winners.json",
        help="Optional discovery_winners.json path to include deduplicated novel companions in --mode meta-audit.",
    )
    parser.add_argument(
        "--no-winners",
        action="store_true",
        help="Ignore discovery_winners.json in --mode meta-audit (blend core strategies + static anchors only).",
    )
    parser.add_argument(
        "--max-winners",
        type=int,
        default=15,
        help="Max diverse discovered winners to pull from --winners-file in --mode meta-audit (default: 15).",
    )
    parser.add_argument(
        "--sleeves",
        type=int,
        choices=[2, 3],
        default=2,
        help="Number of blended sleeves in --mode meta-audit (2 or 3; default: 2).",
    )
    parser.add_argument(
        "--no-static",
        action="store_true",
        help="Exclude static ETF anchors (RSSB, SPY, RSBT, GLDM) in --mode meta-audit.",
    )
    parser.add_argument(
        "--allow-same-family",
        action="store_true",
        help="Allow blending strategies from the same engine archetype in --mode meta-audit (off by default).",
    )
    parser.add_argument(
        "--max-blends",
        type=int,
        default=1500,
        help="Safety cap on total coarse blends evaluated in --mode meta-audit (default: 1500).",
    )
    parser.add_argument(
        "--min-synergy",
        type=float,
        default=0.05,
        help="Meta-Gate 1 minimum WF OOS UPI Lift over weighted standalone sleeves (default: 0.05).",
    )
    parser.add_argument(
        "--max-stress-corr",
        type=float,
        default=0.65,
        help="Meta-Gate 3 maximum allowed Stress-Day (SPY < -1%) pairwise correlation (default: 0.65).",
    )
    parser.add_argument(
        "--min-dd-saved",
        type=float,
        default=1.0,
        help="Meta-Gate 3 minimum Max Drawdown reduction (pts) vs weighted standalone sleeves (default: 1.0).",
    )
    parser.add_argument(
        "--save-meta",
        default="",
        help="Optional JSON output path to save 4-gate winning Meta-Portfolios for 1-click import into the UI Blender tab.",
    )
    parser.add_argument(
        "--ablation-only",
        action="store_true",
        help="In --mode hgsa-search, run only the baseline + clean single-pillar ablations.",
    )
    parser.add_argument(
        "--require-meta-lift",
        action="store_true",
        help="In --mode hgsa-search, enforce Gate 5 (50/50 FactorReal9 blend must match or beat baseline blend without inflating stress correlation).",
    )
    args = parser.parse_args()

    cfg = load_config()
    show_pb = not args.no_progress

    if args.mode == "discover":
        print(
            f"Compositional Discovery: loading up to {len(DISCOVERY_ALL_TICKERS)} tickers | "
            f"budget={args.budget}, family={args.family}, workers={args.workers} cores..."
        )
        px_df = _load_cli_prices(cfg, DISCOVERY_ALL_TICKERS, offline=args.offline)
        t0 = time.time()
        rep_df, winners = run_compositional_discovery_audit(
            prices_df=px_df,
            budget=args.budget,
            family=args.family,
            seed=args.seed,
            n_workers=args.workers,
            min_dsr=args.min_dsr,
            min_wf_upi=args.min_wf_upi,
            min_neighbor_ratio=args.min_plateau,
            max_switches_yr=args.max_switches,
            max_dd_floor_pct=args.max_dd,
            prior_trials=args.prior_trials,
            run_all_gates=args.all_gates,
            show_progress=show_pb,
        )
        _print_audit_summary(rep_df, time.time() - t0, args)
        if args.export and not rep_df.empty:
            rep_df.to_csv(args.export, index=False)
            print(f"\nSaved full discovery audit CSV to {args.export}")
        if args.save_winners:
            with open(args.save_winners, "w", encoding="utf-8") as f:
                json.dump(winners, f, indent=2)
            print(f"Saved {len(winners)} 4-gate winner config(s) to {args.save_winners}")

    elif args.mode == "audit":
        hyps = _build_research_hypotheses(cfg, args.hypotheses)
        req_t = set()
        for h in hyps:
            for c in h["candidates"]:
                req_t.update(collect_required_tickers(c["cfg"]))
        print(f"Curated Audit: loading {len(req_t)} tickers across {len(hyps)} hypotheses | workers={args.workers} cores...")
        px_df = _load_cli_prices(cfg, sorted(req_t), offline=args.offline)
        t0 = time.time()
        rep_df = run_hypothesis_robustness_audit(
            prices_df=px_df,
            cfg=cfg,
            hypothesis_ids=args.hypotheses,
            min_dsr=args.min_dsr,
            min_wf_upi=args.min_wf_upi,
            min_neighbor_ratio=args.min_plateau,
            n_workers=args.workers,
            show_progress=show_pb,
            run_all_gates=args.all_gates,
            prior_trials=args.prior_trials,
        )
        _print_audit_summary(rep_df, time.time() - t0, args)
        if args.export and not rep_df.empty:
            rep_df.to_csv(args.export, index=False)
            print(f"\nSaved full audit CSV to {args.export}")

    elif args.mode == "meta-audit":
        w_file = "" if args.no_winners else args.winners_file
        if w_file and not os.path.exists(w_file):
            w_file = ""
        pool_preview, auto_pt = _build_meta_audit_pool(
            cfg=cfg,
            winners_file=w_file,
            max_winners=args.max_winners,
            include_static=(not args.no_static),
        )
        req_t = {"SPY"}
        for p in pool_preview:
            if p.get("is_static"):
                req_t.add(p["static_ticker"])
            elif p.get("strategy_config"):
                req_t.update(collect_required_tickers(p["strategy_config"]))

        # Stricter sensible defaults for second-stage meta-blending unless user explicitly overrides
        eff_wf_upi = args.min_wf_upi if args.min_wf_upi != 0.75 else 1.00
        eff_plateau = args.min_plateau if args.min_plateau != 0.85 else 0.90
        eff_dsr = args.min_dsr if args.min_dsr != 0.90 else 0.95
        eff_max_dd = args.max_dd if args.max_dd != -55.0 else -45.0
        args.min_wf_upi = eff_wf_upi
        args.min_plateau = eff_plateau
        args.min_dsr = eff_dsr

        print(
            f"Meta-Portfolio Audit: loading {len(req_t)} tickers for {len(pool_preview)} sleeves "
            f"(anchor={args.anchor}, sleeves={args.sleeves}, winners={'none' if not w_file else w_file}, "
            f"auto_prior_trials={auto_pt}, workers={args.workers} cores)..."
        )
        px_df = _load_cli_prices(cfg, sorted(req_t), offline=args.offline)
        t0 = time.time()
        rep_df, meta_winners = run_meta_portfolio_robustness_audit(
            prices_df=px_df,
            cfg=cfg,
            winners_file=w_file,
            anchor=args.anchor,
            n_sleeves=args.sleeves,
            max_winners=args.max_winners,
            include_static=(not args.no_static),
            allow_same_family=args.allow_same_family,
            max_blends=args.max_blends,
            n_workers=args.workers,
            min_wf_upi=eff_wf_upi,
            min_synergy=args.min_synergy,
            min_plateau=eff_plateau,
            max_stress_corr=args.max_stress_corr,
            min_dd_saved=args.min_dd_saved,
            min_dsr=eff_dsr,
            max_dd_floor_pct=eff_max_dd,
            prior_trials=args.prior_trials,
            show_progress=show_pb,
        )
        _print_meta_audit_summary(rep_df, time.time() - t0, args)
        if args.export and not rep_df.empty:
            rep_df.to_csv(args.export, index=False)
            print(f"\nSaved full meta-audit CSV to {args.export}")
        if args.save_meta:
            with open(args.save_meta, "w", encoding="utf-8") as f:
                json.dump(meta_winners, f, indent=2)
            print(f"Saved {len(meta_winners)} 4-gate Meta-Portfolio winner(s) to {args.save_meta}")

    elif args.mode == "hgsa-search":
        print(
            f"HGS-Adaptive Upgrade Search: loading {len(HGSA_SEARCH_TICKERS)} tickers | "
            f"budget={args.budget}, ablation_only={args.ablation_only}, workers={args.workers} cores..."
        )
        px_df = _load_cli_prices(cfg, HGSA_SEARCH_TICKERS, offline=args.offline)
        t0 = time.time()
        eff_wf = args.min_wf_upi if args.min_wf_upi != 0.75 else 1.00
        eff_sw = args.max_switches if args.max_switches != 12.0 else 6.0
        eff_dd = args.max_dd if args.max_dd != -55.0 else -50.0
        args.min_wf_upi = eff_wf
        rep_df, winners = run_hgsa_upgrade_search(
            prices_df=px_df,
            cfg=cfg,
            budget=args.budget,
            ablation_only=args.ablation_only,
            seed=args.seed,
            n_workers=args.workers,
            min_dsr=args.min_dsr,
            min_wf_upi=eff_wf,
            min_neighbor_ratio=args.min_plateau,
            max_switches_yr=eff_sw,
            max_dd_floor_pct=eff_dd,
            require_meta_lift=args.require_meta_lift,
            prior_trials=args.prior_trials,
            run_all_gates=args.all_gates,
            show_progress=show_pb,
        )
        _print_audit_summary(rep_df, time.time() - t0, args)
        if not rep_df.empty and "Blend50_FR9_UPI" in rep_df.columns:
            show_g5 = rep_df[rep_df["Blend50_FR9_UPI"].notna()][
                [
                    "Candidate", "Full CAGR (%)", "Full Max DD (%)", "Full UPI", "WF OOS UPI",
                    "Blend50_FR9_UPI", "Blend50_FR9_DD (%)", "Blend50_StressCorr",
                    "Blend_UPI_vs_Base", "Gate5_MetaBlend", "Verdict",
                ]
            ].head(20)
            if not show_g5.empty:
                print("\n=== GATE 5: 50/50 BLEND WITH FACTORREAL9 (VS BASELINE HIGH GROWTH SWITCH) ===")
                print(show_g5.to_string(index=False))
        if args.export and not rep_df.empty:
            rep_df.to_csv(args.export, index=False)
            print(f"\nSaved HGS-Adaptive audit CSV to {args.export}")
        if args.save_winners:
            with open(args.save_winners, "w", encoding="utf-8") as f:
                json.dump(winners, f, indent=2)
            print(f"Saved {len(winners)} winning HGS-Adaptive config(s) to {args.save_winners}")

    elif args.mode == "civ-rbe-search":
        print(
            f"CIV-RBE Search (objective={args.objective.upper()}): loading {len(CIV_RBE_SEARCH_TICKERS)} tickers | "
            f"budget={args.budget}, workers={args.workers} cores..."
        )
        px_df = _load_cli_prices(cfg, CIV_RBE_SEARCH_TICKERS, offline=args.offline)
        t0 = time.time()
        eff_sw = args.max_switches if args.max_switches != 12.0 else 60.0
        eff_dd = args.max_dd if args.max_dd != -55.0 else (-70.0 if args.objective == "cagr" else -45.0)
        rep_df, winners = run_civ_rbe_optimization(
            prices_df=px_df,
            cfg=cfg,
            objective=args.objective,
            budget=args.budget,
            split_date=args.split_date,
            max_switches_yr=eff_sw,
            max_dd_floor_pct=eff_dd,
            n_workers=args.workers,
            seed=args.seed,
            show_progress=show_pb,
        )
        elap = time.time() - t0
        if rep_df.empty:
            print("No valid CIV-RBE candidates evaluated.")
        else:
            print(f"Completed CIV-RBE search in {elap:.1f}s ({len(rep_df)} evaluated, {len(winners)} passed guardrails).")
            show_cols = [
                c for c in [
                    "label", "Window", "Target Vol (%)", "Max Lev (x)", "Fast/Slow", "Drift (%)",
                    "Full CAGR (%)", "Full Max DD (%)", "Full UPI", "OOS CAGR (%)", "OOS UPI",
                    "Avg Risk-On (%)", "Rebal/Yr", "Guardrails",
                ] if c in rep_df.columns
            ]
            print(rep_df[show_cols].head(20).to_string(index=False))
            if args.export:
                rep_df.to_csv(args.export, index=False)
                print(f"Saved full CIV-RBE leaderboard CSV to {args.export}")
            if args.save_winners:
                with open(args.save_winners, "w", encoding="utf-8") as f:
                    json.dump(winners, f, indent=2)
                print(f"Saved {len(winners)} CIV-RBE winner config(s) to {args.save_winners}")

    elif args.mode == "haa-variants":
        req_t = {"TIP", "SPY", "BIL", "HYG", "IEF", "SHY", "PULS"}
        for nm in HAA_PRESET_NAMES:
            p = STRATEGY_PRESETS.get(nm, {}).get("haa", {})
            for r in p.get("offensive_universe", []):
                req_t.add(r["ticker"])
                if r.get("lev2x_ticker"):
                    req_t.add(r["lev2x_ticker"])
            for r in p.get("defensive_universe", []):
                req_t.add(r["ticker"])
        px_df = _load_cli_prices(cfg, sorted(req_t), offline=args.offline)
        df_haa = run_haa_variant_comparison(px_df, cfg["strategies"]["haa_lab"], split_date=args.split_date)
        print(df_haa.to_string(index=False))
        if args.export:
            df_haa.to_csv(args.export, index=False)
            print(f"\nSaved HAA variant report to {args.export}")

    else:
        sk = args.strategy if args.strategy in cfg["strategies"] else "mid_ladder"
        base_sc = cfg["strategies"][sk]
        space = default_search_space()
        req_t = set(collect_required_tickers(base_sc)) | {"^VIX", "^VIX3M", "SPY"}
        px_df = _load_cli_prices(cfg, sorted(req_t), offline=args.offline)
        total_sp = len(build_candidate_specs(space))
        pbar = _CliProgressBar(total=total_sp, label="[Exhaustive Sweep]", workers=args.workers, enabled=show_pb)

        def _pb_cb(done_n: int, _tot_n: int) -> None:
            pbar.set_progress(done_n)

        res_df, meta = run_exhaustive_analysis(
            prices_df=px_df,
            base_strat_cfg=base_sc,
            space=space,
            split_date=args.split_date,
            n_workers=args.workers,
            progress_cb=_pb_cb,
        )
        pbar.close()
        print(f"Evaluated {meta['total_tested']} combos in {meta['elapsed_sec']:.1f}s ({meta['passed_guardrails']} passed).")
        if not res_df.empty:
            out_df = res_df.sort_values(by="Robust UPI", ascending=False).drop(columns=["_spec"])
            print(out_df.head(20).to_string(index=False))
            if args.export:
                out_df.to_csv(args.export, index=False)
                print(f"\nSaved exhaustive leaderboard to {args.export}")


if __name__ == "__main__":
    main_cli()
