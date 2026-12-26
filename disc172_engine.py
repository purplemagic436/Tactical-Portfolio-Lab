"""
disc172_engine.py
=================
Independent pure-NumPy/Pandas rebuild of Neutrino Quant v6.4.6 Discovery #172
(roth_adaptive_switch) for Tactical Portfolio Lab verification and visual backtesting.

Supports four variants on the exact same chassis:
  - full_ensemble       : All 4 members (M1-M4) with exact Section 9.3 weights
  - m2_only             : Cleanest 4-factor, same-sign member (M2) only
  - zero_signal_chassis : Flat alpha (pure inv-vol offensive + QQQ switch + defensive ballast)
  - Any variant with dedupe_gold=True (removes duplicate GLD, keeping GLDM)
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

DISC172_ENGINE_MODE = "Discovery #172 Adaptive Switch"

DISC172_TICKERS: List[str] = [
    "CTA", "DBMF", "GLD", "GLDM", "KMLM", "QLD", "QQQ", "ROM", "SMH",
    "SOXL", "SSO", "TECL", "TQQQ", "UGL", "UPRO", "UUP", "XLK",
]

DISC172_VARIANTS: List[str] = [
    "full_ensemble",
    "m2_only",
    "zero_signal_chassis",
]

DISC172_MEMBERS: Dict[str, List[Dict]] = {
    "full_ensemble": [
        {
            "alpha_smooth": 0.10,
            "weights": {
                "126d_BetaRes_Momentum": 0.408802,
                "60d_LowVolOfVol": -0.112411,
                "20d_PosSkewness": -0.161586,
                "20d_LowDownsideSemiVol": 0.259089,
                "60d_Trend_Efficiency_ER": 0.058111,
            },
        },
        {
            "alpha_smooth": 0.10,
            "weights": {
                "126d_BetaRes_Momentum": 0.215337,
                "60d_LowVolOfVol": 0.268588,
                "60d_Abs_Trend_TSMom": 0.225680,
                "60d_Trend_Efficiency_ER": 0.290394,
            },
        },
        {
            "alpha_smooth": 0.18,
            "weights": {
                "126d_BetaRes_Momentum": -0.075397,
                "60d_LowVolOfVol": 0.189666,
                "20d_PosSkewness": 0.013942,
                "200d_Price_vs_SMA": 0.203810,
                "20d_LowDownsideBeta": -0.414569,
                "60d_Sortino_Trend": 0.102617,
            },
        },
        {
            "alpha_smooth": 0.10,
            "weights": {
                "126d_BetaRes_Momentum": 0.127403,
                "Mom_Acceleration_20v126": -0.143394,
                "60d_Abs_Trend_TSMom": 0.284033,
                "13612U_Unweighted_Mom": 0.103029,
                "60d_Sortino_Trend": 0.342140,
            },
        },
    ],
    "m2_only": [
        {
            "alpha_smooth": 0.10,
            "weights": {
                "126d_BetaRes_Momentum": 0.215337,
                "60d_LowVolOfVol": 0.268588,
                "60d_Abs_Trend_TSMom": 0.225680,
                "60d_Trend_Efficiency_ER": 0.290394,
            },
        },
    ],
    "zero_signal_chassis": [
        {
            "alpha_smooth": 0.10,
            "weights": {},
        },
    ],
}


def base_disc172_defaults() -> Dict:
    return {
        "variant": "full_ensemble",
        "dedupe_gold": False,
        "vol_hi_pct": 27.0,
        "vol_lo_pct": 22.5,
        "bull_off_budget_pct": 70.0,
        "bear_off_budget_pct": 0.0,
        "max_pos_weight_pct": 45.0,
        "min_price": 5.0,
        "min_dollar_vol": 2_000_000.0,
        "spaxx_carry_pct": 4.0,
        "tickers": list(DISC172_TICKERS),
        "live_etf_start_date": "2015-01-02",
        "prefer_live_cache": True,
        "prices_csv_path": os.path.join(os.path.dirname(os.path.abspath(__file__)), "disc172_cache", "prices_live.csv"),
        "volume_csv_path": os.path.join(os.path.dirname(os.path.abspath(__file__)), "disc172_cache", "volume_live.csv"),
    }


def _rolling_sum_causal(x: np.ndarray, window: int) -> np.ndarray:
    t_len = x.shape[0]
    out = np.zeros_like(x, dtype=np.float64)
    if t_len < window:
        return out
    cs = np.cumsum(x, axis=0, dtype=np.float64)
    out[window - 1] = cs[window - 1]
    out[window:] = cs[window:] - cs[:-window]
    return out


def _rolling_mean_1d_causal(x: np.ndarray, window: int) -> np.ndarray:
    t_len = len(x)
    out = x.astype(np.float64).copy()
    if t_len < 2:
        return out
    cs = np.cumsum(out, dtype=np.float64)
    w = min(window, t_len)
    denom = np.arange(1, t_len + 1, dtype=np.float64)
    out[:w] = cs[:w] / denom[:w]
    if t_len > w:
        out[w:] = (cs[w:] - cs[:-w]) / float(w)
    return out


def _rolling_std_causal(x: np.ndarray, window: int, default: float = 0.015) -> np.ndarray:
    t_len = x.shape[0]
    out = np.full_like(x, default, dtype=np.float64)
    if t_len < window:
        return out
    win = np.lib.stride_tricks.sliding_window_view(x, window, axis=0)
    out[window - 1 :] = np.std(win, axis=-1, ddof=1) + 1e-6
    return out


def _rolling_skew_causal(x: np.ndarray, window: int) -> np.ndarray:
    t_len = x.shape[0]
    out = np.zeros_like(x, dtype=np.float64)
    if t_len < window:
        return out
    win = np.lib.stride_tricks.sliding_window_view(x, window, axis=0)
    c = win - np.mean(win, axis=-1, keepdims=True)
    sd = np.std(c, axis=-1, ddof=1, keepdims=True) + 1e-6
    out[window - 1 :] = np.clip(np.mean((c / sd) ** 3, axis=-1), -4.0, 4.0)
    return out


def _lag_pct_ret(px_mat: np.ndarray, lag_d: int) -> np.ndarray:
    out_r = np.zeros_like(px_mat, dtype=np.float64)
    if px_mat.shape[0] > lag_d:
        prev = np.maximum(px_mat[:-lag_d], 1e-4)
        valid_p = px_mat[:-lag_d] > 1e-4
        out_r[lag_d:] = np.where(valid_p, (px_mat[lag_d:] / prev) - 1.0, 0.0)
    return np.clip(out_r, -0.95, 5.0)


def _masked_cs_zscore(x: np.ndarray, mask: np.ndarray, clip: float = 3.0) -> np.ndarray:
    m = mask.astype(np.float64)
    cnt = np.maximum(m.sum(axis=1, keepdims=True), 1.0)
    xc = np.where(mask, x, 0.0)
    mean = xc.sum(axis=1, keepdims=True) / cnt
    diff = np.where(mask, xc - mean, 0.0)
    var = (diff * diff).sum(axis=1, keepdims=True) / np.maximum(cnt, 2.0)
    z = np.clip(diff / np.sqrt(var + 1e-8), -clip, clip)
    return np.where(mask, z, 0.0)


def _load_optional_volume(d_cfg: Dict, vol_df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    if vol_df is not None:
        return vol_df
    vp = str(d_cfg.get("volume_csv_path", "") or "").strip()
    if vp and os.path.exists(vp):
        try:
            vdf = pd.read_csv(vp, index_col=0, parse_dates=True)
            vdf.index = pd.to_datetime(vdf.index).tz_localize(None)
            return vdf.sort_index()
        except Exception:
            return None
    return None


def compute_disc172_weights(
    prices_df: pd.DataFrame,
    d_cfg: Optional[Dict] = None,
    vol_df: Optional[pd.DataFrame] = None,
) -> Dict:
    cfg = dict(base_disc172_defaults())
    if d_cfg:
        cfg.update(d_cfg)

    variant = str(cfg.get("variant", "full_ensemble"))
    if variant not in DISC172_MEMBERS:
        variant = "full_ensemble"
    dedupe_gold = bool(cfg.get("dedupe_gold", False))
    req_tickers = [t.strip().upper() for t in cfg.get("tickers", DISC172_TICKERS) if t.strip()]
    cols = [t for t in req_tickers if t in prices_df.columns and not (dedupe_gold and t == "GLD")]

    if "SPY" not in prices_df.columns:
        return {"error": "Discovery #172 requires SPY in prices_df for 60d rolling OLS beta."}
    if "QQQ" not in cols:
        return {"error": "Discovery #172 requires QQQ in prices_df for the 20d downside-semivol switch."}
    if len(cols) < 6:
        return {"error": f"Discovery #172 requires at least 6 universe tickers in prices_df (found {len(cols)})."}

    px_sorted = prices_df.sort_index()
    if bool(cfg.get("prefer_live_cache", True)):
        pp = str(cfg.get("prices_csv_path", "") or "").strip()
        if pp and os.path.exists(pp):
            try:
                cpx = pd.read_csv(pp, index_col=0, parse_dates=True)
                cpx.index = pd.to_datetime(cpx.index).tz_localize(None)
                cpx = cpx.sort_index()
                tail = px_sorted.loc[px_sorted.index > cpx.index.max()]
                if not tail.empty:
                    cpx = pd.concat([cpx, tail.reindex(columns=cpx.columns)], axis=0)
                px_sorted = cpx
                cols = [t for t in req_tickers if t in px_sorted.columns and not (dedupe_gold and t == "GLD")]
            except Exception:
                pass
    live_start = str(cfg.get("live_etf_start_date", "") or "").strip()
    if live_start:
        px_sorted = px_sorted.loc[px_sorted.index >= pd.Timestamp(live_start)]
    close_df = px_sorted[cols].copy()
    # Trim leading all-NaN rows before universe data starts
    first_valid = close_df.notna().any(axis=1)
    if not first_valid.any():
        return {"error": "No valid prices found for Discovery #172 universe."}
    close_df = close_df.loc[first_valid.idxmax() :]
    bench_s = px_sorted["SPY"].reindex(close_df.index).ffill().bfill()

    ret_df = close_df.pct_change(fill_method=None)
    mkt_ret_s = bench_s.pct_change(fill_method=None).fillna(0.0)

    v_loaded = _load_optional_volume(cfg, vol_df)
    has_volume = v_loaded is not None
    if has_volume:
        v_al = v_loaded.reindex(index=close_df.index, columns=cols).fillna(0.0)
    else:
        v_al = pd.DataFrame(0.0, index=close_df.index, columns=cols)

    # Match gpu_engine.py L257-L269 exact alignment (drop first return row)
    close_df = close_df.iloc[1:]
    v_al = v_al.iloc[1:]
    ret_df = ret_df.iloc[1:]
    mkt_ret_s = mkt_ret_s.iloc[1:]
    idx = ret_df.index
    t_len, n_assets = ret_df.shape

    raw_valid = close_df.notna().to_numpy(dtype=bool) & ret_df.notna().to_numpy(dtype=bool)
    close_np = np.nan_to_num(close_df.to_numpy(dtype=np.float64), nan=0.0)
    dvol_df = (close_df.fillna(0.0) * v_al).rolling(20, min_periods=5).median().fillna(0.0)
    dvol_np = dvol_df.to_numpy(dtype=np.float64)

    R = np.clip(np.nan_to_num(ret_df.to_numpy(dtype=np.float64), nan=0.0), -0.80, 3.0)
    Rm = np.clip(np.nan_to_num(mkt_ret_s.to_numpy(dtype=np.float64), nan=0.0), -0.25, 0.25)

    min_price = float(cfg.get("min_price", 5.0))
    min_dvol = float(cfg.get("min_dollar_vol", 2_000_000.0))
    hist_cnt = _rolling_sum_causal(raw_valid.astype(np.float64), 65)
    tradable_mask = raw_valid & (hist_cnt >= 55.0) & (close_np >= min_price) & (dvol_np >= min_dvol)
    vol_gate_active = True
    if float(tradable_mask.astype(np.float64).sum(axis=1).mean()) < 6.0:
        tradable_mask = raw_valid & (hist_cnt >= 55.0) & (close_np >= min_price)
        vol_gate_active = False

    # 1. Causal 60d OLS beta & downside beta (exact match to gpu_engine.py L296-L323)
    beta_w = 60
    beta = np.ones((t_len, n_assets), dtype=np.float64)
    downside_beta = np.ones((t_len, n_assets), dtype=np.float64)
    if t_len >= beta_w:
        r_win = np.lib.stride_tricks.sliding_window_view(R, beta_w, axis=0)
        m_win = np.lib.stride_tricks.sliding_window_view(Rm, beta_w, axis=0)[:, None, :]
        v_win = np.lib.stride_tricks.sliding_window_view(raw_valid.astype(np.float64), beta_w, axis=0)
        v_cnt = np.maximum(v_win.sum(axis=-1, keepdims=True), 10.0)
        r_mean = (r_win * v_win).sum(axis=-1, keepdims=True) / v_cnt
        m_mean = (m_win * v_win).sum(axis=-1, keepdims=True) / v_cnt
        r_c = (r_win - r_mean) * v_win
        m_c = (m_win - m_mean) * v_win
        cov = (r_c * m_c).sum(axis=-1) / v_cnt[..., 0]
        var = (m_c * m_c).sum(axis=-1) / v_cnt[..., 0] + 1e-8
        beta_est = np.clip(cov / var, -2.5, 3.5)
        has_enough = v_win.sum(axis=-1) >= (beta_w * 0.7)
        beta[beta_w - 1 :] = np.where(has_enough, beta_est, 1.0)

        dn_mask = v_win * (m_win < 0.0).astype(np.float64)
        dn_cnt = np.maximum(dn_mask.sum(axis=-1, keepdims=True), 5.0)
        dn_cov = (r_win * m_win * dn_mask).sum(axis=-1) / dn_cnt[..., 0]
        dn_var = ((m_win ** 2) * dn_mask).sum(axis=-1) / dn_cnt[..., 0] + 1e-8
        dn_est = np.clip(dn_cov / dn_var, -2.5, 3.5)
        downside_beta[beta_w - 1 :] = np.where(has_enough, dn_est, beta[beta_w - 1 :])

    beta_lag = np.roll(beta, shift=1, axis=0)
    beta_lag[0] = 1.0
    res_ret = np.where(raw_valid, R - beta_lag * Rm[:, None], 0.0)

    # 2. Volatility, Skew, & Active Features (exact match to gpu_engine.py L353-L432)
    vol_20 = _rolling_std_causal(res_ret, 20, default=0.015)
    raw_vol_20 = _rolling_std_causal(R, 20, default=0.015)
    vol_of_vol = _rolling_std_causal(vol_20, 60, default=0.005)
    skew_20 = _rolling_skew_causal(res_ret, 20)

    r10 = _rolling_sum_causal(res_ret, 10)
    r20 = _rolling_sum_causal(res_ret, 20)
    r126 = _rolling_sum_causal(res_ret, 126)

    raw_r60 = _rolling_sum_causal(R, 60)
    tsmom_60 = np.clip(raw_r60 / (raw_vol_20 * np.sqrt(60.0)), -3.0, 3.0)

    px_sma200 = _rolling_sum_causal(close_np, 200) / 200.0
    px_vs_sma200 = np.where(px_sma200 > 1e-4, (close_np / np.maximum(px_sma200, 1e-4)) - 1.0, 0.0)

    mom_13612u = 0.25 * (
        _lag_pct_ret(close_np, 21)
        + _lag_pct_ret(close_np, 63)
        + _lag_pct_ret(close_np, 126)
        + _lag_pct_ret(close_np, 252)
    )

    neg_r_sq = np.minimum(R, 0.0) ** 2
    dsemi_20_mat = np.sqrt(np.maximum(_rolling_sum_causal(neg_r_sq, 20) / 20.0, 1e-10) * 252.0)
    dsemi_60_mat = np.sqrt(np.maximum(_rolling_sum_causal(neg_r_sq, 60) / 60.0, 1e-10) * 252.0)

    abs_r_sum60 = np.maximum(_rolling_sum_causal(np.abs(R), 60), 1e-4)
    trend_er60 = np.clip(raw_r60 / abs_r_sum60, -1.0, 1.0)
    sortino_trend60 = np.clip(raw_r60 / (dsemi_60_mat / np.sqrt(4.2) + 1e-4), -4.0, 4.0)

    z_feats = {
        "126d_BetaRes_Momentum": _masked_cs_zscore(r126 - r10, tradable_mask),
        "Mom_Acceleration_20v126": _masked_cs_zscore((r20 / 20.0) - (r126 / 126.0), tradable_mask),
        "60d_LowVolOfVol": _masked_cs_zscore(-vol_of_vol, tradable_mask),
        "20d_PosSkewness": _masked_cs_zscore(skew_20, tradable_mask),
        "60d_Abs_Trend_TSMom": _masked_cs_zscore(tsmom_60, tradable_mask),
        "200d_Price_vs_SMA": _masked_cs_zscore(px_vs_sma200, tradable_mask),
        "20d_LowDownsideBeta": _masked_cs_zscore(-downside_beta, tradable_mask),
        "13612U_Unweighted_Mom": _masked_cs_zscore(mom_13612u, tradable_mask),
        "20d_LowDownsideSemiVol": _masked_cs_zscore(-dsemi_20_mat, tradable_mask),
        "60d_Trend_Efficiency_ER": _masked_cs_zscore(trend_er60, tradable_mask),
        "60d_Sortino_Trend": _masked_cs_zscore(sortino_trend60, tradable_mask),
    }

    # 3. Discrete Symmetric QQQ 20d Downside-Semivol Hysteresis Switch (L186-L212)
    qqq_r = R[:, cols.index("QQQ")]
    neg_qqq_sq = np.minimum(qqq_r, 0.0) ** 2
    dsemi_qqq = np.sqrt(np.maximum(_rolling_mean_1d_causal(neg_qqq_sq, 20), 1e-10) * 252.0)

    hi_thr = max(0.16, float(cfg.get("vol_hi_pct", 27.0)) / 100.0)
    lo_thr = max(0.12, float(cfg.get("vol_lo_pct", 22.5)) / 100.0)
    regime_score = np.ones(t_len, dtype=np.float64)
    risk_on = True
    for ti in range(t_len):
        dv = float(dsemi_qqq[ti])
        if risk_on and dv > hi_thr:
            risk_on = False
        elif (not risk_on) and dv < lo_thr:
            risk_on = True
        regime_score[ti] = 1.0 if risk_on else 0.0

    bull_l = float(np.clip(float(cfg.get("bull_off_budget_pct", 70.0)) / 100.0, 0.50, 1.0))
    bear_l = float(np.clip(float(cfg.get("bear_off_budget_pct", 0.0)) / 100.0, 0.0, bull_l))
    net_exp_t = bear_l + regime_score * (bull_l - bear_l)
    def_budget_t = np.maximum(1.0 - net_exp_t, 0.0)

    # 4. Calendar Month-End Indices (L446-L451 & L730-L737)
    me_flags = np.zeros(t_len, dtype=bool)
    if t_len > 1:
        months = idx.month.to_numpy()
        me_flags[:-1] = months[:-1] != months[1:]
        me_flags[0] = True
    t_idx = np.arange(t_len, dtype=np.int64)
    last_me_idx = np.maximum.accumulate(np.where(me_flags, t_idx, 0))
    prev_me_idx = last_me_idx[np.maximum(last_me_idx - 1, 0)]

    # 5. Per-Member Portfolio Projection (exact match to gpu_engine.py L558-L763)
    m_f = tradable_mask.astype(np.float64)
    n_active = np.maximum(m_f.sum(axis=1, keepdims=True), 4.0)
    max_pos_wt = float(cfg.get("max_pos_weight_pct", 45.0)) / 100.0
    eff_cap = np.maximum(max_pos_wt, 1.15 / (n_active * 0.5))

    off_cand = tradable_mask & (beta >= 0.85)
    has_off = off_cand.sum(axis=1, keepdims=True) >= 3
    off_mask = np.where(has_off, off_cand, tradable_mask)

    safe_mask = tradable_mask & (beta < 0.45) & (mom_13612u > 0.0)
    v_sm_d = _rolling_sum_causal(np.maximum(vol_20, 0.005), 40) / 40.0
    inv_v_d = 1.0 / np.maximum(v_sm_d, 0.005)
    raw_def = np.where(safe_mask, inv_v_d, 0.0)
    n_safe = safe_mask.astype(np.float64).sum(axis=1, keepdims=True)
    def_fill = np.clip(n_safe / 2.0, 0.0, 1.0)
    def_sum = raw_def.sum(axis=1, keepdims=True)
    w_def_daily = np.where(def_sum > 1e-8, (raw_def / np.maximum(def_sum, 1e-8)) * def_fill, 0.0)
    w_def_me = 0.70 * w_def_daily[last_me_idx] + 0.30 * w_def_daily[prev_me_idx]
    def_fill_me = 0.70 * def_fill[last_me_idx] + 0.30 * def_fill[prev_me_idx]

    v_sm_off = _rolling_sum_causal(np.maximum(vol_20, 0.006), 40) / 40.0
    e_col = net_exp_t[:, None]
    d_col = def_budget_t[:, None]

    members = DISC172_MEMBERS[variant]
    w_members = []
    for mem in members:
        w_map = mem["weights"]
        a_sm = float(mem["alpha_smooth"])
        if a_sm <= 0.06:
            k_req, tilt_temp, v_pow, cap_mult = 5, 0.70, 0.65, 0.40
        elif a_sm <= 0.13:
            k_req, tilt_temp, v_pow, cap_mult = 4, 1.25, 0.35, 0.45
        else:
            k_req, tilt_temp, v_pow, cap_mult = 3, 1.65, 0.15, 0.45

        inv_v_off = (1.0 / np.maximum(v_sm_off, 0.006)) ** v_pow

        if not w_map:
            # Zero-signal chassis: deterministic pure inverse-vol across all qualifying offensive assets
            z_sc = np.zeros((t_len, n_assets), dtype=np.float64)
            top_mask = off_mask
        else:
            sc = np.zeros((t_len, n_assets), dtype=np.float64)
            for fname, fw in w_map.items():
                sc += float(fw) * z_feats[fname]
            sc_m = sc * m_f
            sc_mean = sc_m.sum(axis=1, keepdims=True) / n_active
            sc_std = np.sqrt((((sc_m - sc_mean) * m_f) ** 2).sum(axis=1, keepdims=True) / n_active + 1e-6)
            z_sc = np.clip((sc_m - sc_mean) / sc_std, -3.0, 3.0)

            k_top = min(k_req, max(2, n_assets // 3))
            z_off_masked = np.where(off_mask, z_sc, -1e9)
            top_cut = np.sort(z_off_masked, axis=1)[:, -k_top][:, None]
            top_mask = off_mask & (z_sc >= top_cut)

        alpha_mult = np.exp(np.clip(tilt_temp * z_sc, -2.5, 2.5))
        raw_off = np.where(top_mask, inv_v_off * alpha_mult, 0.0)
        w_off_daily = raw_off / (raw_off.sum(axis=1, keepdims=True) + 1e-8)
        w_off_me = 0.70 * w_off_daily[last_me_idx] + 0.30 * w_off_daily[prev_me_idx]

        w_comb = (w_off_me * e_col + w_def_me * d_col) * m_f
        lo_cap = np.maximum(eff_cap, cap_mult)
        total_tgt = e_col + d_col * def_fill_me
        for _ in range(2):
            w_comb = np.minimum(np.maximum(w_comb, 0.0), lo_cap) * m_f
            s_w = w_comb.sum(axis=1, keepdims=True)
            scale = np.where(s_w > 1e-6, total_tgt / np.maximum(s_w, 1e-6), 0.0)
            w_comb = w_comb * np.minimum(scale, 1.35)
        w_comb = np.minimum(np.maximum(w_comb, 0.0), lo_cap) * m_f
        w_members.append(w_comb)

    w_ens = np.mean(np.stack(w_members, axis=0), axis=0)
    w_df = pd.DataFrame(w_ens, index=idx, columns=cols)
    ret_out = pd.DataFrame(R, index=idx, columns=cols)

    return {
        "error": None,
        "dates": idx,
        "cols": cols,
        "weights_df": w_df,
        "ret_df": ret_out,
        "rm_series": pd.Series(Rm, index=idx, name="SPY"),
        "qqq_price": close_df["QQQ"],
        "dsemi_qqq_pct": pd.Series(dsemi_qqq * 100.0, index=idx, name="QQQ_dsemi20_pct"),
        "regime_score": pd.Series(regime_score, index=idx, name="risk_on"),
        "net_exp_target": pd.Series(net_exp_t, index=idx, name="off_budget"),
        "vol_gate_active": vol_gate_active,
        "warmup": 200,
        "cfg": cfg,
    }


def _fmt_holdings(w_map: Dict[str, float]) -> str:
    items = [(k, v) for k, v in w_map.items() if v > 0.002]
    items.sort(key=lambda x: x[1], reverse=True)
    return " / ".join(f"{k} {v * 100.0:.1f}%" for k, v in items) if items else "SPAXX 100.0%"


def evaluate_disc172_signals(prices_df: pd.DataFrame, strat_cfg: Dict, vol_df: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, Dict]:
    d_cfg = dict(base_disc172_defaults())
    d_cfg.update(strat_cfg.get("disc172", {}) or {})
    res = compute_disc172_weights(prices_df, d_cfg, vol_df=vol_df)
    if res.get("error"):
        return pd.DataFrame(), {"error": res["error"]}

    idx = res["dates"]
    w_df = res["weights_df"]
    # Strict t -> t+1 execution lag: weights decided at close t-1 are held during session t
    exec_w = w_df.shift(1).fillna(0.0)
    risk_on_raw = res["regime_score"] > 0.5
    risk_on_del = risk_on_raw.shift(1).fillna(True)

    raw_reg = pd.Series(np.where(risk_on_raw, "Calm Bull", "Safe Assets"), index=idx, dtype="object")
    del_reg = pd.Series(np.where(risk_on_del, "Calm Bull", "Safe Assets"), index=idx, dtype="object")
    dsemi_pct = res["dsemi_qqq_pct"]

    sig_df = pd.DataFrame(
        {
            "price": res["qqq_price"],
            "vol_s4": dsemi_pct,
            "vol_mm": dsemi_pct,
            "mm_unfiltered_w": res["net_exp_target"],
            "mm_raw_w": res["net_exp_target"],
            "mm_delayed_w": res["net_exp_target"].shift(1).fillna(0.70),
            "raw_regime": raw_reg,
            "delayed_regime": del_reg,
        },
        index=idx,
    )

    # Latest close-t target weights (to trade at t+1)
    last_row = w_df.iloc[-1]
    latest_w = {t: float(last_row[t]) for t in res["cols"] if float(last_row[t]) > 1e-4}
    cash_w = max(0.0, 1.0 - sum(latest_w.values()))
    if cash_w > 0.005:
        latest_w["SPAXX"] = cash_w

    hi_pct = float(d_cfg["vol_hi_pct"])
    lo_pct = float(d_cfg["vol_lo_pct"])
    is_on = bool(risk_on_raw.iloc[-1])
    flip_vol = hi_pct if is_on else lo_pct
    latest_v = float(dsemi_pct.iloc[-1])

    # Days in current regime
    cur_r = str(del_reg.iloc[-1])
    reg_start = idx[0]
    days_in = 1
    for j in range(len(idx) - 1, -1, -1):
        if str(del_reg.iloc[j]) != cur_r:
            reg_start = idx[min(j + 1, len(idx) - 1)]
            days_in = len(idx) - 1 - j
            break
    else:
        days_in = len(idx)

    variant = str(d_cfg["variant"])
    dg_tag = " | Dedupe Gold" if d_cfg.get("dedupe_gold") else ""
    vg_tag = "ADDV>=$2M Active" if res["vol_gate_active"] else "Price-Only Mask"
    diagnostics = {
        "error": None,
        "basis_label": f"Disc #172 ({variant}{dg_tag} | {vg_tag})",
        "engine_mode": strat_cfg.get("engine_mode", DISC172_ENGINE_MODE),
        "vol_estimator": f"QQQ 20d Downside SemiVol (>{hi_pct:.1f}% SAFE / <{lo_pct:.1f}% ON)",
        "use_vix_overlay": False,
        "use_s5": False,
        "vix_coverage_note": "",
        "latest_date": idx[-1],
        "prev_date": idx[-2] if len(idx) >= 2 else idx[-1],
        "latest_price": float(res["qqq_price"].iloc[-1]),
        "latest_vol_s4": latest_v,
        "latest_vol_mm": latest_v,
        "s4_state": is_on,
        "s4_flip_vol": flip_vol,
        "s4_buffer": (flip_vol - latest_v) if is_on else (latest_v - flip_vol),
        "mm_unfiltered_w_latest": float(res["net_exp_target"].iloc[-1]),
        "mm_raw_w_latest": float(res["net_exp_target"].iloc[-1]),
        "mm_delayed_w_latest": float(sig_df["mm_delayed_w"].iloc[-1]),
        "target_weights_today": latest_w,
        "active_holdings_str": _fmt_holdings(latest_w),
        "raw_regime_latest": str(raw_reg.iloc[-1]),
        "raw_regime_prev": str(raw_reg.iloc[-2]) if len(idx) >= 2 else str(raw_reg.iloc[-1]),
        "delayed_regime_latest": cur_r,
        "regime_start_date": reg_start,
        "days_in_regime": int(days_in),
        "_d172_res": res,
        "_d172_exec_weights": exec_w,
        "_d172_cfg": d_cfg,
    }
    return sig_df, diagnostics


def _fallback_stats(nav: pd.Series, bench: Optional[pd.Series], rf_annual: float) -> Dict[str, float]:
    rets = nav.pct_change().dropna()
    n = len(rets)
    if n < 2:
        return {}
    yrs = n / 252.0
    cagr = (float(nav.iloc[-1] / nav.iloc[0]) ** (1.0 / yrs) - 1.0) * 100.0
    vol = float(rets.std(ddof=1)) * np.sqrt(252.0) * 100.0
    rf_d = rf_annual / 252.0
    sr = float((rets.mean() - rf_d) / (rets.std(ddof=1) + 1e-12) * np.sqrt(252.0))
    dd = (nav / nav.cummax() - 1.0) * 100.0
    mdd = float(dd.min())
    ui = float(np.sqrt(np.mean(dd ** 2)))
    upi = (cagr - rf_annual * 100.0) / max(ui, 1e-6)
    return {"CAGR (%)": cagr, "Max Drawdown (%)": mdd, "Volatility (%)": vol, "Sharpe Ratio": sr, "Ulcer Index": ui, "UPI": upi}


def run_disc172_backtest(
    prices_df: pd.DataFrame,
    strat_cfg: Dict,
    rf_annual: float = 0.03,
    include_sleeves: bool = True,
    vol_df: Optional[pd.DataFrame] = None,
) -> Dict:
    sig_df, diagnostics = evaluate_disc172_signals(prices_df, strat_cfg, vol_df=vol_df)
    if diagnostics.get("error"):
        return {"error": diagnostics["error"]}

    res = diagnostics["_d172_res"]
    d_cfg = diagnostics["_d172_cfg"]
    bt_cfg = strat_cfg.get("backtest", {}) or {}

    dates = res["dates"]
    warmup = int(res["warmup"])
    if len(dates) <= warmup + 5:
        return {"error": "Insufficient history after 200-day warmup for Discovery #172."}

    # Start at max(warmup+1, requested start_date) so strict t-1 -> t lag is valid
    min_valid_dt = dates[warmup + 1]
    req_start = pd.Timestamp(bt_cfg.get("start_date", str(min_valid_dt.date())))
    req_end = pd.Timestamp(bt_cfg.get("end_date", str(dates[-1].date())))
    eff_start = max(min_valid_dt, req_start)
    sim_mask = (dates >= eff_start) & (dates <= req_end)
    sim_idx = dates[sim_mask]
    if len(sim_idx) < 5:
        return {"error": f"Insufficient overlap for Discovery #172 between {eff_start.date()} and {req_end.date()}."}

    w_full = res["weights_df"].to_numpy(dtype=np.float64)
    r_full = res["ret_df"].to_numpy(dtype=np.float64)
    pos_idx = np.nonzero(sim_mask)[0]
    # W_exec at day pos_idx[k] uses weights determined at close pos_idx[k] - 1
    w_exec = w_full[pos_idx - 1]
    r_exec = r_full[pos_idx]
    dsemi_lag = res["dsemi_qqq_pct"].to_numpy(dtype=np.float64)[pos_idx - 1]

    base_cost_rate = max(0.0, float(bt_cfg.get("trading_cost_pct", 0.05))) / 100.0
    use_crisis = bool(bt_cfg.get("use_crisis_slippage", False))
    crisis_extra = max(0.0, float(bt_cfg.get("crisis_slippage_extra_pct", 0.15))) / 100.0
    crisis_trig = float(bt_cfg.get("crisis_vol_trigger_pct", 30.0))
    ann_drag = max(0.0, float(bt_cfg.get("annual_drag_pct", 0.0))) / 100.0
    drag_daily = (1.0 - ann_drag) ** (1.0 / 252.0) - 1.0
    spaxx_carry = max(0.0, float(d_cfg.get("spaxx_carry_pct", 4.0))) / 100.0

    start_val = float(bt_cfg.get("starting_value", 10000.0))
    n = len(sim_idx)

    # Match Neutrino Quant simulate_weights_pnl: initial Day-0 entry turnover from 0 to w_exec[0]
    w_prev = np.vstack([np.zeros((1, w_exec.shape[1]), dtype=np.float64), w_exec[:-1]])
    dw_daily = np.abs(w_exec - w_prev).sum(axis=1)

    gross_ret = (w_exec * r_exec).sum(axis=1)
    in_crisis_arr = (dsemi_lag > crisis_trig) if use_crisis else np.zeros(n, dtype=bool)
    eff_rate_arr = base_cost_rate + np.where(in_crisis_arr, crisis_extra, 0.0)
    tc_arr = dw_daily * eff_rate_arr

    long_notional = np.maximum(w_exec, 0.0).sum(axis=1)
    idle_cash = np.maximum(1.0 - long_notional, 0.0)
    daily_carry = idle_cash * (spaxx_carry / 252.0)

    net_ret = np.clip(gross_ret - tc_arr + daily_carry + drag_daily, -0.95, 5.0)
    unit_nav = np.cumprod(1.0 + net_ret)
    unit_nav_s = pd.Series(unit_nav, index=sim_idx, name="Unit NAV")
    port_val_s = unit_nav_s * start_val

    # Build readable trade log (regime switches & meaningful rotations >= 2% turnover)
    cols = res["cols"]
    reg_del = sig_df["delayed_regime"].reindex(sim_idx)
    risk_on_s = (res["net_exp_target"].shift(1).reindex(sim_idx).fillna(0.70) * 100.0)
    trade_records = []
    total_switches = 0
    total_rebalances = 0
    crisis_events = int(np.sum(in_crisis_arr & (dw_daily > 0.01)))

    ev_list = []
    for k in range(n):
        sw = (k > 0) and (str(reg_del.iloc[k]) != str(reg_del.iloc[k - 1]))
        if sw:
            total_switches += 1
        if dw_daily[k] >= 0.02 or k == 0 or sw:
            if k > 0:
                total_rebalances += 1
            ev_list.append((k, sw))

    for m_idx, (k_start, sw) in enumerate(ev_list):
        k_end = (ev_list[m_idx + 1][0] - 1) if (m_idx + 1 < len(ev_list)) else (n - 1)
        p_ret = (float(np.prod(1.0 + net_ret[k_start : k_end + 1])) - 1.0) * 100.0
        w_dict = {cols[j]: float(w_exec[k_start, j]) for j in range(len(cols)) if w_exec[k_start, j] > 0.002}
        if idle_cash[k_start] > 0.005:
            w_dict["SPAXX"] = float(idle_cash[k_start])
        trade_records.append(
            {
                "Start Date": sim_idx[k_start].strftime("%Y-%m-%d"),
                "End Date": sim_idx[k_end].strftime("%Y-%m-%d"),
                "Action": "Initial Deploy" if k_start == 0 else ("Regime Switch" if sw else "Month-End / Buffer Rebal"),
                "Regime": str(reg_del.iloc[k_start]),
                "Days": int(k_end - k_start + 1),
                "Period Return (%)": round(p_ret, 2),
                "Turnover (%)": round(float(dw_daily[k_start] * 100.0), 2),
                "Slippage (bps)": round(float(eff_rate_arr[k_start] * 10000.0), 1),
                "Target Holdings": _fmt_holdings(w_dict),
            }
        )

    bench_ticker = str(bt_cfg.get("benchmark_ticker", "SPY")).strip() or "SPY"
    try:
        from engine import compute_annual_returns_table, compute_performance_stats, parse_benchmark_spec
        bw, bench_lbl = parse_benchmark_spec(bench_ticker)
        b_cols = [t for t in bw.keys() if t in prices_df.columns]
        if b_cols:
            b_ret = sum(bw[t] * prices_df[t].reindex(sim_idx).ffill().pct_change().fillna(0.0) for t in b_cols)
            bench_nav = (1.0 + b_ret).cumprod()
            bench_ticker = bench_lbl
        else:
            bench_nav = (1.0 + res["rm_series"].reindex(sim_idx).fillna(0.0)).cumprod()
        strat_stats = compute_performance_stats(unit_nav_s, bench_nav, rf_annual)
        bench_stats = compute_performance_stats(bench_nav, bench_nav, rf_annual)
        annual_df = (
            compute_annual_returns_table(unit_nav_s, bench_nav, {}, f"Benchmark ({bench_ticker})")
            if include_sleeves
            else pd.DataFrame()
        )
    except Exception:
        bench_nav = (1.0 + res["rm_series"].reindex(sim_idx).fillna(0.0)).cumprod()
        strat_stats = _fallback_stats(unit_nav_s, bench_nav, rf_annual)
        bench_stats = _fallback_stats(bench_nav, bench_nav, rf_annual)
        annual_df = pd.DataFrame()

    years = max(n / 252.0, 1.0 / 252.0)
    dd_series = ((unit_nav_s / np.maximum(1.0, unit_nav_s.cummax())) - 1.0) * 100.0
    equity_df = pd.DataFrame(
        {
            "Portfolio Value": port_val_s,
            "Unit NAV": port_val_s,
            "Total Contributed": pd.Series(start_val, index=sim_idx),
            "Drawdown (%)": dd_series,
            "Regime": reg_del,
            "Risk-On Weight (%)": risk_on_s,
            f"Benchmark ({bench_ticker})": bench_nav * start_val,
        },
        index=sim_idx,
    )

    tot_to = float(dw_daily.sum())
    tot_cost_paid = float(tc_arr.sum())
    eff_bps = (tot_cost_paid / tot_to) * 10000.0 if tot_to > 0 else base_cost_rate * 10000.0
    reg_counts = reg_del.value_counts(normalize=True) * 100.0

    return {
        "error": None,
        "clamped_note": (
            f"Discovery #172 ({d_cfg['variant']}{' | Dedupe Gold' if d_cfg.get('dedupe_gold') else ''}): "
            f"{sim_idx[0].date()} to {sim_idx[-1].date()} | "
            f"QQQ dSemi >{d_cfg['vol_hi_pct']:.1f}%/<{d_cfg['vol_lo_pct']:.1f}% | "
            f"Slippage {base_cost_rate*10000:.1f} bps | SPAXX Carry {spaxx_carry*100:.1f}% | "
            f"{'ADDV>=$2M Active' if res['vol_gate_active'] else 'Price-Only Mask'}."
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
        "total_rebalances": total_rebalances,
        "crisis_trade_events": crisis_events,
        "effective_avg_slippage_bps": eff_bps,
        "annual_turnover_pct": (tot_to / years) * 100.0,
        "time_in_regime": {
            "Calm Bull": float(reg_counts.get("Calm Bull", 0.0)),
            "Safe Assets": float(reg_counts.get("Safe Assets", 0.0)),
        },
        "avg_risk_on_pct": float(risk_on_s.mean()),
        "ending_value": float(port_val_s.iloc[-1]),
        "total_contributed": float(start_val),
        "weights_df": pd.DataFrame(w_exec, index=sim_idx, columns=cols),
        "net_ret_series": pd.Series(net_ret, index=sim_idx, name="net_ret"),
    }