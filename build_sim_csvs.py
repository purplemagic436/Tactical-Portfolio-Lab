"""
build_sim_csvs.py (LOCAL PERSONAL RESEARCH ONLY)
================================================
Builds local stitched CSV backfills for personal, non-commercial research.
Do NOT upload or redistribute generated CSVs or SQLite databases publicly;
upstream providers (Yahoo Finance, Stooq) prohibit bulk redistribution.
"""

import argparse
import io
import os
import zipfile
from typing import Dict, Optional

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from config_data import SIM_CSV_DIR, SIM_SQLITE_DB, save_series_to_permanent_db

OUT_DIR = SIM_CSV_DIR


def fetch_yahoo_close(tickers: list, start: str = "1986-01-01") -> pd.DataFrame:
    print(f"Downloading {len(tickers)} tickers from Yahoo Finance...")
    raw = yf.download(
        tickers=tickers,
        start=start,
        interval="1d",
        auto_adjust=True,
        progress=False,
        threads=True,
        group_by="ticker",
    )
    cols: Dict[str, pd.Series] = {}
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = set(raw.columns.get_level_values(0))
        for t in tickers:
            if t in lvl0 and "Close" in raw[t].columns:
                s = raw[t]["Close"].dropna()
                if not s.empty:
                    cols[t] = s
    elif "Close" in raw.columns:
        cols[tickers[0]] = raw["Close"].dropna()

    df = pd.DataFrame(cols)
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df.sort_index()


def fetch_stooq_gold(api_key: str = "") -> Optional[pd.Series]:
    """Fetch daily XAUUSD spot gold from Stooq only when user supplies a personal Stooq API key."""
    key = str(api_key or "").strip()
    if not key:
        print("Info: Skipping Stooq XAUUSD download (no --stooq-api-key supplied); falling back to GC=F / GLD / GLDM.")
        return None
    try:
        url = f"https://stooq.com/q/d/l/?s=xauusd&i=d&apikey={key}"
        resp = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code != 200 or "Date" not in resp.text:
            return None
        df = pd.read_csv(io.StringIO(resp.text))
        s = pd.Series(
            pd.to_numeric(df["Close"], errors="coerce").values,
            index=pd.to_datetime(df["Date"], errors="coerce"),
        ).dropna()
        s.index = s.index.tz_localize(None).normalize()
        return s.sort_index()
    except Exception as exc:
        print(f"Warning: Stooq gold fetch skipped ({exc}).")
        return None


def fetch_ken_french_daily() -> pd.DataFrame:
    """Fetch free daily Momentum (Mom) and Quality (RMW, CMA) factors from Ken French."""
    base = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp"
    files = {
        "ff5": f"{base}/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
        "mom": f"{base}/F-F_Momentum_Factor_daily_CSV.zip",
    }
    frames = []
    for key, url in files.items():
        try:
            resp = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code != 200:
                continue
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                csv_name = zf.namelist()[0]
                lines = zf.read(csv_name).decode("latin1").splitlines()
            start_idx = next(
                i for i, ln in enumerate(lines)
                if ln.strip().startswith(",") and ("Mkt-RF" in ln or "Mom" in ln)
            )
            data_lines = [lines[start_idx]]
            for ln in lines[start_idx + 1:]:
                tok = ln.split(",")[0].strip()
                if len(tok) == 8 and tok.isdigit():
                    data_lines.append(ln)
                elif len(data_lines) > 10:
                    break
            df_part = pd.read_csv(io.StringIO("\n".join(data_lines)), index_col=0)
            df_part.index = pd.to_datetime(df_part.index.astype(str), format="%Y%m%d")
            df_part.columns = [c.strip() for c in df_part.columns]
            frames.append(df_part / 100.0)
        except Exception as exc:
            print(f"Warning: Ken French {key} fetch skipped ({exc}).")
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, axis=1).sort_index()


def stitch_backwards(live_series: Optional[pd.Series], proxy_returns: pd.Series) -> pd.Series:
    """Back-propagate a live ETF price series backward in time using daily proxy returns."""
    if live_series is None or live_series.dropna().empty:
        return 100.0 * (1.0 + proxy_returns.fillna(0.0)).cumprod()
    live = live_series.dropna().sort_index()
    first_dt = live.index[0]
    older_rets = proxy_returns[proxy_returns.index < first_dt].dropna()
    if older_rets.empty:
        return live

    bridge_ret = float(proxy_returns.reindex([first_dt]).fillna(0.0).iloc[0])
    anchor_prev_val = float(live.iloc[0]) / max(1e-6, (1.0 + bridge_ret))

    rev_factors = 1.0 / (1.0 + older_rets.iloc[::-1]).clip(lower=0.05)
    back_vals = anchor_prev_val * rev_factors.cumprod().iloc[::-1]
    back_vals = back_vals.shift(-1, fill_value=anchor_prev_val)

    combined = pd.concat([back_vals, live]).sort_index()
    return combined[~combined.index.duplicated(keep="last")]


def build_tsmom_trend_returns(
    eq_ret: pd.Series,
    bond_ret: pd.Series,
    gold_ret: pd.Series,
    fx_ret: pd.Series,
    rf_daily: pd.Series,
    include_eq: bool = True,
) -> pd.Series:
    """Replicate diversified time-series momentum (4-asset SG Trend or 3-asset non-equity KMLM/CTA)."""
    cols = {"BD": bond_ret, "GL": gold_ret, "FX": fx_ret}
    if include_eq:
        cols["EQ"] = eq_ret
    assets = pd.DataFrame(cols).fillna(0.0)
    excess = assets.sub(rf_daily.reindex(assets.index).fillna(0.0), axis=0)
    cum_idx = (1.0 + excess).cumprod()

    sig_20 = np.sign(cum_idx.pct_change(20))
    sig_60 = np.sign(cum_idx.pct_change(60))
    sig_120 = np.sign(cum_idx.pct_change(120))
    raw_sig = ((sig_20 + sig_60 + sig_120) / 3.0).shift(1).fillna(0.0)

    ann_vol = excess.rolling(40, min_periods=15).std(ddof=1) * np.sqrt(252.0)
    vol_scale = (0.12 / ann_vol.clip(lower=0.04)).shift(1).fillna(1.0).clip(upper=2.5)
    weights = (raw_sig * vol_scale) / float(len(cols))

    return (weights * excess).sum(axis=1)


def _col(px: pd.DataFrame, ticker: str) -> Optional[pd.Series]:
    return px[ticker].dropna() if ticker in px.columns and not px[ticker].dropna().empty else None


def _build_2x_etf(
    live_2x: Optional[pd.Series],
    base_1x: pd.Series,
    rf_daily: pd.Series,
    annual_fee_plus_spread: float = 0.0135,
) -> pd.Series:
    base_ret = base_1x.pct_change().fillna(0.0)
    rf_al = rf_daily.reindex(base_ret.index).fillna(0.0)
    proxy_2x_ret = 2.0 * base_ret - 1.0 * rf_al - (annual_fee_plus_spread / 252.0)
    return stitch_backwards(live_2x, proxy_2x_ret)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build stitched CSV backfills for Volatility Ladders, HGS-Adaptive, and HAA."
    )
    parser.add_argument(
        "--haa-only",
        action="store_true",
        help="Generate HAA, HGS-Adaptive, Return-Stacked, and 2x swap CSVs (preserve your 7 core CSVs).",
    )
    parser.add_argument(
        "--hgsa-only",
        action="store_true",
        help="Only generate HGS-Adaptive ETFs (KMLM, DBMF, CTA, GDE) and required support series.",
    )
    parser.add_argument(
        "--keep-existing",
        action="store_true",
        help="Skip writing any CSV file that already exists in sim_csvs/.",
    )
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    yf_tickers = [
        # Core indices & rates
        "^NDX", "^GSPC", "^RUT", "^IRX", "^TNX", "^TYX", "DX-Y.NYB",
        # Original 7 ladder assets & proxies
        "QQQ", "TQQQ", "UPRO", "GLDM", "GLD", "GC=F",
        "SPMO", "MTUM", "QUAL", "RSBT", "IEF", "VFITX",
        "KMLM", "DBMF", "CTA", "AQMIX", "GDE",
        # HAA 1x universe & mutual fund backfills
        "TIP", "VIPSX", "SPY", "IWM", "EFA", "VGTSX", "EEM", "VEIEX",
        "VNQ", "VGSIX", "DBC", "QRAAX", "PCRIX", "TLT", "VUSTX", "BIL",
        # Return-stacked, 2x leveraged & ultra-short bond ETFs/proxies
        "RSST", "RSSB", "VT", "SSO", "QLD", "UWM", "EFO", "EET", "URE", "UST", "UBT", "EDV",
        "PULS", "MINT", "VFSTX",
        # Macro filter & multi-strategy backfills
        "HYG", "VWEHX", "SHY", "VFISX", "AGG", "VBMFX", "LQD", "VFICX", "VWESX",
        "VGK", "VEURX", "EWJ", "VPACX", "SCZ", "VINEX",
    ]
    px = fetch_yahoo_close(yf_tickers, start="1986-01-01")
    gold_stooq = fetch_stooq_gold()
    kf = fetch_ken_french_daily()

    irx = px["^IRX"].reindex(px.index).ffill().bfill().clip(lower=0.0) / 100.0
    rf_daily = (1.0 + irx) ** (1.0 / 252.0) - 1.0

    # --- Core 7 series ---
    ndx_ret = px["^NDX"].pct_change().fillna(0.0) + (0.0080 / 252.0)
    qqq_full = stitch_backwards(_col(px, "QQQ"), ndx_ret)

    tqqq_proxy_ret = 3.0 * qqq_full.pct_change().fillna(0.0) - 2.0 * rf_daily - (0.0135 / 252.0)
    tqqq_full = stitch_backwards(_col(px, "TQQQ"), tqqq_proxy_ret)

    spx_tr_ret = px["^GSPC"].pct_change().fillna(0.0) + (0.0185 / 252.0)
    spy_full = stitch_backwards(_col(px, "SPY"), spx_tr_ret)
    upro_proxy_ret = 3.0 * spy_full.pct_change().fillna(0.0) - 2.0 * rf_daily - (0.0140 / 252.0)
    upro_full = stitch_backwards(_col(px, "UPRO"), upro_proxy_ret)

    gold_raw = px["GC=F"].copy() if "GC=F" in px.columns else pd.Series(dtype=float)
    if gold_stooq is not None and not gold_stooq.empty:
        gold_raw = stitch_backwards(gold_raw, gold_stooq.pct_change().fillna(0.0))
    gld_full = stitch_backwards(_col(px, "GLD"), gold_raw.pct_change().fillna(0.0) - (0.0040 / 252.0))
    gldm_full = stitch_backwards(_col(px, "GLDM"), gld_full.pct_change().fillna(0.0) + (0.0030 / 252.0))

    mom_f = kf["Mom"].reindex(px.index).fillna(0.0) if "Mom" in kf.columns else pd.Series(0.0, index=px.index)
    rmw_f = kf["RMW"].reindex(px.index).fillna(0.0) if "RMW" in kf.columns else pd.Series(0.0, index=px.index)
    cma_f = kf["CMA"].reindex(px.index).fillna(0.0) if "CMA" in kf.columns else pd.Series(0.0, index=px.index)

    mtum_full = stitch_backwards(_col(px, "MTUM"), spx_tr_ret + 0.35 * mom_f - (0.0015 / 252.0))
    spmo_full = stitch_backwards(_col(px, "SPMO"), mtum_full.pct_change().fillna(0.0))
    qual_full = stitch_backwards(_col(px, "QUAL"), spx_tr_ret + 0.30 * rmw_f + 0.15 * cma_f - (0.0015 / 252.0))

    tnx = px["^TNX"].reindex(px.index).ffill().bfill() / 100.0
    synth_bond_ret = (tnx / 252.0) - 6.5 * tnx.diff().fillna(0.0)
    vfitx_full = stitch_backwards(_col(px, "VFITX"), synth_bond_ret)
    ief_full = stitch_backwards(_col(px, "IEF"), vfitx_full.pct_change().fillna(0.0))
    bond_ret = ief_full.pct_change().fillna(0.0)

    dxy_ret = px["DX-Y.NYB"].reindex(px.index).ffill().pct_change().fillna(0.0) + rf_daily
    gold_ret = gldm_full.pct_change().fillna(0.0)

    tsmom_4 = build_tsmom_trend_returns(
        eq_ret=spx_tr_ret,
        bond_ret=bond_ret,
        gold_ret=gold_ret,
        fx_ret=dxy_ret,
        rf_daily=rf_daily,
        include_eq=True,
    )
    tsmom_3 = build_tsmom_trend_returns(
        eq_ret=spx_tr_ret,
        bond_ret=bond_ret,
        gold_ret=gold_ret,
        fx_ret=dxy_ret,
        rf_daily=rf_daily,
        include_eq=False,
    )

    # Apply 0.98%/yr fee only to uncosted synthetic tsmom_4; real funds (AQMIX/DBMF/KMLM) + IEF already embed >= 1.0% ER
    mf_excess = tsmom_4 - (0.0098 / 252.0)
    for mf_tkr in ["AQMIX", "DBMF", "KMLM"]:
        s_mf = _col(px, mf_tkr)
        if s_mf is not None:
            s_mf_ret = s_mf.pct_change().dropna()
            ex_mf = s_mf_ret - rf_daily.reindex(s_mf_ret.index).fillna(0.0)
            mf_excess.loc[ex_mf.index] = ex_mf

    rsbt_proxy_ret = bond_ret + mf_excess
    rsbt_full = stitch_backwards(_col(px, "RSBT"), rsbt_proxy_ret)

    # --- v0.2d Standalone Managed Futures & Gold+Equity Backfills (KMLM, DBMF, CTA, GDE) ---
    # DBMF (May 2019, 0.85% ER): T-bill + 4-sector TSMOM -> AQMIX (2010) -> live DBMF
    dbmf_pre = rf_daily + tsmom_4 - (0.0085 / 252.0)
    aqmix_s = _col(px, "AQMIX")
    if aqmix_s is not None:
        aq_full = stitch_backwards(aqmix_s, dbmf_pre)
        dbmf_full = stitch_backwards(_col(px, "DBMF"), aq_full.pct_change().fillna(0.0))
    else:
        dbmf_full = stitch_backwards(_col(px, "DBMF"), dbmf_pre)

    # KMLM (Dec 2020, 0.90% ER): T-bill + 3-sector non-equity TSMOM -> AQMIX -> DBMF -> live KMLM
    # Apply ER only to uncosted synthetic tsmom_3; real AQMIX/DBMF returns are already net of fees
    kmlm_pre_ex = tsmom_3 - (0.0090 / 252.0)
    cta_pre_ex = tsmom_3 - (0.0086 / 252.0)
    for mf_tkr in ["AQMIX", "DBMF"]:
        s_mf = _col(px, mf_tkr)
        if s_mf is not None:
            s_mf_ret = s_mf.pct_change().dropna()
            ex_mf = s_mf_ret - rf_daily.reindex(s_mf_ret.index).fillna(0.0)
            kmlm_pre_ex.loc[ex_mf.index] = ex_mf
            cta_pre_ex.loc[ex_mf.index] = ex_mf
    kmlm_proxy_ret = rf_daily + kmlm_pre_ex
    kmlm_full = stitch_backwards(_col(px, "KMLM"), kmlm_proxy_ret)

    # CTA (Mar 2022, 0.86% net ER): T-bill + 3-sector non-equity TSMOM -> AQMIX -> DBMF -> live CTA
    cta_proxy_ret = rf_daily + cta_pre_ex
    cta_full = stitch_backwards(_col(px, "CTA"), cta_proxy_ret)

    # GDE (Mar 2022, 0.20% ER + ~0.15% roll): 90% US Equity + 90% Gold - 80% T-bills - 0.35%/yr -> live GDE
    gde_proxy_ret = (
        0.90 * spy_full.pct_change().fillna(0.0)
        + 0.90 * gold_ret
        - 0.80 * rf_daily
        - (0.0035 / 252.0)
    )
    gde_full = stitch_backwards(_col(px, "GDE"), gde_proxy_ret)

    # --- HAA 1x Universe Backfills ---
    # TIP canary: VIPSX (June 2000) -> TIP (Dec 2003), matching real TIPS history
    vipsx = _col(px, "VIPSX")
    tip_full = stitch_backwards(_col(px, "TIP"), vipsx.pct_change().fillna(0.0)) if vipsx is not None else _col(px, "TIP")

    rut_ret = px["^RUT"].pct_change().fillna(0.0) + (0.0130 / 252.0) if "^RUT" in px.columns else spx_tr_ret
    iwm_full = stitch_backwards(_col(px, "IWM"), rut_ret)

    vgtsx = _col(px, "VGTSX")
    efa_full = stitch_backwards(_col(px, "EFA"), vgtsx.pct_change().fillna(0.0)) if vgtsx is not None else _col(px, "EFA")

    veiex = _col(px, "VEIEX")
    eem_full = stitch_backwards(_col(px, "EEM"), veiex.pct_change().fillna(0.0)) if veiex is not None else _col(px, "EEM")

    vgsix = _col(px, "VGSIX")
    vnq_full = stitch_backwards(_col(px, "VNQ"), vgsix.pct_change().fillna(0.0)) if vgsix is not None else _col(px, "VNQ")

    # Commodities: QRAAX (1997) -> PCRIX (2002) -> DBC (2006)
    dbc_proxy = _col(px, "PCRIX")
    qraax = _col(px, "QRAAX")
    if dbc_proxy is not None and qraax is not None:
        dbc_proxy = stitch_backwards(dbc_proxy, qraax.pct_change().fillna(0.0))
    elif dbc_proxy is None:
        dbc_proxy = qraax
    dbc_full = stitch_backwards(_col(px, "DBC"), dbc_proxy.pct_change().fillna(0.0)) if dbc_proxy is not None else _col(px, "DBC")

    # Long Treasuries: ^TYX duration-14 -> VUSTX (1986) -> TLT (2002)
    tyx = px["^TYX"].reindex(px.index).ffill().bfill() / 100.0 if "^TYX" in px.columns else tnx
    synth_long_ret = (tyx / 252.0) - 14.0 * tyx.diff().fillna(0.0)
    vustx_full = stitch_backwards(_col(px, "VUSTX"), synth_long_ret)
    tlt_full = stitch_backwards(_col(px, "TLT"), vustx_full.pct_change().fillna(0.0))

    # T-Bills: ^IRX minus 0.14% ER -> BIL (2007)
    bil_full = stitch_backwards(_col(px, "BIL"), rf_daily - (0.0014 / 252.0))

    # Ultra-Short IG Bond (PULS, inception Apr 2018, ~0.28y duration, 0.15% ER):
    #   1) 1986 to Nov 2009: T-bills (^IRX) + 0.03x IEF duration excess (~0.23y duration)
    #      + 0.50x duration-matched VFSTX credit excess over Treasuries
    #      minus PULS 0.15% ER.
    #   2) Nov 2009 to Apr 2018: Live MINT (unpadded for conservatism).
    #   3) Apr 2018 to Present: Live PULS adjusted total return.
    vfstx = _col(px, "VFSTX")
    if vfstx is not None:
        vfstx_ret = vfstx.pct_change().reindex(px.index).fillna(0.0)
        matched_tsy_ret = 0.36 * bond_ret + 0.64 * rf_daily
        vfstx_credit_excess = vfstx_ret - matched_tsy_ret
        puls_early_ret = (
            rf_daily
            + 0.03 * (bond_ret - rf_daily)
            + 0.50 * vfstx_credit_excess
            - (0.0015 / 252.0)
        )
    else:
        puls_early_ret = rf_daily + (0.0035 / 252.0) - (0.0015 / 252.0)

    mint_s = _col(px, "MINT")
    if mint_s is not None:
        mint_full = stitch_backwards(mint_s, puls_early_ret)
        puls_full = stitch_backwards(_col(px, "PULS"), mint_full.pct_change().fillna(0.0))
    else:
        puls_full = stitch_backwards(_col(px, "PULS"), puls_early_ret)

    # --- Macro Filter & Multi-Strategy Backfills (HYG, SHY, AGG, LQD, VGK, EWJ, SCZ) ---
    vwehx = _col(px, "VWEHX")
    hyg_full = stitch_backwards(_col(px, "HYG"), vwehx.pct_change().fillna(0.0)) if vwehx is not None else _col(px, "HYG")

    synth_shy_ret = 0.25 * bond_ret + 0.75 * rf_daily - (0.0015 / 252.0)
    vfisx_full = stitch_backwards(_col(px, "VFISX"), synth_shy_ret)
    shy_full = stitch_backwards(_col(px, "SHY"), vfisx_full.pct_change().fillna(0.0))

    vbmfx = _col(px, "VBMFX")
    agg_full = stitch_backwards(_col(px, "AGG"), vbmfx.pct_change().fillna(0.0)) if vbmfx is not None else _col(px, "AGG")

    vficx = _col(px, "VFICX")
    vwesx = _col(px, "VWESX")
    if vficx is not None and vwesx is not None:
        lqd_proxy = stitch_backwards(vficx, vwesx.pct_change().fillna(0.0))
    else:
        lqd_proxy = vficx if vficx is not None else vwesx
    lqd_full = stitch_backwards(_col(px, "LQD"), lqd_proxy.pct_change().fillna(0.0)) if lqd_proxy is not None else _col(px, "LQD")

    veurx = _col(px, "VEURX")
    vgk_full = stitch_backwards(_col(px, "VGK"), veurx.pct_change().fillna(0.0)) if veurx is not None else _col(px, "VGK")

    vpacx = _col(px, "VPACX")
    ewj_full = stitch_backwards(_col(px, "EWJ"), vpacx.pct_change().fillna(0.0)) if vpacx is not None else _col(px, "EWJ")

    vinex = _col(px, "VINEX")
    if vinex is not None and vgtsx is not None:
        scz_proxy = stitch_backwards(vinex, vgtsx.pct_change().fillna(0.0))
    else:
        scz_proxy = vinex if vinex is not None else vgtsx
    scz_full = stitch_backwards(_col(px, "SCZ"), scz_proxy.pct_change().fillna(0.0)) if scz_proxy is not None else _col(px, "SCZ")

    # --- Return-Stacked & 2x ETF Backfills ---
    rsst_proxy_ret = spy_full.pct_change().fillna(0.0) + mf_excess - (0.0098 / 252.0)
    rsst_full = stitch_backwards(_col(px, "RSST"), rsst_proxy_ret)

    global_eq_ret = 0.60 * spy_full.pct_change().fillna(0.0) + 0.40 * (
        efa_full.pct_change().reindex(spy_full.index).fillna(0.0) if efa_full is not None else 0.0
    )
    vt_full = stitch_backwards(_col(px, "VT"), global_eq_ret)
    bond_excess = ief_full.pct_change().reindex(vt_full.index).fillna(0.0) - rf_daily.reindex(vt_full.index).fillna(0.0)
    rssb_proxy_ret = vt_full.pct_change().fillna(0.0) + bond_excess - (0.0036 / 252.0)
    rssb_full = stitch_backwards(_col(px, "RSSB"), rssb_proxy_ret)

    sso_full = _build_2x_etf(_col(px, "SSO"), spy_full, rf_daily, 0.0125)
    qld_full = _build_2x_etf(_col(px, "QLD"), qqq_full, rf_daily, 0.0125)
    uwm_full = _build_2x_etf(_col(px, "UWM"), iwm_full, rf_daily, 0.0135)
    efo_full = _build_2x_etf(_col(px, "EFO"), efa_full, rf_daily, 0.0145) if efa_full is not None else None
    eet_full = _build_2x_etf(_col(px, "EET"), eem_full, rf_daily, 0.0155) if eem_full is not None else None
    ure_full = _build_2x_etf(_col(px, "URE"), vnq_full, rf_daily, 0.0145) if vnq_full is not None else None
    ust_full = _build_2x_etf(_col(px, "UST"), ief_full, rf_daily, 0.0120)
    ubt_full = _build_2x_etf(_col(px, "UBT"), tlt_full, rf_daily, 0.0125)
    edv_proxy_ret = 1.45 * tlt_full.pct_change().fillna(0.0) - 0.45 * rf_daily.reindex(tlt_full.index).fillna(0.0)
    edv_full = stitch_backwards(_col(px, "EDV"), edv_proxy_ret)

    core_outputs = {
        "QQQ": qqq_full,
        "TQQQ": tqqq_full,
        "UPRO": upro_full,
        "GLDM": gldm_full,
        "SPMO": spmo_full,
        "QUAL": qual_full,
        "RSBT": rsbt_full,
    }
    hgsa_outputs = {
        "KMLM": kmlm_full,
        "DBMF": dbmf_full,
        "CTA": cta_full,
        "GDE": gde_full,
        "SPY": spy_full,
        "PULS": puls_full,
        "IEF": ief_full,
        "SHY": shy_full,
        "BIL": bil_full,
        "HYG": hyg_full,
        "QLD": qld_full,
        "SSO": sso_full,
    }
    haa_outputs = {
        "TIP": tip_full,
        "SPY": spy_full,
        "IWM": iwm_full,
        "EFA": efa_full,
        "EEM": eem_full,
        "VNQ": vnq_full,
        "DBC": dbc_full,
        "IEF": ief_full,
        "TLT": tlt_full,
        "BIL": bil_full,
        "PULS": puls_full,
        "HYG": hyg_full,
        "SHY": shy_full,
        "AGG": agg_full,
        "LQD": lqd_full,
        "VGK": vgk_full,
        "EWJ": ewj_full,
        "SCZ": scz_full,
        "RSST": rsst_full,
        "RSSB": rssb_full,
        "SSO": sso_full,
        "QLD": qld_full,
        "UWM": uwm_full,
        "EFO": efo_full,
        "EET": eet_full,
        "URE": ure_full,
        "UST": ust_full,
        "UBT": ubt_full,
        "EDV": edv_full,
        "KMLM": kmlm_full,
        "DBMF": dbmf_full,
        "CTA": cta_full,
        "GDE": gde_full,
    }

    if args.hgsa_only:
        outputs = dict(hgsa_outputs)
    elif args.haa_only:
        outputs = dict(haa_outputs)
    else:
        outputs = {**core_outputs, **haa_outputs}

    written_map: Dict[str, pd.Series] = {}

    print("\nExported CSV summaries:")
    for name, s in outputs.items():
        if s is None or s.dropna().empty:
            print(f"  Skipped {name} (empty series)")
            continue
        out_path = os.path.join(OUT_DIR, f"{name}.csv")
        if args.keep_existing and os.path.exists(out_path):
            print(f"  Kept existing {out_path}")
            continue
        clean = s.dropna()
        clean = clean[clean.index >= pd.Timestamp("1987-12-31")]
        clean.rename("Close").to_csv(out_path, index_label="Date")
        written_map[name] = clean
        print(
            f"  {out_path}: {clean.index[0].strftime('%Y-%m-%d')} to "
            f"{clean.index[-1].strftime('%Y-%m-%d')} ({len(clean)} rows)"
        )

    if written_map:
        ok, db_msg = save_series_to_permanent_db(
            written_map, source_label="build_sim_csvs.py", db_path=SIM_SQLITE_DB
        )
        print(f"\nPermanent SQLite sync: {db_msg}")


if __name__ == "__main__":
    main()