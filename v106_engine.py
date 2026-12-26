"""
v106_engine.py - Pure NumPy/Pandas Port of Neutrino Quant v1.0.6 (T0 to T4)
for Tactical Portfolio Lab v0.3.

Zero PyTorch / SciPy dependencies (Streamlit Community Cloud ready).
Implements the exact frozen v1.0.6 manifest (SHA-256: 4f46398e7bba6e39):
  - 3 ETF pools (39 unique ETFs, UBT excluded, SPY causal market benchmark)
  - 11 atomic sleeves (6 evolved 4-member ensembles + 5 N=1 textbook anchors)
  - Causal multi-mode QQQ regime switches (binary_hysteresis, graduated_3state, graduated_trend_vol)
  - Rule 8 execution cadence (causal NYSE month-end S3 freeze, 8% L1 band, 15% cash-jump override)
  - 8-constraint water-fill risk overlay + <1.5% dust pruning
  - Capital-efficient T4-AllWeather (60% post-overlay T3 + 40% 1x IEF/TIP/DBMF/GLDM ballast)
  - Configurable idle cash sweep (SGOV for US Roth IRA, UBIL.U for Canadian TFSA)
"""

import base64
import copy
import datetime as dt
import glob
import hashlib
import json
import math
import os
import zlib
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

V106_MANIFEST_SHA256 = "4f46398e7bba6e39"
V106_RELEASE_VERSION = "v1.0.6"

# Exact 3-pool ETF definitions (SPY benchmark excluded from tradable columns; UBT excluded globally)
V106_POOL_TICKERS: Dict[str, List[str]] = {
    "Roth_HGS_AllWeather_19_Pool": [
        "TQQQ", "UPRO", "QLD", "SSO", "ROM", "TECL", "SOXL",
        "SMH", "QQQ", "XLK",
        "DBMF", "KMLM", "CTA", "GLDM", "UGL", "UUP",
        "TLT", "IEF",
    ],
    "Roth_HighOctane_Orthogonal_Pool": [
        "TNA", "UDOW", "FAS", "ERX", "CURE", "EDC", "UWM", "UPRO", "QLD", "QQQ",
        "TMF", "TLT", "UGL", "AGQ", "GLD", "DBC", "UUP", "DBMF", "KMLM",
    ],
    "Roth_IRA_ETF_Challenger_Pool": [
        "DBMF", "CTA", "KMLM", "GLDM", "UGL", "SLV", "CPER",
        "DBC", "DBO", "DBA", "EDV", "TLT", "IEF", "TIP", "UUP",
        "EFA", "EEM", "EWJ", "VGK",
    ],
}

V106_SECTOR_MAP: Dict[str, str] = {
    "TQQQ": "LevGrowth", "UPRO": "LevGrowth", "QLD": "LevGrowth", "SSO": "LevGrowth",
    "ROM": "LevTech", "TECL": "LevTech", "SOXL": "LevSemi",
    "SMH": "Semi", "QQQ": "CoreGrowth", "SPY": "CoreEq", "XLK": "Tech",
    "TNA": "LevSmall", "UDOW": "LevBlue", "FAS": "LevFin", "ERX": "LevEnergy",
    "CURE": "LevHealth", "EDC": "LevEM", "UWM": "LevSmall",
    "DBMF": "MgdFut", "KMLM": "MgdFut", "CTA": "MgdFut",
    "GLDM": "Metals", "GLD": "Metals", "SLV": "Metals", "CPER": "Metals",
    "UGL": "LevGold", "AGQ": "LevSilver",
    "DBC": "Commod", "DBO": "Commod", "DBA": "Commod",
    "EDV": "LongDur", "TLT": "Rates", "IEF": "Rates", "TIP": "InflDur", "TMF": "LevRates",
    "UUP": "FX",
    "EFA": "IntlEq", "EEM": "IntlEq", "EWJ": "IntlEq", "VGK": "IntlEq",
}

V106_SAFE_SECTORS = {
    "Rates", "MgdFut", "Gold", "USD", "Cash", "Defensive", "FixedIncome", "Bonds",
    "Commodity", "Currency", "LongDur", "Commod", "Metals", "FX",
    "LevGold", "LevSilver", "LevRates", "InflDur", "MidDur",
}
V106_SAFE_TICKERS = {
    "TLT", "IEF", "UBT", "TMF", "EDV", "GLDM", "GLD", "IAU", "UGL", "AGQ", "SLV",
    "DBC", "DBO", "PDBC", "UUP", "DBMF", "KMLM", "CTA", "SHY", "BIL", "SGOV",
    "USFR", "TIP", "AGG", "BND", "VGSH",
}

LEV_EQ_3X = {"CURE", "EDC", "ERX", "FAS", "SOXL", "TECL", "TMF", "TNA", "TQQQ", "UDOW", "UPRO"}
LEV_COMM_SET = {"AGQ", "UGL"}
LEV_EQ_2X = {"QLD", "ROM", "SSO", "UWM"}
LEV_ALL_SET = LEV_EQ_3X | LEV_COMM_SET | LEV_EQ_2X
COMM_ALL_SET = {"AGQ", "UGL", "DBO", "SLV", "CPER", "DBC", "GLD", "GLDM", "DBA"}
TECH_SET = {"SOXL", "TECL", "TQQQ", "ROM", "QLD", "SMH", "XLK", "QQQ"}
CRO_3X_SET = LEV_EQ_3X | LEV_COMM_SET
T4_BALLAST = {"IEF": 0.10, "TIP": 0.10, "DBMF": 0.10, "GLDM": 0.10}

V106_ALL_39_TICKERS: List[str] = sorted(
    {tk for tks in V106_POOL_TICKERS.values() for tk in tks}
)

V106_IDLE_CASH_OPTIONS: List[str] = ["SGOV", "UBIL.U", "BIL", "CASH"]
V106_SLIPPAGE_MODES: List[str] = [
    "5 bps Base (Standard)",
    "15 bps Harsh (Flat)",
    "SD-25 bps (25 bps on 3x & Panic Days)",
    "SD-40 bps (40 bps on 3x & Panic Days)",
]

_MANIFEST_DATA = json.loads('{"atomic_sleeves":{"E_10075":{"cost_config":{"bear_net_exposure":0.0,"borrow_fee_annual":0.0,"bull_net_exposure":1.0,"defensive_rank_mode":"inv_vol_13612u","disp_gate_pct":0.0,"exec_lag":1,"gross_leverage":1.0,"low_beta_tilt":0.15,"margin_rate_annual":0.055,"max_borrow_fee":0.15,"max_pos_weight":0.45,"min_dollar_vol":2000000.0,"min_price":5.0,"portfolio_mode":"roth_adaptive_switch","regime_sma_window":125,"regime_switch_mode":"graduated_3state","regime_vol_trigger":0.27,"rf_annual":0.04,"sector_neutral":false,"short_rebate_annual":0.015,"slippage_bps":5.0,"stock_basket_size":10,"target_vol":0.0},"db_id":10075,"description":"Frozen v1.0.3 evolved sleeve #10075","kind":"ev","members":[{"alpha_smooth":0.26,"feat_weights":[0.0,0.0,0.0,0.0,-0.20000000298023224,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.30000001192092896,0.5,0.0,0.0,0.0],"inv_vol_power":0.0,"quantile_keep":1.0},{"alpha_smooth":0.26,"feat_weights":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.10000000149011612,0.0,0.0,0.0,0.0,0.0,0.0,0.30000001192092896,0.5,0.0,0.10000000149011612],"inv_vol_power":0.0,"quantile_keep":1.0},{"alpha_smooth":0.26,"feat_weights":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.44999998807907104,0.0,0.0,0.0,0.20000000298023224,0.3499999940395355,0.0,0.0],"inv_vol_power":0.0,"quantile_keep":1.0},{"alpha_smooth":0.26,"feat_weights":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.20000000298023224,0.0,0.0,0.0,-0.10000000149011612,0.0,0.0,0.30000001192092896,0.4000000059604645,0.0,0.0],"inv_vol_power":0.0,"quantile_keep":1.0}],"pca_factors":4,"pool":"S2","universe":"Roth_HighOctane_Orthogonal_Pool"},"E_2970":{"cost_config":{"bear_net_exposure":0.0,"borrow_fee_annual":0.0,"bull_net_exposure":0.9,"defensive_rank_mode":"inv_vol_top3_safe","disp_gate_pct":0.0,"exec_lag":1,"gross_leverage":1.0,"low_beta_tilt":0.0,"margin_rate_annual":0.055,"max_borrow_fee":0.15,"max_pos_weight":0.55,"min_dollar_vol":2000000.0,"min_price":5.0,"portfolio_mode":"roth_adaptive_switch","regime_sma_window":200,"regime_switch_mode":"graduated_trend_vol","regime_vol_trigger":0.26,"rf_annual":0.04,"sector_neutral":false,"short_rebate_annual":0.015,"slippage_bps":5.0,"stock_basket_size":10,"target_vol":0.0},"db_id":2970,"description":"Frozen v1.0.3 evolved sleeve #2970","kind":"ev","members":[{"alpha_smooth":0.26,"feat_weights":[0.0,0.0,0.0,0.3499999940395355,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.30000001192092896,-0.10000000149011612,0.25],"inv_vol_power":0.0,"quantile_keep":1.0},{"alpha_smooth":0.26,"feat_weights":[0.0,0.0,0.0,0.4000000059604645,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.30000001192092896,0.0,0.30000001192092896],"inv_vol_power":0.0,"quantile_keep":1.0},{"alpha_smooth":0.26,"feat_weights":[0.0,0.0,0.0,0.4000000059604645,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.3499999940395355,0.0,0.25],"inv_vol_power":0.0,"quantile_keep":1.0},{"alpha_smooth":0.26,"feat_weights":[0.0,0.0,0.0,0.4000000059604645,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.3499999940395355,0.0,0.25],"inv_vol_power":0.0,"quantile_keep":1.0}],"pca_factors":3,"pool":"S1","universe":"Roth_HGS_AllWeather_19_Pool"},"E_4431":{"cost_config":{"bear_net_exposure":0.0,"borrow_fee_annual":0.0,"bull_net_exposure":0.95,"defensive_rank_mode":"inv_vol_13612u","disp_gate_pct":0.0,"exec_lag":1,"gross_leverage":1.0,"low_beta_tilt":0.0,"margin_rate_annual":0.055,"max_borrow_fee":0.15,"max_pos_weight":0.45,"min_dollar_vol":2000000.0,"min_price":5.0,"portfolio_mode":"roth_adaptive_switch","regime_sma_window":125,"regime_switch_mode":"binary_hysteresis","regime_vol_trigger":0.27,"rf_annual":0.04,"sector_neutral":false,"short_rebate_annual":0.015,"slippage_bps":5.0,"stock_basket_size":10,"target_vol":0.0},"db_id":4431,"description":"Frozen v1.0.3 evolved sleeve #4431","kind":"ev","members":[{"alpha_smooth":0.26,"feat_weights":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.4000000059604645,0.0,0.0,0.0,0.25,0.3499999940395355,0.0,0.0],"inv_vol_power":0.0,"quantile_keep":1.0},{"alpha_smooth":0.26,"feat_weights":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.4000000059604645,0.0,0.0,0.0,0.25,0.3499999940395355,0.0,0.0],"inv_vol_power":0.0,"quantile_keep":1.0},{"alpha_smooth":0.26,"feat_weights":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.3499999940395355,0.0,0.0,0.15000000596046448,0.0,0.0,0.5,0.0],"inv_vol_power":0.0,"quantile_keep":1.0},{"alpha_smooth":0.26,"feat_weights":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.25,0.0,0.0,0.44999998807907104,0.30000001192092896,0.0,0.0,0.0],"inv_vol_power":0.0,"quantile_keep":1.0}],"pca_factors":4,"pool":"S2","universe":"Roth_HighOctane_Orthogonal_Pool"},"E_4514":{"cost_config":{"bear_net_exposure":0.0,"borrow_fee_annual":0.0,"bull_net_exposure":1.0,"defensive_rank_mode":"inv_vol_top3_safe","disp_gate_pct":0.0,"exec_lag":1,"gross_leverage":1.0,"low_beta_tilt":0.7,"margin_rate_annual":0.055,"max_borrow_fee":0.15,"max_pos_weight":0.5,"min_dollar_vol":2000000.0,"min_price":5.0,"portfolio_mode":"roth_adaptive_switch","regime_sma_window":125,"regime_switch_mode":"graduated_3state","regime_vol_trigger":0.22,"rf_annual":0.04,"sector_neutral":false,"short_rebate_annual":0.015,"slippage_bps":5.0,"stock_basket_size":10,"target_vol":0.0},"db_id":4514,"description":"Frozen v1.0.3 evolved sleeve #4514","kind":"ev","members":[{"alpha_smooth":0.26,"feat_weights":[0.0,0.0,0.0,0.0,0.0,0.20000000298023224,0.0,0.0,0.0,0.30000001192092896,0.0,0.0,0.0,0.0,0.3499999940395355,-0.15000000596046448,0.0,0.0,0.0,0.0],"inv_vol_power":0.0,"quantile_keep":1.0},{"alpha_smooth":0.18,"feat_weights":[0.0,0.0,0.0,0.0,0.0,0.15000000596046448,0.0,0.0,0.0,0.44999998807907104,0.0,0.0,0.0,0.0,0.4000000059604645,0.0,0.0,0.0,0.0,0.0],"inv_vol_power":0.0,"quantile_keep":1.0},{"alpha_smooth":0.18,"feat_weights":[0.0,0.0,0.0,0.0,0.0,0.15000000596046448,0.0,0.0,0.0,0.4000000059604645,0.0,0.0,0.0,0.0,0.44999998807907104,0.0,0.0,0.0,0.0,0.0],"inv_vol_power":0.0,"quantile_keep":1.0},{"alpha_smooth":0.18,"feat_weights":[0.0,0.0,0.0,0.0,0.0,0.10000000149011612,0.0,0.0,0.0,0.4000000059604645,0.0,0.0,0.0,0.0,0.3499999940395355,0.0,0.15000000596046448,0.0,0.0,0.0],"inv_vol_power":0.0,"quantile_keep":1.0}],"pca_factors":4,"pool":"S3","universe":"Roth_IRA_ETF_Challenger_Pool"},"E_4677":{"cost_config":{"bear_net_exposure":0.15,"borrow_fee_annual":0.0,"bull_net_exposure":0.7,"defensive_rank_mode":"eq_top2_13612u","disp_gate_pct":0.0,"exec_lag":1,"gross_leverage":1.0,"low_beta_tilt":0.15,"margin_rate_annual":0.055,"max_borrow_fee":0.15,"max_pos_weight":0.55,"min_dollar_vol":2000000.0,"min_price":5.0,"portfolio_mode":"roth_adaptive_switch","regime_sma_window":150,"regime_switch_mode":"binary_hysteresis","regime_vol_trigger":0.27,"rf_annual":0.04,"sector_neutral":false,"short_rebate_annual":0.015,"slippage_bps":5.0,"stock_basket_size":10,"target_vol":0.0},"db_id":4677,"description":"Frozen v1.0.3 evolved sleeve #4677","kind":"ev","members":[{"alpha_smooth":0.26,"feat_weights":[0.0,0.0,0.0,0.3499999940395355,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,-0.10000000149011612,0.0,0.0,0.0,0.0,0.30000001192092896,0.0,0.25],"inv_vol_power":0.0,"quantile_keep":1.0},{"alpha_smooth":0.26,"feat_weights":[0.0,0.0,0.0,0.4000000059604645,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.3499999940395355,0.0,0.25],"inv_vol_power":0.0,"quantile_keep":1.0},{"alpha_smooth":0.26,"feat_weights":[0.0,0.0,0.0,0.4000000059604645,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.30000001192092896,0.0,0.30000001192092896],"inv_vol_power":0.0,"quantile_keep":1.0},{"alpha_smooth":0.26,"feat_weights":[0.0,0.0,0.0,0.4000000059604645,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.30000001192092896,0.0,0.30000001192092896],"inv_vol_power":0.0,"quantile_keep":1.0}],"pca_factors":4,"pool":"S1","universe":"Roth_HGS_AllWeather_19_Pool"},"E_7031":{"cost_config":{"bear_net_exposure":0.0,"borrow_fee_annual":0.0,"bull_net_exposure":0.8,"defensive_rank_mode":"inv_vol_top3_safe","disp_gate_pct":0.0,"exec_lag":1,"gross_leverage":1.0,"low_beta_tilt":1.0,"margin_rate_annual":0.055,"max_borrow_fee":0.15,"max_pos_weight":0.45,"min_dollar_vol":2000000.0,"min_price":5.0,"portfolio_mode":"roth_adaptive_switch","regime_sma_window":200,"regime_switch_mode":"graduated_trend_vol","regime_vol_trigger":0.22,"rf_annual":0.04,"sector_neutral":false,"short_rebate_annual":0.015,"slippage_bps":5.0,"stock_basket_size":10,"target_vol":0.1},"db_id":7031,"description":"Frozen v1.0.3 evolved sleeve #7031","kind":"ev","members":[{"alpha_smooth":0.26,"feat_weights":[0.0,0.0,0.0,0.0,0.10000000149011612,0.10000000149011612,0.0,0.0,0.0,0.44999998807907104,0.0,0.0,0.0,0.0,0.3499999940395355,0.0,0.0,0.0,0.0,0.0],"inv_vol_power":0.0,"quantile_keep":1.0},{"alpha_smooth":0.18,"feat_weights":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.5,0.0,0.0,0.0,0.0,0.5,0.0,0.0,0.0,0.0,0.0],"inv_vol_power":0.0,"quantile_keep":1.0},{"alpha_smooth":0.26,"feat_weights":[0.0,0.0,0.0,0.0,0.0,0.25,0.0,0.0,0.0,0.3499999940395355,0.0,0.0,0.0,0.0,0.0,0.0,0.25,0.0,0.0,0.15000000596046448],"inv_vol_power":0.0,"quantile_keep":1.0},{"alpha_smooth":0.18,"feat_weights":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.4000000059604645,0.0,0.0,0.20000000298023224,0.0,0.4000000059604645,0.0,0.0,0.0,0.0,0.0],"inv_vol_power":0.0,"quantile_keep":1.0}],"pca_factors":2,"pool":"S3","universe":"Roth_IRA_ETF_Challenger_Pool"},"T_S1_MOM":{"cost_config":{"bear_net_exposure":0.0,"borrow_fee_annual":0.0,"bull_net_exposure":0.9,"defensive_rank_mode":"inv_vol_top3_safe","disp_gate_pct":0.0,"exec_lag":1,"gross_leverage":1.0,"low_beta_tilt":0.0,"margin_rate_annual":0.055,"max_borrow_fee":0.15,"max_pos_weight":0.55,"min_dollar_vol":2000000.0,"min_price":5.0,"portfolio_mode":"roth_adaptive_switch","regime_sma_window":200,"regime_switch_mode":"binary_hysteresis","regime_vol_trigger":0.25,"rf_annual":0.04,"sector_neutral":false,"short_rebate_annual":0.015,"slippage_bps":5.0,"stock_basket_size":4,"target_vol":0.0},"db_id":null,"description":"N=1 Textbook Pure Momentum (K=4, binary_hysteresis vol=0.25; Max-Growth mandate)","kind":"txt","members":[{"alpha_smooth":0.25,"feat_weights":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.25,0.25,0.25,0.0,0.25,0.0,0.0,0.0],"inv_vol_power":0.0,"quantile_keep":1.0}],"pca_factors":3,"pool":"S1","universe":"Roth_HGS_AllWeather_19_Pool"},"T_S1_RAM":{"cost_config":{"bear_net_exposure":0.0,"borrow_fee_annual":0.0,"bull_net_exposure":0.9,"defensive_rank_mode":"inv_vol_top3_safe","disp_gate_pct":0.0,"exec_lag":1,"gross_leverage":1.0,"low_beta_tilt":0.0,"margin_rate_annual":0.055,"max_borrow_fee":0.15,"max_pos_weight":0.55,"min_dollar_vol":2000000.0,"min_price":5.0,"portfolio_mode":"roth_adaptive_switch","regime_sma_window":200,"regime_switch_mode":"binary_hysteresis","regime_vol_trigger":0.25,"rf_annual":0.04,"sector_neutral":false,"short_rebate_annual":0.015,"slippage_bps":5.0,"stock_basket_size":4,"target_vol":0.0},"db_id":null,"description":"N=1 Textbook Risk-Aware Momentum (K=4, binary_hysteresis vol=0.25)","kind":"txt","members":[{"alpha_smooth":0.25,"feat_weights":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.25,0.0,0.0,0.0,0.25,0.0,0.0,0.25,0.25,0.0,0.0,0.0],"inv_vol_power":0.0,"quantile_keep":1.0}],"pca_factors":3,"pool":"S1","universe":"Roth_HGS_AllWeather_19_Pool"},"T_S2_RAM":{"cost_config":{"bear_net_exposure":0.0,"borrow_fee_annual":0.0,"bull_net_exposure":1.0,"defensive_rank_mode":"inv_vol_13612u","disp_gate_pct":0.0,"exec_lag":1,"gross_leverage":1.0,"low_beta_tilt":0.0,"margin_rate_annual":0.055,"max_borrow_fee":0.15,"max_pos_weight":0.45,"min_dollar_vol":2000000.0,"min_price":5.0,"portfolio_mode":"roth_adaptive_switch","regime_sma_window":200,"regime_switch_mode":"binary_hysteresis","regime_vol_trigger":0.25,"rf_annual":0.04,"sector_neutral":false,"short_rebate_annual":0.015,"slippage_bps":5.0,"stock_basket_size":3,"target_vol":0.0},"db_id":null,"description":"N=1 Textbook Risk-Aware Momentum (K=3, binary_hysteresis vol=0.25)","kind":"txt","members":[{"alpha_smooth":0.25,"feat_weights":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.25,0.0,0.0,0.0,0.25,0.0,0.0,0.25,0.25,0.0,0.0,0.0],"inv_vol_power":0.0,"quantile_keep":1.0}],"pca_factors":4,"pool":"S2","universe":"Roth_HighOctane_Orthogonal_Pool"},"T_S3_BAL":{"cost_config":{"bear_net_exposure":0.0,"borrow_fee_annual":0.0,"bull_net_exposure":1.0,"defensive_rank_mode":"inv_vol_top3_safe","disp_gate_pct":0.0,"exec_lag":1,"gross_leverage":1.0,"low_beta_tilt":1.0,"margin_rate_annual":0.055,"max_borrow_fee":0.15,"max_pos_weight":0.5,"min_dollar_vol":2000000.0,"min_price":5.0,"portfolio_mode":"roth_adaptive_switch","regime_sma_window":200,"regime_switch_mode":"binary_hysteresis","regime_vol_trigger":0.22,"rf_annual":0.04,"sector_neutral":false,"short_rebate_annual":0.015,"slippage_bps":5.0,"stock_basket_size":10,"target_vol":0.0},"db_id":null,"description":"N=1 Textbook Defensive Inv-Beta (vol=0.22, target_vol=0.0)","kind":"txt","members":[{"alpha_smooth":0.25,"feat_weights":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.25,0.0,0.0,0.0,0.25,0.0,0.25,0.25,0.0,0.0,0.0,0.0],"inv_vol_power":0.0,"quantile_keep":1.0}],"pca_factors":2,"pool":"S3","universe":"Roth_IRA_ETF_Challenger_Pool"},"T_S3_MIN":{"cost_config":{"bear_net_exposure":0.0,"borrow_fee_annual":0.0,"bull_net_exposure":0.8,"defensive_rank_mode":"inv_vol_top3_safe","disp_gate_pct":0.0,"exec_lag":1,"gross_leverage":1.0,"low_beta_tilt":1.0,"margin_rate_annual":0.055,"max_borrow_fee":0.15,"max_pos_weight":0.45,"min_dollar_vol":2000000.0,"min_price":5.0,"portfolio_mode":"roth_adaptive_switch","regime_sma_window":200,"regime_switch_mode":"binary_hysteresis","regime_vol_trigger":0.22,"rf_annual":0.04,"sector_neutral":false,"short_rebate_annual":0.015,"slippage_bps":5.0,"stock_basket_size":10,"target_vol":0.08},"db_id":null,"description":"N=1 Textbook Defensive Inv-Beta (vol=0.22, target_vol=0.08)","kind":"txt","members":[{"alpha_smooth":0.25,"feat_weights":[0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.25,0.0,0.0,0.0,0.25,0.0,0.25,0.25,0.0,0.0,0.0,0.0],"inv_vol_power":0.0,"quantile_keep":1.0}],"pca_factors":2,"pool":"S3","universe":"Roth_IRA_ETF_Challenger_Pool"}},"frozen_utc":"2026-12-24T04:07:47Z","manifest_sha256":"4f46398e7bba6e39","profiles":[{"atomic_weights":{"E_10075":0.10625,"E_2970":0.10625,"E_4431":0.10625,"E_4514":0.075,"E_4677":0.10625,"T_S1_MOM":0.2125,"T_S2_RAM":0.2125,"T_S3_BAL":0.075},"benchmark_peer":"SPY (100/0)","effective_component_weights":{"E_10075":0.10625,"E_2970":0.10625,"E_4431":0.10625,"E_4514":0.075,"E_4677":0.10625,"T_S1_MOM":0.2125,"T_S2_RAM":0.2125,"T_S3_BAL":0.075},"key":"T0","main_scale":1.0,"mandate_note":"Explicit high-growth pure-momentum satellite mandate (T_S1_MOM, A4 profile: Tech<=65%, 3x<=20%, 2x<=25%, Lev<=75%, Sng<=35%); beats SPY 27Y MaxDD by >20 pts and beats SPY on Sharpe & UPI across both 27Y and 11Y.","name":"T0. Max-Growth Mom (85/15, 20/25/75/65)","offensive_weight":0.85,"risk_overlay":{"dust_pruning_floor":0.015,"max_combined_commodity_metals":0.2,"max_combined_leveraged_all":0.75,"max_combined_tech_semi":0.65,"max_single_2x_equity":0.25,"max_single_3x_equity_bond":0.2,"max_single_asset":0.35,"max_single_leveraged_commodity":0.08,"mode":"water_fill_8constraint_caps_plus_dust_floor"},"s1_s2_split":"50:50 Symmetric","s1_textbook_anchor":"T_S1_MOM","s3_variant":"bal","shrinkage":"50% Evolved / 50% N=1 Textbook","static_allweather_ballast":{}},{"atomic_weights":{"E_10075":0.0875,"E_2970":0.0875,"E_4431":0.0875,"E_4514":0.15,"E_4677":0.0875,"T_S1_RAM":0.175,"T_S2_RAM":0.175,"T_S3_BAL":0.15},"benchmark_peer":"SPY (100/0)","effective_component_weights":{"E_10075":0.0875,"E_2970":0.0875,"E_4431":0.0875,"E_4514":0.15,"E_4677":0.0875,"T_S1_RAM":0.175,"T_S2_RAM":0.175,"T_S3_BAL":0.15},"key":"T1","main_scale":1.0,"mandate_note":"Core equity-risk tactical growth tier (unified T_S1_RAM, combined 3x+2x <= 50%).","name":"T1. Equity-Risk (70/30, 15/20/50/55)","offensive_weight":0.7,"risk_overlay":{"dust_pruning_floor":0.015,"max_combined_commodity_metals":0.2,"max_combined_leveraged_all":0.5,"max_combined_tech_semi":0.55,"max_single_2x_equity":0.2,"max_single_3x_equity_bond":0.15,"max_single_asset":0.35,"max_single_leveraged_commodity":0.06,"mode":"water_fill_8constraint_caps_plus_dust_floor"},"s1_s2_split":"50:50 Symmetric","s1_textbook_anchor":"T_S1_RAM","s3_variant":"bal","shrinkage":"50% Evolved / 50% N=1 Textbook","static_allweather_ballast":{}},{"atomic_weights":{"E_10075":0.0625,"E_2970":0.0625,"E_4431":0.0625,"E_4514":0.25,"E_4677":0.0625,"T_S1_RAM":0.125,"T_S2_RAM":0.125,"T_S3_BAL":0.25},"benchmark_peer":"VASGX (80/20)","effective_component_weights":{"E_10075":0.0625,"E_2970":0.0625,"E_4431":0.0625,"E_4514":0.25,"E_4677":0.0625,"T_S1_RAM":0.125,"T_S2_RAM":0.125,"T_S3_BAL":0.25},"key":"T2","main_scale":1.0,"mandate_note":"Balanced growth core tier (VASGX 80/20 peer).","name":"T2. Growth 80/20 (50/50, 10/15/40/50)","offensive_weight":0.5,"risk_overlay":{"dust_pruning_floor":0.015,"max_combined_commodity_metals":0.2,"max_combined_leveraged_all":0.4,"max_combined_tech_semi":0.5,"max_single_2x_equity":0.15,"max_single_3x_equity_bond":0.1,"max_single_asset":0.3,"max_single_leveraged_commodity":0.05,"mode":"water_fill_8constraint_caps_plus_dust_floor"},"s1_s2_split":"50:50 Symmetric","s1_textbook_anchor":"T_S1_RAM","s3_variant":"bal","shrinkage":"50% Evolved / 50% N=1 Textbook","static_allweather_ballast":{}},{"atomic_weights":{"E_10075":0.05,"E_2970":0.05,"E_4431":0.05,"E_4677":0.05,"E_7031":0.3,"T_S1_RAM":0.1,"T_S2_RAM":0.1,"T_S3_MIN":0.3},"benchmark_peer":"VSMGX (60/40)","effective_component_weights":{"E_10075":0.05,"E_2970":0.05,"E_4431":0.05,"E_4677":0.05,"E_7031":0.3,"T_S1_RAM":0.1,"T_S2_RAM":0.1,"T_S3_MIN":0.3},"key":"T3","main_scale":1.0,"mandate_note":"Flagship moderate all-weather core tier (VSMGX 60/40 peer).","name":"T3. Moderate 60/40 (40/60, 8/12/30/40)","offensive_weight":0.4,"risk_overlay":{"dust_pruning_floor":0.015,"max_combined_commodity_metals":0.15,"max_combined_leveraged_all":0.3,"max_combined_tech_semi":0.4,"max_single_2x_equity":0.12,"max_single_3x_equity_bond":0.08,"max_single_asset":0.3,"max_single_leveraged_commodity":0.05,"mode":"water_fill_8constraint_caps_plus_dust_floor"},"s1_s2_split":"50:50 Symmetric","s1_textbook_anchor":"T_S1_RAM","s3_variant":"min","shrinkage":"50% Evolved / 50% N=1 Textbook","static_allweather_ballast":{}},{"atomic_weights":{"E_10075":0.05,"E_2970":0.05,"E_4431":0.05,"E_4677":0.05,"E_7031":0.3,"T_S1_RAM":0.1,"T_S2_RAM":0.1,"T_S3_MIN":0.3},"benchmark_peer":"VSCGX (40/60)","effective_component_weights":{"BALLAST_DBMF":0.1,"BALLAST_GLDM":0.1,"BALLAST_IEF":0.1,"BALLAST_TIP":0.1,"E_10075":0.03,"E_2970":0.03,"E_4431":0.03,"E_4677":0.03,"E_7031":0.18,"T_S1_RAM":0.06,"T_S2_RAM":0.06,"T_S3_MIN":0.18},"key":"T4","main_scale":0.6,"mandate_note":"Capital-efficient conservative tier: 60% T3 (post-overlay) + 40% equal-weight 1x ballast (IEF/TIP/DBMF/GLDM), zero static SGOV filler.","name":"T4. Conserv AllWeather (60%T3+40%AW)","offensive_weight":0.4,"risk_overlay":{"dust_pruning_floor":0.015,"max_combined_commodity_metals":0.19,"max_combined_leveraged_all":0.18,"max_combined_tech_semi":0.24,"max_single_2x_equity":0.075,"max_single_3x_equity_bond":0.05,"max_single_asset":0.3,"max_single_leveraged_commodity":0.03,"mode":"t4_allweather_60_t3_plus_40_ballast"},"s1_s2_split":"50:50 Symmetric","s1_textbook_anchor":"T_S1_RAM","s3_variant":"min","shrinkage":"50% Evolved / 50% N=1 Textbook","static_allweather_ballast":{"DBMF":0.1,"GLDM":0.1,"IEF":0.1,"TIP":0.1}}],"release_version":"v1.0.6"}')
V106_ATOMIC_SPECS: Dict[str, Dict] = _MANIFEST_DATA["atomic_sleeves"]
V106_PROFILES: Dict[str, Dict] = {p["key"]: p for p in _MANIFEST_DATA["profiles"]}

# Audited Pre-Live Era (2000-01-03 to 2015-12-31, 4,025 trading days) from v106_daily_returns_27y_rule8_wf.csv
# Encoded as int32 * 1e-6 (0.01 bps precision) + zlib + base64; supports exact algebraic recovery of 5/15/SD25/SD40 bps.
_V106_LIVE_ERA_START = pd.Timestamp("2016-01-04")
_V106_PRELIVE_COLS: List[str] = ['T0_v106_NetRet_5bps', 'T1_v106_NetRet_5bps', 'T2_v106_NetRet_5bps', 'T3_v106_NetRet_5bps', 'T4_v106_NetRet_5bps', 'T0_v106_NetRet_SD40bps', 'T1_v106_NetRet_SD40bps', 'T2_v106_NetRet_SD40bps', 'T3_v106_NetRet_SD40bps', 'T4_v106_NetRet_SD40bps', 'T0_v106_Turnover', 'T1_v106_Turnover', 'T2_v106_Turnover', 'T3_v106_Turnover', 'T4_v106_Turnover', 'Bench_SPY', 'Bench_VASGX', 'Bench_VSMGX', 'Bench_VSCGX']
_V106_PRELIVE_NROWS: int = 4025
_V106_PRELIVE_2000_2015_B64: str = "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"
_V106_PRELIVE_CACHE: Dict[str, object] = {}


def _load_v106_prelive_df() -> Tuple[pd.DataFrame, str]:
    """
    Load audited pre-live (< 2016-01-04) daily returns for T0..T4.
    1) Auto-detects an optional user-provided 55-year (1972-2015) CSV dropped in the app folder
       (e.g. v106_daily_returns_55y_rule8_wf.csv or v106_prelive_1972_2015.csv).
    2) Falls back cleanly to the embedded audited 2000-2015 pre-live dataset (4,025 trading days).
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    search_dirs = [os.getcwd(), base_dir]
    cand_files: List[str] = []
    for d in search_dirs:
        for pat in (
            "v106_daily_returns_55y*.csv",
            "v106_prelive_1972*.csv",
            "*v106*55y*daily*.csv",
            "*v106*1972*daily*.csv",
        ):
            for fp in sorted(glob.glob(os.path.join(d, pat))):
                if fp not in cand_files:
                    cand_files.append(fp)

    for fp in cand_files:
        try:
            mtime = os.path.getmtime(fp)
            ckey = f"csv:{fp}:{mtime}"
            if ckey in _V106_PRELIVE_CACHE:
                return _V106_PRELIVE_CACHE[ckey]  # type: ignore[return-value]
            df_ext = pd.read_csv(fp, index_col=0, parse_dates=True).sort_index()
            req_5 = [f"T{k}_v106_NetRet_5bps" for k in range(5)]
            if all(c in df_ext.columns for c in req_5):
                df_pre_ext = df_ext.loc[df_ext.index < _V106_LIVE_ERA_START].copy()
                if len(df_pre_ext) >= 500:
                    start_yr = int(df_pre_ext.index[0].year)
                    lbl = f"Drop-In {os.path.basename(fp)} ({start_yr}-2015)"
                    _V106_PRELIVE_CACHE[ckey] = (df_pre_ext, lbl)
                    return df_pre_ext, lbl
        except Exception:
            continue

    if "embedded" not in _V106_PRELIVE_CACHE:
        raw = zlib.decompress(base64.b64decode(_V106_PRELIVE_2000_2015_B64))
        n = _V106_PRELIVE_NROWS
        n_cols = len(_V106_PRELIVE_COLS)
        ord_arr = np.frombuffer(raw[: n * 4], dtype=np.int32)
        val_arr = np.frombuffer(raw[n * 4 :], dtype=np.int32).reshape((n_cols, n)).T.astype(np.float64) * 1e-6
        idx = pd.DatetimeIndex([dt.date.fromordinal(int(o)) for o in ord_arr])
        df_emb = pd.DataFrame(val_arr, index=idx, columns=_V106_PRELIVE_COLS)
        _V106_PRELIVE_CACHE["embedded"] = (df_emb, "Audited 2000-2015 Pre-Live Proxy")
    return _V106_PRELIVE_CACHE["embedded"]  # type: ignore[return-value]


# Bounded in-memory cache of computed 11 atomic sleeves so T0..T4 comparisons share 1 computation
_ATOMIC_MEM_CACHE: Dict[str, Dict] = {}
_ATOMIC_MEM_CACHE_ORDER: List[str] = []
_ATOMIC_MEM_CACHE_MAX = 4


def base_v106_defaults(tier_key: str = "T2", idle_cash_ticker: str = "SGOV") -> Dict:
    tk = str(tier_key or "T2").strip().upper()
    if tk not in V106_PROFILES:
        tk = "T2"
    ic = str(idle_cash_ticker or "SGOV").strip().upper()
    if ic not in V106_IDLE_CASH_OPTIONS:
        ic = "SGOV"
    return {
        "tier_key": tk,
        "idle_cash_ticker": ic,
        "slippage_mode": V106_SLIPPAGE_MODES[0],
        "manifest_sha256": V106_MANIFEST_SHA256,
    }


def get_v106_required_tickers(v106_cfg: Optional[Dict] = None) -> List[str]:
    cfg = base_v106_defaults()
    if isinstance(v106_cfg, dict):
        cfg.update(v106_cfg)
    req = set(V106_ALL_39_TICKERS) | {"SPY", "SGOV", "BIL"}
    ic = str(cfg.get("idle_cash_ticker", "SGOV")).strip().upper()
    if ic and ic != "CASH":
        req.add(ic)
    return sorted(req)


# =============================================================================
# PURE NUMPY CAUSAL MATH PRIMITIVES (EXACT PARITY WITH gpu_engine.py)
# =============================================================================
def _rolling_sum_causal_np(x: np.ndarray, window: int) -> np.ndarray:
    t_len = x.shape[0]
    out = np.zeros_like(x, dtype=np.float32)
    if t_len < window:
        return out
    cs = np.cumsum(x.astype(np.float64), axis=0)
    out[window - 1] = cs[window - 1].astype(np.float32)
    if t_len > window:
        out[window:] = (cs[window:] - cs[:-window]).astype(np.float32)
    return out


def _rolling_mean_1d_causal_np(x: np.ndarray, window: int) -> np.ndarray:
    x64 = x.astype(np.float64)
    t_len = x64.shape[0]
    if t_len < 2:
        return x.astype(np.float32).copy()
    cs = np.cumsum(x64)
    w = min(int(window), t_len)
    out = np.empty(t_len, dtype=np.float64)
    denom = np.arange(1, w + 1, dtype=np.float64)
    out[:w] = cs[:w] / denom
    if t_len > w:
        out[w:] = (cs[w:] - cs[:-w]) / float(w)
    return out.astype(np.float32)


def _rolling_std_causal_np(x: np.ndarray, window: int, default: float = 0.015) -> np.ndarray:
    t_len = x.shape[0]
    out = np.full_like(x, default, dtype=np.float32)
    if t_len < window:
        return out
    from numpy.lib.stride_tricks import sliding_window_view

    win = sliding_window_view(x.astype(np.float64), window_shape=window, axis=0)
    # PyTorch .std(dim=-1) uses Bessel's correction (ddof=1)
    sd = np.std(win, axis=-1, ddof=1) + 1e-6
    out[window - 1:] = sd.astype(np.float32)
    return out


def _masked_cs_zscore_np(x: np.ndarray, mask: np.ndarray, clip: float = 3.0) -> np.ndarray:
    m = mask.astype(np.float32)
    cnt = np.maximum(m.sum(axis=1, keepdims=True), 1.0)
    xc = np.where(mask, x, 0.0).astype(np.float32)
    mean = xc.sum(axis=1, keepdims=True) / cnt
    diff = np.where(mask, xc - mean, 0.0).astype(np.float32)
    var = (diff * diff).sum(axis=1, keepdims=True) / np.maximum(cnt, 2.0)
    z = np.clip(diff / np.sqrt(var + 1e-8), -clip, clip)
    return np.where(mask, z, 0.0).astype(np.float32)


def _nyse_last_td_of_month(d: dt.date) -> bool:
    def _easter(y: int) -> dt.date:
        a, b, c = y % 19, y // 100, y % 100
        d_, e = b // 4, b % 4
        f = (b + 8) // 25
        g = (b - f + 1) // 3
        h = (19 * a + b - d_ - g + 15) % 30
        i, k = c // 4, c % 4
        l = (32 + 2 * e + 2 * i - h - k) % 7
        m = (a + 11 * h + 22 * l) // 451
        mo = (h + l - 7 * m + 114) // 31
        dy = ((h + l - 7 * m + 114) % 31) + 1
        return dt.date(y, mo, dy)

    def _obs(dd_: dt.date, allow_dec31: bool = True) -> dt.date:
        if dd_.weekday() == 5:
            if (not allow_dec31) and dd_.month == 1 and dd_.day == 1:
                return dd_
            return dd_ - dt.timedelta(days=1)
        if dd_.weekday() == 6:
            return dd_ + dt.timedelta(days=1)
        return dd_

    def _nth_wd(y: int, mo: int, wd: int, n: int) -> dt.date:
        f1 = dt.date(y, mo, 1)
        return f1 + dt.timedelta(days=((wd - f1.weekday()) % 7) + 7 * (n - 1))

    def _last_wd(y: int, mo: int, wd: int) -> dt.date:
        nm = dt.date(y + 1, 1, 1) if mo == 12 else dt.date(y, mo + 1, 1)
        ld = nm - dt.timedelta(days=1)
        return ld - dt.timedelta(days=(ld.weekday() - wd) % 7)

    def _is_hol(dd_: dt.date) -> bool:
        y = dd_.year
        hols = {
            _obs(dt.date(y, 1, 1), allow_dec31=False),
            _nth_wd(y, 1, 0, 3),
            _nth_wd(y, 2, 0, 3),
            _easter(y) - dt.timedelta(days=2),
            _last_wd(y, 5, 0),
            _obs(dt.date(y, 7, 4)),
            _nth_wd(y, 9, 0, 1),
            _nth_wd(y, 11, 3, 4),
            _obs(dt.date(y, 12, 25)),
        }
        if y >= 2022:
            hols.add(_obs(dt.date(y, 6, 19)))
        return dd_ in hols

    nxt = d + dt.timedelta(days=1)
    while nxt.weekday() >= 5 or _is_hol(nxt):
        nxt += dt.timedelta(days=1)
    return nxt.month != d.month


def _build_pool_dataset_np(
    prices_df: pd.DataFrame,
    pool_tickers: List[str],
    bench_close_s: pd.Series,
    qqq_close_s: pd.Series,
    beta_window: int = 60,
    min_price: float = 0.01,
    volume_df: Optional[pd.DataFrame] = None,
    min_dollar_vol: float = 2_000_000.0,
) -> Dict[str, object]:
    """Build causal feature tensor and masks for one v1.0.6 pool in pure NumPy."""
    avail_tks = [t for t in pool_tickers if t in prices_df.columns and not prices_df[t].dropna().empty]
    if len(avail_tks) < 4:
        return {"error": f"Insufficient tickers available in pool (found {len(avail_tks)})."}

    base_idx = bench_close_s.dropna().index
    close_df = prices_df.reindex(base_idx)[avail_tks].astype(np.float64)
    ret_df = close_df.pct_change(fill_method=None)
    mkt_ret_s = bench_close_s.pct_change(fill_method=None).reindex(base_idx).fillna(0.0)

    close_df = close_df.iloc[1:]
    ret_df = ret_df.iloc[1:]
    mkt_ret_s = mkt_ret_s.iloc[1:]
    bench_px_s = bench_close_s.reindex(ret_df.index).ffill().bfill()
    raw_valid = (close_df.notna().to_numpy() & ret_df.notna().to_numpy())
    close_np = np.nan_to_num(close_df.to_numpy(dtype=np.float32), nan=0.0)
    R = np.clip(np.nan_to_num(ret_df.to_numpy(dtype=np.float32), nan=0.0), -0.80, 3.0)
    Rm = np.clip(np.nan_to_num(mkt_ret_s.to_numpy(dtype=np.float32), nan=0.0), -0.25, 0.25)
    bench_close_t = bench_px_s.to_numpy(dtype=np.float32)
    if "QQQ" in avail_tks:
        qi = avail_tks.index("QQQ")
        qqq_ret_t = R[:, qi].copy()
        qqq_close_t = close_np[:, qi].copy()
    else:
        qqq_ret_t = Rm.copy()
        qqq_close_t = bench_close_t.copy()

    t_len, n_assets = R.shape
    hist_cnt = _rolling_sum_causal_np(raw_valid.astype(np.float32), 65)
    base_tradable = raw_valid & (hist_cnt >= 55.0) & (close_np >= min_price)
    vol_filtered_tickers = 0
    if volume_df is not None and (not volume_df.empty) and float(min_dollar_vol) > 0.0:
        liq_ok = np.ones((t_len, n_assets), dtype=bool)
        idx_d_liq = close_df.index
        for j, tk in enumerate(avail_tks):
            if tk not in volume_df.columns:
                continue
            v_raw = pd.to_numeric(volume_df[tk], errors="coerce").reindex(idx_d_liq)
            v_vals = v_raw.to_numpy(dtype=np.float64)
            pos_idx = np.where(np.isfinite(v_vals) & (v_vals > 0.0))[0]
            if len(pos_idx) == 0:
                continue
            vol_filtered_tickers += 1
            first_v = int(pos_idx[0])
            last_v = int(pos_idx[-1])
            c_vals = close_df[tk].to_numpy(dtype=np.float64)
            dv_arr = np.full(t_len, np.nan, dtype=np.float64)
            live_c = np.nan_to_num(c_vals[first_v:last_v + 1], nan=0.0)
            live_v = np.nan_to_num(v_vals[first_v:last_v + 1], nan=0.0)
            dv_arr[first_v:last_v + 1] = live_c * live_v
            # Exact causal 20-day rolling median (matches gpu_engine.py: rolling(20, min_periods=5).median())
            # Synthetic backfill dates (< first_v) pass through as True.
            # On the 4-day transition [first_v .. first_v+3] when synthetic backfill precedes live launch,
            # use min_periods=1 so newly launched illiquid ETFs are filtered immediately on live inception.
            # Trailing intraday preview bar (> last_v) carries forward last live liquidity state.
            dvol_med = pd.Series(dv_arr).rolling(20, min_periods=5).median().to_numpy(dtype=np.float64, copy=True)
            if first_v > 0:
                dvol_med_early = pd.Series(dv_arr).rolling(20, min_periods=1).median().to_numpy(dtype=np.float64)
                early_end = min(last_v + 1, first_v + 4)
                dvol_med[first_v:early_end] = dvol_med_early[first_v:early_end]
            live_ok = np.isfinite(dvol_med[first_v:last_v + 1]) & (dvol_med[first_v:last_v + 1] >= float(min_dollar_vol))
            liq_ok[first_v:last_v + 1, j] = live_ok
            if last_v + 1 < t_len:
                liq_ok[last_v + 1:, j] = bool(live_ok[-1])
        tradable_mask = base_tradable & liq_ok
    else:
        tradable_mask = base_tradable

    # 1. Causal rolling 60d OLS beta & downside beta
    beta = np.ones((t_len, n_assets), dtype=np.float32)
    downside_beta = np.ones((t_len, n_assets), dtype=np.float32)
    if t_len >= beta_window:
        from numpy.lib.stride_tricks import sliding_window_view

        r_win = sliding_window_view(R.astype(np.float64), beta_window, axis=0)          # [T-W+1, N, W]
        m_win = sliding_window_view(Rm.astype(np.float64), beta_window, axis=0)[:, None, :]  # [T-W+1, 1, W]
        v_win = sliding_window_view(raw_valid.astype(np.float64), beta_window, axis=0)  # [T-W+1, N, W]
        v_cnt = np.maximum(v_win.sum(axis=-1, keepdims=True), 10.0)
        r_mean = (r_win * v_win).sum(axis=-1, keepdims=True) / v_cnt
        m_mean = (m_win * v_win).sum(axis=-1, keepdims=True) / v_cnt
        r_c = (r_win - r_mean) * v_win
        m_c = (m_win - m_mean) * v_win
        cov = (r_c * m_c).sum(axis=-1) / v_cnt[..., 0]
        var = (m_c * m_c).sum(axis=-1) / v_cnt[..., 0] + 1e-8
        beta_est = np.clip(cov / var, -2.5, 3.5).astype(np.float32)
        has_enough = v_win.sum(axis=-1) >= (beta_window * 0.7)
        beta[beta_window - 1:] = np.where(has_enough, beta_est, 1.0)

        dn_mask = v_win * (m_win < 0.0).astype(np.float64)
        dn_cnt = np.maximum(dn_mask.sum(axis=-1, keepdims=True), 5.0)
        dn_cov = (r_win * m_win * dn_mask).sum(axis=-1) / dn_cnt[..., 0]
        dn_var = ((m_win ** 2) * dn_mask).sum(axis=-1) / dn_cnt[..., 0] + 1e-8
        dn_est = np.clip(dn_cov / dn_var, -2.5, 3.5).astype(np.float32)
        downside_beta[beta_window - 1:] = np.where(has_enough, dn_est, beta[beta_window - 1:])

    beta_lag = np.roll(beta, shift=1, axis=0)
    beta_lag[0] = 1.0
    res_ret = np.where(raw_valid, R - beta_lag * Rm[:, None], 0.0).astype(np.float32)

    # 2. Causal 20-Feature Alpha Tensor (exact feature indices matching v106_frozen_manifest.json)
    vol_20 = _rolling_std_causal_np(res_ret, 20)
    raw_vol_20 = _rolling_std_causal_np(R, 20)
    raw_vol_60 = _rolling_std_causal_np(R, 60)
    vol_of_vol = _rolling_std_causal_np(vol_20, 60, default=0.005)

    r5 = _rolling_sum_causal_np(res_ret, 5)
    r10 = _rolling_sum_causal_np(res_ret, 10)
    r20 = _rolling_sum_causal_np(res_ret, 20)
    r60 = _rolling_sum_causal_np(res_ret, 60)
    r126 = _rolling_sum_causal_np(res_ret, 126)

    raw_r60 = _rolling_sum_causal_np(R, 60)
    raw_r126 = _rolling_sum_causal_np(R, 126)
    tsmom_60 = np.clip(raw_r60 / (raw_vol_20 * math.sqrt(60.0)), -3.0, 3.0).astype(np.float32)
    tsmom_126 = np.clip(raw_r126 / (raw_vol_60 * math.sqrt(126.0)), -3.0, 3.0).astype(np.float32)

    valid_cnt_200 = _rolling_sum_causal_np(raw_valid.astype(np.float32), 200)
    valid_close_200 = np.where(raw_valid, close_np, 0.0).astype(np.float32)
    px_sma200 = np.where(
        valid_cnt_200 >= 200.0,
        _rolling_sum_causal_np(valid_close_200, 200) / 200.0,
        0.0,
    ).astype(np.float32)
    px_vs_sma200 = np.where(
        (valid_cnt_200 >= 200.0) & (px_sma200 > 1e-4),
        (close_np / np.maximum(px_sma200, 1e-4)) - 1.0,
        0.0,
    ).astype(np.float32)

    def _lag_pct_ret(px_mat: np.ndarray, lag_d: int) -> np.ndarray:
        out_r = np.zeros_like(px_mat, dtype=np.float32)
        if px_mat.shape[0] > lag_d:
            prev = np.maximum(px_mat[:-lag_d], 1e-4)
            valid_p = px_mat[:-lag_d] > 1e-4
            out_r[lag_d:] = np.where(valid_p, (px_mat[lag_d:] / prev) - 1.0, 0.0)
        return np.clip(out_r, -0.95, 5.0).astype(np.float32)

    mom_13612u = (
        0.25
        * (
            _lag_pct_ret(close_np, 21)
            + _lag_pct_ret(close_np, 63)
            + _lag_pct_ret(close_np, 126)
            + _lag_pct_ret(close_np, 252)
        )
    ).astype(np.float32)

    neg_r_sq = (np.minimum(R, 0.0) ** 2).astype(np.float32)
    dsemi_20_mat = np.sqrt(np.maximum(_rolling_sum_causal_np(neg_r_sq, 20) / 20.0, 1e-10) * 252.0).astype(np.float32)
    dsemi_60_mat = np.sqrt(np.maximum(_rolling_sum_causal_np(neg_r_sq, 60) / 60.0, 1e-10) * 252.0).astype(np.float32)

    abs_r_sum60 = np.maximum(_rolling_sum_causal_np(np.abs(R), 60), 1e-4)
    trend_er60 = np.clip(raw_r60 / abs_r_sum60, -1.0, 1.0).astype(np.float32)
    sortino_trend60 = np.clip(raw_r60 / (dsemi_60_mat / math.sqrt(4.2) + 1e-4), -4.0, 4.0).astype(np.float32)

    zeros_tn = np.zeros((t_len, n_assets), dtype=np.float32)
    features = np.stack(
        [
            zeros_tn,                                                       # 0: unused in v1.0.6
            zeros_tn,                                                       # 1: unused
            zeros_tn,                                                       # 2: unused
            _masked_cs_zscore_np(r60 - r5, tradable_mask),                  # 3: 60d_BetaRes_Momentum
            _masked_cs_zscore_np(r126 - r10, tradable_mask),                # 4: 126d_BetaRes_Momentum
            _masked_cs_zscore_np((r20 / 20.0) - (r126 / 126.0), tradable_mask),  # 5: Mom_Acceleration_20v126
            zeros_tn,                                                       # 6: unused (PCA 5d)
            zeros_tn,                                                       # 7: unused (PCA 15d)
            _masked_cs_zscore_np(-vol_20, tradable_mask),                   # 8: 20d_LowIdioVol
            _masked_cs_zscore_np(-vol_of_vol, tradable_mask),               # 9: 60d_LowVolOfVol
            zeros_tn,                                                       # 10: unused
            zeros_tn,                                                       # 11: unused (VolShock)
            _masked_cs_zscore_np(tsmom_60, tradable_mask),                  # 12: 60d_Abs_Trend_TSMom
            _masked_cs_zscore_np(tsmom_126, tradable_mask),                 # 13: 126d_Abs_Trend_TSMom
            _masked_cs_zscore_np(px_vs_sma200, tradable_mask),              # 14: 200d_Price_vs_SMA
            _masked_cs_zscore_np(-downside_beta, tradable_mask),            # 15: 20d_LowDownsideBeta
            _masked_cs_zscore_np(mom_13612u, tradable_mask),                # 16: 13612U_Unweighted_Mom
            _masked_cs_zscore_np(-dsemi_20_mat, tradable_mask),             # 17: 20d_LowDownsideSemiVol
            _masked_cs_zscore_np(trend_er60, tradable_mask),                # 18: 60d_Trend_Efficiency_ER
            _masked_cs_zscore_np(sortino_trend60, tradable_mask),           # 19: 60d_Sortino_Trend
        ],
        axis=-1,
    )

    idx_dates = ret_df.index
    me_np = np.zeros(len(idx_dates), dtype=bool)
    if len(idx_dates) > 1:
        months = idx_dates.month.to_numpy()
        me_np[:-1] = months[:-1] != months[1:]
        me_np[0] = True
    if len(idx_dates) >= 1:
        me_np[-1] = _nyse_last_td_of_month(pd.Timestamp(idx_dates[-1]).date())

    safe_asset_mask = np.array(
        [(V106_SECTOR_MAP.get(t, "") in V106_SAFE_SECTORS) or (t in V106_SAFE_TICKERS) for t in avail_tks],
        dtype=bool,
    )

    return {
        "error": None,
        "dates": idx_dates,
        "tickers": avail_tks,
        "R": R,
        "Rm": Rm,
        "bench_close_t": bench_close_t,
        "qqq_ret_t": qqq_ret_t,
        "qqq_close_t": qqq_close_t,
        "tradable_mask": tradable_mask,
        "beta": beta,
        "vol_20": vol_20,
        "raw_vol_20": raw_vol_20,
        "features": features,
        "abs_mom_13612u": mom_13612u,
        "safe_asset_mask": safe_asset_mask,
        "is_month_end_t": me_np,
        "vol_filtered_tickers": vol_filtered_tickers,
        "warmup": 200,
    }


def _compute_regime_net_exposure_np(
    bench_close_t: np.ndarray,
    Rm_t: np.ndarray,
    cc: Dict,
    trigger_ret_t: Optional[np.ndarray] = None,
    trigger_close_t: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    sig_r = trigger_ret_t if trigger_ret_t is not None else Rm_t
    sig_px = trigger_close_t if trigger_close_t is not None else bench_close_t
    neg_sig_sq = (np.minimum(sig_r, 0.0) ** 2).astype(np.float32)
    dsemi_sig = np.sqrt(np.maximum(_rolling_mean_1d_causal_np(neg_sig_sq, 20), 1e-10) * 252.0)

    vt = max(0.10, float(cc["regime_vol_trigger"]))
    hi_thr = max(0.16, vt)
    lo_thr = max(0.12, hi_thr - 0.045)
    sw_mode = str(cc.get("regime_switch_mode", "binary_hysteresis") or "binary_hysteresis")

    t_len = len(dsemi_sig)
    state_np = np.ones(t_len, dtype=np.float32)

    if sw_mode == "graduated_3state":
        hi_safe = max(0.20, hi_thr)
        lo_safe = max(0.14, hi_safe - 0.045)
        hi_caut = max(0.16, hi_safe - 0.040)
        lo_caut = max(0.12, hi_caut - 0.035)
        st = 2
        for t_i in range(t_len):
            dv = float(dsemi_sig[t_i])
            if st == 2:
                if dv > hi_safe:
                    st = 0
                elif dv > hi_caut:
                    st = 1
            elif st == 1:
                if dv > hi_safe:
                    st = 0
                elif dv < lo_caut:
                    st = 2
            else:
                if dv < lo_caut:
                    st = 2
                elif dv < lo_safe:
                    st = 1
            state_np[t_i] = 1.0 if st == 2 else (0.5 if st == 1 else 0.0)
    elif sw_mode == "graduated_trend_vol":
        sma_win = max(50, int(cc["regime_sma_window"]))
        sig_sma = _rolling_mean_1d_causal_np(sig_px, sma_win)
        rel_px_np = (sig_px / np.maximum(sig_sma, 1e-4)) - 1.0
        elev_hi = max(0.15, hi_thr - 0.045)
        elev_lo = max(0.11, elev_hi - 0.035)
        vol_high, vol_elev, trend_dn = False, False, False
        below_cnt, above_cnt = 0, 0
        for t_i in range(t_len):
            dv = float(dsemi_sig[t_i])
            if (not vol_high) and dv > hi_thr:
                vol_high = True
            elif vol_high and dv < lo_thr:
                vol_high = False
            if (not vol_elev) and dv > elev_hi:
                vol_elev = True
            elif vol_elev and dv < elev_lo:
                vol_elev = False
            rp = float(rel_px_np[t_i])
            if rp < -0.005:
                below_cnt += 1
                above_cnt = 0
            elif rp > 0.005:
                above_cnt += 1
                below_cnt = 0
            else:
                below_cnt = 0
                above_cnt = 0
            if (not trend_dn) and below_cnt >= 3:
                trend_dn = True
            elif trend_dn and above_cnt >= 3:
                trend_dn = False
            if vol_high or (trend_dn and vol_elev):
                state_np[t_i] = 0.0
            elif trend_dn or vol_elev:
                state_np[t_i] = 0.50
            else:
                state_np[t_i] = 1.0
    else:
        risk_on = True
        for t_i in range(t_len):
            dv = float(dsemi_sig[t_i])
            if risk_on and dv > hi_thr:
                risk_on = False
            elif (not risk_on) and dv < lo_thr:
                risk_on = True
            state_np[t_i] = 1.0 if risk_on else 0.0

    gross_lev = float(cc["gross_leverage"])
    bull_l = float(np.clip(cc["bull_net_exposure"], 0.50, max(0.50, gross_lev)))
    bear_l = float(np.clip(cc["bear_net_exposure"], 0.0, bull_l))
    net_exp = bear_l + state_np * (bull_l - bear_l)
    return net_exp.astype(np.float32), state_np


def _apply_causal_ema_conv_np(weights_tn: np.ndarray, alpha: float) -> np.ndarray:
    if alpha >= 0.99:
        return weights_tn
    t_len, n_assets = weights_tn.shape
    k_len = min(45, t_len)
    exponents = np.arange(k_len - 1, -1, -1, dtype=np.float64)
    kernel = alpha * ((1.0 - alpha) ** exponents)
    kernel = kernel / kernel.sum()

    from numpy.lib.stride_tricks import sliding_window_view

    pad_left = np.repeat(weights_tn[:1, :].astype(np.float64), k_len - 1, axis=0)
    x_pad = np.vstack([pad_left, weights_tn.astype(np.float64)])
    wins = sliding_window_view(x_pad, window_shape=k_len, axis=0)  # [T, N, K]
    out = np.einsum("tnk,k->tn", wins, kernel)
    return out.astype(np.float32)


def _topk_cutoff_np(x_tn: np.ndarray, k: int) -> np.ndarray:
    """Return [T, 1] k-th largest value per row (matches torch.topk(x, k, dim=-1).values[:, -1:])."""
    n = x_tn.shape[1]
    k_eff = max(1, min(int(k), n))
    part = np.partition(x_tn, n - k_eff, axis=1)
    return part[:, n - k_eff : n - k_eff + 1]


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _softmax_rows_np(logits: np.ndarray) -> np.ndarray:
    m = np.max(logits, axis=1, keepdims=True)
    e = np.exp(np.clip(logits - m, -80.0, 0.0))
    return e / (e.sum(axis=1, keepdims=True) + 1e-12)


def _project_roth_adaptive_weights_np(
    scores_tn: np.ndarray,
    ds: Dict[str, object],
    alpha_smooth: float,
    cc: Dict,
) -> np.ndarray:
    """Exact NumPy equivalent of gpu_engine.project_neutral_weights for roth_adaptive_switch."""
    mask_tn = ds["tradable_mask"]
    m_f = mask_tn.astype(np.float32)
    b_tn = ds["beta"]
    vol_tn = ds["vol_20"]
    raw_vol_tn = ds["raw_vol_20"]
    abs_mom_tn = ds["abs_mom_13612u"]
    me_t = ds["is_month_end_t"]
    safe_mask_n = ds["safe_asset_mask"]

    t_len, n_assets = scores_tn.shape
    gross_lev = float(cc["gross_leverage"])
    max_pos_weight = float(cc["max_pos_weight"])
    low_beta_tilt = float(cc["low_beta_tilt"])
    def_rank_mode = str(cc.get("defensive_rank_mode", "inv_vol_13612u"))

    net_exp_t, _ = _compute_regime_net_exposure_np(
        ds["bench_close_t"], ds["Rm"], cc,
        trigger_ret_t=ds["qqq_ret_t"], trigger_close_t=ds["qqq_close_t"],
    )

    n_active = np.maximum(m_f.sum(axis=1, keepdims=True), 4.0)
    eff_cap = np.maximum(max_pos_weight, (gross_lev * 1.15) / (n_active * 0.5)).astype(np.float32)

    sc_m = scores_tn * m_f
    sc_mean = sc_m.sum(axis=1, keepdims=True) / n_active
    sc_std = np.sqrt((((sc_m - sc_mean) * m_f) ** 2).sum(axis=1, keepdims=True) / n_active + 1e-6)
    z_sc = np.clip((sc_m - sc_mean) / sc_std, -3.0, 3.0).astype(np.float32)

    b_clamped = np.clip(b_tn, 0.35, 2.50)
    inv_b = b_clamped ** (-low_beta_tilt)
    e_t1 = np.clip(net_exp_t[:, None], 0.0, gross_lev).astype(np.float32)

    if low_beta_tilt <= 0.25:
        big = np.float32(1e9)
        has_both_roles = (
            def_rank_mode in ("top1_13612u", "eq_top2_13612u", "inv_vol_top3_safe")
            and bool(np.any(safe_mask_n))
            and bool(np.any(~safe_mask_n))
        )
        if has_both_roles:
            static_safe = safe_mask_n[None, :]
            off_mask = mask_tn & (~static_safe)
        else:
            off_cand = mask_tn & (b_tn >= 0.85)
            has_off = off_cand.sum(axis=1, keepdims=True) >= 3
            off_mask = np.where(has_off, off_cand, mask_tn)

        if alpha_smooth <= 0.06:
            k_req, tilt_temp, v_pow, cap_mult, off_me_w = 5, 0.70, 0.65, 0.40, 0.70
        elif alpha_smooth <= 0.13:
            k_req, tilt_temp, v_pow, cap_mult, off_me_w = 4, 1.25, 0.35, 0.45, 0.70
        elif alpha_smooth <= 0.22:
            k_req, tilt_temp, v_pow, cap_mult, off_me_w = 3, 1.65, 0.15, 0.45, 0.70
        elif alpha_smooth <= 0.60:
            k_req, tilt_temp, v_pow, cap_mult, off_me_w = 2, 0.00, 0.00, 0.55, 1.00
        elif alpha_smooth <= 0.85:
            k_req, tilt_temp, v_pow, cap_mult, off_me_w = 2, 0.00, 1.00, 0.78, 1.00
        else:
            k_req, tilt_temp, v_pow, cap_mult, off_me_w = 2, 0.00, 1.00, 0.78, 0.50

        k_top = min(k_req, max(2, n_assets // 3))
        z_off_masked = np.where(off_mask, z_sc, -big)
        top_cut = _topk_cutoff_np(z_off_masked, k_top)
        top_mask = off_mask & (z_sc >= top_cut)

        alpha_mult = np.exp(np.clip(tilt_temp * z_sc, -2.5, 2.5)).astype(np.float32)
        if v_pow > 0.0:
            if k_req == 2 and v_pow >= 0.99:
                inv_v_off = 1.0 / np.maximum(raw_vol_tn, 0.0005)
            else:
                v_sm_off = _rolling_sum_causal_np(np.maximum(vol_tn, 0.006), 40) / 40.0
                inv_v_off = (1.0 / np.maximum(v_sm_off, 0.006)) ** v_pow
            raw_off = np.where(top_mask, inv_v_off * alpha_mult, 0.0).astype(np.float32)
        else:
            raw_off = np.where(top_mask, alpha_mult, 0.0).astype(np.float32)
        w_off_daily = raw_off / (raw_off.sum(axis=1, keepdims=True) + 1e-8)

        safe_mask = (mask_tn & safe_mask_n[None, :]) if has_both_roles else (mask_tn & (b_tn < 0.45))
        safe_mask = safe_mask & (abs_mom_tn > 0.0)
        n_safe = safe_mask.sum(axis=1, keepdims=True).astype(np.float32)
        def_me_w = 0.70
        def_cap_mult = cap_mult

        if def_rank_mode in ("top1_13612u", "eq_top2_13612u"):
            k_def = 1 if def_rank_mode == "top1_13612u" else min(2, n_assets)
            am_masked = np.where(safe_mask, abs_mom_tn, -big)
            def_cut = _topk_cutoff_np(am_masked, k_def)
            top_safe = safe_mask & (abs_mom_tn >= def_cut)
            raw_def = top_safe.astype(np.float32)
            def_fill = np.clip(n_safe, 0.0, 1.0)
            def_me_w = 1.00
            def_cap_mult = 1.00
        elif def_rank_mode == "inv_vol_top3_safe":
            k_def = min(3, n_assets)
            am_masked = np.where(safe_mask, abs_mom_tn, -big)
            def_cut = _topk_cutoff_np(am_masked, k_def)
            top_safe = safe_mask & (abs_mom_tn >= def_cut)
            v_sm_d = _rolling_sum_causal_np(np.maximum(vol_tn, 0.005), 40) / 40.0
            inv_v_d = 1.0 / np.maximum(v_sm_d, 0.005)
            raw_def = np.where(top_safe, inv_v_d, 0.0).astype(np.float32)
            def_fill = np.clip(n_safe / 2.0, 0.0, 1.0)
            def_me_w = 0.70
            def_cap_mult = 0.55
        else:
            v_sm_d = _rolling_sum_causal_np(np.maximum(vol_tn, 0.005), 40) / 40.0
            inv_v_d = 1.0 / np.maximum(v_sm_d, 0.005)
            def_fill = np.clip(n_safe / 2.0, 0.0, 1.0)
            raw_def = np.where(safe_mask, inv_v_d, 0.0).astype(np.float32)

        def_sum = raw_def.sum(axis=1, keepdims=True)
        w_def_daily = np.where(def_sum > 1e-8, (raw_def / np.maximum(def_sum, 1e-8)) * def_fill, 0.0).astype(np.float32)

        t_idx = np.arange(t_len, dtype=np.int64)
        me_flags = me_t.copy()
        me_flags[0] = True
        me_pos = np.where(me_flags, t_idx, 0)
        last_me_idx = np.maximum.accumulate(me_pos)
        prev_me_idx = last_me_idx[np.maximum(last_me_idx - 1, 0)]

        w_off_me = w_off_daily[last_me_idx] if off_me_w >= 0.999 else (off_me_w * w_off_daily[last_me_idx] + (1.0 - off_me_w) * w_off_daily[prev_me_idx])
        w_def_me = w_def_daily[last_me_idx] if def_me_w >= 0.999 else (def_me_w * w_def_daily[last_me_idx] + (1.0 - def_me_w) * w_def_daily[prev_me_idx])
        def_fill_me = def_fill[last_me_idx] if def_me_w >= 0.999 else (def_me_w * def_fill[last_me_idx] + (1.0 - def_me_w) * def_fill[prev_me_idx])
        m_f_me = np.maximum(m_f[last_me_idx], m_f[prev_me_idx])

        def_budget = np.maximum(gross_lev - e_t1, 0.0)
        w_comb = (w_off_me * e_t1 + w_def_me * def_budget) * m_f_me
        if def_cap_mult > cap_mult + 1e-6:
            g_l = max(1.0, gross_lev)
            dyn_cap = (e_t1 / g_l) * (cap_mult * g_l) + (def_budget / g_l) * (def_cap_mult * g_l)
            lo_cap = np.maximum(eff_cap, dyn_cap)
        else:
            lo_cap = np.maximum(eff_cap, cap_mult * max(1.0, gross_lev))
        total_tgt = e_t1 + def_budget * def_fill_me
        for _ in range(2):
            w_comb = np.minimum(np.maximum(w_comb, 0.0), lo_cap) * m_f_me
            s_w = w_comb.sum(axis=1, keepdims=True)
            scale = np.where(s_w > 1e-6, total_tgt / np.maximum(s_w, 1e-6), 0.0)
            w_comb = w_comb * np.minimum(scale, 1.35)
        return (np.minimum(np.maximum(w_comb, 0.0), lo_cap) * m_f_me).astype(np.float32)

    # S3 path (low_beta_tilt > 0.25): softmax(1.15*z + log(inv_b)) + causal EMA conv
    logits = np.where(mask_tn, 1.15 * z_sc + np.log(np.maximum(inv_b, 1e-4)), -1e9).astype(np.float64)
    w_unit = (_softmax_rows_np(logits) * m_f).astype(np.float32)
    w_unit = w_unit / (w_unit.sum(axis=1, keepdims=True) + 1e-8)
    lo_cap = np.maximum(eff_cap, 0.30 * max(1.0, gross_lev)).astype(np.float32)

    w = _apply_causal_ema_conv_np(w_unit * e_t1, alpha_smooth) * m_f
    for _ in range(2):
        w = np.minimum(np.maximum(w, 0.0), lo_cap) * m_f
        s_w = w.sum(axis=1, keepdims=True)
        scale = np.where(s_w > 1e-6, e_t1 / np.maximum(s_w, 1e-6), 0.0)
        w = w * np.minimum(scale, 1.5)
    return (np.minimum(np.maximum(w, 0.0), lo_cap) * m_f).astype(np.float32)


def _calc_atomic_sleeve_weights_np(ds: Dict[str, object], members: List[Dict], cc: Dict) -> pd.DataFrame:
    w_mems = []
    feats = ds["features"]
    mask_tn = ds["tradable_mask"]
    for m in members:
        fw = np.asarray(m["feat_weights"], dtype=np.float32)
        sc = np.einsum("tnf,f->tn", feats, fw)
        sc = np.where(mask_tn, sc, 0.0).astype(np.float32)
        wm = _project_roth_adaptive_weights_np(sc, ds, float(m["alpha_smooth"]), cc)
        w_mems.append(wm)

    W_ens = np.mean(np.stack(w_mems, axis=0), axis=0).astype(np.float32)
    tgt_vol = float(cc.get("target_vol", 0.0))
    if tgt_vol > 0.0 and W_ens.shape[0] > 1:
        from numpy.lib.stride_tricks import sliding_window_view

        raw_r = (W_ens[:-1].astype(np.float64) * ds["R"][1:].astype(np.float64)).sum(axis=-1)
        pad_r = np.concatenate([np.repeat(raw_r[:1], 20), raw_r])
        wins = sliding_window_view(pad_r, window_shape=20)
        rv_c = (np.std(wins, axis=-1, ddof=1) + 1e-5) * math.sqrt(252.0)
        rv_c[0] = tgt_vol
        v_sc = np.clip(tgt_vol / rv_c, 0.25, 1.0).astype(np.float32)
        W_ens = W_ens * v_sc[:, None]

    return pd.DataFrame(W_ens.astype(np.float64), index=pd.DatetimeIndex(ds["dates"]), columns=ds["tickers"])


def _freeze_s3_monthly_np(W_s3: pd.DataFrame, is_me_arr: np.ndarray, cash_jump_thr: float) -> pd.DataFrame:
    arr = W_s3.to_numpy(dtype=np.float64)
    t_len, n_cols = arr.shape
    out = np.zeros_like(arr)
    curr = np.zeros(n_cols, dtype=np.float64)
    for t in range(t_len):
        tgt = arr[t]
        if t == 0 or is_me_arr[t] or abs(float(tgt.sum()) - float(curr.sum())) >= cash_jump_thr:
            curr = tgt.copy()
        out[t] = curr
    return pd.DataFrame(out, index=W_s3.index, columns=W_s3.columns)


def apply_risk_overlay_v106(
    w_row: np.ndarray,
    tickers: List[str],
    max_3x: float,
    max_lcomm: float,
    max_2x: float,
    max_lev_tot: float,
    max_comm: float,
    max_tech: float,
    max_single: float,
    dust_thr: float = 0.015,
) -> np.ndarray:
    """Exact 8-constraint water-fill pre-trade risk overlay + <1.5% dust pruning."""
    w = np.clip(w_row.astype(np.float64).copy(), 0.0, 1.0)
    s0 = float(w.sum())
    if s0 > 1.0:
        w /= s0

    idx_lev_all = [j for j, tk in enumerate(tickers) if tk in LEV_ALL_SET]
    idx_comm = [j for j, tk in enumerate(tickers) if tk in COMM_ALL_SET]
    idx_tech = [j for j, tk in enumerate(tickers) if tk in TECH_SET]

    def _single_cap(tk: str) -> float:
        if tk in LEV_COMM_SET:
            return min(max_lcomm, max_single)
        if tk in LEV_EQ_3X:
            return min(max_3x, max_single)
        if tk in LEV_EQ_2X:
            return min(max_2x, max_single)
        return max_single

    def _cap_pass(vec: np.ndarray) -> float:
        clipped = 0.0
        for j, tk in enumerate(tickers):
            cj = _single_cap(tk)
            if vec[j] > cj:
                clipped += vec[j] - cj
                vec[j] = cj
        if idx_lev_all and max_lev_tot < 1.0:
            ls = float(vec[idx_lev_all].sum())
            if ls > max_lev_tot:
                clipped += ls - max_lev_tot
                vec[idx_lev_all] *= (max_lev_tot / ls)
        if idx_comm and max_comm < 1.0:
            cs = float(vec[idx_comm].sum())
            if cs > max_comm:
                clipped += cs - max_comm
                vec[idx_comm] *= (max_comm / cs)
        if idx_tech and max_tech < 1.0:
            ts = float(vec[idx_tech].sum())
            if ts > max_tech:
                clipped += ts - max_tech
                vec[idx_tech] *= (max_tech / ts)
        return clipped

    def _water_fill(vec: np.ndarray, mass: float) -> None:
        rem = max(0.0, float(mass))
        for _ in range(12):
            if rem <= 1e-12:
                break
            lev_room = max(0.0, max_lev_tot - (float(vec[idx_lev_all].sum()) if idx_lev_all else 0.0))
            comm_room = max(0.0, max_comm - (float(vec[idx_comm].sum()) if idx_comm else 0.0))
            tech_room = max(0.0, max_tech - (float(vec[idx_tech].sum()) if idx_tech else 0.0))
            elig = []
            for j, tk in enumerate(tickers):
                if vec[j] <= 0.0 or vec[j] >= _single_cap(tk) - 1e-12:
                    continue
                if tk in LEV_ALL_SET and lev_room <= 1e-12:
                    continue
                if tk in COMM_ALL_SET and comm_room <= 1e-12:
                    continue
                if tk in TECH_SET and tech_room <= 1e-12:
                    continue
                elig.append(j)
            if not elig:
                break
            esum = float(vec[elig].sum())
            if esum <= 1e-12:
                break
            adds = np.zeros(len(tickers), dtype=np.float64)
            for j in elig:
                adds[j] = min(rem * (vec[j] / esum), max(0.0, _single_cap(tickers[j]) - vec[j]))
            if idx_lev_all:
                la = float(adds[idx_lev_all].sum())
                if la > lev_room and la > 1e-12:
                    adds[idx_lev_all] *= (lev_room / la)
            if idx_comm:
                ca = float(adds[idx_comm].sum())
                if ca > comm_room and ca > 1e-12:
                    adds[idx_comm] *= (comm_room / ca)
            if idx_tech:
                ta = float(adds[idx_tech].sum())
                if ta > tech_room and ta > 1e-12:
                    adds[idx_tech] *= (tech_room / ta)
            added = float(adds.sum())
            if added <= 1e-12:
                break
            vec += adds
            rem = max(0.0, rem - added)

    for _ in range(8):
        clipped = _cap_pass(w)
        if clipped > 1e-12:
            _water_fill(w, clipped)
        if dust_thr > 0.0:
            dmask = (w > 0.0) & (w < dust_thr - 1e-12)
            if np.any(dmask):
                dm = float(w[dmask].sum())
                w[dmask] = 0.0
                _water_fill(w, dm)
                continue
        if clipped <= 1e-12:
            break

    _cap_pass(w)
    if dust_thr > 0.0:
        dmask = (w > 0.0) & (w < dust_thr - 1e-12)
        if np.any(dmask):
            w[dmask] = 0.0
    return w


def blend_t4_allweather(
    w_t3_ov: np.ndarray,
    tickers: List[str],
    ballast: Dict[str, float],
    dust_thr: float = 0.015,
    max_single_t4: float = 0.30,
) -> np.ndarray:
    """Exact T4-AllWeather constructor: 60% post-overlay T3 + 40% equal-weight 1x ballast."""
    w = 0.60 * w_t3_ov.copy()
    for b_tk, b_w in ballast.items():
        if b_tk in tickers:
            w[tickers.index(b_tk)] += b_w
    dm = (w > 0.0) & (w < dust_thr - 1e-12)
    if np.any(dm):
        dm_mass = float(w[dm].sum())
        w[dm] = 0.0
        non_cm_b = [tickers.index(tk) for tk in ("IEF", "TIP", "DBMF") if tk in tickers]
        if non_cm_b:
            rem = dm_mass
            for _ in range(5):
                elig = [j for j in non_cm_b if w[j] < max_single_t4 - 1e-12]
                if not elig or rem <= 1e-12:
                    break
                share = rem / len(elig)
                added = 0.0
                for j in elig:
                    add_j = min(share, max_single_t4 - w[j])
                    w[j] += add_j
                    added += add_j
                rem -= added
                if added <= 1e-12:
                    break
    for j in range(len(w)):
        if w[j] > max_single_t4:
            w[j] = max_single_t4
    s_tot = float(w.sum())
    if s_tot > 1.0:
        w /= s_tot
    return w


def _prices_fingerprint(
    prices_df: pd.DataFrame,
    volume_df: Optional[pd.DataFrame] = None,
) -> str:
    cols = [c for c in V106_ALL_39_TICKERS + ["SPY"] if c in prices_df.columns]
    if not cols or prices_df.empty:
        return "empty"
    h = hashlib.sha256()
    h.update(f"{len(prices_df)}|{prices_df.index[0]}|{prices_df.index[-1]}|{','.join(cols)}".encode("utf-8"))
    sub = prices_df[cols]
    for pos in (0, len(sub) // 2, len(sub) - 1):
        arr = np.nan_to_num(sub.iloc[pos].to_numpy(dtype=np.float64), nan=-999.0)
        h.update(np.round(arr, 6).tobytes())
    if volume_df is not None and not volume_df.empty:
        vcols = [c for c in V106_ALL_39_TICKERS if c in volume_df.columns]
        if vcols:
            h.update(f"|VOL:{len(volume_df)}|{volume_df.index[0]}|{volume_df.index[-1]}|{','.join(vcols)}".encode("utf-8"))
            vsub = volume_df[vcols]
            for pos in (0, len(vsub) // 2, len(vsub) - 1):
                varr = np.nan_to_num(vsub.iloc[pos].to_numpy(dtype=np.float64), nan=-1.0)
                h.update(np.round(varr, 1).tobytes())
            # Also hash non-null counts per column so any newly loaded volume history invalidates cache
            cnts = vsub.notna().sum(axis=0).to_numpy(dtype=np.int64)
            h.update(cnts.tobytes())
    else:
        h.update(b"|VOL:NONE")
    return h.hexdigest()[:20]


def _compute_all_atomic_bundle(
    prices_df: pd.DataFrame,
    volume_df: Optional[pd.DataFrame] = None,
) -> Dict[str, object]:
    """Compute (and cache) the 3 pool datasets and all 11 atomic sleeve weight DataFrames."""
    if prices_df is None or prices_df.empty:
        return {"error": "No price data available for Neutrino Quant v1.0.6."}
    if "SPY" not in prices_df.columns or prices_df["SPY"].dropna().empty:
        return {"error": "Missing required market benchmark ticker SPY for Neutrino Quant v1.0.6."}
    if "QQQ" not in prices_df.columns or prices_df["QQQ"].dropna().empty:
        return {"error": "Missing required signal ticker QQQ for Neutrino Quant v1.0.6."}

    fp = _prices_fingerprint(prices_df, volume_df=volume_df)
    if fp in _ATOMIC_MEM_CACHE:
        return _ATOMIC_MEM_CACHE[fp]

    spy_s = prices_df["SPY"].dropna().sort_index()
    qqq_s = prices_df["QQQ"].dropna().sort_index()
    common_base = spy_s.index.intersection(qqq_s.index)
    if len(common_base) < 220:
        return {"error": f"Neutrino Quant v1.0.6 requires at least 220 trading days of SPY/QQQ history (found {len(common_base)})."}
    spy_s = spy_s.loc[common_base]
    qqq_s = qqq_s.loc[common_base]

    pool_ds: Dict[str, Dict] = {}
    for uni_name, p_tks in V106_POOL_TICKERS.items():
        ds_p = _build_pool_dataset_np(prices_df, p_tks, spy_s, qqq_s, volume_df=volume_df)
        if ds_p.get("error"):
            return {"error": f"{uni_name}: {ds_p['error']}"}
        pool_ds[uni_name] = ds_p

    ref_ds = pool_ds["Roth_HGS_AllWeather_19_Pool"]
    ref_idx = pd.DatetimeIndex(ref_ds["dates"])
    is_me_ref = ref_ds["is_month_end_t"]
    spy_ret_ref = pd.Series(ref_ds["Rm"].astype(np.float64), index=ref_idx)
    qqq_close_ref = pd.Series(ref_ds["qqq_close_t"].astype(np.float64), index=ref_idx)
    qqq_ret_ref = pd.Series(ref_ds["qqq_ret_t"].astype(np.float64), index=ref_idx)
    neg_q_sq = (np.minimum(ref_ds["qqq_ret_t"], 0.0) ** 2).astype(np.float32)
    qqq_dsemi20_ref = pd.Series(
        np.sqrt(np.maximum(_rolling_mean_1d_causal_np(neg_q_sq, 20), 1e-10) * 252.0) * 100.0,
        index=ref_idx,
    )

    all_tks = sorted({tk for ds_x in pool_ds.values() for tk in ds_x["tickers"]})
    R_union = pd.DataFrame(0.0, index=ref_idx, columns=all_tks)
    for ds_x in pool_ds.values():
        df_r = pd.DataFrame(ds_x["R"].astype(np.float64), index=pd.DatetimeIndex(ds_x["dates"]), columns=ds_x["tickers"])
        for c in df_r.columns:
            R_union[c] = df_r[c].reindex(ref_idx).fillna(0.0)

    w_atomic_al: Dict[str, pd.DataFrame] = {}
    for ak, sp in V106_ATOMIC_SPECS.items():
        ds_x = pool_ds[sp["universe"]]
        w_df = _calc_atomic_sleeve_weights_np(ds_x, sp["members"], sp["cost_config"])
        w_atomic_al[ak] = w_df.reindex(index=ref_idx, columns=all_tks).fillna(0.0)

    vol_tks_covered = 0
    if volume_df is not None and not volume_df.empty:
        vol_tks_covered = int(
            sum(
                1
                for tk in all_tks
                if tk in volume_df.columns and (pd.to_numeric(volume_df[tk], errors="coerce") > 0.0).any()
            )
        )

    bundle = {
        "error": None,
        "dates": ref_idx,
        "tickers": all_tks,
        "is_me": is_me_ref,
        "spy_ret": spy_ret_ref,
        "qqq_close": qqq_close_ref,
        "qqq_ret": qqq_ret_ref,
        "qqq_dsemi20": qqq_dsemi20_ref,
        "R_union": R_union,
        "w_atomic_al": w_atomic_al,
        "liquidity_filter_active": bool(vol_tks_covered > 0),
        "liquidity_volume_tickers": vol_tks_covered,
        "warmup": 200,
    }
    _ATOMIC_MEM_CACHE[fp] = bundle
    _ATOMIC_MEM_CACHE_ORDER.append(fp)
    while len(_ATOMIC_MEM_CACHE_ORDER) > _ATOMIC_MEM_CACHE_MAX:
        old_k = _ATOMIC_MEM_CACHE_ORDER.pop(0)
        _ATOMIC_MEM_CACHE.pop(old_k, None)
    return bundle


def compute_tier_weights_and_returns(
    prices_df: pd.DataFrame,
    tier_key: str,
    idle_cash_ticker: str = "SGOV",
    rf_annual_fallback: float = 0.03,
    volume_df: Optional[pd.DataFrame] = None,
) -> Dict[str, object]:
    """Run Rule 8 + 8-Constraint Water-Fill Overlay + T4 All-Weather for a single v1.0.6 tier."""
    tk_u = str(tier_key or "T2").strip().upper()
    if tk_u not in V106_PROFILES:
        return {"error": f"Unknown Neutrino Quant v1.0.6 tier: {tk_u}"}

    bundle = _compute_all_atomic_bundle(prices_df, volume_df=volume_df)
    if bundle.get("error"):
        return bundle

    tier_cfg = V106_PROFILES[tk_u]
    t3_ov_ref = V106_PROFILES["T3"]["risk_overlay"]
    w_atomic_al = bundle["w_atomic_al"]
    is_me = bundle["is_me"]
    dts = bundle["dates"]
    tks = bundle["tickers"]
    warmup_idx = int(bundle["warmup"])

    legs = tier_cfg["atomic_weights"]
    W_off, W_s3 = None, None
    for ak, wt in legs.items():
        if abs(wt) <= 1e-12:
            continue
        if V106_ATOMIC_SPECS[ak]["pool"] == "S3":
            W_s3 = wt * w_atomic_al[ak] if W_s3 is None else W_s3 + wt * w_atomic_al[ak]
        else:
            W_off = wt * w_atomic_al[ak] if W_off is None else W_off + wt * w_atomic_al[ak]

    w_s3_tot = 1.0 - float(tier_cfg["offensive_weight"])
    W_s3_use = _freeze_s3_monthly_np(W_s3, is_me, cash_jump_thr=0.15 * w_s3_tot) if W_s3 is not None else None
    W_raw = (W_off + W_s3_use) if W_s3_use is not None else W_off
    W_np = W_raw.to_numpy(dtype=np.float64)
    t_len, n_cols = W_np.shape

    ov = tier_cfg["risk_overlay"]
    ballast = tier_cfg.get("static_allweather_ballast", {})
    W_ov = np.zeros_like(W_np)

    if ballast:
        ov_base = t3_ov_ref
        for t in range(t_len):
            if t < warmup_idx:
                continue
            if t > warmup_idx and np.array_equal(W_np[t], W_np[t - 1]):
                W_ov[t] = W_ov[t - 1]
                continue
            w_t3 = apply_risk_overlay_v106(
                W_np[t], tks,
                max_3x=float(ov_base["max_single_3x_equity_bond"]),
                max_lcomm=float(ov_base["max_single_leveraged_commodity"]),
                max_2x=float(ov_base["max_single_2x_equity"]),
                max_lev_tot=float(ov_base["max_combined_leveraged_all"]),
                max_comm=float(ov_base["max_combined_commodity_metals"]),
                max_tech=float(ov_base["max_combined_tech_semi"]),
                max_single=float(ov_base["max_single_asset"]),
                dust_thr=float(ov_base["dust_pruning_floor"]),
            )
            W_ov[t] = blend_t4_allweather(
                w_t3, tks, ballast,
                dust_thr=float(ov["dust_pruning_floor"]),
                max_single_t4=float(ov["max_single_asset"]),
            )
    else:
        for t in range(t_len):
            if t < warmup_idx:
                continue
            if t > warmup_idx and np.array_equal(W_np[t], W_np[t - 1]):
                W_ov[t] = W_ov[t - 1]
                continue
            W_ov[t] = apply_risk_overlay_v106(
                W_np[t], tks,
                max_3x=float(ov["max_single_3x_equity_bond"]),
                max_lcomm=float(ov["max_single_leveraged_commodity"]),
                max_2x=float(ov["max_single_2x_equity"]),
                max_lev_tot=float(ov["max_combined_leveraged_all"]),
                max_comm=float(ov["max_combined_commodity_metals"]),
                max_tech=float(ov["max_combined_tech_semi"]),
                max_single=float(ov["max_single_asset"]),
                dust_thr=float(ov["dust_pruning_floor"]),
            )

    # Rule 8 execution cadence (8% L1 band OR 15% cash jump override)
    W_held = np.zeros_like(W_ov)
    rebal_flags = np.zeros(t_len, dtype=bool)
    curr = np.zeros(n_cols, dtype=np.float64)
    for t in range(t_len):
        if t < warmup_idx:
            W_held[t] = 0.0
            continue
        tgt = W_ov[t]
        if t == warmup_idx:
            curr = tgt.copy()
            rebal_flags[t] = True
        else:
            l1 = float(np.abs(tgt - curr).sum())
            c_jump = abs(max(0.0, 1.0 - float(tgt.sum())) - max(0.0, 1.0 - float(curr.sum()))) >= 0.15
            if l1 >= 0.08 or c_jump:
                curr = tgt.copy()
                rebal_flags[t] = True
        W_held[t] = curr

    W_held_df = pd.DataFrame(W_held, index=dts, columns=tks)
    W_ov_df = pd.DataFrame(W_ov, index=dts, columns=tks)

    # Idle cash daily return series: prefer SGOV / selected cash ETF, fall back to BIL, then rf_annual_fallback
    ic_tkr = str(idle_cash_ticker or "SGOV").strip().upper()
    cash_ret = pd.Series(rf_annual_fallback / 252.0, index=dts, dtype=np.float64)
    for cand in (ic_tkr, "SGOV", "BIL"):
        if cand and cand != "CASH" and cand in prices_df.columns:
            cs = prices_df[cand].dropna().sort_index()
            if len(cs) >= 10:
                cr = cs.pct_change().reindex(dts)
                valid_cr = cr.notna() & np.isfinite(cr)
                if cand == ic_tkr:
                    cash_ret = np.where(valid_cr, cr.to_numpy(dtype=np.float64), cash_ret.to_numpy(dtype=np.float64))
                    cash_ret = pd.Series(cash_ret, index=dts, dtype=np.float64)
                else:
                    # Only fill pre-inception gaps where cash_ret wasn't already populated by preferred ticker
                    if ic_tkr not in prices_df.columns or prices_df[ic_tkr].dropna().empty:
                        cash_ret = np.where(valid_cr, cr.to_numpy(dtype=np.float64), cash_ret.to_numpy(dtype=np.float64))
                        cash_ret = pd.Series(cash_ret, index=dts, dtype=np.float64)
                    else:
                        first_ic = prices_df[ic_tkr].dropna().index[0]
                        pre_mask = (dts < first_ic) & valid_cr.to_numpy()
                        arr_c = cash_ret.to_numpy(dtype=np.float64, copy=True)
                        arr_c[pre_mask] = cr.to_numpy(dtype=np.float64)[pre_mask]
                        cash_ret = pd.Series(arr_c, index=dts, dtype=np.float64)
    cash_ret = cash_ret.clip(lower=-0.02, upper=0.02)

    return {
        "error": None,
        "tier_key": tk_u,
        "tier_cfg": tier_cfg,
        "dates": dts,
        "tickers": tks,
        "warmup": warmup_idx,
        "W_held_df": W_held_df,
        "W_ov_df": W_ov_df,
        "rebal_flags": rebal_flags,
        "R_union": bundle["R_union"],
        "spy_ret": bundle["spy_ret"],
        "qqq_close": bundle["qqq_close"],
        "qqq_dsemi20": bundle["qqq_dsemi20"],
        "cash_ret": cash_ret,
        "liquidity_filter_active": bool(bundle.get("liquidity_filter_active", False)),
        "liquidity_volume_tickers": int(bundle.get("liquidity_volume_tickers", 0)),
    }


def _weights_row_to_map(
    w_row: pd.Series, idle_cash_ticker: str = "SGOV"
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    invested = 0.0
    for tkr, val in w_row.items():
        fv = float(val)
        if fv > 1e-6:
            out[str(tkr)] = fv
            invested += fv
    idle = max(0.0, 1.0 - invested)
    if idle >= 0.0025:
        ic = str(idle_cash_ticker or "SGOV").strip().upper()
        if ic == "CASH":
            ic = "SGOV"
        out[ic] = out.get(ic, 0.0) + idle
    return out


def _format_holdings_str(weights_map: Dict[str, float]) -> str:
    items = sorted(weights_map.items(), key=lambda kv: (-kv[1], kv[0]))
    return ", ".join(f"{t} {w * 100.0:.1f}%" for t, w in items if w > 1e-5)


def audit_v106_feed_health(
    prices_df: pd.DataFrame,
    max_stale_tdays: int = 2,
    spike_abs_thresh: float = 0.40,
    spike_lookback_days: int = 10,
) -> Dict[str, object]:
    """
    Pre-execution data-integrity audit for the 39 tradable v1.0.6 ETFs + SPY:
      1) Missing ticker check (prevents silent zero-weighting / false rebalance)
      2) Stale-feed check (> max_stale_tdays behind SPY latest close)
      3) Split-glitch / bad-tick check (|1D return| > 40% within trailing 10 trading days)
    """
    alerts: List[str] = []
    missing_tks: List[str] = []
    stale_items: List[str] = []
    spike_items: List[str] = []

    if prices_df is None or prices_df.empty or "SPY" not in prices_df.columns:
        return {
            "halt": True,
            "alerts": ["Missing SPY benchmark history; cannot validate v1.0.6 feed health."],
            "missing_tickers": ["SPY"],
            "stale_items": [],
            "spike_items": [],
        }

    spy_s = prices_df["SPY"].dropna().sort_index()
    if len(spy_s) < 5:
        return {
            "halt": True,
            "alerts": ["Insufficient SPY bars to validate v1.0.6 feed health."],
            "missing_tickers": ["SPY"],
            "stale_items": [],
            "spike_items": [],
        }
    spy_idx = spy_s.index
    spy_last = spy_idx[-1]
    stale_cutoff = spy_idx[max(0, len(spy_idx) - 1 - int(max_stale_tdays))]
    req_check = sorted(set(V106_ALL_39_TICKERS) | {"SPY"})

    for tk in req_check:
        if tk not in prices_df.columns:
            missing_tks.append(tk)
            continue
        s = prices_df[tk].dropna().sort_index()
        if s.empty:
            missing_tks.append(tk)
            continue
        last_dt = s.index[-1]
        if last_dt < stale_cutoff:
            stale_items.append(f"{tk} (last bar {last_dt.strftime('%Y-%m-%d')} vs SPY {spy_last.strftime('%Y-%m-%d')})")
        tail_s = s.iloc[-(int(spike_lookback_days) + 1) :]
        if len(tail_s) >= 2:
            r_tail = tail_s.pct_change().dropna()
            bad = r_tail[r_tail.abs() > float(spike_abs_thresh)]
            if not bad.empty:
                worst_dt = bad.abs().idxmax()
                worst_r = float(bad.loc[worst_dt]) * 100.0
                spike_items.append(f"{tk} ({worst_r:+.1f}% on {worst_dt.strftime('%Y-%m-%d')})")

    if missing_tks:
        alerts.append(
            f"Missing required v1.0.6 ETF(s) ({len(missing_tks)}): {', '.join(missing_tks[:12])}"
            + (" ..." if len(missing_tks) > 12 else "")
            + ". Do NOT rebalance on an incomplete universe."
        )
    if stale_items:
        alerts.append(
            f"Stale feed detected ({len(stale_items)} ticker(s) > {max_stale_tdays} trading days behind SPY): "
            + ", ".join(stale_items[:8])
            + (" ..." if len(stale_items) > 8 else "")
            + "."
        )
    if spike_items:
        alerts.append(
            f"Potential unadjusted split or bad-tick spike (|1D return| > {spike_abs_thresh*100:.0f}% in last {spike_lookback_days}d): "
            + ", ".join(spike_items[:8])
            + ". Verify corporate action adjustment before trading."
        )

    return {
        "halt": bool(missing_tks or stale_items or spike_items),
        "alerts": alerts,
        "missing_tickers": missing_tks,
        "stale_items": stale_items,
        "spike_items": spike_items,
    }


def evaluate_v106_signals(
    prices_df: pd.DataFrame,
    strat_cfg: Dict,
    volume_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, Dict]:
    """Evaluate Neutrino Quant v1.0.6 live weights, exposure diagnostics, and regime status."""
    v_cfg = base_v106_defaults()
    if isinstance(strat_cfg.get("v106"), dict):
        v_cfg.update(strat_cfg["v106"])
    tk_u = v_cfg["tier_key"]
    idle_tkr = v_cfg["idle_cash_ticker"]

    res = compute_tier_weights_and_returns(
        prices_df, tk_u, idle_cash_ticker=idle_tkr, volume_df=volume_df
    )
    if res.get("error"):
        return pd.DataFrame(), {"error": res["error"]}

    dts = res["dates"]
    warmup = int(res["warmup"])
    W_held_df = res["W_held_df"]
    W_ov_df = res["W_ov_df"]
    tier_cfg = res["tier_cfg"]
    qqq_close = res["qqq_close"]
    qqq_dsemi20 = res["qqq_dsemi20"]

    invested_s = W_held_df.sum(axis=1).clip(0.0, 1.0)
    lev_cols = [c for c in W_held_df.columns if c in LEV_ALL_SET]
    lev_3x_cols = [c for c in W_held_df.columns if c in (LEV_EQ_3X | LEV_COMM_SET)]
    lev_2x_cols = [c for c in W_held_df.columns if c in LEV_EQ_2X]
    tech_cols = [c for c in W_held_df.columns if c in TECH_SET]
    comm_cols = [c for c in W_held_df.columns if c in COMM_ALL_SET]

    lev_wt_s = W_held_df[lev_cols].sum(axis=1) if lev_cols else pd.Series(0.0, index=dts)
    eff_lev_s = (
        invested_s
        + (W_held_df[lev_2x_cols].sum(axis=1) if lev_2x_cols else 0.0) * 1.0
        + (W_held_df[lev_3x_cols].sum(axis=1) if lev_3x_cols else 0.0) * 2.0
    )

    # Classify intuitive display regime from live leveraged/risk exposure
    def _tier_regime(inv_v: float, lev_v: float) -> str:
        if inv_v < 0.45 or (lev_v < 0.05 and float(tier_cfg["offensive_weight"]) >= 0.50):
            return "Safe Assets"
        if lev_v >= 0.25 or inv_v >= 0.85:
            return "Calm Bull"
        return "Volatile Bull"

    raw_reg = pd.Series(
        [
            None if i < warmup else _tier_regime(float(invested_s.iloc[i]), float(lev_wt_s.iloc[i]))
            for i in range(len(dts))
        ],
        index=dts,
        dtype="object",
    )
    # 1-day execution lag: close t weights execute on session t+1
    delayed_reg = raw_reg.shift(1)

    sig_df = pd.DataFrame(
        {
            "price": qqq_close,
            "vol_s4": qqq_dsemi20,
            "vol_mm": qqq_dsemi20,
            "mm_unfiltered_w": invested_s,
            "mm_raw_w": invested_s,
            "mm_delayed_w": invested_s.shift(1),
            "invested_pct": invested_s * 100.0,
            "lev_pct": lev_wt_s * 100.0,
            "eff_lev": eff_lev_s,
            "raw_regime": raw_reg,
            "delayed_regime": delayed_reg,
        },
        index=dts,
    )

    # Latest causal close target (W_held at t=-1) and executed-today (W_held at t=-2)
    latest_row = W_held_df.iloc[-1]
    prev_row = W_held_df.iloc[-2] if len(W_held_df) >= 2 else latest_row
    target_w_latest = _weights_row_to_map(latest_row, idle_cash_ticker=idle_tkr)
    target_w_prev = _weights_row_to_map(prev_row, idle_cash_ticker=idle_tkr)

    feed_health = audit_v106_feed_health(prices_df)
    l1_pending = float(np.abs(latest_row.to_numpy() - prev_row.to_numpy()).sum())
    pending_rebal = (not bool(feed_health["halt"])) and bool(res["rebal_flags"][-1]) and (l1_pending > 1e-4)

    latest_date = dts[-1]
    prev_date = dts[-2] if len(dts) >= 2 else latest_date
    inv_now = float(latest_row.sum())
    idle_now = max(0.0, 1.0 - inv_now)
    lev_now = float(latest_row[lev_cols].sum()) if lev_cols else 0.0
    tech_now = float(latest_row[tech_cols].sum()) if tech_cols else 0.0
    comm_now = float(latest_row[comm_cols].sum()) if comm_cols else 0.0
    eff_lev_now = float(eff_lev_s.iloc[-1])

    curr_reg = str(raw_reg.iloc[-1]) if pd.notna(raw_reg.iloc[-1]) else "Calm Bull"
    del_reg = str(delayed_reg.iloc[-1]) if pd.notna(delayed_reg.iloc[-1]) else curr_reg

    # Count days since last Rule 8 rebalance
    reb_idx_pos = np.where(res["rebal_flags"])[0]
    last_rebal_dt = dts[reb_idx_pos[-1]] if len(reb_idx_pos) > 0 else latest_date
    days_since_rebal = int((latest_date - last_rebal_dt).days)

    diagnostics = {
        "error": None,
        "basis_label": f"Neutrino Quant v1.0.6 {tk_u} ({int(tier_cfg['offensive_weight']*100)}/{int((1-tier_cfg['offensive_weight'])*100)} | SHA {V106_MANIFEST_SHA256[:8]})",
        "engine_mode": strat_cfg.get("engine_mode", "Neutrino Quant v1.0.6"),
        "vol_estimator": "20d QQQ Downside SemiVol + 11-Sleeve Rule 8 Overlay",
        "use_vix_overlay": False,
        "vix_coverage_note": "",
        "latest_date": latest_date,
        "prev_date": prev_date,
        "latest_price": float(qqq_close.iloc[-1]),
        "latest_vol_s4": float(qqq_dsemi20.iloc[-1]),
        "latest_vol_mm": float(qqq_dsemi20.iloc[-1]),
        "s4_state": bool(qqq_dsemi20.iloc[-1] < 27.0),
        "s4_flip_vol": 27.0,
        "s4_buffer": float(27.0 - float(qqq_dsemi20.iloc[-1])),
        "mm_unfiltered_w_latest": inv_now,
        "mm_raw_w_latest": inv_now,
        "mm_delayed_w_latest": float(prev_row.sum()),
        "raw_regime_latest": curr_reg,
        "raw_regime_prev": str(raw_reg.iloc[-2]) if (len(raw_reg) >= 2 and pd.notna(raw_reg.iloc[-2])) else curr_reg,
        "delayed_regime_latest": del_reg,
        "regime_start_date": last_rebal_dt,
        "days_in_regime": days_since_rebal,
        "target_weights_today": target_w_latest,
        "pending_weights_next": target_w_latest,
        "prev_weights_today": target_w_prev,
        "active_holdings_str": _format_holdings_str(target_w_latest),
        "v106_tier_key": tk_u,
        "v106_tier_name": tier_cfg["name"],
        "v106_idle_cash_ticker": idle_tkr,
        "v106_invested_pct": round(inv_now * 100.0, 2),
        "v106_idle_pct": round(idle_now * 100.0, 2),
        "v106_lev_pct": round(lev_now * 100.0, 2),
        "v106_tech_pct": round(tech_now * 100.0, 2),
        "v106_comm_pct": round(comm_now * 100.0, 2),
        "v106_eff_lev": round(eff_lev_now, 2),
        "v106_pending_rebal": pending_rebal,
        "v106_l1_pending_pct": round(l1_pending * 100.0, 2),
        "v106_last_rebal_date": last_rebal_dt,
        "v106_active_tickers_count": int(sum(1 for w in latest_row.to_numpy(dtype=np.float64) if w > 1e-4)),
        "v106_total_rows_count": int(sum(1 for w in target_w_latest.values() if w > 1e-4)),
        "v106_feed_halt": bool(feed_health["halt"]),
        "v106_feed_alerts": list(feed_health["alerts"]),
        "v106_liquidity_filter_active": bool(res.get("liquidity_filter_active", False)),
        "v106_liquidity_volume_tickers": int(res.get("liquidity_volume_tickers", 0)),
        "_v106_res": res,
        "_v106_cfg": v_cfg,
    }
    return sig_df, diagnostics


def run_v106_backtest(
    prices_df: pd.DataFrame,
    strat_cfg: Dict,
    rf_annual: float = 0.03,
    include_sleeves: bool = True,
    volume_df: Optional[pd.DataFrame] = None,
) -> Dict:
    """Full causal daily-close backtest for Neutrino Quant v1.0.6 tiers T0 to T4."""
    from engine import (
        _build_benchmark_nav,
        _is_recurring_cashflow_day,
        compute_annual_returns_table,
        compute_performance_stats,
    )

    sig_df, diagnostics = evaluate_v106_signals(prices_df, strat_cfg, volume_df=volume_df)
    if diagnostics.get("error"):
        return {"error": diagnostics["error"]}

    res = diagnostics["_v106_res"]
    v_cfg = diagnostics["_v106_cfg"]
    tier_cfg = res["tier_cfg"]
    bt_cfg = strat_cfg["backtest"]
    bench_raw = bt_cfg.get("benchmark_ticker", "SPY")

    dts = res["dates"]
    tks = res["tickers"]
    warmup_idx = int(res["warmup"])
    W_held_np = res["W_held_df"].to_numpy(dtype=np.float64)
    R_np = res["R_union"].to_numpy(dtype=np.float64)
    spy_np = res["spy_ret"].to_numpy(dtype=np.float64)
    cash_r_np = res["cash_ret"].to_numpy(dtype=np.float64)

    # Strictly causal t -> t+1 execution starting after warmup
    if len(dts) <= warmup_idx + 5:
        return {"error": "Not enough trading days after 200-day warmup for Neutrino Quant v1.0.6 backtest."}

    W_ex_all = W_held_np[warmup_idx:-1]
    R_ex_all = R_np[warmup_idx + 1:]
    spy_ex_all = spy_np[warmup_idx + 1:]
    cash_ex_all = cash_r_np[warmup_idx + 1:]
    dts_ex_all = dts[warmup_idx + 1:]

    tk_u = v_cfg["tier_key"]
    req_start = pd.Timestamp(bt_cfg.get("start_date", "2000-01-03"))
    req_end = pd.Timestamp(bt_cfg.get("end_date", dts_ex_all[-1].strftime("%Y-%m-%d")))

    # Slippage model matching v1.0.6 audit modes
    slip_mode = str(v_cfg.get("slippage_mode", V106_SLIPPAGE_MODES[0]))
    base_bps = max(0.0, float(bt_cfg.get("trading_cost_pct", 0.05))) * 100.0
    daily_drag_r = max(0.0, float(bt_cfg.get("annual_drag_pct", 0.0))) / (100.0 * 252.0)

    # Era 1: Audited Pre-Live History (< 2016-01-04) stitched seamlessly before Era 2 Live Real-ETF History (>= 2016-01-04)
    pre_df_all, prelive_src_label = _load_v106_prelive_df()
    use_prelive = (req_start < _V106_LIVE_ERA_START) and (not pre_df_all.empty) and (f"{tk_u}_v106_NetRet_5bps" in pre_df_all.columns)

    pre_idx = pd.DatetimeIndex([])
    net_ret_pre = np.array([], dtype=np.float64)
    to_pre = np.array([], dtype=np.float64)
    slip_cost_pre = np.array([], dtype=np.float64)
    panic_pre = np.array([], dtype=bool)
    invested_pre = np.array([], dtype=np.float64)
    pre_slice = pd.DataFrame()

    if use_prelive:
        m_pre = (pre_df_all.index >= req_start) & (pre_df_all.index <= min(req_end, pd.Timestamp("2015-12-31")))
        pre_slice = pre_df_all.loc[m_pre]
        if len(pre_slice) > 0:
            pre_idx = pd.DatetimeIndex(pre_slice.index)
            r5_p = pre_slice[f"{tk_u}_v106_NetRet_5bps"].to_numpy(dtype=np.float64)
            r40_p = (
                pre_slice[f"{tk_u}_v106_NetRet_SD40bps"].to_numpy(dtype=np.float64)
                if f"{tk_u}_v106_NetRet_SD40bps" in pre_slice.columns
                else r5_p
            )
            to_pre = (
                pre_slice[f"{tk_u}_v106_Turnover"].to_numpy(dtype=np.float64)
                if f"{tk_u}_v106_Turnover" in pre_slice.columns
                else np.zeros_like(r5_p)
            )
            sd_diff = np.maximum(0.0, r5_p - r40_p)
            if slip_mode.startswith("SD-40"):
                net_ret_pre = r40_p - daily_drag_r
                slip_cost_pre = to_pre * 0.0005 + sd_diff
            elif slip_mode.startswith("SD-25"):
                net_ret_pre = r5_p - sd_diff * (20.0 / 35.0) - daily_drag_r
                slip_cost_pre = to_pre * 0.0005 + sd_diff * (20.0 / 35.0)
            elif slip_mode.startswith("15 bps"):
                net_ret_pre = r5_p - to_pre * 0.0010 - daily_drag_r
                slip_cost_pre = to_pre * 0.0015
            else:
                extra_flat = (base_bps - 5.0) / 10000.0
                net_ret_pre = r5_p - to_pre * extra_flat - daily_drag_r
                slip_cost_pre = to_pre * (base_bps / 10000.0)
            if "Bench_SPY" in pre_slice.columns:
                panic_pre = np.abs(pre_slice["Bench_SPY"].to_numpy(dtype=np.float64)) > 0.02
            else:
                panic_pre = np.zeros(len(pre_idx), dtype=bool)
            nom_inv = 87.1 if tk_u == "T4" else (78.8 if tk_u == "T3" else 95.0)
            invested_pre = np.full(len(pre_idx), nom_inv, dtype=np.float64)

    has_prelive = len(pre_idx) > 0
    live_start_dt = _V106_LIVE_ERA_START if has_prelive else req_start
    mask_live = (dts_ex_all >= live_start_dt) & (dts_ex_all <= req_end)
    if (not has_prelive) and int(mask_live.sum()) < 20:
        mask_live = np.ones(len(dts_ex_all), dtype=bool)

    pos_win = np.where(mask_live)[0]
    has_live = len(pos_win) > 0

    if has_live:
        W_ex = W_ex_all[pos_win]
        R_ex = R_ex_all[pos_win]
        spy_ex = spy_ex_all[pos_win]
        cash_ex = cash_ex_all[pos_win]
        live_idx = dts_ex_all[pos_win]

        is_3x_col = np.array([tk in CRO_3X_SET for tk in tks], dtype=bool)
        panic_live = np.abs(spy_ex) > 0.02

        if has_prelive and pos_win[0] > 0:
            w_init = W_ex_all[pos_win[0] - 1 : pos_win[0]]
        else:
            w_init = np.zeros((1, len(tks)))
        w_prev = np.vstack([w_init, W_ex[:-1]])
        dw_abs = np.abs(W_ex - w_prev)
        to_live = dw_abs.sum(axis=1)

        if slip_mode.startswith("SD-40"):
            bps_mat = np.full_like(dw_abs, 5.0)
            bps_mat[:, is_3x_col] = 40.0
            bps_mat[panic_live, :] = 40.0
        elif slip_mode.startswith("SD-25"):
            bps_mat = np.full_like(dw_abs, 5.0)
            bps_mat[:, is_3x_col] = 25.0
            bps_mat[panic_live, :] = 25.0
        elif slip_mode.startswith("15 bps"):
            bps_mat = np.full_like(dw_abs, 15.0)
        else:
            bps_mat = np.full_like(dw_abs, base_bps)
            if bool(bt_cfg.get("use_crisis_slippage", False)):
                extra_bps = max(0.0, float(bt_cfg.get("crisis_slippage_extra_pct", 0.15))) * 100.0
                bps_mat[:, is_3x_col] = base_bps + extra_bps
                bps_mat[panic_live, :] = base_bps + extra_bps

        gross_live = (W_ex * R_ex).sum(axis=1)
        idle_w_live = np.clip(1.0 - np.clip(W_ex, 0.0, None).sum(axis=1), 0.0, 1.0)
        carry_live = idle_w_live * cash_ex
        slip_cost_live = (dw_abs * (bps_mat / 10000.0)).sum(axis=1)
        net_ret_live = gross_live - slip_cost_live + carry_live - daily_drag_r
        invested_live = np.clip(W_ex.sum(axis=1), 0.0, 1.0) * 100.0
    else:
        W_ex = np.zeros((0, len(tks)), dtype=np.float64)
        live_idx = pd.DatetimeIndex([])
        net_ret_live = np.array([], dtype=np.float64)
        to_live = np.array([], dtype=np.float64)
        slip_cost_live = np.array([], dtype=np.float64)
        panic_live = np.array([], dtype=bool)
        invested_live = np.array([], dtype=np.float64)

    n_pre = len(pre_idx)
    if has_prelive and has_live:
        sim_idx = pre_idx.append(live_idx)
        net_ret = np.concatenate([net_ret_pre, net_ret_live])
        to_d = np.concatenate([to_pre, to_live])
        slip_cost_d = np.concatenate([slip_cost_pre, slip_cost_live])
        panic_day = np.concatenate([panic_pre, panic_live])
        invested_arr = np.concatenate([invested_pre, invested_live])
    elif has_prelive:
        sim_idx = pre_idx
        net_ret = net_ret_pre
        to_d = to_pre
        slip_cost_d = slip_cost_pre
        panic_day = panic_pre
        invested_arr = invested_pre
    else:
        sim_idx = live_idx
        net_ret = net_ret_live
        to_d = to_live
        slip_cost_d = slip_cost_live
        panic_day = panic_live
        invested_arr = invested_live

    n = len(sim_idx)
    if n < 5:
        return {"error": "Not enough trading days in selected window for Neutrino Quant v1.0.6 backtest."}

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

    # Match exact audit compounding: apply Day 0 return on Day 0 when stitched, or start NAV at 1.0 on Day 0
    unit_nav = np.ones(n, dtype=np.float64)
    port_val = np.zeros(n, dtype=np.float64)
    total_contrib = np.zeros(n, dtype=np.float64)
    port_val[0] = start_val
    total_contrib[0] = start_val

    regime_s_aligned = sig_df["delayed_regime"].reindex(sim_idx).ffill().fillna("Calm Bull")
    trade_records: List[Dict] = []
    rebal_days = 0
    crisis_events = 0
    idle_tkr = v_cfg["idle_cash_ticker"]

    # Track Era 1 calendar-year log entries cleanly, and exact holding-by-holding rows in Era 2
    pre_yr_start_idx = 0
    pre_yr_rebs = 0
    live_period_start_idx = n_pre

    for i in range(1, n):
        r_i = float(net_ret[i])
        unit_nav[i] = max(1e-9, unit_nav[i - 1] * (1.0 + r_i))
        port_val[i] = max(0.0, port_val[i - 1] * (1.0 + r_i))
        total_contrib[i] = total_contrib[i - 1]

        cf_today = 0.0
        if rec_cf != 0.0 and _is_recurring_cashflow_day(sim_idx[i - 1], sim_idx[i], rec_freq):
            cf_today += rec_cf
        if sim_idx[i] in one_time_map:
            cf_today += one_time_map[sim_idx[i]]
        if cf_today != 0.0:
            port_val[i] = max(0.0, port_val[i] + cf_today)
            total_contrib[i] += cf_today

        is_reb = bool(to_d[i] > 1e-4)
        if is_reb:
            rebal_days += 1
            if panic_day[i]:
                crisis_events += 1

        if i < n_pre:
            if is_reb:
                pre_yr_rebs += 1
            is_last_pre = (i == n_pre - 1)
            yr_changed = (not is_last_pre) and (sim_idx[i + 1].year != sim_idx[i].year)
            if yr_changed or is_last_pre:
                p_ret = (unit_nav[i] / unit_nav[pre_yr_start_idx]) - 1.0
                trade_records.append(
                    {
                        "Start Date": sim_idx[pre_yr_start_idx].strftime("%Y-%m-%d"),
                        "End Date": sim_idx[i].strftime("%Y-%m-%d"),
                        "Days": int((sim_idx[i] - sim_idx[pre_yr_start_idx]).days),
                        "Regime": "Pre-Live Audited",
                        "Holdings": f"Audited Pre-Live Rule 8 Proxy ({pre_yr_rebs} rebal days)",
                        "Period Return (%)": round(p_ret * 100.0, 2),
                    }
                )
                pre_yr_start_idx = i
                pre_yr_rebs = 0
        else:
            li = i - n_pre
            if li > 0 and is_reb:
                p_ret = (unit_nav[i] / unit_nav[live_period_start_idx]) - 1.0
                prev_map = _weights_row_to_map(pd.Series(W_ex[li - 1], index=tks), idle_cash_ticker=idle_tkr)
                trade_records.append(
                    {
                        "Start Date": sim_idx[live_period_start_idx].strftime("%Y-%m-%d"),
                        "End Date": sim_idx[i].strftime("%Y-%m-%d"),
                        "Days": int((sim_idx[i] - sim_idx[live_period_start_idx]).days),
                        "Regime": str(regime_s_aligned.iloc[i - 1] or "Calm Bull"),
                        "Holdings": _format_holdings_str(prev_map),
                        "Period Return (%)": round(p_ret * 100.0, 2),
                    }
                )
                live_period_start_idx = i

    if has_live:
        final_p_ret = (unit_nav[-1] / unit_nav[live_period_start_idx]) - 1.0
        final_map = _weights_row_to_map(pd.Series(W_ex[-1], index=tks), idle_cash_ticker=idle_tkr)
        trade_records.append(
            {
                "Start Date": sim_idx[live_period_start_idx].strftime("%Y-%m-%d"),
                "End Date": sim_idx[-1].strftime("%Y-%m-%d"),
                "Days": int((sim_idx[-1] - sim_idx[live_period_start_idx]).days),
                "Regime": str(regime_s_aligned.iloc[-1] or "Calm Bull"),
                "Holdings": _format_holdings_str(final_map),
                "Period Return (%)": round(final_p_ret * 100.0, 2),
            }
        )

    unit_nav_s = pd.Series(unit_nav, index=sim_idx, name="Strategy")
    port_val_s = pd.Series(port_val, index=sim_idx, name="Portfolio Value")
    contrib_s = pd.Series(total_contrib, index=sim_idx, name="Total Contributed")
    invested_s = pd.Series(invested_arr, index=sim_idx, name="Risk-On Weight (%)")
    regime_s = regime_s_aligned.rename("Regime")

    # Build benchmark NAV; seamlessly backfill pre-inception benchmark gaps (e.g., AGG pre-2003) from audited peer returns
    sim_prices_bench = prices_df.reindex(sim_idx)
    from config_data import parse_benchmark_spec
    bw_map, bench_lbl_req = parse_benchmark_spec(bench_raw)
    missing_early_bench = any(
        (t not in sim_prices_bench.columns) or sim_prices_bench[t].iloc[:min(5, len(sim_idx))].isna().any()
        for t in bw_map.keys()
    )
    if has_prelive and missing_early_bench and not pre_slice.empty:
        # Map tier peer or SPY to audited pre-live benchmark return column
        if set(bw_map.keys()) == {"SPY"} and "Bench_SPY" in pre_slice.columns:
            peer_col = "Bench_SPY"
        else:
            peer_col = {"T0": "Bench_SPY", "T1": "Bench_SPY", "T2": "Bench_VASGX", "T3": "Bench_VSMGX", "T4": "Bench_VSCGX"}.get(tk_u, "Bench_SPY")
        if peer_col in pre_slice.columns:
            # Find first date where all requested benchmark tickers are present in prices_df
            avail_tks_b = [t for t in bw_map.keys() if t in sim_prices_bench.columns]
            if len(avail_tks_b) == len(bw_map):
                first_ok_mask = sim_prices_bench[avail_tks_b].notna().all(axis=1)
                first_ok_pos = int(np.argmax(first_ok_mask.to_numpy())) if first_ok_mask.any() else len(sim_idx)
            else:
                first_ok_pos = len(sim_idx)
            pre_b_rets = pre_slice[peer_col].reindex(sim_idx).fillna(0.0).to_numpy(dtype=np.float64)
            if first_ok_pos < len(sim_idx) - 5:
                live_b_nav, bench_ticker = _build_benchmark_nav(sim_prices_bench.iloc[first_ok_pos:].ffill(), bench_raw)
                live_b_rets = live_b_nav.pct_change().fillna(0.0).to_numpy(dtype=np.float64) if live_b_nav is not None else np.zeros(len(sim_idx) - first_ok_pos)
                comb_b_rets = np.concatenate([pre_b_rets[:first_ok_pos], live_b_rets])
            else:
                bench_ticker = bench_lbl_req
                comb_b_rets = pre_b_rets
            comb_b_rets[0] = 0.0
            bench_nav = pd.Series(np.cumprod(1.0 + comb_b_rets), index=sim_idx, name=bench_ticker)
        else:
            bench_nav, bench_ticker = _build_benchmark_nav(sim_prices_bench.ffill().bfill(), bench_raw)
    else:
        bench_nav, bench_ticker = _build_benchmark_nav(sim_prices_bench.ffill(), bench_raw)

    strat_stats = compute_performance_stats(unit_nav_s, bench_nav, rf_annual)
    bench_stats = compute_performance_stats(bench_nav, bench_nav, rf_annual) if bench_nav is not None else {}

    years = max((sim_idx[-1] - sim_idx[0]).days / 365.25, 1.0 / 252.0)
    dd_series = ((unit_nav_s / unit_nav_s.cummax()) - 1.0) * 100.0
    tot_to = float(to_d[1:].sum())
    tot_cost = float(slip_cost_d[1:].sum())
    eff_bps = (tot_cost / tot_to) * 10000.0 if tot_to > 0 else base_bps

    equity_df = pd.DataFrame(
        {
            "Portfolio Value": port_val_s,
            "Unit NAV": unit_nav_s * start_val,
            "Total Contributed": contrib_s,
            "Drawdown (%)": dd_series,
            "Regime": regime_s,
            "Risk-On Weight (%)": invested_s,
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
    reg_counts = regime_s.value_counts(normalize=True) * 100.0
    time_in_regime = {r: float(reg_counts.get(r, 0.0)) for r in ["Calm Bull", "Volatile Bull", "Safe Assets"]}

    liq_cnt = int(res.get("liquidity_volume_tickers", 0))
    liq_tag = (
        f"$2M Vol Filter: ON ({liq_cnt}/{len(tks)} ETFs)"
        if res.get("liquidity_filter_active", False)
        else "$2M Vol Filter: Close-Only Fallback"
    )
    era_tag = f"2-Era Stitch ({prelive_src_label} + Live 2016+)" if (has_prelive and has_live) else (prelive_src_label if has_prelive else "Live ETF Era")
    clamped_note = (
        f"Neutrino Quant v1.0.6 {v_cfg['tier_key']} Daily-Close Backtest: {sim_idx[0].date()} to {sim_idx[-1].date()} "
        f"({years:.1f} yrs | {era_tag} | 11-Sleeve 50/50 Shrinkage | 8-Constraint Water-Fill + Rule 8 | {liq_tag} | "
        f"Idle Cash: {idle_tkr} | Slippage: {slip_mode} | SHA: {V106_MANIFEST_SHA256[:8]})."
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
        "sleeve_stats": {},
        "annual_df": annual_df,
        "trade_log": pd.DataFrame(trade_records).iloc[::-1].reset_index(drop=True),
        "total_switches": rebal_days,
        "switches_per_year": rebal_days / years,
        "total_rebalances": rebal_days,
        "crisis_trade_events": crisis_events,
        "effective_avg_slippage_bps": eff_bps,
        "annual_turnover_pct": (tot_to / years) * 100.0,
        "time_in_regime": time_in_regime,
        "avg_risk_on_pct": float(invested_s.mean()),
        "ending_value": float(port_val_s.iloc[-1]),
        "total_contributed": float(contrib_s.iloc[-1]),
    }
