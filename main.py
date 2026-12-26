import hashlib
import json

import pandas as pd
import streamlit as st

from config_data import (
    APP_VERSION,
    DEFAULT_CONFIG,
    SIM_ARCHIVE_FILE,
    SIM_SQLITE_DB,
    clear_market_data_caches,
    clear_strategy_widget_keys,
    deep_merge_defaults,
    get_strategy_group_name,
    import_archive_to_permanent_db,
    is_cloud_mode,
    load_config,
    load_permanent_database,
    merge_csv_layers,
    migrate_legacy_names,
    parse_uploaded_csvs,
    reset_all_to_defaults,
    save_config,
    save_series_to_permanent_db,
)
from ui_views import (
    render_canadian_tfsa_guide_tab,
    render_comparison_tab,
    render_instructions_tab,
    render_meta_portfolio_tab,
    render_methodology_audit_tab,
    render_simple_dashboard,
    render_strategy_lab_tab,
)

st.set_page_config(
    page_title=f"Tactical Portfolio Lab v{APP_VERSION}",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .alert-trade {
        background-color: #7f1d1d;
        border-left: 6px solid #ef4444;
        color: #fef2f2;
        padding: 16px 20px;
        border-radius: 6px;
        margin-bottom: 10px;
    }
    .alert-pending {
        background-color: #78350f;
        border-left: 6px solid #f59e0b;
        color: #fffbeb;
        padding: 16px 20px;
        border-radius: 6px;
        margin-bottom: 10px;
    }
    .alert-hold {
        background-color: #14532d;
        border-left: 6px solid #22c55e;
        color: #f0fdf4;
        padding: 16px 20px;
        border-radius: 6px;
        margin-bottom: 10px;
    }
    .regime-badge {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 4px;
        font-weight: 700;
        font-size: 0.9rem;
        letter-spacing: 0.02em;
    }
    .badge-ultra { background-color: #059669; color: #ffffff; }
    .badge-calm { background-color: #1d4ed8; color: #ffffff; }
    .badge-volatile { background-color: #b45309; color: #ffffff; }
    .badge-safe { background-color: #374151; color: #ffffff; }
    .regime-highlight-hdr {
        background-color: #1d4ed8;
        color: #ffffff;
        padding: 6px 10px;
        border-radius: 5px;
        font-weight: 700;
        margin-bottom: 8px;
    }

    /* Hide zero-height CSS marker containers */
    div[data-testid="stElementContainer"]:has(.apply-settings-marker),
    div.element-container:has(.apply-settings-marker),
    div[data-testid="stElementContainer"]:has(.top-nav-tabs-marker),
    div.element-container:has(.top-nav-tabs-marker) {
        height: 0 !important;
        min-height: 0 !important;
        margin: 0 !important;
        padding: 0 !important;
        overflow: hidden !important;
    }

    /* Floating top-left "Apply New Settings" button (mirrors "Deploy" at top-right) */
    div[data-testid="stElementContainer"]:has(.apply-settings-marker) + div[data-testid="stElementContainer"],
    div.element-container:has(.apply-settings-marker) + div.element-container {
        position: fixed !important;
        top: 0.55rem !important;
        left: 3.75rem !important;
        width: auto !important;
        z-index: 999999 !important;
        margin: 0 !important;
        padding: 0 !important;
    }
    /* When desktop sidebar is expanded, place button at top-left of main canvas */
    @media (min-width: 900px) {
        [data-testid="stAppViewContainer"]:has(section[data-testid="stSidebar"][aria-expanded="true"])
            div[data-testid="stElementContainer"]:has(.apply-settings-marker) + div[data-testid="stElementContainer"],
        [data-testid="stAppViewContainer"]:has(section[data-testid="stSidebar"][aria-expanded="true"])
            div.element-container:has(.apply-settings-marker) + div.element-container {
            left: 22.0rem !important;
        }
    }
    div[data-testid="stElementContainer"]:has(.apply-settings-marker) + div[data-testid="stElementContainer"] button,
    div.element-container:has(.apply-settings-marker) + div.element-container button {
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.22) !important;
        border-radius: 0.5rem !important;
        padding: 0.35rem 1.05rem !important;
        font-weight: 700 !important;
        white-space: nowrap !important;
    }

    /* Crisp horizontal tab styling for lazy top-level navigation */
    div[data-testid="stElementContainer"]:has(.top-nav-tabs-marker) + div[data-testid="stElementContainer"] div[role="radiogroup"],
    div.element-container:has(.top-nav-tabs-marker) + div.element-container div[role="radiogroup"] {
        gap: 0.25rem !important;
        border-bottom: 1px solid rgba(128, 128, 128, 0.28);
        padding-bottom: 0.25rem;
        margin-bottom: 0.75rem;
        flex-wrap: wrap;
    }
    div[data-testid="stElementContainer"]:has(.top-nav-tabs-marker) + div[data-testid="stElementContainer"] label[data-baseweb="radio"],
    div.element-container:has(.top-nav-tabs-marker) + div.element-container label[data-baseweb="radio"] {
        background: transparent !important;
        padding: 0.4rem 0.85rem !important;
        border-radius: 0.4rem 0.4rem 0 0 !important;
        border-bottom: 2px solid transparent !important;
        margin-right: 0.15rem !important;
    }
    div[data-testid="stElementContainer"]:has(.top-nav-tabs-marker) + div[data-testid="stElementContainer"] label[data-baseweb="radio"] > div:first-child,
    div.element-container:has(.top-nav-tabs-marker) + div.element-container label[data-baseweb="radio"] > div:first-child {
        display: none !important;
    }
    div[data-testid="stElementContainer"]:has(.top-nav-tabs-marker) + div[data-testid="stElementContainer"] label[data-baseweb="radio"]:has(input:checked),
    div.element-container:has(.top-nav-tabs-marker) + div.element-container label[data-baseweb="radio"]:has(input:checked) {
        border-bottom: 2.5px solid #ef4444 !important;
        font-weight: 700 !important;
    }

    /* Two-column frank usage guide placed right above the legal disclaimer */
    .usage-guide-card {
        margin-top: 2.0rem;
        margin-bottom: 0.9rem;
        padding: 1.15rem 1.35rem;
        border: 1px solid rgba(128, 128, 128, 0.32);
        background-color: rgba(128, 128, 128, 0.05);
        border-radius: 8px;
        font-size: 0.90rem;
        line-height: 1.5;
    }
    .usage-guide-title {
        font-weight: 700;
        font-size: 1.02rem;
        margin: 0 0 0.75rem 0;
    }
    .usage-guide-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 1.15rem;
    }
    @media (max-width: 768px) {
        .usage-guide-grid {
            grid-template-columns: 1fr;
        }
    }
    .usage-guide-col {
        padding: 0.85rem 1.0rem;
        border-radius: 6px;
        background-color: rgba(128, 128, 128, 0.05);
    }
    .usage-guide-do {
        border-left: 4px solid #16a34a;
    }
    .usage-guide-dont {
        border-left: 4px solid #dc2626;
    }
    .usage-guide-col h4 {
        margin: 0 0 0.5rem 0;
        font-size: 0.94rem;
        font-weight: 700;
    }
    .usage-guide-col ul {
        margin: 0;
        padding-left: 1.15rem;
    }
    .usage-guide-col li {
        margin-bottom: 0.42rem;
    }
    .usage-guide-col li:last-child {
        margin-bottom: 0;
    }

    /* Site-wide legal disclaimer footer (theme-aware) */
    .legal-footer {
        margin-top: 0.5rem;
        padding: 1rem 1.25rem;
        border-top: 1px solid rgba(128, 128, 128, 0.30);
        background-color: rgba(128, 128, 128, 0.06);
        border-radius: 6px;
        font-size: 0.82rem;
        line-height: 1.5;
        opacity: 0.88;
    }
    .legal-footer-tagline {
        font-weight: 700;
        margin-bottom: 0.35rem;
        font-size: 0.85rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _cb_reset_all_to_defaults() -> None:
    """Reset all strategies/settings to defaults and force Display Mode back to Simplified."""
    reset_all_to_defaults()
    st.session_state["config"]["ui_mode"] = "Simplified"
    st.session_state["sidebar_ui_mode_radio"] = "Simplified"
    st.session_state["whole_shares_only"] = False
    try:
        st.query_params.clear()
    except Exception:
        pass
    st.session_state["sidebar_applied_msg"] = (
        "Session settings reset to defaults (Simplified Mode)."
        if is_cloud_mode()
        else "All strategies reset to defaults (Simplified Mode)."
    )


def _apply_url_query_params_once(cfg: dict) -> None:
    """Hydrate strategy, dollar amount, display mode, and whole-share toggle from URL query params once per session."""
    if st.session_state.get("_url_qp_hydrated"):
        return
    st.session_state["_url_qp_hydrated"] = True
    try:
        qp = st.query_params
    except Exception:
        return
    if not qp:
        return

    def _get_qp(name: str) -> str:
        try:
            v = qp.get(name, "")
            if isinstance(v, list):
                v = v[0] if v else ""
            return str(v).strip()
        except Exception:
            return ""

    mode_q = _get_qp("mode").lower()
    strat_q = _get_qp("strategy")
    amt_q = _get_qp("amount")
    whole_q = _get_qp("whole").lower()

    if whole_q in ("1", "true", "yes", "on"):
        st.session_state["whole_shares_only"] = True
    elif whole_q in ("0", "false", "no", "off"):
        st.session_state["whole_shares_only"] = False

    if mode_q in ("expert", "advanced"):
        cfg["ui_mode"] = "Expert"
        st.session_state["sidebar_ui_mode_radio"] = "Expert"
    elif mode_q in ("simple", "simplified"):
        cfg["ui_mode"] = "Simplified"
        st.session_state["sidebar_ui_mode_radio"] = "Simplified"

    strats = cfg.get("strategies", {})
    if strat_q in strats:
        if amt_q:
            try:
                amt_val = float(amt_q)
                if 100.0 <= amt_val <= 1e8:
                    strats[strat_q]["live_account"]["account_value"] = amt_val
                    st.session_state[f"simple_invest_amt_{strat_q}"] = amt_val
                    st.session_state[f"{strat_q}_acct_val"] = amt_val
            except Exception:
                pass
        if strat_q in ("nq_t0", "nq_t1", "nq_t2", "nq_t3", "nq_t4", "haa_light", "haa_lab") and cfg.get("ui_mode", "Simplified") == "Simplified":
            st.session_state["simple_selected_strat"] = strat_q
        else:
            # Expert strategy deep link opens Expert Mode -> Strategy Lab on that exact strategy
            cfg["ui_mode"] = "Expert"
            st.session_state["sidebar_ui_mode_radio"] = "Expert"
            st.session_state["main_active_tab"] = "Strategy Lab"
            st.session_state["strategy_lab_group"] = get_strategy_group_name(strat_q)
            st.session_state["strategy_lab_selected_key"] = strat_q
    elif amt_q:
        try:
            amt_val = float(amt_q)
            if 100.0 <= amt_val <= 1e8:
                first_k = "nq_t2" if "nq_t2" in strats else ("haa_light" if "haa_light" in strats else next(iter(strats.keys())))
                strats[first_k]["live_account"]["account_value"] = amt_val
                st.session_state[f"simple_invest_amt_{first_k}"] = amt_val
        except Exception:
            pass


def _render_sidebar_save_load(cfg: dict, cloud: bool, simple_labels: bool = False) -> None:
    """Render Save / Download / Load Settings controls cleanly for both Local and Cloud modes."""
    if cloud:
        dl_lbl = "Save Settings File" if simple_labels else "Download My Settings (.json)"
        st.download_button(
            label=dl_lbl,
            data=json.dumps(cfg, indent=2).encode("utf-8"),
            file_name="tactical_portfolio_settings.json",
            mime="application/json",
            type="primary",
            width="stretch",
        )
        st.button(
            "Reset to Defaults",
            width="stretch",
            on_click=_cb_reset_all_to_defaults,
            key="sb_reset_defaults_cloud",
        )
    else:
        sb_c1, sb_c2 = st.columns(2)
        with sb_c1:
            if st.button("Save All", width="stretch", type="primary"):
                ok, msg = save_config(cfg)
                st.success(msg) if ok else st.error(msg)
        with sb_c2:
            st.button(
                "Reset All",
                width="stretch",
                on_click=_cb_reset_all_to_defaults,
                key="sb_reset_all_local",
            )

        exp_lbl = "Download Settings File" if simple_labels else "Export Config JSON"
        st.download_button(
            label=exp_lbl,
            data=json.dumps(cfg, indent=2).encode("utf-8"),
            file_name="tactical_portfolio_settings.json",
            mime="application/json",
            width="stretch",
        )

    up_lbl = "Restore Settings File" if simple_labels else "Load Settings (.json)"
    imp_json = st.file_uploader(
        up_lbl,
        type=["json"],
        key="import_cfg_json",
    )
    if imp_json is not None:
        raw_bytes = imp_json.getvalue()
        sig_hash = hashlib.sha256(raw_bytes).hexdigest()
        if st.session_state.get("_last_imported_cfg_sig") != sig_hash:
            try:
                loaded_json = json.loads(raw_bytes.decode("utf-8"))
                st.session_state["config"] = migrate_legacy_names(
                    deep_merge_defaults(DEFAULT_CONFIG, loaded_json)
                )
                for sk in st.session_state["config"]["strategies"].keys():
                    clear_strategy_widget_keys(sk)
                for k in ("main_active_tab", "simple_selected_strat", "strategy_lab_group", "strategy_lab_selected_key"):
                    st.session_state.pop(k, None)
                st.session_state["_pending_ui_mode"] = st.session_state["config"].get("ui_mode", "Simplified")
                if not cloud:
                    save_config(st.session_state["config"])
                st.session_state["_last_imported_cfg_sig"] = sig_hash
                st.session_state["sidebar_applied_msg"] = "Restored saved settings."
                st.rerun()
            except Exception as exc:
                st.error(f"Invalid settings file: {exc}")


def _render_cloud_real_data_gate(cfg: dict) -> None:
    """Prompt hosted web visitors to connect real market data (Tiingo free API key or CSV upload)."""
    from config_data import parse_uploaded_csvs_or_archives

    st.info(
        "Public Cloud Mode uses real market data only. To comply with market-data licensing rules, "
        "this hosted site does not bundle third-party price databases or scrape Yahoo Finance on the server. "
        "Connect your own free personal Tiingo API key below (takes about 60 seconds) or upload your own CSV price files."
    )
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Option 1: Free Personal Tiingo API Key (Recommended)")
        st.caption(
            "Sign up for a free Starter account at [tiingo.com](https://www.tiingo.com), copy your API token, "
            "and paste it below. Your key stays strictly in your browser session and is never saved to the server."
        )
        with st.form(key="cloud_gate_tiingo_form"):
            gate_key = st.text_input(
                "Tiingo API Key",
                value=cfg.get("tiingo_api_key", ""),
                type="password",
                placeholder="Paste your free Tiingo API token",
            )
            submitted = st.form_submit_button("Connect Real ETF Data", type="primary", width="stretch")
        if submitted:
            cleaned = gate_key.strip()
            if not cleaned:
                st.warning("Please paste a valid Tiingo API key.")
            else:
                cfg["tiingo_api_key"] = cleaned
                st.session_state["tiingo_api_key"] = cleaned
                st.session_state.pop("_tiingo_cache", None)
                st.session_state["sidebar_applied_msg"] = "Connected Tiingo API key for this browser session."
                st.rerun()

    with c2:
        st.subheader("Option 2: Upload Daily CSVs, ZIP, or 7z")
        st.caption(
            "Upload individual ticker CSVs or a single .zip / .7z archive containing your ticker CSVs "
            "with Date and Close/Adj Close columns. Files stay strictly in memory for your current session."
        )
        up_files = st.file_uploader(
            "Upload CSV, ZIP, or 7z Files",
            type=["csv", "zip", "7z"],
            accept_multiple_files=True,
            key="cloud_gate_csv_uploader",
        )
        if up_files:
            parsed, notes = parse_uploaded_csvs_or_archives(up_files)
            if parsed:
                existing = st.session_state.get("_cloud_uploaded_csvs", {})
                existing.update(parsed)
                st.session_state["_cloud_uploaded_csvs"] = existing
                st.session_state["sidebar_applied_msg"] = f"Loaded {len(parsed)} uploaded CSV series for this session."
                st.rerun()
            elif notes:
                st.warning(" | ".join(notes))


def main() -> None:
    if "config" not in st.session_state:
        st.session_state["config"] = load_config()

    cfg = st.session_state["config"]
    _apply_url_query_params_once(cfg)
    cloud = is_cloud_mode()
    perm_db, db_info = load_permanent_database()
    session_overrides = {}

    with st.sidebar:
        st.title("Control Panel")

        sb_msg = st.session_state.pop("sidebar_applied_msg", None)
        if sb_msg:
            st.success(sb_msg)

        # Apply any pending Display Mode change (e.g., from restored JSON settings) before widget creation
        pending_ui = st.session_state.pop("_pending_ui_mode", None)
        if pending_ui in ("Simplified", "Expert"):
            cfg["ui_mode"] = pending_ui
            st.session_state["sidebar_ui_mode_radio"] = pending_ui

        # Instant 2-way toggle between Simplified and Expert views
        cur_ui = cfg.get("ui_mode", "Simplified")
        ui_mode = st.radio(
            "Display Mode",
            options=["Simplified", "Expert"],
            index=0 if cur_ui == "Simplified" else 1,
            horizontal=True,
            key="sidebar_ui_mode_radio",
            help="Simplified shows a plain-English daily check; Expert unlocks backtests, charts, and strategy editing.",
        )
        cfg["ui_mode"] = ui_mode

        if st.button("Refresh Market Data", width="stretch"):
            from config_data import get_tiingo_cooldown_remaining_minutes
            clear_market_data_caches()
            rem_min = get_tiingo_cooldown_remaining_minutes()
            if rem_min > 0:
                st.session_state["sidebar_applied_msg"] = (
                    f"Refreshed live quotes. Tiingo daily history stays cached for {rem_min} more min "
                    "(61-min cooldown protects your 50/hr free quota)."
                )
            else:
                st.session_state.pop("_tiingo_cache", None)
                st.session_state["sidebar_applied_msg"] = "Cleared caches and refreshed market data."
            st.rerun()

        merge_opts = [
            "Stitch (Backfill older CSV + live Yahoo)",
            "Override (Use uploaded CSV only)",
        ]
        cur_mm = cfg.get("csv_merge_mode", merge_opts[0])

        if ui_mode == "Simplified":
            # Keep Finnhub API key and Save/Restore settings tucked cleanly inside collapsed expanders
            with st.expander(
                "Market Data API (Tiingo - Free)" if cloud else "Market Data API (Tiingo - Optional)",
                expanded=bool(cloud and not cfg.get("tiingo_api_key")),
            ):
                with st.form(key="simple_tiingo_form"):
                    in_tg_key = st.text_input(
                        "Tiingo API Key (Daily ETF Prices)",
                        value=cfg.get("tiingo_api_key", ""),
                        type="password",
                        help="Free personal Starter key from tiingo.com for adjusted daily ETF prices. Session-only on Cloud.",
                    )
                    st.caption("Free key: [tiingo.com](https://www.tiingo.com) -> Account -> API Token")
                    tg_apply = st.form_submit_button("Apply Tiingo Key", type="primary", width="stretch")
                if tg_apply:
                    old_tg = str(cfg.get("tiingo_api_key", "")).strip()
                    new_tg = in_tg_key.strip()
                    cfg["tiingo_api_key"] = new_tg
                    st.session_state["tiingo_api_key"] = new_tg
                    if new_tg != old_tg:
                        st.session_state.pop("_tiingo_cache", None)
                    st.session_state["sidebar_applied_msg"] = "Updated Tiingo API key for this session."
                    st.rerun()

            with st.expander("Live Intraday Prices (Optional)", expanded=False):
                with st.form(key="simple_finnhub_form"):
                    in_fh_key = st.text_input(
                        "Finnhub API Key",
                        value=cfg.get("finnhub_api_key", ""),
                        type="password",
                        help="Optional free key from finnhub.io/register for live intraday ETF quotes.",
                    )
                    st.caption("Optional free key: [finnhub.io/register](https://finnhub.io/register)")
                    in_intra = st.checkbox(
                        "Use Live Intraday Quote in Signal",
                        value=bool(cfg.get("use_intraday_preview", False)),
                    )
                    fh_apply = st.form_submit_button(
                        "Apply Live Quote Settings",
                        type="primary",
                        width="stretch",
                    )
                if fh_apply:
                    cfg["finnhub_api_key"] = in_fh_key.strip()
                    cfg["use_intraday_preview"] = bool(in_intra and bool(cfg["finnhub_api_key"]))
                    st.session_state["sidebar_applied_msg"] = "Updated live quote settings."
                    st.rerun()

            if cloud:
                with st.expander("Upload CSV / ZIP / 7z Backfills (Optional)", expanded=False):
                    from config_data import parse_uploaded_csvs_or_archives
                    sb_up = st.file_uploader(
                        "Upload CSV, ZIP, or 7z",
                        type=["csv", "zip", "7z"],
                        accept_multiple_files=True,
                        key="cloud_sidebar_archive_uploader",
                        help="Session-only uploads; stitches older CSVs with live Tiingo data.",
                    )
                    if sb_up:
                        p_sb, n_sb = parse_uploaded_csvs_or_archives(sb_up)
                        if p_sb:
                            ex_sb = st.session_state.get("_cloud_uploaded_csvs", {})
                            ex_sb.update(p_sb)
                            st.session_state["_cloud_uploaded_csvs"] = ex_sb
                            st.session_state["sidebar_applied_msg"] = f"Loaded {len(p_sb)} ticker series from upload."
                            st.rerun()
                        elif n_sb:
                            st.warning(" | ".join(n_sb))

            with st.expander("Save or Restore Settings", expanded=False):
                _render_sidebar_save_load(cfg=cfg, cloud=cloud, simple_labels=True)
        else:
            st.divider()
            with st.form(key="sidebar_settings_form"):
                st.subheader("Historical Market Data (Tiingo)")
                in_tiingo_key = st.text_input(
                    "Tiingo API Key (Daily ETFs)" if cloud else "Tiingo API Key (Optional locally)",
                    value=cfg.get("tiingo_api_key", ""),
                    type="password",
                    help="Free personal key from tiingo.com for split- and dividend-adjusted daily ETF history.",
                )
                st.caption("Free key: [tiingo.com](https://www.tiingo.com) -> Account -> API Token.")
                st.subheader("Live Quotes (Optional)")
                in_finnhub_key = st.text_input(
                    "Finnhub API Key",
                    value=cfg.get("finnhub_api_key", ""),
                    type="password",
                    help="Register for a free key at finnhub.io/register and paste it here for live intraday ETF prices.",
                )
                st.caption("Free key: [finnhub.io/register](https://finnhub.io/register) -> Dashboard -> copy API Key.")
                in_intraday = st.checkbox(
                    "Include Live Intraday Quote in Signal",
                    value=bool(cfg.get("use_intraday_preview", False)),
                    help="Appends Finnhub's live intraday price as today's provisional bar (requires a Finnhub API key).",
                )
                in_merge_mode = st.radio(
                    "Database / CSV Merge Mode",
                    options=merge_opts,
                    index=merge_opts.index(cur_mm) if cur_mm in merge_opts else 0,
                )

                sb_apply = st.form_submit_button(
                    "Apply Control Panel Settings",
                    type="primary",
                    width="stretch",
                )

            if sb_apply:
                old_tg = str(cfg.get("tiingo_api_key", "")).strip()
                new_tg = in_tiingo_key.strip()
                cfg["tiingo_api_key"] = new_tg
                st.session_state["tiingo_api_key"] = new_tg
                if new_tg != old_tg:
                    st.session_state.pop("_tiingo_cache", None)
                cfg["finnhub_api_key"] = in_finnhub_key.strip()
                cfg["use_intraday_preview"] = bool(in_intraday and bool(cfg["finnhub_api_key"]))
                cfg["csv_merge_mode"] = in_merge_mode
                st.session_state["sidebar_applied_msg"] = (
                    "Applied Control Panel settings for this session."
                    if cloud
                    else "Applied Control Panel settings. Click Save All to keep them across restarts."
                )
                st.rerun()

            st.divider()
            st.subheader("Historical Database")
            if perm_db:
                mode_tag = "Read-Only Cloud DB" if cloud else "Auto-Loaded"
                st.success(f"{mode_tag} ({len(perm_db)}): {', '.join(sorted(perm_db.keys()))}")
                if db_info.get("meta"):
                    with st.expander(f"Inspect {SIM_SQLITE_DB} Contents", expanded=False):
                        st.dataframe(pd.DataFrame(db_info["meta"]), width="stretch", hide_index=True)
            else:
                st.info(
                    "No local historical database bundled; running on live Yahoo Finance history."
                    if cloud
                    else f"Place {SIM_ARCHIVE_FILE} in the app folder or import it below to store historical CSVs permanently."
                )

            for note in db_info.get("notes", []):
                if "not" in note.lower() or "failed" in note.lower() or "error" in note.lower():
                    st.warning(note)
                else:
                    st.caption(note)

            exp_label = (
                "Upload Session-Only Ticker CSVs"
                if cloud
                else "Import sim_csvs.7z or Extra CSVs Permanently"
            )
            with st.expander(exp_label, expanded=False):
                if not cloud:
                    uploaded_archive = st.file_uploader(
                        "One-Time Archive Import (.7z or .zip)",
                        type=["7z", "zip"],
                        key="perm_archive_uploader",
                    )
                    if uploaded_archive is not None:
                        if st.button("Ingest Archive into Permanent DB", type="primary", width="stretch"):
                            ok, msg = import_archive_to_permanent_db(
                                uploaded_archive.getvalue(), uploaded_archive.name
                            )
                            if ok:
                                clear_market_data_caches()
                                st.success(msg)
                                st.rerun()
                            else:
                                st.error(msg)

                uploaded_csvs = st.file_uploader(
                    "Session Ticker CSVs (Private to Your Session)",
                    type=["csv"],
                    accept_multiple_files=True,
                    key="extra_csv_uploader",
                )
                session_overrides = parse_uploaded_csvs(uploaded_csvs)
                if session_overrides:
                    st.caption(f"Session CSVs: {', '.join(sorted(session_overrides.keys()))}")
                    if not cloud:
                        if st.button("Save Session CSVs to Permanent DB", width="stretch"):
                            ok, msg = save_series_to_permanent_db(
                                session_overrides, source_label="Uploaded CSV"
                            )
                            if ok:
                                clear_market_data_caches()
                                st.success(msg)
                                st.rerun()
                            else:
                                st.error(msg)

            st.divider()
            st.subheader("Save & Load Settings")
            _render_sidebar_save_load(cfg=cfg, cloud=cloud, simple_labels=False)

            if cloud:
                st.caption(
                    "Hosted Cloud Mode: your API key and settings stay private to your browser session "
                    "and are never written to the server."
                )
            else:
                st.divider()
                st.caption(
                    "Local DB note: sim_csvs.7z and sim_csvs/*.csv auto-ingest into sim_database.sqlite "
                    "and stitch onto live Yahoo Finance quotes. Run `python build_sim_csvs.py --haa-only --keep-existing` "
                    "for HAA / RSST / 2x ETFs and `python build_sim_csvs.py --hgsa-only --keep-existing` for HGS-Adaptive (KMLM/DBMF/CTA)."
                )

    cloud_up_csvs = st.session_state.get("_cloud_uploaded_csvs", {})
    if cloud_up_csvs:
        session_overrides = dict(session_overrides)
        session_overrides.update(cloud_up_csvs)
    csv_overrides = merge_csv_layers(perm_db, session_overrides)
    st.session_state["tiingo_api_key"] = str(cfg.get("tiingo_api_key", "")).strip()
    cloud_needs_data = bool(cloud and not st.session_state["tiingo_api_key"] and not csv_overrides)

    st.title(f"Tactical Portfolio Lab v{APP_VERSION}")
    if ui_mode == "Simplified":
        if cloud_needs_data:
            _render_cloud_real_data_gate(cfg)
        else:
            render_simple_dashboard(
                cfg=cfg,
                csv_overrides=csv_overrides,
                finnhub_key=cfg["finnhub_api_key"],
                include_intraday=cfg["use_intraday_preview"],
            )
    else:
        tab_options = [
            "Instructions",
            "Strategy Lab",
            "Meta-Portfolio Blender",
            "Compare All Strategies",
            "Methodology & Audit",
            "Canadian TFSA Brokerage Guide",
        ]
        if "main_active_tab" not in st.session_state or st.session_state["main_active_tab"] not in tab_options:
            st.session_state["main_active_tab"] = tab_options[0]

        st.markdown('<span class="top-nav-tabs-marker"></span>', unsafe_allow_html=True)
        active_tab = st.radio(
            "Main Navigation",
            options=tab_options,
            horizontal=True,
            key="main_active_tab",
            label_visibility="collapsed",
        )

        if active_tab == "Instructions":
            render_instructions_tab(cfg=cfg, perm_db=perm_db)
        elif active_tab == "Canadian TFSA Brokerage Guide":
            render_canadian_tfsa_guide_tab()
        elif cloud_needs_data:
            _render_cloud_real_data_gate(cfg)
        elif active_tab == "Strategy Lab":
            render_strategy_lab_tab(
                cfg=cfg,
                csv_overrides=csv_overrides,
                finnhub_key=cfg["finnhub_api_key"],
                include_intraday=cfg["use_intraday_preview"],
                ui_mode=ui_mode,
            )
        elif active_tab == "Meta-Portfolio Blender":
            render_meta_portfolio_tab(
                cfg=cfg,
                csv_overrides=csv_overrides,
                finnhub_key=cfg["finnhub_api_key"],
                include_intraday=cfg["use_intraday_preview"],
            )
        elif active_tab == "Compare All Strategies":
            render_comparison_tab(cfg=cfg, csv_overrides=csv_overrides)
        elif active_tab == "Methodology & Audit":
            render_methodology_audit_tab(
                cfg=cfg,
                perm_db=perm_db,
                db_info=db_info,
                csv_overrides=csv_overrides,
            )
        else:
            render_canadian_tfsa_guide_tab()

    st.markdown(
        f"""
        <div class="usage-guide-card">
            <div class="usage-guide-title">Before You Use These Signals</div>
            <div class="usage-guide-grid">
                <div class="usage-guide-col usage-guide-do">
                    <h4>How This App Is Meant to Be Used</h4>
                    <ul>
                        <li><strong>Free rules-based research:</strong> Tracks mechanical strategies (monthly rotation and market-stress switches) typically locked behind paid research sites, with honest daily drawdown math and no fees.</li>
                        <li><strong>Use tax-sheltered accounts:</strong> Designed for retirement or tax-free accounts (like an IRA, Roth IRA, or TFSA) where switching funds does not trigger short-term capital gains taxes.</li>
                        <li><strong>Size for your real stomach:</strong> Pick a risk level whose temporary drop you can sit through calmly, and place <strong>Limit Orders</strong> near the Bid/Ask midpoint during regular market hours (10:00 AM to 3:45 PM ET).</li>
                        <li><strong>Stick to the rules:</strong> Expect the strategy to trail plain index funds during fast V-shaped rebounds or stretches of choppy markets. Aiming for a smoother ride over full market cycles means accepting occasional false alarms.</li>
                    </ul>
                </div>
                <div class="usage-guide-col usage-guide-dont">
                    <h4>How NOT to Use This App</h4>
                    <ul>
                        <li><strong>Do not expect past gains to repeat:</strong> Historical backtests always look cleaner than real life. Never assume a strategy that beat the market in the past will beat it by the same margin, or beat it every year, going forward.</li>
                        <li><strong>Do not abandon the plan during whipsaws or panic-sell at lows:</strong> Quitting a strategy after it misses a quick bounce, or selling a 2x/3x leveraged fund during a sharp 30% to 50% drop, is the fastest way to lock in losses.</li>
                        <li><strong>Do not force it into the wrong account:</strong> If your money is in a regular taxable brokerage account, a workplace 401(k) with limited funds, or you prefer a hands-off auto-invested setup, a simple buy-and-hold index fund is usually the better choice.</li>
                    </ul>
                </div>
            </div>
        </div>
        <div class="legal-footer">
            <div class="legal-footer-tagline">Tactical Portfolio Lab v{APP_VERSION} | Built for portfolio research and education.</div>
            <div>
                <strong>Disclaimer:</strong> Past performance, including backtested, simulated, or pre-inception proxy
                results, does not indicate or guarantee future results. Information, signals, calculations, and order
                tickets presented in this application are for educational and research purposes only and do not
                constitute financial, investment, legal, or tax advice, nor do they establish any fiduciary or
                advisor-client relationship. Leveraged ETFs, volatility-managed strategies, and derivative-linked funds
                involve substantial risk of loss, including rapid drawdowns and total loss of principal. No guarantees
                or warranties are made regarding the accuracy, completeness, or timeliness of market data, third-party
                API feeds, or computations. You assume full responsibility for your own investment decisions and use
                this tool solely at your own risk. Consult a qualified financial professional before making investment
                decisions.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


    st.caption(
        "Data & Licensing Notice: Source code is open-source; zero proprietary historical market databases are hosted "
        "in this repository. Tactical Portfolio Lab is not affiliated with Tiingo, Finnhub, Yahoo Finance, Stooq, Fidelity, "
        "or any ETF issuer. Users are responsible for complying with their chosen data provider Terms of Service. "
        "All signals, backtests, and order tickets are educational research outputs, not personalized investment advice."
    )


if __name__ == "__main__":
    main()
