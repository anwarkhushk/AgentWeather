#!/usr/bin/env python3
"""
AgentWeather Phase 6 — Weather & Air Quality Monitoring Dashboard

Run locally from the repository root:
    streamlit run phase6/dashboard/app.py

Compatible with free Streamlit Community Cloud hosting:
    Main file path: phase6/dashboard/app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from time import monotonic
from typing import Any

import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parent
for source_dir in (DASHBOARD_DIR.parent.parent, DASHBOARD_DIR):
    if str(source_dir) not in sys.path:
        sys.path.insert(0, str(source_dir))

from data_loader import (
    AQI_EXPLANATION_FILENAME,
    EXPLAINABILITY_DIR,
    extract_latest_forecasts,
    freshness_status,
    with_github_snapshot,
    get_data_availability_status,
    load_eda_bundle,
    load_explainability_bundle,
    load_historical_dataset,
    load_live_merged_data,
    load_model_selection_metadata,
    load_operational_bundle_with_fallback,
    load_phase4_operational_bundle,
)
from sections import (
    render_agent_activity,
    render_drift_monitoring,
    render_eda,
    render_explainability,
    render_forecast_analytics,
    render_overview,
)
from styles import PREMIUM_THEME_CSS, brand_logo_html, pill_html

st.set_page_config(
    page_title="AgentWeather · Weather & AQI Intelligence",
    page_icon=":material/partly_cloudy_day:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject restrained SaaS dark-theme styling
st.markdown(PREMIUM_THEME_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Secure credential resolution (never logged, displayed, or exposed)
# Priority: Streamlit Secrets (`st.secrets`) -> Environment Variables
# ---------------------------------------------------------------------------


def _resolve_hopsworks_credentials() -> tuple[str | None, str | None]:
    """Read optional Hopsworks credentials securely without raising if secrets.toml is absent."""
    api_key: str | None = None
    project_name: str | None = None

    try:
        secrets_obj = st.secrets
        if "HOPSWORKS_API_KEY" in secrets_obj:
            api_key = str(secrets_obj["HOPSWORKS_API_KEY"]).strip() or None
        elif "hopsworks" in secrets_obj and "api_key" in secrets_obj["hopsworks"]:
            api_key = str(secrets_obj["hopsworks"]["api_key"]).strip() or None

        if "HOPSWORKS_PROJECT" in secrets_obj:
            project_name = str(secrets_obj["HOPSWORKS_PROJECT"]).strip() or None
        elif "hopsworks" in secrets_obj and "project" in secrets_obj["hopsworks"]:
            project_name = str(secrets_obj["hopsworks"]["project"]).strip() or None
    except Exception:
        # Missing secrets.toml locally is expected; fall back to environment variables
        pass

    if not api_key:
        api_key = os.getenv("HOPSWORKS_API_KEY", "").strip() or None
    if not project_name:
        project_name = os.getenv("HOPSWORKS_PROJECT", "").strip() or None

    return api_key, project_name


# ---------------------------------------------------------------------------
# Tiered caching:
# - Remote Hopsworks read-only Feature Store bundle uses 120s TTL so live cloud
#   updates stay fresh without overloading Hopsworks on every widget rerun.
# - Local operational JSONL & merged_data.csv use 30s TTL.
# - Static historical archives & Phase 6 precomputed EDA/XAI artifacts use 300s TTL.
# ---------------------------------------------------------------------------


@st.cache_data(ttl=120, show_spinner=False)
def _cached_hopsworks_ops() -> dict[str, Any]:
    api_key, project_name = _resolve_hopsworks_credentials()
    return with_github_snapshot(load_operational_bundle_with_fallback(
        api_key=api_key,
        project_name=project_name,
    ))


@st.cache_data(ttl=30, show_spinner=False)
def _cached_local_ops() -> dict[str, Any]:
    return with_github_snapshot(load_phase4_operational_bundle())


def cached_phase4_ops() -> dict[str, Any]:
    api_key, _ = _resolve_hopsworks_credentials()
    if api_key:
        return _cached_hopsworks_ops()
    return _cached_local_ops()


@st.cache_data(ttl=30, show_spinner=False)
def cached_live_merged() -> tuple[Any, str | None]:
    return load_live_merged_data()


@st.cache_data(ttl=300, show_spinner=False)
def cached_historical(filename: str) -> tuple[Any, str | None]:
    return load_historical_dataset(filename)


@st.cache_data(ttl=300, show_spinner=False)
def cached_model_metadata() -> dict[str, Any]:
    return load_model_selection_metadata()


@st.cache_data(ttl=300, show_spinner=False)
def _cached_explainability(aqi_snapshot_mtime: int | None) -> dict[str, Any]:
    return load_explainability_bundle()


def cached_explainability() -> dict[str, Any]:
    snapshot = EXPLAINABILITY_DIR / AQI_EXPLANATION_FILENAME
    try:
        modified_at = snapshot.stat().st_mtime_ns
    except FileNotFoundError:
        modified_at = None
    return _cached_explainability(modified_at)


@st.cache_data(ttl=300, show_spinner=False)
def cached_eda() -> dict[str, Any]:
    return load_eda_bundle()


@st.cache_data(ttl=60, show_spinner=False)
def cached_data_availability() -> list[dict[str, Any]]:
    return get_data_availability_status()


NAV_ITEMS = [
    ("Overview", ":material/dashboard:  Overview"),
    ("Forecast Analytics", ":material/monitoring:  Forecast analytics"),
    ("Explainability", ":material/psychology:  Explainability"),
    ("EDA", ":material/query_stats:  Exploratory analysis"),
    ("Agent Activity", ":material/smart_toy:  Agent activity"),
    ("Drift Monitoring", ":material/radar:  Drift monitoring"),
]
NAV_KEYS = [k for k, _ in NAV_ITEMS]
NAV_LABEL_MAP = dict(NAV_ITEMS)


@st.fragment(run_every=120)
def _refresh_active_dashboard(render_started_at: float) -> None:
    # The first fragment invocation is part of the full render.
    if monotonic() - render_started_at >= 120:
        st.rerun()


def main() -> None:
    ops_bundle = cached_phase4_ops()
    _, ops_meta = extract_latest_forecasts(ops_bundle)
    avail = cached_data_availability()
    present_count = sum(1 for r in avail if r["available"])

    with st.sidebar:
        st.markdown(brand_logo_html(), unsafe_allow_html=True)
        st.markdown('<div class="aw-nav-kicker">Workspace</div>', unsafe_allow_html=True)

        selected_page = st.radio(
            "Navigation",
            options=NAV_KEYS,
            format_func=lambda k: NAV_LABEL_MAP[k],
            index=0,
            label_visibility="collapsed",
            key="aw_nav_page",
        )

        st.space("small")
        if st.button(
            "Refresh operational data",
            icon=":material/refresh:",
            width="stretch",
        ):
            _cached_hopsworks_ops.clear()
            _cached_local_ops.clear()
            cached_live_merged.clear()
            cached_data_availability.clear()
            st.rerun()

        target_ts = str(ops_meta.get("target_timestamp") or "Unavailable").replace("T", " ")[:16]
        run_id_short = str(ops_meta.get("run_id") or "Unavailable")
        if len(run_id_short) > 22:
            run_id_short = run_id_short[:22] + "…"

        data_source = ops_bundle.get("data_source", "local_jsonl")
        source_label = ops_bundle.get("source_label", "Local JSONL snapshot")
        live_source_label = ops_bundle.get("live_source_label", "Local merged_data.csv")
        if data_source == "hopsworks":
            source_pill = pill_html("Hopsworks (read-only)", "ok")
            cache_ttl_txt = "120s"
        elif data_source == "github_fallback":
            source_pill = pill_html("GitHub Actions fallback", "warn")
            cache_ttl_txt = "120s"
        elif ops_bundle.get("fallback_active"):
            source_pill = pill_html("Local JSONL fallback", "warn")
            cache_ttl_txt = "120s"
        else:
            source_pill = pill_html("Local JSONL snapshot", "info")
            cache_ttl_txt = "30s"

        st.markdown(
            '<div class="aw-sidebar-meta">'
            f'<div style="margin-bottom:0.4rem;">{source_pill}</div>'
            f"<div>Target (+24h): <strong>{target_ts}</strong></div>"
            f"<div>Run: <code>{run_id_short}</code></div>"
            f"<div>Observations: <strong>{live_source_label}</strong></div>"
            f"<div>Local files: <strong>{present_count}/{len(avail)}</strong> · TTL {cache_ttl_txt}</div>"
            "</div>",
            unsafe_allow_html=True,
        )

        st.space("small")
        with st.expander("Data sources", icon=":material/database:", expanded=False):
            st.caption(f"Operational source: {source_label}")
            st.caption(f"Live observations: {live_source_label}")
            for row in avail:
                tone = "ok" if row["available"] else "warn"
                state_lbl = "OK" if row["available"] else "Missing"
                st.markdown(
                    f"{pill_html(state_lbl, tone)} "
                    f"<span style='font-size:0.78rem;color:#B8C5D9;'>{row['label']}</span>",
                    unsafe_allow_html=True,
                )

    # Surface non-intrusive warning if Hopsworks credentials were present but read fell back locally
    if ops_bundle.get("fallback_active") and ops_bundle.get("fallback_reason"):
        st.warning(
            str(ops_bundle["fallback_reason"]),
            icon=":material/cloud_off:",
        )
    elif ops_bundle.get("live_fallback_active") and ops_bundle.get("live_fallback_reason"):
        st.warning(
            str(ops_bundle["live_fallback_reason"]),
            icon=":material/cloud_off:",
        )

    # Resolve live observations from the shared operational bundle (Hopsworks weather_features v2 or merged_data.csv fallback)
    bundle_live_df = ops_bundle.get("live_observations")
    if bundle_live_df is None:
        bundle_live_df, _ = cached_live_merged()

    timestamps, warning = freshness_status(bundle_live_df, ops_meta)
    if timestamps:
        st.caption(f"Karachi time (PKT) · {timestamps}")
    if warning:
        st.warning(warning)

    # Route to selected dashboard section with graceful exception guard
    try:
        if selected_page == "Overview":
            model_meta = cached_model_metadata()
            render_overview(ops_bundle, bundle_live_df, model_meta)

        elif selected_page == "Forecast Analytics":
            model_meta = cached_model_metadata()
            exp_bundle = cached_explainability()
            render_forecast_analytics(
                ops_bundle=ops_bundle,
                live_df=bundle_live_df,
                model_meta=model_meta,
                exp_bundle=exp_bundle,
                hist_loader_fn=cached_historical,
            )

        elif selected_page == "Explainability":
            exp_bundle = cached_explainability()
            render_explainability(exp_bundle)

        elif selected_page == "EDA":
            eda_bundle = cached_eda()
            render_eda(eda_bundle)

        elif selected_page == "Agent Activity":
            render_agent_activity(ops_bundle)

        elif selected_page == "Drift Monitoring":
            render_drift_monitoring(ops_bundle)

    except Exception as exc:
        st.error(
            f"Unable to render section '{selected_page}' due to a data or display error: {exc}",
            icon=":material/error:",
        )


if __name__ == "__main__":
    render_started_at = monotonic()
    main()
    _refresh_active_dashboard(render_started_at)
