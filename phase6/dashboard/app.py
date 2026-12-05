#!/usr/bin/env python3
"""
AgentWeather Phase 6 — Weather & Air Quality Monitoring Dashboard

Run locally from the repository root:
    streamlit run phase6/dashboard/app.py

Compatible with free Streamlit Community Cloud hosting:
    Main file path: phase6/dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import streamlit as st

DASHBOARD_DIR = Path(__file__).resolve().parent
if str(DASHBOARD_DIR) not in sys.path:
    sys.path.insert(0, str(DASHBOARD_DIR))

from data_loader import (
    extract_latest_forecasts,
    get_data_availability_status,
    load_eda_bundle,
    load_explainability_bundle,
    load_historical_dataset,
    load_live_merged_data,
    load_model_selection_metadata,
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
# Tiered caching:
# - Operational Phase 4 logs & live merged_data.csv use short TTL (30s) so
#   mutable runtime files are never cached indefinitely.
# - Static historical archives & Phase 6 precomputed EDA/XAI artifacts use 300s TTL.
# ---------------------------------------------------------------------------


@st.cache_data(ttl=30, show_spinner=False)
def cached_phase4_ops() -> dict[str, Any]:
    return load_phase4_operational_bundle()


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
def cached_explainability() -> dict[str, Any]:
    return load_explainability_bundle()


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
            cached_phase4_ops.clear()
            cached_live_merged.clear()
            cached_data_availability.clear()
            st.rerun()

        target_ts = str(ops_meta.get("target_timestamp") or "Unavailable").replace("T", " ")[:16]
        run_id_short = str(ops_meta.get("run_id") or "Unavailable")
        if len(run_id_short) > 22:
            run_id_short = run_id_short[:22] + "…"

        st.markdown(
            '<div class="aw-sidebar-meta">'
            '<div><span class="aw-live-dot"></span><strong>Read-only telemetry</strong></div>'
            f"<div>Target (+24h): <strong>{target_ts}</strong></div>"
            f"<div>Run: <code>{run_id_short}</code></div>"
            f"<div>Sources: <strong>{present_count}/{len(avail)}</strong> · Cache TTL 30s</div>"
            "</div>",
            unsafe_allow_html=True,
        )

        st.space("small")
        with st.expander("Data sources", icon=":material/database:", expanded=False):
            for row in avail:
                tone = "ok" if row["available"] else "warn"
                state_lbl = "OK" if row["available"] else "Missing"
                st.markdown(
                    f"{pill_html(state_lbl, tone)} "
                    f"<span style='font-size:0.78rem;color:#B8C5D9;'>{row['label']}</span>",
                    unsafe_allow_html=True,
                )

    # Route to selected dashboard section with graceful exception guard
    try:
        if selected_page == "Overview":
            live_df, _ = cached_live_merged()
            model_meta = cached_model_metadata()
            render_overview(ops_bundle, live_df, model_meta)

        elif selected_page == "Forecast Analytics":
            live_df, _ = cached_live_merged()
            model_meta = cached_model_metadata()
            exp_bundle = cached_explainability()
            render_forecast_analytics(
                ops_bundle=ops_bundle,
                live_df=live_df,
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
    main()
