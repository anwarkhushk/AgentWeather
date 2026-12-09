"""
Refined modular Streamlit page renderers for all six AgentWeather Phase 6 sections:
  A. Overview
  B. Forecast Analytics
  C. Explainability
  D. EDA
  E. Agent Activity
  F. Drift Monitoring

Preserves all existing Phase 6 data loaders, data contracts, and read-only guarantees.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from charts import (
    AMBER,
    CYAN,
    INDIGO,
    TEAL,
    build_agent_activity_timeline_chart,
    build_drift_ks_zscore_chart,
    build_historical_context_chart,
    build_horizontal_bar_chart,
    build_live_timeseries_with_forecast,
    build_lstm_heatmap_chart,
    build_lstm_lag_profile_chart,
    build_overview_forecast_comparison_chart,
    build_wind_compass_chart,
)
from data_loader import (
    METRIC_COLUMN_MAP,
    METRIC_ORDER,
    METRIC_PROVENANCE_LABELS,
    degrees_to_compass,
    extract_latest_forecasts,
    extract_weather_report,
    flatten_drift_records,
    format_numeric,
)
from styles import (
    briefing_card_html,
    headline_tiles_html,
    metric_strip_html,
    notice_html,
    page_header_html,
    pipeline_nodes_html,
    section_head_html,
)


def _render_png(path: Path | None, caption: str) -> None:
    if path is not None and path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.caption(f"Precomputed figure unavailable: {caption}")


def _fmt_ts(ts_val: Any) -> str:
    if not ts_val:
        return "Unavailable"
    return str(ts_val).replace("T", " ")[:19]


def _status_tone(status: str | None) -> str:
    s = str(status or "").upper()
    if "SUCCESS" in s or "CHAMPION" in s or "EVALUATED" in s:
        return "ok"
    if "FAIL" in s or "ERROR" in s:
        return "error"
    if "SKIP" in s or "BASELINE" in s or "INSUFFICIENT" in s or "FALLBACK" in s:
        return "warn"
    return "neutral"


def _aqi_category(aqi_val: float | None) -> tuple[str, str]:
    if aqi_val is None:
        return "Unavailable", "neutral"
    v = float(aqi_val)
    if v <= 50:
        return "Good", "ok"
    if v <= 100:
        return "Moderate", "info"
    if v <= 150:
        return "Sensitive", "warn"
    if v <= 200:
        return "Unhealthy", "error"
    return "Very unhealthy", "error"


# ===========================================================================
# SECTION A — OVERVIEW
# ===========================================================================


def render_overview(
    ops_bundle: dict[str, Any],
    live_df: pd.DataFrame,
    model_meta: dict[str, Any],
) -> None:
    forecasts, meta = extract_latest_forecasts(ops_bundle)
    report_info = extract_weather_report(ops_bundle)

    feat_ts = _fmt_ts(meta.get("feature_timestamp"))
    target_ts = _fmt_ts(meta.get("target_timestamp"))
    run_id = meta.get("run_id") or "Unavailable"

    alerts = meta.get("alerts")
    if alerts is None:
        alert_pill = ("Alerts: local-only", "neutral")
    elif alerts:
        alert_pill = (f"{len(alerts)} active alert(s)", "error")
    else:
        alert_pill = ("0 active alerts", "ok")

    source_lbl = ops_bundle.get("source_label", "Local JSONL snapshot")
    source_tone = (
        "ok"
        if ops_bundle.get("data_source") == "hopsworks"
        else "warn"
        if ops_bundle.get("fallback_active")
        else "info"
    )

    drift_flag = meta.get("drift_detected")
    drift_pill = (
        ("Drift triggered", "error")
        if drift_flag is True
        else ("Drift: nominal", "ok")
        if drift_flag is False
        else ("Drift: unavailable", "neutral")
    )

    is_legacy_run = bool(meta.get("latest_run_is_legacy_future_origin"))
    origin_pill = (
        (f"Legacy future origin: {feat_ts}", "warn")
        if is_legacy_run
        else (f"Reference origin: {feat_ts}", "neutral")
    )

    st.markdown(
        page_header_html(
            eyebrow="Karachi · 24.86°N, 67.00°E · Live intelligence",
            title="Weather & air quality overview",
            description="24-hour-ahead forecasts across all six meteorological and air-quality metrics, synthesized with verified Phase 3 models and Phase 4 agentic monitoring.",
            pills=[
                (f"Source: {source_lbl}", source_tone),
                origin_pill,
                (f"Target (+24h): {target_ts}", "info"),
                alert_pill,
                drift_pill,
            ],
        ),
        unsafe_allow_html=True,
    )

    if is_legacy_run:
        st.markdown(
            notice_html(
                "Legacy pre-fix forecast run displayed (awaiting next fixed hourly run)",
                f"Stored run `{run_id}` predates the Phase 1 current-hour ceiling fix and used a future-dated upstream API forecast origin (`{feat_ts}`). "
                "Once the fixed hourly ingestion and Phase 4 pipeline execute, valid current-origin forecasts automatically take priority without deleting historical records.",
                tone="warn",
            ),
            unsafe_allow_html=True,
        )

    if not forecasts:
        st.markdown(
            notice_html(
                "Forecast snapshot unavailable",
                "Neither phase4_storage/shared_state.json nor forecast_ledger.jsonl contains forecast records. Zero values are never substituted for missing operational data.",
                tone="warn",
            ),
            unsafe_allow_html=True,
        )
        return

    # --- Primary Hero Split: Briefing + Headline 3 KPIs (Left) | Wind Radar + Alert Status (Right) ---
    left_col, right_col = st.columns([1.55, 1.0], gap="medium")

    with left_col:
        # 1. Featured 3 Headline Tiles: Temperature, US AQI, Rain Probability
        temp_e = forecasts.get("Temperature") or {}
        aqi_e = forecasts.get("AQI") or {}
        rain_e = forecasts.get("Rain probability") or {}

        temp_val = temp_e.get("forecast_value")
        temp_obs = (temp_e.get("metadata") or {}).get("current_observed_value")
        temp_delta = (
            f"Observed {format_numeric(temp_obs, 2, '°C')} ({float(temp_val) - float(temp_obs):+.2f}°C)"
            if temp_val is not None and temp_obs is not None
            else "Observed: Unavailable"
        )

        aqi_val = aqi_e.get("forecast_value")
        aqi_obs = (aqi_e.get("metadata") or {}).get("current_observed_value")
        aqi_cat, aqi_tone = _aqi_category(aqi_val)
        aqi_sub = (
            f"Observed {format_numeric(aqi_obs, 0)} ({float(aqi_val) - float(aqi_obs):+.1f})"
            if aqi_val is not None and aqi_obs is not None
            else "Observed: Unavailable"
        )

        rain_val = rain_e.get("forecast_value")
        rain_pct = float(rain_val) * 100.0 if rain_val is not None else None
        rain_meta = rain_e.get("metadata") or {}
        thr_monsoon = float(rain_meta.get("monsoon_validated_threshold", 0.15))
        rain_pill_txt = (
            "Above 15% watch" if (rain_val is not None and float(rain_val) >= thr_monsoon) else "Low likelihood"
        )
        rain_pill_tone = "warn" if (rain_val is not None and float(rain_val) >= thr_monsoon) else "ok"

        headline_tiles = [
            {
                "label": "Temperature (+24h)",
                "value": format_numeric(temp_val, 1),
                "unit": "°C",
                "badge_text": "SARIMAX v2",
                "badge_tone": "info",
                "subtitle": temp_delta,
                "model": f"{temp_e.get('model_name', 'N/A')} · {temp_e.get('selection_status', '')}",
            },
            {
                "label": "US AQI (+24h)",
                "value": format_numeric(aqi_val, 1),
                "unit": "AQI",
                "badge_text": aqi_cat,
                "badge_tone": aqi_tone,
                "subtitle": aqi_sub,
                "model": f"{aqi_e.get('model_name', 'N/A')} v{aqi_e.get('model_version', '?')}",
            },
            {
                "label": "Rain probability (+24h)",
                "value": format_numeric(rain_pct, 2),
                "unit": "%",
                "badge_text": rain_pill_txt,
                "badge_tone": rain_pill_tone,
                "subtitle": f"Thresholds: {thr_monsoon * 100:.0f}% monsoon · 5% incumbent",
                "model": f"{rain_e.get('model_name', 'N/A')} v{rain_e.get('model_version', '?')}",
            },
        ]
        st.markdown(headline_tiles_html(headline_tiles), unsafe_allow_html=True)

        # 2. Prominent News-Style Weather Briefing
        if report_info["available"]:
            lines = [ln.strip() for ln in report_info["text"].splitlines() if ln.strip()]
            headline = lines[0] if lines else "Karachi 24-hour weather & air quality briefing"
            paragraphs = lines[1:] if len(lines) > 1 else lines
            footer_parts = [
                f"Source: {report_info['source_label']}",
                f"Run: {report_info.get('run_id') or 'Unavailable'}",
                f"Logged: {_fmt_ts(report_info.get('timestamp'))}",
                f"Status: {report_info.get('status')}",
            ]
            st.markdown(
                briefing_card_html(
                    kicker="24-hour forecast bulletin",
                    headline=headline,
                    paragraphs=paragraphs,
                    footer="  ·  ".join(footer_parts),
                ),
                unsafe_allow_html=True,
            )
            if report_info.get("note"):
                st.caption(report_info["note"])
        else:
            st.markdown(
                notice_html(
                    "Weather briefing unavailable",
                    report_info.get("note") or "No stored weather report was found.",
                    tone="info",
                ),
                unsafe_allow_html=True,
            )

    with right_col:
        wd_entry = forecasts.get("Wind direction") or {}
        wd_meta = wd_entry.get("metadata") or {}
        st.plotly_chart(
            build_wind_compass_chart(
                current_deg=wd_meta.get("current_observed_degrees"),
                forecast_deg=wd_entry.get("forecast_value"),
                forecast_compass=wd_meta.get("compass_direction", ""),
            ),
            width="stretch",
        )

        # Calm / Prominent Hazard Alert Panel (never fabricate alerts when source is Hopsworks-only)
        if alerts is None:
            st.markdown(
                notice_html(
                    "Alert records not stored in Hopsworks",
                    "Hopsworks Feature Groups store forecast_ledger, agent_call_log, and drift_log. Hazard alert lists are persisted in local shared_state.json and are not fabricated in remote-only mode.",
                    tone="info",
                ),
                unsafe_allow_html=True,
            )
        elif alerts:
            for al in alerts:
                st.markdown(
                    notice_html(
                        f"Hazard alert: {al.get('metric', 'Weather')} ({al.get('severity', 'Active')})",
                        str(al.get("reason") or al.get("message") or al),
                        tone="error",
                    ),
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                notice_html(
                    "All hazard rules clear",
                    f"Alert Agent checked all six metrics for {target_ts} (run {run_id}) with 0 thresholds breached.",
                    tone="ok",
                ),
                unsafe_allow_html=True,
            )

    # --- Secondary 5-Metric Atmospheric Strip (Unified Hairline Container) ---
    st.markdown(
        section_head_html(
            "Atmospheric & surface conditions",
            "Genuine zero readings (e.g., 0.00 mm dry or 0.00 nighttime UV) are explicitly distinguished from unavailable values",
        ),
        unsafe_allow_html=True,
    )

    strip_specs = [
        ("Humidity", "%", 1),
        ("Precipitation", "mm", 2),
        ("UV", "UV", 2),
        ("Wind speed", "m/s", 2),
        ("Wind direction", "°", 1),
    ]
    strip_items = []
    for mkey, default_unit, dec in strip_specs:
        entry = forecasts.get(mkey)
        if not entry:
            strip_items.append(
                {
                    "label": METRIC_COLUMN_MAP[mkey]["brief_metric"],
                    "value": "Unavailable",
                    "unit": "",
                    "subtitle": "Missing from snapshot",
                    "model": "—",
                }
            )
            continue

        em = entry.get("metadata") or {}
        val = entry.get("forecast_value")
        unit = entry.get("unit") or default_unit

        if mkey == "Wind direction":
            cmp = em.get("compass_direction") or degrees_to_compass(val)
            val_txt = format_numeric(val, 1)
            unit_txt = f"° {cmp}"
            cur_deg = em.get("current_observed_degrees")
            sub_txt = (
                f"Observed {format_numeric(cur_deg, 0, '°')} {em.get('current_observed_compass', '')}"
                if cur_deg is not None
                else "Observed: Unavailable"
            )
        else:
            val_txt = format_numeric(val, dec)
            unit_txt = unit
            cur_val = em.get("current_observed_value")
            tag = " · dry" if (mkey == "Precipitation" and val == 0.0) else " · night" if (mkey == "UV" and val == 0.0) else ""
            sub_txt = (
                f"Observed {format_numeric(cur_val, dec)} {unit}{tag}"
                if cur_val is not None
                else f"Observed: Unavailable{tag}"
            )

        strip_items.append(
            {
                "label": METRIC_COLUMN_MAP[mkey]["brief_metric"],
                "value": val_txt,
                "unit": unit_txt,
                "subtitle": sub_txt,
                "model": f"{entry.get('model_name', 'N/A')} · {entry.get('selection_status', '')}",
            }
        )
    st.markdown(metric_strip_html(strip_items), unsafe_allow_html=True)
    st.caption(
        "Data provenance: Weather inputs anchor current station measurements (OpenWeather /data/2.5/weather) "
        "to past-hour NWP analysis (Open-Meteo); AQI uses Open-Meteo CAMS atmospheric analysis estimates; "
        "UV and live precipitation probability are model-derived; +24h targets are AgentWeather Phase 3 ML/baseline forecasts."
    )

    # --- 24-Hour Scalar Forecast Outlook Chart ---
    st.plotly_chart(
        build_overview_forecast_comparison_chart(forecasts),
        width="stretch",
    )


# ===========================================================================
# SECTION B — FORECAST ANALYTICS
# ===========================================================================


def render_forecast_analytics(
    ops_bundle: dict[str, Any],
    live_df: pd.DataFrame,
    model_meta: dict[str, Any],
    exp_bundle: dict[str, Any],
    hist_loader_fn: Any,
) -> None:
    forecasts, fc_meta = extract_latest_forecasts(ops_bundle)
    selection = model_meta.get("selection") or {}
    promotion = model_meta.get("promotion") or {}
    live_prov = ops_bundle.get("live_provenance") or {}
    is_legacy_run = bool(fc_meta.get("latest_run_is_legacy_future_origin"))

    live_src_lbl = ops_bundle.get("live_source_label", "Local merged_data.csv")
    live_src_tone = (
        "ok"
        if ops_bundle.get("live_data_source") == "hopsworks"
        else "warn"
        if ops_bundle.get("live_fallback_active")
        else "info"
    )

    st.markdown(
        page_header_html(
            eyebrow="Time-series & model governance",
            title="Forecast analytics",
            description="Inspect recent live observations alongside 24-hour-ahead point forecasts, holdout archive ranges, and verified validation model comparisons.",
            pills=[
                (f"Observations: {live_src_lbl}", live_src_tone),
                ("Precipitation (mm) & rain probability separated", "info"),
                ("Naive persistence baselines transparent", "neutral"),
            ],
        ),
        unsafe_allow_html=True,
    )

    # 1-click segmented metric selector
    short_labels = {
        "AQI": "AQI",
        "Temperature": "Temperature",
        "Humidity": "Humidity",
        "Precipitation": "Precipitation (mm)",
        "Rain probability": "Rain prob (%)",
        "UV": "UV index",
        "Wind speed": "Wind speed",
        "Wind direction": "Wind direction",
    }
    picked = st.segmented_control(
        "Forecast metric",
        options=METRIC_ORDER,
        default="AQI",
        format_func=lambda k: short_labels[k],
        selection_mode="single",
        key="fa_metric_seg",
    )
    selected_metric = picked if picked in METRIC_ORDER else "AQI"

    spec = METRIC_COLUMN_MAP[selected_metric]
    fc_entry = forecasts.get(selected_metric)
    sel_info = selection.get(selected_metric) or {}
    prom_info = promotion.get(selected_metric) or {}

    model_name = sel_info.get("model") or (fc_entry.get("model_name") if fc_entry else "Unavailable")
    status_str = prom_info.get("status") or (fc_entry.get("selection_status") if fc_entry else "Unavailable")
    reg_str = (
        f"{prom_info.get('registry_model')} v{prom_info.get('registry_version')}"
        if prom_info.get("registry_model")
        else f"Baseline (comp: {prom_info.get('registered_comparison_model', 'None')})"
    )

    if fc_entry and fc_entry.get("forecast_value") is not None:
        if selected_metric == "Rain probability":
            fc_disp = format_numeric(float(fc_entry["forecast_value"]) * 100.0, 2, "%")
        elif selected_metric == "Wind direction":
            cmp = (fc_entry.get("metadata") or {}).get("compass_direction", "")
            fc_disp = f"{format_numeric(fc_entry['forecast_value'], 1, '°')} {cmp}"
        else:
            fc_disp = f"{format_numeric(fc_entry['forecast_value'], spec['decimals'])} {fc_entry.get('unit', spec['unit'])}"
    else:
        fc_disp = "Unavailable"

    val_rmse = sel_info.get("validation_RMSE")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected model", str(model_name), help=f"Registry: {reg_str}")
    c2.metric("Selection status", str(status_str))
    c3.metric("Validation RMSE", format_numeric(val_rmse, 4))
    c4.metric("Latest 24h forecast", fc_disp)

    # Contextual single-notice banner (never stacked callout walls)
    if status_str == "RETAIN_BASELINE" or str(model_name).lower().startswith("naive"):
        comp_pred = (fc_entry.get("metadata") or {}).get("comparison_model_prediction") if fc_entry else None
        comp_model = prom_info.get("registered_comparison_model", "comparison_sarimax")
        extra_unit = (
            " Live station/NWP wind speed is in m/s (matching the Naive output), while historical Open-Meteo archive wind_speed_10m is in km/h."
            if selected_metric == "Wind speed"
            else ""
        )
        st.markdown(
            notice_html(
                f"Naive 24-hour persistence retained ({selected_metric})",
                f"No ML candidate beat Naive 24h persistence (ŷ(t+24h) = max(0, x(t))) on validation RMSE ({format_numeric(val_rmse, 4)}). "
                f"Registered comparison model `{comp_model}` is not promoted (comparison prediction: {format_numeric(comp_pred, 4)}).{extra_unit}",
                tone="warn",
            ),
            unsafe_allow_html=True,
        )
    elif selected_metric == "Rain probability":
        st.markdown(
            notice_html(
                "Rain probability vs. precipitation amount",
                "Rain probability predicts the probability of measurable rain (>0.1 mm) 24h ahead using `rain_probability_rf v1` "
                "(beats Naive on validation PR-AUC 0.2083 vs 0.1304 and RMSE 0.2148 vs 0.2718; monsoon threshold 0.15 vs incumbent 0.05; "
                "Naive binary F1 is 0.3057 vs RF 0.3002). Rainfall amount (mm) is tracked separately under Precipitation.",
                tone="info",
            ),
            unsafe_allow_html=True,
        )

    # Primary Live + 24h Forecast Chart
    scale = 100.0 if selected_metric == "Rain probability" else 1.0
    unit_for_live = "%" if selected_metric == "Rain probability" else spec["live_unit"]

    if live_df.empty and not fc_entry:
        st.warning("Historical reference window and latest forecast are both unavailable.")
    else:
        st.plotly_chart(
            build_live_timeseries_with_forecast(
                live_df=live_df,
                live_col=spec["live_col"],
                metric_label=spec["brief_metric"],
                unit=unit_for_live,
                forecast_entry=fc_entry,
                scale_factor=scale,
                live_source_label=live_src_lbl,
                is_legacy_future_origin=is_legacy_run,
            ),
            width="stretch",
        )
        prov_parts = [f"Provenance ({selected_metric}): {METRIC_PROVENANCE_LABELS.get(selected_metric, 'Historical reference data')}."]
        excl_fut = int(live_prov.get("excluded_future_rows_count") or 0)
        excl_post = int(live_prov.get("excluded_post_commit_legacy_rows_count") or 0)
        excl_pre = int(live_prov.get("excluded_pre_fix_legacy_rows_count") or 0)
        if excl_fut > 0 or excl_post > 0 or excl_pre > 0:
            prov_parts.append(
                f"Excluded {excl_fut} future-dated, {excl_post} post-commit legacy, and {excl_pre} pre-fix legacy row(s) from historical reference chart."
            )
        st.caption(" ".join(prov_parts))

    # Optional Historical Archive + Validation Comparison split
    show_hist = st.toggle("Show holdout historical archive context (2025)", value=True, key="fa_show_hist")
    if show_hist:
        hist_file = spec["hist_file"]
        hist_col = spec["hist_col"]
        if selected_metric == "Rain probability":
            aux_df, aux_err = hist_loader_fn("historical_auxiliary_data.csv")
            if aux_err or aux_df.empty:
                st.caption("Optional auxiliary archive (`historical_auxiliary_data.csv`) unavailable.")
            else:
                st.plotly_chart(
                    build_historical_context_chart(
                        aux_df,
                        "precipitation_probability",
                        "Archived auxiliary precipitation probability (Open-Meteo)",
                        "%",
                    ),
                    width="stretch",
                )
                st.caption(
                    "Auxiliary archive `precipitation_probability` has 44.11% leading nulls (2023–Apr 2024) and was excluded "
                    "from Phase 3 training features; the RF classifier predicts binary rain occurrence (>0.1 mm)."
                )
        else:
            hist_df, hist_err = hist_loader_fn(hist_file)
            if hist_err or hist_df.empty:
                st.caption(f"Optional historical dataset (`{hist_file}`) unavailable: {hist_err}")
            else:
                st.plotly_chart(
                    build_historical_context_chart(
                        hist_df,
                        hist_col,
                        spec["brief_metric"],
                        spec["hist_unit"],
                    ),
                    width="stretch",
                )

    val_df = model_meta.get("validation_comparison")
    if isinstance(val_df, pd.DataFrame) and not val_df.empty and "Metric" in val_df.columns:
        sub_val = val_df[val_df["Metric"] == selected_metric]
        if not sub_val.empty:
            st.markdown(
                section_head_html(f"Validation model comparison — {selected_metric}", "Lower RMSE & MAE and higher R² indicate stronger validation performance"),
                unsafe_allow_html=True,
            )
            st.dataframe(sub_val.sort_values("RMSE"), width="stretch", hide_index=True)


# ===========================================================================
# SECTION C — EXPLAINABILITY
# ===========================================================================


def render_explainability(exp_bundle: dict[str, Any]) -> None:
    st.markdown(
        page_header_html(
            eyebrow="Phase 6 explainability · zero retraining",
            title="Model explainability",
            description="Global feature importance, local forecast attributions, and 24-hour LSTM temporal lag profiles from precomputed Phase 6 outputs. Attribution measures model reliance, not physical causation.",
            pills=[
                ("Precomputed read-only artifacts", "info"),
                ("Attribution ≠ causation", "warn"),
            ],
        ),
        unsafe_allow_html=True,
    )

    summary = exp_bundle.get("summary")
    plots = exp_bundle.get("plots") or {}
    tables = exp_bundle.get("tables") or {}

    if not summary:
        st.error(
            f"Phase 6 explainability outputs are unavailable (`{exp_bundle.get('error')}`).",
            icon=":material/error:",
        )
        return

    models = summary.get("models") or {}

    tabs = st.tabs(
        [
            "Overview",
            "AQI LSTM",
            "Temp & Humidity SARIMAX",
            "Rain RF (Saabas)",
            "Wind Direction LSTM",
            "Naive & Limitations",
        ]
    )

    # --- Tab 1: Overview & Provenance ---
    with tabs[0]:
        st.markdown(
            notice_html(
                "Attribution vs. causation",
                summary.get("metadata", {}).get("attribution_vs_causation_notice", ""),
                tone="info",
            ),
            unsafe_allow_html=True,
        )
        if "model_provenance_summary" in tables and not tables["model_provenance_summary"].empty:
            st.markdown(section_head_html("Verified model provenance & explainability methods"), unsafe_allow_html=True)
            st.dataframe(tables["model_provenance_summary"], width="stretch", hide_index=True)
        with st.expander("View high-resolution architecture summary figure", icon=":material/image:", expanded=True):
            _render_png(
                plots.get("01_model_selection_explainability_overview.png"),
                "Verified model provenance & explainability architecture",
            )

    # --- Tab 2: AQI LSTM ---
    with tabs[1]:
        aqi = models.get("AQI")
        if not aqi:
            st.info("AQI LSTM explainability data unavailable.")
        else:
            ver = aqi["verification"]
            last6 = sum(r["share_of_total_pct"] for r in aqi["temporal_lag_attribution"][-6:])
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Method", "Integrated Gradients", help="m=50 trapezoidal + grouped permutation")
            c2.metric("Test RMSE", f"{ver['test_RMSE']:.2f} AQI")
            c3.metric("IG completeness err", f"{ver['ig_global_completeness_mean_abs_err_aqi']:.3f} AQI")
            c4.metric("Last 6h lag share", f"{last6:.1f}%")

            gi = aqi["global_importance"]
            col_a, col_b = st.columns(2, gap="medium")
            with col_a:
                st.plotly_chart(
                    build_horizontal_bar_chart(
                        [r["label"] for r in gi],
                        [r["perm_delta_rmse_mean"] for r in gi],
                        title="Grouped permutation importance",
                        subtitle="Increase in test RMSE when full 24h feature trajectory is permuted (N=1,500)",
                        x_title="Δ Test RMSE (US AQI)",
                        error_x=[r["perm_delta_rmse_std"] for r in gi],
                        color=CYAN,
                    ),
                    width="stretch",
                )
            with col_b:
                st.plotly_chart(
                    build_horizontal_bar_chart(
                        [r["label"] for r in gi],
                        [r["ig_mean_abs_net_24h_aqi"] for r in gi],
                        title="Global Integrated Gradients",
                        subtitle="Mean |24h net attribution| across N=250 test sequences",
                        x_title="Mean |IG| (US AQI)",
                        color=TEAL,
                    ),
                    width="stretch",
                )

            col_c, col_d = st.columns([1.25, 1.0], gap="medium")
            with col_c:
                feat_lbls = [
                    next((r["label"] for r in gi if r["feature"] == f), f)
                    for f in aqi["model_structure"]["features"]
                ]
                st.plotly_chart(
                    build_lstm_heatmap_chart(
                        aqi["temporal_lag_heatmap_24x8"],
                        feat_lbls,
                        title="24-hour temporal lag × feature heatmap",
                        colorbar_title="Mean |IG|",
                    ),
                    width="stretch",
                )
            with col_d:
                st.plotly_chart(
                    build_lstm_lag_profile_chart(
                        aqi["temporal_lag_attribution"],
                        title="24-hour lookback importance profile",
                    ),
                    width="stretch",
                )

            st.markdown(section_head_html("Local Integrated Gradients explanations", "Coral pushes forecast up · Teal pulls forecast down"), unsafe_allow_html=True)
            aqi_cases = aqi["local_explanations"]
            chosen_aqi = st.segmented_control(
                "Episode",
                options=list(range(len(aqi_cases))),
                default=0,
                format_func=lambda i, _c=aqi_cases: f"{_c[i]['label']} ({_c[i]['prediction_aqi']:.1f} AQI)",
                key="xai_aqi_loc",
            )
            lc = aqi_cases[chosen_aqi if chosen_aqi is not None else 0]
            st.caption(
                f"Origin {_fmt_ts(lc['feature_timestamp'])} · Baseline {lc['baseline_prediction_aqi']:.2f} → "
                f"Forecast {lc['prediction_aqi']:.2f} AQI · Actual +24h: {format_numeric(lc['actual_target_24h'], 1, ' AQI')} · "
                f"IG completeness error: {lc['completeness_abs_error_aqi']:.4f} AQI"
            )
            items = lc["contributions_by_feature"]
            st.plotly_chart(
                build_horizontal_bar_chart(
                    [f"{it['label']} ({it['latest_hour_raw_value']:.1f})" for it in items],
                    [it["net_ig_contribution_24h"] for it in items],
                    title=f"Local 24h net IG — {lc['label']}",
                    x_title="Signed IG contribution (US AQI)",
                    signed_colors=True,
                    height=330,
                ),
                width="stretch",
            )
            with st.expander("Static high-resolution AQI figures", icon=":material/image:"):
                _render_png(plots.get("02_aqi_lstm_global_and_temporal.png"), "AQI LSTM global & temporal attribution")
                _render_png(plots.get("03_aqi_lstm_local_explanations.png"), "AQI LSTM local explanations")

    # --- Tab 3: Temperature & Humidity SARIMAX ---
    with tabs[2]:
        sarimax_pick = st.segmented_control(
            "SARIMAX(0,0,0) model",
            options=["Temperature", "Humidity"],
            default="Temperature",
            key="xai_sarimax_pick",
        )
        sarimax_choice = sarimax_pick or "Temperature"
        s_mod = models.get(sarimax_choice)
        if not s_mod:
            st.info(f"{sarimax_choice} SARIMAX explainability data unavailable.")
        else:
            ver = s_mod["verification"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Method", "Exact linear", help="Verified order=(0,0,0) closed-form decomposition")
            c2.metric("Test RMSE / R²", f"{ver['test_RMSE']:.3f} / {ver['test_R2']:.3f}")
            c3.metric("Linear equiv. max err", f"{ver['max_abs_diff_get_forecast_vs_linear_formula']:.1e}")
            c4.metric("Training baseline", f"{ver['baseline_physical']:.2f} {s_mod['unit']}")

            gi = s_mod["global_importance"]
            col_a, col_b = st.columns(2, gap="medium")
            with col_a:
                st.plotly_chart(
                    build_horizontal_bar_chart(
                        [r["label"] for r in gi],
                        [r["effect_per_1sd_physical"] for r in gi],
                        title=f"{sarimax_choice} — standardized linear effect",
                        subtitle=f"Exact physical change per +1 SD of each feature ({s_mod['unit']})",
                        x_title=f"Effect per +1 SD ({s_mod['unit']})",
                        signed_colors=True,
                        height=390,
                    ),
                    width="stretch",
                )
            with col_b:
                st.plotly_chart(
                    build_horizontal_bar_chart(
                        [r["label"] for r in gi],
                        [r["perm_delta_rmse_mean"] for r in gi],
                        title=f"{sarimax_choice} — test permutation importance",
                        subtitle="Increase in test RMSE across 10 permutation repeats",
                        x_title=f"Δ Test RMSE ({s_mod['unit']})",
                        error_x=[r["perm_delta_rmse_std"] for r in gi],
                        color=CYAN,
                        height=390,
                    ),
                    width="stretch",
                )

            st.markdown(section_head_html(f"Exact additive local contributions ({sarimax_choice})"), unsafe_allow_html=True)
            sar_cases = s_mod["local_explanations"]
            sar_unit = s_mod["unit"]
            idx_s = st.segmented_control(
                f"{sarimax_choice} episode",
                options=list(range(len(sar_cases))),
                default=0,
                format_func=lambda i, _c=sar_cases, _u=sar_unit: f"{_c[i]['label']} ({_c[i]['prediction']:.2f} {_u})",
                key=f"xai_sar_{sarimax_choice}",
            )
            lc = sar_cases[idx_s if idx_s is not None else 0]
            st.caption(
                f"Origin {_fmt_ts(lc['feature_timestamp'])} · Baseline {lc['baseline_value']:.2f} → "
                f"Forecast {lc['prediction']:.2f} {s_mod['unit']} · Actual +24h: {format_numeric(lc['actual_target_24h'], 2, ' ' + s_mod['unit'])} · "
                f"Exact completeness error: {lc['completeness_abs_error']:.2e}"
            )
            items = lc["contributions"][:10]
            st.plotly_chart(
                build_horizontal_bar_chart(
                    [f"{it['label']} (val={it['raw_value']:.2f}, z={it['z_score']:+.2f})" for it in items],
                    [it["contribution"] for it in items],
                    title=f"Top 10 exact contributions — {lc['label']}",
                    x_title=f"Contribution ({s_mod['unit']})",
                    signed_colors=True,
                    height=360,
                ),
                width="stretch",
            )
            with st.expander("Static high-resolution SARIMAX figures", icon=":material/image:"):
                _render_png(plots.get("04_sarimax_temperature_humidity_global.png"), "SARIMAX global contributions")
                _render_png(plots.get("05_sarimax_local_waterfalls.png"), "SARIMAX local waterfalls")

    # --- Tab 4: Rain RF (Saabas Tree-Path) ---
    with tabs[3]:
        rf = models.get("Rain probability")
        if not rf:
            st.info("Rain probability RF explainability data unavailable.")
        else:
            st.markdown(
                notice_html(
                    "Method label: Saabas tree-path attribution (NOT exact TreeSHAP)",
                    rf.get("method_caveat", "")
                    + " "
                    + rf.get("selection_reconciliation", {}).get("reason", ""),
                    tone="warn",
                ),
                unsafe_allow_html=True,
            )
            ver = rf["verification"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Test PR-AUC", f"{ver['test_PR_AUC']:.4f}")
            c2.metric("Test prob. RMSE", f"{ver['test_RMSE']:.4f}")
            c3.metric("Saabas completeness err", f"{ver['saabas_max_abs_completeness_error']:.1e}")
            c4.metric("Tree root baseline", f"{ver['saabas_root_baseline_prob']:.3f}", help="0.500 due to class_weight='balanced_subsample'")

            gi = rf["global_importance"][:12]
            gi_saabas = sorted(rf["global_importance"], key=lambda r: r["mean_abs_saabas_tree_path"], reverse=True)[:12]
            col_a, col_b = st.columns(2, gap="medium")
            with col_a:
                st.plotly_chart(
                    build_horizontal_bar_chart(
                        [r["label"] for r in gi],
                        [r["perm_delta_pr_auc_mean"] for r in gi],
                        title="Test permutation importance (Δ PR-AUC)",
                        subtitle="Top 12 features across 5,223 test hours (4.98% rain prevalence)",
                        x_title="Drop in test PR-AUC",
                        error_x=[r["perm_delta_pr_auc_std"] for r in gi],
                        color=CYAN,
                        height=390,
                    ),
                    width="stretch",
                )
            with col_b:
                st.plotly_chart(
                    build_horizontal_bar_chart(
                        [r["label"] for r in gi_saabas],
                        [r["mean_abs_saabas_tree_path"] for r in gi_saabas],
                        title="Global Saabas tree-path attribution",
                        subtitle="Mean |tree-path contribution| (exact single-path decomposition, NOT TreeSHAP)",
                        x_title="Mean |probability contribution|",
                        color=INDIGO,
                        height=390,
                    ),
                    width="stretch",
                )

            st.markdown(section_head_html("Local Saabas tree-path explanations"), unsafe_allow_html=True)
            rf_cases = rf["local_explanations"]
            idx_rf = st.segmented_control(
                "Rain probability episode",
                options=list(range(len(rf_cases))),
                default=0,
                format_func=lambda i, _c=rf_cases: f"{_c[i]['label']} ({_c[i]['predicted_percentage']:.1f}%)",
                key="xai_rf_loc",
            )
            lc = rf_cases[idx_rf if idx_rf is not None else 0]
            st.caption(
                f"{lc['attribution_method_label']} · Root baseline {lc['tree_path_root_baseline_prob']:.3f} → "
                f"Predicted {lc['predicted_probability']:.4f} ({lc['predicted_percentage']:.2f}%) · "
                f"Actual rain (+24h): {lc['actual_rain_24h'] if lc['actual_rain_24h'] is not None else 'Unavailable'}"
            )
            items = lc["contributions"][:10]
            st.plotly_chart(
                build_horizontal_bar_chart(
                    [f"{it['label']} ({it['raw_value']:.2f})" for it in items],
                    [it["tree_path_contribution"] for it in items],
                    title=f"Top 10 Saabas tree-path contributions (NOT TreeSHAP) — {lc['label']}",
                    x_title="Tree-path probability contribution",
                    signed_colors=True,
                    height=360,
                ),
                width="stretch",
            )
            with st.expander("Static high-resolution Rain RF figure", icon=":material/image:"):
                _render_png(plots.get("06_rain_rf_global_and_local.png"), "Rain probability RF explainability")

    # --- Tab 5: Wind Direction LSTM ---
    with tabs[4]:
        wd = models.get("Wind direction")
        if not wd:
            st.info("Wind direction LSTM explainability data unavailable.")
        else:
            ver = wd["verification"]
            last6 = sum(r["share_of_total_pct"] for r in wd["temporal_lag_attribution"][-6:])
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Test circular MAE", f"{ver['test_circular_MAE_deg']:.2f}°")
            c2.metric("Test vector RMSE", f"{ver['test_vector_RMSE']:.4f}")
            c3.metric("IG err (sin / cos)", f"{ver['ig_sin_completeness_mean_abs_err']:.4f} / {ver['ig_cos_completeness_mean_abs_err']:.4f}")
            c4.metric("Last 6h lag share", f"{last6:.1f}%")

            gi = wd["global_importance"][:12]
            gi_mae = sorted(wd["global_importance"], key=lambda r: r["perm_delta_circular_mae_deg"], reverse=True)[:12]
            col_a, col_b = st.columns(2, gap="medium")
            with col_a:
                st.plotly_chart(
                    build_horizontal_bar_chart(
                        [r["label"] for r in gi],
                        [r["mean_angular_shift_deg"] for r in gi],
                        title="Circular angular sensitivity",
                        subtitle="Mean predicted angular displacement (°) when trajectory is permuted",
                        x_title="Mean angular shift (°)",
                        error_x=[r["mean_angular_shift_deg_std"] for r in gi],
                        color=CYAN,
                        height=390,
                    ),
                    width="stretch",
                )
            with col_b:
                st.plotly_chart(
                    build_horizontal_bar_chart(
                        [r["label"] for r in gi_mae],
                        [r["perm_delta_circular_mae_deg"] for r in gi_mae],
                        title="Circular accuracy degradation (Δ MAE)",
                        subtitle="Increase in circular angular error (°) when trajectory is permuted",
                        x_title="Δ Circular MAE (°)",
                        error_x=[r["perm_delta_circular_mae_deg_std"] for r in gi_mae],
                        color=AMBER,
                        height=390,
                    ),
                    width="stretch",
                )

            st.plotly_chart(
                build_lstm_lag_profile_chart(
                    wd["temporal_lag_attribution"],
                    title="Wind direction LSTM — 24-hour temporal lookback profile",
                ),
                width="stretch",
            )

            st.markdown(section_head_html("Local sin(θ) & cos(θ) Integrated Gradients"), unsafe_allow_html=True)
            wd_cases = wd["local_explanations"]
            idx_wd = st.segmented_control(
                "Wind regime",
                options=list(range(len(wd_cases))),
                default=0,
                format_func=lambda i, _c=wd_cases: f"{_c[i]['label']} ({_c[i]['predicted_degrees']:.0f}° {_c[i]['predicted_compass']})",
                key="xai_wd_loc",
            )
            lc = wd_cases[idx_wd if idx_wd is not None else 0]
            st.caption(
                f"Origin {_fmt_ts(lc['feature_timestamp'])} · Baseline {lc['baseline_degrees']:.0f}° ({lc['baseline_compass']}) → "
                f"Forecast {lc['predicted_degrees']:.1f}° ({lc['predicted_compass']}) · "
                f"Actual +24h: {format_numeric(lc['actual_degrees_24h'], 1, '°')} ({lc['actual_compass_24h'] or 'Unavailable'})"
            )
            items = lc["contributions_by_feature"][:8]
            col_s, col_c = st.columns(2, gap="medium")
            with col_s:
                st.plotly_chart(
                    build_horizontal_bar_chart(
                        [it["label"] for it in items],
                        [it["net_ig_sin_24h"] for it in items],
                        title="sin(θ) head — signed 24h net IG",
                        x_title="Net IG (sin units)",
                        signed_colors=True,
                        height=320,
                    ),
                    width="stretch",
                )
            with col_c:
                st.plotly_chart(
                    build_horizontal_bar_chart(
                        [it["label"] for it in items],
                        [it["net_ig_cos_24h"] for it in items],
                        title="cos(θ) head — signed 24h net IG",
                        x_title="Net IG (cos units)",
                        signed_colors=True,
                        height=320,
                    ),
                    width="stretch",
                )
            with st.expander("Static high-resolution Wind Direction figures", icon=":material/image:"):
                _render_png(plots.get("07_wind_direction_lstm_global_and_temporal.png"), "Wind direction global & temporal")
                _render_png(plots.get("08_wind_direction_lstm_local_explanations.png"), "Wind direction local IG")

    # --- Tab 6: Naive Baselines & Limitations ---
    with tabs[5]:
        st.markdown(
            section_head_html(
                "Naive 24-hour persistence transparency",
                "Precipitation (mm), UV index, and wind speed retain exact lag-0 persistence (100% weight on current observation)",
            ),
            unsafe_allow_html=True,
        )
        if "naive_baseline_transparency" in tables and not tables["naive_baseline_transparency"].empty:
            st.dataframe(tables["naive_baseline_transparency"], width="stretch", hide_index=True)
        _render_png(
            plots.get("09_naive_persistence_baselines.png"),
            "Validation RMSE justification for retaining Naive persistence baselines",
        )

        st.markdown(
            section_head_html("Technical limitations & operational diagnostics", "Documented transparently without modifying Phase 1–5 code"),
            unsafe_allow_html=True,
        )
        lims = summary.get("limitations") or []
        l_col1, l_col2 = st.columns(2, gap="medium")
        for idx, lim in enumerate(lims):
            target_col = l_col1 if idx % 2 == 0 else l_col2
            parts = lim.split(":", 1)
            head = parts[0].strip() if len(parts) == 2 else f"Limitation {idx + 1}"
            body = parts[1].strip() if len(parts) == 2 else lim
            target_col.markdown(notice_html(head, body, tone="warn" if idx in (1, 3) else "info"), unsafe_allow_html=True)


# ===========================================================================
# SECTION D — EDA
# ===========================================================================


def render_eda(eda_bundle: dict[str, Any]) -> None:
    st.markdown(
        page_header_html(
            eyebrow="2023–2025 Karachi archive · 26,304 hourly records",
            title="Exploratory data analysis",
            description="Precomputed Phase 6 statistical audit and all ten verified visualizations across six read-only historical datasets — with zero silent imputation or outlier removal.",
            pills=[
                ("10 verified plots", "ok"),
                ("Training-only correlations", "info"),
                ("24h purged split", "neutral"),
            ],
        ),
        unsafe_allow_html=True,
    )

    summary = eda_bundle.get("summary")
    plots = eda_bundle.get("plots") or {}

    if not summary:
        st.error(f"Phase 6 EDA summary unavailable (`{eda_bundle.get('error')}`).", icon=":material/error:")
        return

    aux_miss = summary.get("auxiliary_precipitation_probability_missingness") or {}
    split_info = summary.get("train_test_split_integrity") or {}

    # Scannable Top Summary Strip
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Archive span", "3 full years", help="2023-01-01 to 2025-12-31 (26,304 hourly rows)")
    c2.metric("Complete datasets", "5 of 6", help="Only historical_auxiliary_data.csv has missing values")
    c3.metric("Aux. precip-prob nulls", f"{aux_miss.get('null_pct', 0):.2f}%", help="Leading contiguous gap before Apr 2024")
    c4.metric("Train/test purge gap", f"{split_info.get('purged_hourly_rows', 0)} hours", help="Zero target leakage across 24h horizon")

    tabs = st.tabs(
        [
            "Missing values & integrity",
            "Distributions & outliers",
            "Time series & seasonality",
            "Correlations & split integrity",
        ]
    )

    # --- Tab 1: Missing Values & Dataset Integrity ---
    with tabs[0]:
        dq = summary.get("datasets_quality") or {}
        dq_rows = [
            {
                "Dataset": fname,
                "Rows": info.get("rows"),
                "Cols": info.get("columns"),
                "Start": _fmt_ts((info.get("timestamp_audit") or {}).get("start")),
                "End": _fmt_ts((info.get("timestamp_audit") or {}).get("end")),
                "Duplicates": info.get("duplicate_rows"),
                "Missing slots": (info.get("timestamp_audit") or {}).get("missing_hourly_slots_in_span"),
                "Missing cells": info.get("total_missing_cells"),
            }
            for fname, info in dq.items()
        ]
        st.dataframe(pd.DataFrame(dq_rows), width="stretch", hide_index=True)

        if aux_miss:
            st.markdown(
                notice_html(
                    "Missingness isolated to historical_auxiliary_data.csv::precipitation_probability",
                    f"{aux_miss.get('null_rows'):,} of {aux_miss.get('total_rows'):,} rows ({aux_miss.get('null_pct')}%) are null, "
                    f"driven by {aux_miss.get('leading_contiguous_null_rows'):,} contiguous leading hours prior to "
                    f"{aux_miss.get('first_non_null_timestamp')}. All five core datasets have 0 missing cells.",
                    tone="info",
                ),
                unsafe_allow_html=True,
            )
        _render_png(
            plots.get("01_missing_values_overview.png"),
            "Plot 01 — Dataset missing-cell audit & monthly precipitation_probability missingness",
        )

    # --- Tab 2: Distributions & Outliers ---
    with tabs[1]:
        obs = summary.get("observed_metrics_statistics") or {}
        stat_rows = [
            {
                "Metric": metric,
                "Valid N": st_info.get("valid_count"),
                "Mean": round(st_info["mean"], 3) if st_info.get("mean") is not None else None,
                "Std": round(st_info["std"], 3) if st_info.get("std") is not None else None,
                "Median": st_info.get("median"),
                "P95": round(st_info["p95"], 2) if st_info.get("p95") is not None else None,
                "Max": st_info.get("max"),
                "Zero %": st_info.get("zero_pct"),
                "Tukey IQR outliers": st_info.get("tukey_iqr_outlier_count"),
                "Mod. Z (>3.5)": st_info.get("modified_z_outlier_count"),
            }
            for metric, st_info in obs.items()
        ]
        st.dataframe(pd.DataFrame(stat_rows), width="stretch", hide_index=True)
        st.caption(
            "UV Index note: Observed MAD is 0.05 (non-zero), so global Modified Z-score is mathematically defined "
            "(11,803 / 44.87%), but heavily skewed by the mixed day/night distribution (49.16% nighttime zeros) and "
            "should not be interpreted as an anomaly count. Tukey IQR flags 0 UV outliers."
        )
        p_col1, p_col2 = st.columns(2, gap="medium")
        with p_col1:
            _render_png(plots.get("02_distributions_histograms.png"), "Plot 02 — Distribution histograms")
        with p_col2:
            _render_png(plots.get("03_boxplots_outliers.png"), "Plot 03 — Boxplots & Tukey 1.5×IQR fences")

    # --- Tab 3: Time Series & Seasonality (Plots 04–08 in clean 2-col grid) ---
    with tabs[2]:
        r1a, r1b = st.columns(2, gap="medium")
        with r1a:
            _render_png(plots.get("04_timeseries_air_quality.png"), "Plot 04 — 2023–2025 air quality time series")
        with r1b:
            _render_png(plots.get("05_timeseries_weather_core.png"), "Plot 05 — 2023–2025 core weather time series")

        r2a, r2b = st.columns(2, gap="medium")
        with r2a:
            _render_png(plots.get("06_timeseries_precip_uv_rainprob.png"), "Plot 06 — Precipitation, UV & rain probability archive")
        with r2b:
            _render_png(plots.get("07_seasonal_diurnal_patterns.png"), "Plot 07 — Monthly seasonality & 24-hour diurnal cycles")

        st.markdown(section_head_html("Circular wind direction regimes", "Computed with circular trigonometry (sin/cos & resultant length R̄)"), unsafe_allow_html=True)
        wd_circ = summary.get("wind_direction_circular_statistics") or {}
        wc_left, wc_right = st.columns([1.0, 1.35], gap="medium")
        with wc_left:
            if wd_circ:
                circ_rows = [
                    {
                        "Regime": k,
                        "Hours": v.get("valid_count"),
                        "Mean (°)": v.get("circular_mean_deg"),
                        "Compass": v.get("circular_mean_compass"),
                        "R̄": v.get("mean_resultant_length_R"),
                        "Std (°)": v.get("circular_std_deg"),
                    }
                    for k, v in wd_circ.items()
                ]
                st.dataframe(pd.DataFrame(circ_rows), width="stretch", hide_index=True)
                st.caption(
                    "Summer/monsoon flow (May–Sep) is tightly concentrated onto W/SW Arabian Sea winds (88%, R̄ = 0.85), "
                    "while winter (Nov–Feb) splits bimodally between NE/N continental air and W/NW sea breeze."
                )
        with wc_right:
            _render_png(plots.get("08_wind_direction_circular_rose.png"), "Plot 08 — Circular polar wind roses")

    # --- Tab 4: Correlations & Split Integrity (Plots 09–10) ---
    with tabs[3]:
        corrs = summary.get("notable_training_correlations_abs_ge_0_30") or []
        if corrs:
            st.markdown(
                section_head_html(
                    "Strongest training-split feature associations (|r| or |ρ| ≥ 0.30)",
                    "Computed strictly on training observations (excluding 24h targets) to prevent leakage",
                ),
                unsafe_allow_html=True,
            )
            st.dataframe(pd.DataFrame(corrs).head(12), width="stretch", hide_index=True)

        c_col1, c_col2 = st.columns(2, gap="medium")
        with c_col1:
            _render_png(plots.get("09_correlation_heatmap.png"), "Plot 09 — Training-only Pearson & Spearman heatmaps")
        with c_col2:
            _render_png(plots.get("10_train_test_split_integrity.png"), "Plot 10 — Chronological split, 24h purge gap & rain class balance")


# ===========================================================================
# SECTION E — AGENT ACTIVITY
# ===========================================================================


def render_agent_activity(ops_bundle: dict[str, Any]) -> None:
    state = ops_bundle.get("shared_state") or {}
    ledger = ops_bundle.get("forecast_ledger") or []
    calls = ops_bundle.get("agent_call_log") or []
    failures = ops_bundle.get("agent_failure_log") or []
    warnings = ops_bundle.get("warnings") or {}

    source_lbl = ops_bundle.get("source_label", "Local JSONL snapshot")
    source_tone = (
        "ok"
        if ops_bundle.get("data_source") == "hopsworks"
        else "warn"
        if ops_bundle.get("fallback_active")
        else "info"
    )

    st.markdown(
        page_header_html(
            eyebrow="Phase 4 LangGraph telemetry · read-only",
            title="Agent activity & forecast ledger",
            description="Operational execution status across the LangGraph agents, LLM call and fallback logs, hazard alerts, and persisted forecast ledger entries.",
            pills=[
                (f"Source: {source_lbl}", source_tone),
                (f"Latest run: {state.get('run_id') or 'Unavailable'}", "info"),
                (f"Type: {state.get('run_type') or 'Unavailable'}", "neutral"),
                (f"Logged: {_fmt_ts(state.get('run_timestamp'))}", "neutral"),
            ],
        ),
        unsafe_allow_html=True,
    )

    if warnings:
        for k, msg in warnings.items():
            st.warning(f"Optional log notice ({k}): {msg}", icon=":material/warning:")

    unique_runs = len({r.get("run_id") for r in ledger if r.get("run_id")})
    success_calls = sum(1 for c in calls if str(c.get("status", "")).upper() == "SUCCESS")
    alerts = state.get("alerts")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Ledger forecasts", f"{len(ledger):,}")
    c2.metric("Recorded runs", f"{unique_runs:,}")
    c3.metric("Logged LLM calls", f"{len(calls):,}")
    c4.metric("Fallback / failed calls", f"{len(failures):,}", help=f"Pure LLM successes: {success_calls}")
    c5.metric("Active alerts", "Unavailable" if alerts is None else f"{len(alerts):,}")

    # Visual 4-Node LangGraph Execution Pipeline Strip
    node_statuses = state.get("node_statuses") or {}
    if node_statuses:
        st.markdown(section_head_html("Latest LangGraph execution flow", "Sequential agent states recorded in shared_state.json"), unsafe_allow_html=True)
        ordered_nodes = [
            ("Stage 1", "Forecast Agent", node_statuses.get("forecast_agent", "Unavailable")),
            ("Stage 2", "Alert Agent", node_statuses.get("alert_agent", "Unavailable")),
            ("Stage 3", "Drift Agent", node_statuses.get("drift_agent", "Unavailable")),
            ("Stage 4", "Weather Report Agent", node_statuses.get("weather_report_agent", "Unavailable")),
        ]
        st.markdown(
            pipeline_nodes_html([(st_l, n, st_v, _status_tone(st_v)) for st_l, n, st_v in ordered_nodes]),
            unsafe_allow_html=True,
        )

    # Interactive Execution Timeline Chart
    if ledger or calls:
        st.plotly_chart(build_agent_activity_timeline_chart(ledger, calls), width="stretch")

    # Alerts & LLM Logs Tabs
    alerts_tab_label = "Alerts (unavailable)" if alerts is None else f"Alerts ({len(alerts)})"
    t_calls, t_ledger, t_alerts = st.tabs(
        [
            f"LLM & fallback logs ({len(calls)})",
            f"Forecast ledger ({len(ledger)})",
            alerts_tab_label,
        ]
    )

    with t_calls:
        if not calls and not failures:
            st.info("`agent_call_log.jsonl` and `agent_failure_log.jsonl` are empty or unavailable.")
        else:
            log_view = st.segmented_control(
                "Log filter",
                options=["All calls", "Failed / fallback only"],
                default="All calls",
                key="aa_call_filter",
            )
            active_records = failures if log_view == "Failed / fallback only" else calls
            if not active_records:
                st.info("No records match this filter.")
            else:
                summary_rows = [
                    {
                        "Timestamp": _fmt_ts(r.get("timestamp")),
                        "Run ID": r.get("run_id"),
                        "Agent": r.get("agent_name"),
                        "Status": r.get("status"),
                        "Model": r.get("model"),
                        "Latency (ms)": r.get("latency_ms"),
                        "Error / fallback reason": r.get("error"),
                    }
                    for r in reversed(active_records)
                ]
                st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

                idx = st.selectbox(
                    "Inspect recorded prompt & response",
                    options=range(len(active_records)),
                    format_func=lambda i: (
                        f"{_fmt_ts(active_records[-(i + 1)].get('timestamp'))} · "
                        f"{active_records[-(i + 1)].get('agent_name')} [{active_records[-(i + 1)].get('status')}]"
                    ),
                    key="aa_inspect_call",
                )
                rec = active_records[-(idx + 1)]
                r_col, p_col = st.columns(2, gap="medium")
                with r_col:
                    st.caption("Recorded response")
                    st.code(str(rec.get("response") or ""), language="text")
                with p_col:
                    st.caption("Recorded prompt")
                    st.code(str(rec.get("prompt") or ""), language="text")

    with t_ledger:
        if not ledger:
            st.info("`forecast_ledger.jsonl` is empty or unavailable.")
        else:
            fl_df = pd.DataFrame(
                [
                    {
                        "Run ID": r.get("run_id"),
                        "Metric": r.get("metric"),
                        "Forecast": r.get("forecast_value"),
                        "Unit": r.get("unit"),
                        "Origin (t)": _fmt_ts(r.get("feature_timestamp")),
                        "Target (+24h)": _fmt_ts(r.get("target_timestamp")),
                        "Model": f"{r.get('model_name')} v{r.get('model_version')}",
                        "Status": r.get("selection_status"),
                    }
                    for r in reversed(ledger)
                ]
            )
            f1, f2 = st.columns(2)
            run_opts = ["All runs"] + list(dict.fromkeys(fl_df["Run ID"].dropna().tolist()))
            metric_opts = ["All metrics"] + sorted(fl_df["Metric"].dropna().unique().tolist())
            sel_run = f1.selectbox("Filter by run ID", run_opts, key="aa_fl_run")
            sel_m = f2.selectbox("Filter by metric", metric_opts, key="aa_fl_metric")

            filt = fl_df.copy()
            if sel_run != "All runs":
                filt = filt[filt["Run ID"] == sel_run]
            if sel_m != "All metrics":
                filt = filt[filt["Metric"] == sel_m]

            st.dataframe(filt, width="stretch", hide_index=True)

    with t_alerts:
        if alerts is None:
            st.markdown(
                notice_html(
                    "Alerts unavailable from remote Feature Groups",
                    "Hopsworks Feature Groups store forecast_ledger, agent_call_log, and drift_log. Alert lists are only stored in local phase4_storage/shared_state.json and are never fabricated.",
                    tone="info",
                ),
                unsafe_allow_html=True,
            )
        elif alerts:
            st.dataframe(pd.DataFrame(alerts), width="stretch", hide_index=True)
        else:
            st.markdown(
                notice_html(
                    "No active hazard alerts recorded",
                    "shared_state.json records `alerts: []` and `new_alerts_triggered: false` for the latest operational run.",
                    tone="ok",
                ),
                unsafe_allow_html=True,
            )


# ===========================================================================
# SECTION F — DRIFT MONITORING
# ===========================================================================


def render_drift_monitoring(ops_bundle: dict[str, Any]) -> None:
    state = ops_bundle.get("shared_state") or {}
    drift_records = ops_bundle.get("drift_log") or []
    drift_df = flatten_drift_records(drift_records)

    source_lbl = ops_bundle.get("source_label", "Local JSONL snapshot")
    source_tone = (
        "ok"
        if ops_bundle.get("data_source") == "hopsworks"
        else "warn"
        if ops_bundle.get("fallback_active")
        else "info"
    )
    drift_origin_name = (
        "Hopsworks `drift_log` v1"
        if ops_bundle.get("data_source") == "hopsworks"
        else "phase4_storage/drift_log.jsonl"
    )

    st.markdown(
        page_header_html(
            eyebrow="Statistical & model monitoring · read-only",
            title="Drift monitoring",
            description=f"Recorded data-drift and model-drift checks from {drift_origin_name}. Strictly read-only — never executes live drift detection or modifies stored logs.",
            pills=[
                (f"Source: {source_lbl}", source_tone),
                ("Recorded telemetry only", "info"),
                ("Dual-threshold data drift", "neutral"),
            ],
        ),
        unsafe_allow_html=True,
    )

    if drift_df.empty:
        st.markdown(
            notice_html(
                "No drift logs available",
                "phase4_storage/drift_log.jsonl is missing or empty. No recorded drift events can be displayed.",
                tone="info",
            ),
            unsafe_allow_html=True,
        )
        return

    triggered_count = int(drift_df["drift_detected"].sum())
    unique_runs = list(dict.fromkeys(drift_df["run_id"].dropna().tolist()))
    latest_run_id = unique_runs[-1]
    latest_df = drift_df[drift_df["run_id"] == latest_run_id].copy()

    latest_data = latest_df[latest_df["drift_type"] == "data_drift"].copy()
    latest_model = latest_df[latest_df["drift_type"] == "model_drift"].copy()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Triggered drift events", f"{triggered_count}", help="Entries with drift_detected == True across all logged runs")
    c2.metric("Recorded checks", f"{len(drift_df):,}", help=f"Across {len(unique_runs)} logged pipeline run(s)")
    c3.metric("Latest run drift_detected", "Unavailable" if state.get("drift_detected") is None else str(state.get("drift_detected")))
    c4.metric("Shared state retrain_triggered", "Unavailable" if state.get("retrain_triggered") is None else str(state.get("retrain_triggered")))

    st.markdown(
        notice_html(
            "Recorded events vs. non-triggered checks",
            f"Displaying recorded entries from latest run `{latest_run_id}` ({_fmt_ts(latest_df['timestamp'].iloc[-1])}). "
            f"Data drift triggers only when BOTH KS statistic > 0.35 (p < 0.01) AND mean |z-score shift| ≥ 2.50. "
            f"Model drift remains `insufficient_observations` (`score = Unavailable`, NOT zero) until ≥ 3 verified 24h actuals exist.",
            tone="ok" if triggered_count == 0 else "error",
        ),
        unsafe_allow_html=True,
    )

    t_data, t_model, t_hist = st.tabs(
        [
            f"Data drift checks ({len(latest_data)})",
            f"Model drift checks ({len(latest_model)})",
            f"Recorded log history ({len(drift_df)})",
        ]
    )

    with t_data:
        if latest_data.empty:
            st.info("No data_drift entries recorded for the latest run.")
        else:
            st.plotly_chart(build_drift_ks_zscore_chart(latest_data), width="stretch")
            dd_display = latest_data[
                [
                    "metric",
                    "status",
                    "ks_statistic",
                    "ks_pvalue",
                    "mean_zscore_shift",
                    "live_mean",
                    "reference_mean",
                    "drift_detected",
                    "action_taken",
                ]
            ].sort_values("ks_statistic", ascending=False)
            st.dataframe(dd_display, width="stretch", hide_index=True)

            if "wind_speed_10m" in latest_data["metric"].values:
                ws_row = latest_data[latest_data["metric"] == "wind_speed_10m"].iloc[0]
                if pd.notna(ws_row["live_mean"]) and float(ws_row["live_mean"]) < 7.0:
                    st.caption(
                        f"Diagnostic note: This pre-fix recorded run shows `wind_speed_10m` KS={ws_row['ks_statistic']:.4f} "
                        f"(live mean {ws_row['live_mean']:.2f} vs. reference {ws_row['reference_mean']:.2f}) from before "
                        "the Phase 4 m/s → km/h feature-adapter unit fix. Subsequent runs compare both distributions in km/h."
                    )

    with t_model:
        if latest_model.empty:
            st.info("No model_drift entries recorded for the latest run.")
        else:
            md_cols = [
                "metric",
                "status",
                "score",
                "threshold",
                "matched_observations",
                "min_required_observations",
                "validation_rmse_baseline",
                "drift_detected",
                "action_taken",
            ]
            if "actual_verification_class" in latest_model.columns and latest_model["actual_verification_class"].notna().any():
                md_cols.insert(2, "actual_verification_class")
            md_display = latest_model[md_cols].copy()
            md_display["score"] = [
                "N/A (no ground UV sensor)"
                if str(st_v) == "no_verified_ground_actuals"
                else ("Unavailable (awaiting actuals)" if pd.isna(sc_v) else f"{float(sc_v):.4f}")
                for sc_v, st_v in zip(md_display["score"], md_display["status"])
            ]
            st.dataframe(md_display, width="stretch", hide_index=True)
            st.caption(
                "Evaluation provenance: Weather metrics are evaluated against station-anchored NWP reference data; "
                "AQI uses Open-Meteo CAMS analysis proxy; UV is radiative model output with no ground sensor (`no_verified_ground_actuals`). "
                "Legacy future-origin forecast runs are excluded from RMSE scoring."
            )

    with t_hist:
        f1, f2 = st.columns(2)
        sel_run = f1.selectbox("Filter by run ID", ["All runs"] + list(reversed(unique_runs)), key="dm_run")
        sel_type = f2.selectbox("Filter by drift type", ["All types", "data_drift", "model_drift"], key="dm_type")
        hist_view = drift_df.copy()
        if sel_run != "All runs":
            hist_view = hist_view[hist_view["run_id"] == sel_run]
        if sel_type != "All types":
            hist_view = hist_view[hist_view["drift_type"] == sel_type]
        show_cols = [
            "timestamp",
            "run_id",
            "drift_type",
            "metric",
            "score",
            "threshold",
            "drift_detected",
            "status",
            "action_taken",
        ]
        st.dataframe(hist_view[show_cols].iloc[::-1], width="stretch", hide_index=True)
