"""
Refined dark-themed interactive Plotly visualization builders for the AgentWeather Phase 6 Dashboard.

Design standards:
- Restrained charcoal-navy canvas integration with ultra-subtle gridlines (9% alpha)
- Cohesive cyan/teal primary accents with sparse semantic amber/coral signals
- Clear forecast-origin boundaries, readable top-right horizontal legends, rich hover tooltips
- Responsive autosize margins tuned for desktop and narrow viewports
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BG_PAPER = "rgba(13, 22, 40, 0)"
BG_PLOT = "rgba(13, 22, 40, 0.48)"
GRID_COLOR = "rgba(148, 163, 184, 0.09)"
AXIS_LINE = "rgba(148, 163, 184, 0.18)"
TEXT_COLOR = "#E6EDF7"
MUTED_COLOR = "#8CA0BC"

CYAN = "#38BDF8"
TEAL = "#14B8A6"
AMBER = "#F59E0B"
CORAL = "#F87171"
GREEN = "#34D399"
SLATE = "#64748B"
INDIGO = "#818CF8"


def _apply_saas_layout(
    fig: go.Figure,
    title: str = "",
    subtitle: str = "",
    height: int = 360,
    hovermode: str = "closest",
) -> go.Figure:
    title_text = title
    if subtitle:
        title_text = f"{title}<br><span style='font-size:11px;color:{MUTED_COLOR};font-weight:400;'>{subtitle}</span>"

    fig.update_layout(
        title=dict(
            text=title_text,
            font=dict(size=13.5, color=TEXT_COLOR, family="Inter, sans-serif"),
            x=0.01,
            xanchor="left",
            y=0.96,
        ),
        height=height,
        autosize=True,
        paper_bgcolor=BG_PAPER,
        plot_bgcolor=BG_PLOT,
        font=dict(family="Inter, -apple-system, sans-serif", color=MUTED_COLOR, size=11.5),
        margin=dict(l=46, r=20, t=60 if subtitle else 46, b=42),
        hovermode=hovermode,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0,
            font=dict(size=11, color=TEXT_COLOR),
        ),
        hoverlabel=dict(
            bgcolor="#0D1628",
            bordercolor="rgba(56, 189, 248, 0.45)",
            font=dict(color=TEXT_COLOR, size=11.5, family="Inter, sans-serif"),
        ),
    )
    fig.update_xaxes(
        gridcolor=GRID_COLOR,
        linecolor=AXIS_LINE,
        zerolinecolor=GRID_COLOR,
        tickfont=dict(color=MUTED_COLOR, size=10.5),
        title_font=dict(color=MUTED_COLOR, size=11),
    )
    fig.update_yaxes(
        gridcolor=GRID_COLOR,
        linecolor=AXIS_LINE,
        zerolinecolor=GRID_COLOR,
        tickfont=dict(color=MUTED_COLOR, size=10.5),
        title_font=dict(color=MUTED_COLOR, size=11),
    )
    return fig


def build_overview_forecast_comparison_chart(forecasts: dict[str, dict[str, Any]]) -> go.Figure:
    """
    24-hour forecast vs. current observation across scalar metrics.
    Bars are normalized to a clean 0–100% operating scale while displaying exact physical
    units directly on labels and hover tooltips.
    """
    specs = [
        ("AQI", "US AQI", 300.0, "AQI"),
        ("Temperature", "Temp", 45.0, "°C"),
        ("Humidity", "Humidity", 100.0, "%"),
        ("Precipitation", "Precip", 15.0, "mm"),
        ("Rain probability", "Rain prob", 100.0, "%"),
        ("UV", "UV index", 11.0, "UV"),
        ("Wind speed", "Wind spd", 20.0, "m/s"),
    ]
    labels, cur_pct, fc_pct, cur_txt, fc_txt, delta_txt = [], [], [], [], [], []
    for key, lbl, ref_max, unit in specs:
        entry = forecasts.get(key)
        if not entry:
            continue
        meta = entry.get("metadata") or {}
        fc_val = entry.get("forecast_value")
        if key == "Rain probability":
            fc_num = float(fc_val) * 100.0 if fc_val is not None else np.nan
            cur_num = (
                float(meta["naive_24h_rain_occurrence"]) * 100.0
                if meta.get("naive_24h_rain_occurrence") is not None
                else np.nan
            )
        else:
            fc_num = float(fc_val) if fc_val is not None else np.nan
            cur_num = (
                float(meta["current_observed_value"])
                if meta.get("current_observed_value") is not None
                else np.nan
            )

        labels.append(lbl)
        cur_pct.append(min(100.0, max(0.0, (cur_num / ref_max) * 100.0)) if np.isfinite(cur_num) else 0.0)
        fc_pct.append(min(100.0, max(0.0, (fc_num / ref_max) * 100.0)) if np.isfinite(fc_num) else 0.0)
        cur_txt.append(f"{cur_num:.1f} {unit}" if np.isfinite(cur_num) else "N/A")
        fc_txt.append(f"{fc_num:.1f} {unit}" if np.isfinite(fc_num) else "N/A")
        if np.isfinite(cur_num) and np.isfinite(fc_num):
            diff = fc_num - cur_num
            delta_txt.append(f"{diff:+.2f} {unit}")
        else:
            delta_txt.append("Unavailable")

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Observed (t)",
            x=labels,
            y=cur_pct,
            customdata=list(zip(cur_txt, delta_txt)),
            marker_color="rgba(100, 116, 139, 0.45)",
            marker_line=dict(color="rgba(148, 163, 184, 0.35)", width=1),
            hovertemplate="<b>%{x}</b><br>Observed: %{customdata[0]}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="24h forecast (t + 24h)",
            x=labels,
            y=fc_pct,
            text=fc_txt,
            textposition="outside",
            textfont=dict(size=10.5, color=TEXT_COLOR),
            customdata=list(zip(fc_txt, delta_txt)),
            marker_color=CYAN,
            hovertemplate="<b>%{x}</b><br>24h forecast: %{customdata[0]}<br>Change: %{customdata[1]}<extra></extra>",
        )
    )
    fig.update_layout(
        barmode="group",
        bargap=0.26,
        bargroupgap=0.10,
        yaxis=dict(title="Operating scale (%)", range=[0, 116], showgrid=True),
    )
    return _apply_saas_layout(
        fig,
        title="24-hour forecast vs. latest observation",
        subtitle="Bars scaled to each metric's reference range; labels and tooltips show exact physical units",
        height=350,
    )


def build_wind_compass_chart(
    current_deg: float | None,
    forecast_deg: float | None,
    forecast_compass: str = "",
) -> go.Figure:
    """Refined polar radar compass comparing current observed vs. 24h LSTM wind vector."""
    fig = go.Figure()
    if current_deg is not None and np.isfinite(current_deg):
        fig.add_trace(
            go.Scatterpolar(
                r=[0, 0.82],
                theta=[current_deg, current_deg],
                mode="lines+markers",
                name=f"Observed ({current_deg:.0f}°)",
                line=dict(color=SLATE, width=2.5, dash="dot"),
                marker=dict(size=[4, 9], color=MUTED_COLOR),
                hovertemplate=f"Observed: {current_deg:.1f}°<extra></extra>",
            )
        )
    if forecast_deg is not None and np.isfinite(forecast_deg):
        fig.add_trace(
            go.Scatterpolar(
                r=[0, 0.98],
                theta=[forecast_deg, forecast_deg],
                mode="lines+markers",
                name=f"24h ({forecast_deg:.1f}° {forecast_compass})",
                line=dict(color=CYAN, width=3.5),
                marker=dict(size=[5, 11], color=CYAN, line=dict(color="#070D19", width=1.5)),
                hovertemplate=f"24h LSTM forecast: {forecast_deg:.1f}° ({forecast_compass})<extra></extra>",
            )
        )

    fig.update_layout(
        polar=dict(
            bgcolor="rgba(13, 22, 40, 0.65)",
            angularaxis=dict(
                direction="clockwise",
                rotation=90,
                tickmode="array",
                tickvals=[0, 45, 90, 135, 180, 225, 270, 315],
                ticktext=["N", "NE", "E", "SE", "S", "SW", "W", "NW"],
                tickfont=dict(size=10.5, color=TEXT_COLOR),
                gridcolor=GRID_COLOR,
                linecolor=AXIS_LINE,
            ),
            radialaxis=dict(
                visible=True,
                showticklabels=False,
                ticks="",
                range=[0, 1.12],
                tickvals=[0.35, 0.70, 1.0],
                gridcolor=GRID_COLOR,
                linecolor="rgba(0,0,0,0)",
            ),
        ),
    )
    fig = _apply_saas_layout(
        fig,
        title="Wind direction radar",
        subtitle="Circular 24h vector (LSTM sin/cos heads)",
        height=350,
    )
    fig.update_layout(
        legend=dict(orientation="h", y=-0.12, x=0.5, xanchor="center", yanchor="top"),
        margin=dict(l=28, r=28, t=58, b=46),
    )
    return fig


MAX_ORIGIN_ALIGNMENT_HOURS = 2.0
MAX_TIMELINE_GAP_HOURS = 48.0


def _extract_origin_anchor_value(
    forecast_entry: dict[str, Any] | None,
    scale_factor: float = 1.0,
) -> float | None:
    """
    Extract the authoritative observed value at forecast origin `t` from
    `forecast_entry["metadata"]`, supporting both standard metrics
    (`current_observed_value`) and Wind direction (`current_observed_degrees`).
    """
    if not isinstance(forecast_entry, dict):
        return None
    meta = forecast_entry.get("metadata")
    if not isinstance(meta, dict):
        return None

    for key in ("current_observed_value", "current_observed_degrees"):
        raw = meta.get(key)
        if raw is None:
            continue
        try:
            val = float(raw) * scale_factor
            if np.isfinite(val):
                return val
        except (TypeError, ValueError):
            continue
    return None


def build_live_timeseries_with_forecast(
    live_df: pd.DataFrame,
    live_col: str,
    metric_label: str,
    unit: str,
    forecast_entry: dict[str, Any] | None,
    scale_factor: float = 1.0,
    live_source_label: str = "",
    is_legacy_future_origin: bool = False,
) -> go.Figure:
    """
    Interactive live-window time series with explicit forecast-origin divider line
    and shaded 24-hour forecast horizon band.

    Safeguards:
    - Anchors the origin->forecast connector to `forecast_entry["metadata"]["current_observed_value"]`
      (or `current_observed_degrees`) when available; falls back to `live_df.iloc[-1]` ONLY when
      `live_df`'s final timestamp aligns with `origin_ts` (within 2 hours).
    - Omits stale `live_df` history when it ends more than 48 hours before `origin_ts` so
      outdated local snapshots and live remote forecasts are never stretched across one
      misleading multi-week blank timeline.
    """
    fig = go.Figure()

    fc_ts = (
        pd.to_datetime(forecast_entry.get("target_timestamp"), errors="coerce")
        if isinstance(forecast_entry, dict)
        else pd.NaT
    )
    feat_ts = (
        pd.to_datetime(forecast_entry.get("feature_timestamp"), errors="coerce")
        if isinstance(forecast_entry, dict)
        else pd.NaT
    )
    fc_val: float | None = None
    if isinstance(forecast_entry, dict) and forecast_entry.get("forecast_value") is not None:
        try:
            cand = float(forecast_entry["forecast_value"]) * scale_factor
            if np.isfinite(cand):
                fc_val = cand
        except (TypeError, ValueError):
            fc_val = None

    has_live_series = (
        isinstance(live_df, pd.DataFrame)
        and not live_df.empty
        and "timestamp" in live_df.columns
        and live_col in live_df.columns
    )
    valid_live_df = pd.DataFrame()
    last_live_ts = pd.NaT
    last_live_val: float | None = None

    if has_live_series:
        tmp = live_df[["timestamp", live_col]].copy()
        tmp["timestamp"] = pd.to_datetime(tmp["timestamp"], errors="coerce")
        tmp[live_col] = pd.to_numeric(tmp[live_col], errors="coerce") * scale_factor
        tmp = tmp.dropna(subset=["timestamp"]).sort_values("timestamp")
        if not tmp.empty:
            valid_live_df = tmp
            last_live_ts = tmp["timestamp"].iloc[-1]
            non_na_vals = tmp.dropna(subset=[live_col])
            if not non_na_vals.empty and non_na_vals["timestamp"].iloc[-1] == last_live_ts:
                last_live_val = float(non_na_vals[live_col].iloc[-1])

    origin_ts = feat_ts if pd.notna(feat_ts) else last_live_ts

    # Determine whether live_df is aligned with origin_ts or stale (>48h behind)
    gap_hours: float | None = None
    live_is_stale = False
    live_aligns_with_origin = False
    if pd.notna(last_live_ts) and pd.notna(origin_ts):
        gap_hours = (origin_ts - last_live_ts).total_seconds() / 3600.0
        live_is_stale = gap_hours > MAX_TIMELINE_GAP_HOURS
        live_aligns_with_origin = abs(gap_hours) <= MAX_ORIGIN_ALIGNMENT_HOURS

    # Plot historical reference window ONLY when not stale relative to forecast origin
    if not valid_live_df.empty and not live_is_stale:
        obs_name = (
            f"Historical reference ({live_source_label})"
            if live_source_label
            else "Historical reference window"
        )
        fig.add_trace(
            go.Scatter(
                x=valid_live_df["timestamp"],
                y=valid_live_df[live_col],
                mode="lines",
                name=obs_name,
                line=dict(color=TEAL, width=2.2),
                fill="tozeroy",
                fillcolor="rgba(20, 184, 166, 0.08)",
                hovertemplate="%{y:.2f} " + unit + "<extra>Reference</extra>",
            )
        )

    # Resolve origin anchor value: prefer forecast metadata; fall back to live_df ONLY if aligned
    anchor_val = _extract_origin_anchor_value(forecast_entry, scale_factor=scale_factor)
    if anchor_val is None and live_aligns_with_origin and last_live_val is not None:
        anchor_val = last_live_val

    if fc_val is not None:
        # Shaded 24h forecast horizon & clear origin boundary
        if pd.notna(origin_ts) and pd.notna(fc_ts):
            fig.add_vrect(
                x0=origin_ts,
                x1=fc_ts,
                fillcolor="rgba(245, 158, 11, 0.07)" if is_legacy_future_origin else "rgba(56, 189, 248, 0.06)",
                line_width=0,
                layer="below",
            )
            fig.add_vline(
                x=origin_ts,
                line_width=1.2,
                line_dash="dot",
                line_color=AMBER if is_legacy_future_origin else "rgba(148, 163, 184, 0.55)",
            )
            fig.add_annotation(
                x=origin_ts,
                y=1.0,
                yref="paper",
                text="Legacy future origin (t)" if is_legacy_future_origin else "Forecast origin (t)",
                showarrow=False,
                xanchor="right" if (not valid_live_df.empty and not live_is_stale) else "left",
                xshift=-6 if (not valid_live_df.empty and not live_is_stale) else 6,
                yshift=-6,
                font=dict(size=10, color=AMBER if is_legacy_future_origin else MUTED_COLOR),
            )

            if anchor_val is not None:
                # If live series was omitted (stale or empty), mark the origin point explicitly
                if valid_live_df.empty or live_is_stale:
                    origin_lbl = (
                        "Legacy upstream API origin (t)"
                        if is_legacy_future_origin
                        else "Reference at origin (t)"
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=[origin_ts],
                            y=[anchor_val],
                            mode="markers+text",
                            name=origin_lbl,
                            text=[f"{anchor_val:.2f} {unit}  "],
                            textposition="middle left",
                            textfont=dict(size=10.5, color=AMBER if is_legacy_future_origin else TEAL),
                            marker=dict(
                                size=10,
                                color=AMBER if is_legacy_future_origin else TEAL,
                                symbol="circle",
                                line=dict(color="#070D19", width=1.5),
                            ),
                            hovertemplate="%{y:.2f} " + unit + f"<extra>{origin_lbl}</extra>",
                        )
                    )

                fig.add_trace(
                    go.Scatter(
                        x=[origin_ts, fc_ts],
                        y=[anchor_val, fc_val],
                        mode="lines",
                        name="24h horizon projection",
                        line=dict(color=CYAN, width=1.8, dash="dash"),
                        hoverinfo="skip",
                    )
                )

        if pd.notna(fc_ts):
            fig.add_trace(
                go.Scatter(
                    x=[fc_ts],
                    y=[fc_val],
                    mode="markers+text",
                    name="AgentWeather +24h forecast",
                    text=[f"  {fc_val:.2f} {unit}"],
                    textposition="middle right",
                    textfont=dict(size=11, color=CYAN),
                    marker=dict(
                        size=12,
                        color=CYAN,
                        symbol="diamond",
                        line=dict(color="#070D19", width=1.5),
                    ),
                    hovertemplate="%{y:.2f} " + unit + "<extra>AgentWeather +24h Forecast</extra>",
                )
            )

    if is_legacy_future_origin:
        subtitle = (
            "Legacy pre-fix forecast run (upstream future API origin) · "
            "Historical reference rows > latest ingestion commit are excluded"
        )
    elif live_is_stale and pd.notna(last_live_ts):
        subtitle = (
            f"Historical reference series omitted (ended {last_live_ts.strftime('%Y-%m-%d %H:%M')}); "
            "showing latest forecast origin and +24h target only"
        )
    elif valid_live_df.empty and fc_val is not None:
        subtitle = "Historical reference series unavailable; showing latest forecast origin and +24h target only"
    else:
        src_note = f"Source: {live_source_label} · " if live_source_label else ""
        subtitle = f"{src_note}Shaded region separates past/current reference data from the AgentWeather +24h forecast"

    fig.update_yaxes(title=f"{metric_label} ({unit})")
    fig.update_xaxes(title="Timestamp (Asia/Karachi)")
    return _apply_saas_layout(
        fig,
        title=f"{metric_label} — historical reference & 24-hour ML forecast",
        subtitle=subtitle,
        height=390,
        hovermode="x unified",
    )


def build_historical_context_chart(
    hist_df: pd.DataFrame,
    hist_col: str,
    metric_label: str,
    unit: str,
) -> go.Figure:
    """Resampled daily mean & min–max envelope of the holdout historical archive (2025)."""
    fig = go.Figure()
    if hist_df.empty or "timestamp" not in hist_df.columns or hist_col not in hist_df.columns:
        return _apply_saas_layout(fig, f"{metric_label} — historical context unavailable", height=310)

    tmp = hist_df[["timestamp", hist_col]].dropna().copy()
    tmp["val"] = pd.to_numeric(tmp[hist_col], errors="coerce")
    tmp = tmp.dropna(subset=["val"])
    daily = tmp.set_index("timestamp")["val"].resample("D").agg(["mean", "min", "max"]).dropna()

    fig.add_trace(
        go.Scatter(
            x=daily.index,
            y=daily["max"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hovertemplate="%{y:.2f} " + unit + "<extra>Daily max</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily.index,
            y=daily["min"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(56, 189, 248, 0.12)",
            name="Daily min–max range",
            hovertemplate="%{y:.2f} " + unit + "<extra>Daily min</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily.index,
            y=daily["mean"],
            mode="lines",
            name="Daily mean",
            line=dict(color=CYAN, width=1.9),
            hovertemplate="%{y:.2f} " + unit + "<extra>Daily mean</extra>",
        )
    )
    fig.update_yaxes(title=f"{metric_label} ({unit})")
    fig.update_xaxes(title="Holdout archive date")
    return _apply_saas_layout(
        fig,
        title=f"{metric_label} — holdout historical archive",
        subtitle=f"Daily mean & min–max envelope in native historical units ({unit})",
        height=320,
        hovermode="x unified",
    )


def build_horizontal_bar_chart(
    labels: list[str],
    values: list[float],
    title: str,
    x_title: str,
    subtitle: str = "",
    error_x: list[float] | None = None,
    signed_colors: bool = False,
    color: str = CYAN,
    height: int = 360,
) -> go.Figure:
    rev_labels = list(labels)[::-1]
    rev_vals = list(values)[::-1]
    bar_colors = (
        [CORAL if v >= 0 else TEAL for v in rev_vals]
        if signed_colors
        else [color] * len(rev_vals)
    )
    err_dict = (
        dict(type="data", array=list(error_x)[::-1], visible=True, color="rgba(226, 232, 240, 0.65)", thickness=1.4)
        if error_x
        else None
    )

    fig = go.Figure(
        go.Bar(
            x=rev_vals,
            y=rev_labels,
            orientation="h",
            marker_color=bar_colors,
            error_x=err_dict,
            hovertemplate="<b>%{y}</b><br>Value: %{x:.4f}<extra></extra>",
        )
    )
    if signed_colors:
        fig.add_vline(x=0.0, line_width=1.1, line_color="rgba(148, 163, 184, 0.55)")
    fig.update_xaxes(title=x_title)
    fig.update_yaxes(automargin=True)
    return _apply_saas_layout(fig, title=title, subtitle=subtitle, height=height)


def build_lstm_lag_profile_chart(
    lag_rows: list[dict[str, Any]],
    title: str,
    subtitle: str = "Percentage of total stepwise Integrated Gradients across the 24-hour input window",
    y_title: str = "Share of attribution (%)",
) -> go.Figure:
    lags = [r["lag_label"] for r in lag_rows]
    shares = [float(r["share_of_total_pct"]) for r in lag_rows]
    colors = [CYAN if i >= len(lags) - 6 else "rgba(56, 189, 248, 0.35)" for i in range(len(lags))]
    fig = go.Figure(
        go.Bar(
            x=lags,
            y=shares,
            marker_color=colors,
            hovertemplate="Lookback <b>%{x}</b><br>Attribution share: %{y:.2f}%<extra></extra>",
        )
    )
    fig.update_xaxes(title="Lookback hour (t-23h oldest → t-0h latest; last 6h highlighted)")
    fig.update_yaxes(title=y_title)
    return _apply_saas_layout(fig, title=title, subtitle=subtitle, height=340)


def build_lstm_heatmap_chart(
    heatmap_24xF: list[list[float]],
    feature_labels: list[str],
    title: str,
    colorbar_title: str,
) -> go.Figure:
    mat = np.asarray(heatmap_24xF, dtype=float).T  # (F, 24)
    lags = [f"t-{23 - i}h" for i in range(mat.shape[1])]
    custom_scale = [
        [0.0, "#0A1324"],
        [0.25, "#0F2942"],
        [0.55, "#0E6B74"],
        [0.82, "#22D3EE"],
        [1.0, "#E0F2FE"],
    ]
    fig = go.Figure(
        go.Heatmap(
            z=mat,
            x=lags,
            y=feature_labels,
            colorscale=custom_scale,
            colorbar=dict(
                title=dict(text=colorbar_title, font=dict(size=10.5, color=MUTED_COLOR)),
                tickfont=dict(size=10, color=MUTED_COLOR),
                thickness=12,
            ),
            hovertemplate="<b>%{y}</b> · %{x}<br>Mean |IG|: %{z:.4f}<extra></extra>",
        )
    )
    fig.update_xaxes(title="Lookback lag hour")
    fig.update_yaxes(automargin=True)
    return _apply_saas_layout(
        fig,
        title=title,
        subtitle="Brighter cells indicate stronger temporal feature reliance",
        height=370,
    )


def build_agent_activity_timeline_chart(
    ledger: list[dict[str, Any]],
    calls: list[dict[str, Any]],
) -> go.Figure:
    """Compact timeline visualizing recorded forecast runs and LLM/fallback call events."""
    fig = go.Figure()

    # Group ledger by run_id
    run_counts: dict[str, int] = {}
    run_order: list[str] = []
    for r in ledger:
        rid = str(r.get("run_id") or "")
        if not rid:
            continue
        if rid not in run_counts:
            run_order.append(rid)
            run_counts[rid] = 0
        run_counts[rid] += 1

    if run_order:
        short_ids = [rid.replace("run_", "")[:15] for rid in run_order]
        fig.add_trace(
            go.Bar(
                name="Forecast metrics logged",
                x=short_ids,
                y=[run_counts[rid] for rid in run_order],
                marker_color="rgba(56, 189, 248, 0.55)",
                hovertemplate="Run %{x}<br>Forecasts logged: %{y}<extra></extra>",
            )
        )

    if calls:
        call_by_run: dict[str, list[dict[str, Any]]] = {}
        for c in calls:
            rid = str(c.get("run_id") or "")
            call_by_run.setdefault(rid, []).append(c)

        x_ok, y_ok, t_ok = [], [], []
        x_fb, y_fb, t_fb = [], [], []
        for rid in run_order:
            if rid not in call_by_run:
                continue
            short = rid.replace("run_", "")[:15]
            for c in call_by_run[rid]:
                st_str = str(c.get("status", "")).upper()
                lat = c.get("latency_ms", 0)
                if st_str == "SUCCESS":
                    x_ok.append(short)
                    y_ok.append(run_counts[rid] + 0.6)
                    t_ok.append(f"{c.get('agent_name')} · SUCCESS ({lat} ms)")
                else:
                    x_fb.append(short)
                    y_fb.append(run_counts[rid] + 0.6)
                    t_fb.append(f"{c.get('agent_name')} · {st_str} ({lat} ms)")

        if x_ok:
            fig.add_trace(
                go.Scatter(
                    name="LLM call (SUCCESS)",
                    x=x_ok,
                    y=y_ok,
                    mode="markers",
                    marker=dict(size=10, color=GREEN, symbol="circle"),
                    customdata=t_ok,
                    hovertemplate="Run %{x}<br>%{customdata}<extra></extra>",
                )
            )
        if x_fb:
            fig.add_trace(
                go.Scatter(
                    name="LLM fallback / failed call",
                    x=x_fb,
                    y=y_fb,
                    mode="markers",
                    marker=dict(size=10, color=AMBER, symbol="diamond"),
                    customdata=t_fb,
                    hovertemplate="Run %{x}<br>%{customdata}<extra></extra>",
                )
            )

    fig.update_xaxes(title="Recorded Phase 4 run ID")
    fig.update_yaxes(title="Logged metric entries", range=[0, 10.5])
    return _apply_saas_layout(
        fig,
        title="Recorded pipeline execution timeline",
        subtitle="Forecast ledger completeness per run overlaid with logged LLM / fallback agent calls",
        height=300,
    )


def build_drift_ks_zscore_chart(data_drift_df: pd.DataFrame) -> go.Figure:
    """Side-by-side KS Statistic vs. Mean Z-Score Shift against Phase 4 dual drift thresholds."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "KS statistic (threshold = 0.35)",
            "Mean |z-score shift| (threshold = 2.50)",
        ),
        horizontal_spacing=0.14,
    )
    if data_drift_df.empty:
        return _apply_saas_layout(fig, "Data drift evaluation — no records", height=350)

    df = data_drift_df.sort_values("ks_statistic", ascending=True)
    ks_colors = [
        AMBER if (pd.notna(v) and float(v) > 0.35) else TEAL for v in df["ks_statistic"]
    ]
    z_colors = [
        CORAL if (pd.notna(v) and float(v) >= 2.5) else CYAN for v in df["mean_zscore_shift"]
    ]

    custom_info = list(
        zip(
            df["live_mean"].fillna(np.nan),
            df["reference_mean"].fillna(np.nan),
            df["ks_pvalue"].fillna(np.nan),
            df["drift_detected"].astype(str),
        )
    )

    fig.add_trace(
        go.Bar(
            x=df["ks_statistic"],
            y=df["metric"],
            orientation="h",
            marker_color=ks_colors,
            customdata=custom_info,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "KS statistic: %{x:.4f}<br>"
                "p-value: %{customdata[2]:.4f}<br>"
                "Live mean: %{customdata[0]:.2f} vs Ref: %{customdata[1]:.2f}<br>"
                "Triggered: %{customdata[3]}<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )
    fig.add_vline(x=0.35, line_dash="dash", line_width=1.4, line_color=AMBER, row=1, col=1)

    fig.add_trace(
        go.Bar(
            x=df["mean_zscore_shift"],
            y=df["metric"],
            orientation="h",
            marker_color=z_colors,
            customdata=custom_info,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Mean |z-shift|: %{x:.4f}<br>"
                "Live mean: %{customdata[0]:.2f} vs Ref: %{customdata[1]:.2f}<br>"
                "Triggered: %{customdata[3]}<extra></extra>"
            ),
        ),
        row=1,
        col=2,
    )
    fig.add_vline(x=2.50, line_dash="dash", line_width=1.4, line_color=CORAL, row=1, col=2)

    fig.update_xaxes(title_text="Two-sample KS statistic", range=[0, 1.05], row=1, col=1)
    fig.update_xaxes(title_text="Mean |z-score shift|", range=[0, 2.85], row=1, col=2)
    fig.update_yaxes(automargin=True)
    fig.update_layout(showlegend=False)

    # Style subplot titles subtly
    for ann in fig.layout.annotations:
        ann.font = dict(size=11.5, color=TEXT_COLOR, family="Inter, sans-serif")

    return _apply_saas_layout(
        fig,
        title="Recorded data drift checks (latest run)",
        subtitle="Phase 4 triggers data drift only when BOTH KS > 0.35 (p < 0.01) AND mean |z-score shift| >= 2.50",
        height=390,
    )
