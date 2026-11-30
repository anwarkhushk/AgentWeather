import json
from phase4.ledger_store import LedgerStore
from phase4.llm_client import LLMClient
from phase4.state import AgentWeatherState, AlertEntry, ForecastEntry


class WeatherReportAgent:
    """
    Phase 4 Weather Report Agent:
    - Generates one coherent, news-style 24-hour weather and air-quality report
      from the shared state's forecasts and alerts.
    - Uses Groq LLM when configured and falls back deterministically when the
      LLM is unavailable or fails.
    - Logs every LLM call (prompt, response, latency, status, error) via LedgerStore.
    """

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        ledger_store: LedgerStore | None = None,
    ):
        self.llm_client = llm_client or LLMClient()
        self.ledger_store = ledger_store or LedgerStore()

    @staticmethod
    def build_deterministic_report(
        forecasts: dict[str, ForecastEntry] | list[ForecastEntry],
        alerts: list[AlertEntry],
        target_timestamp: str,
    ) -> str:
        """
        Generate a coherent, news-style weather and AQI bulletin deterministically
        using the 24-hour-ahead forecasts and audience-specific hazard alerts.
        """
        if not forecasts:
            return (
                "KARACHI 24-HOUR WEATHER & AQI DESK: Forecast data is currently "
                "unavailable for this bulletin cycle."
            )

        if isinstance(forecasts, list):
            forecasts = {str(e["metric"]): e for e in forecasts if "metric" in e}

        aqi_val = forecasts.get("AQI", {}).get("forecast_value", "N/A")
        temp_val = forecasts.get("Temperature", {}).get("forecast_value", "N/A")
        hum_val = forecasts.get("Humidity", {}).get("forecast_value", "N/A")
        precip_val = forecasts.get("Precipitation", {}).get("forecast_value", "N/A")
        rain_entry = forecasts.get("Rain probability", {})
        rain_pct = rain_entry.get("metadata", {}).get(
            "forecast_percentage",
            round(float(rain_entry.get("forecast_value", 0.0)) * 100.0, 1),
        )
        uv_val = forecasts.get("UV", {}).get("forecast_value", "N/A")
        wind_spd = forecasts.get("Wind speed", {}).get("forecast_value", "N/A")
        wind_dir_entry = forecasts.get("Wind direction", {})
        wind_deg = wind_dir_entry.get("forecast_value", "N/A")
        wind_compass = wind_dir_entry.get("metadata", {}).get("compass_direction", "")

        lines = [
            f"KARACHI 24-HOUR WEATHER & AIR QUALITY REPORT (Valid for {target_timestamp} Asia/Karachi)",
            "",
            (
                f"Karachi's 24-hour outlook projects a temperature of {temp_val} °C "
                f"with relative humidity near {hum_val}% and surface winds at "
                f"{wind_spd} m/s from {wind_deg}° ({wind_compass}). "
                f"Expected precipitation stands at {precip_val} mm with a 24-hour rain "
                f"occurrence probability of {rain_pct}%, while the UV Index is projected "
                f"at {uv_val} and the US Air Quality Index (AQI) is forecast at {aqi_val}."
            ),
        ]

        if alerts:
            unique_metrics = sorted({a["metric"] for a in alerts})
            lines.append("")
            lines.append(
                f"ACTIVE HAZARD ADVISORIES ({len(alerts)} audience alerts across {', '.join(unique_metrics)}):"
            )
            by_audience: dict[str, list[AlertEntry]] = {
                "general_public": [],
                "sensitive_groups": [],
                "outdoor_workers": [],
            }
            for alert in alerts:
                aud = alert.get("audience", "general_public")
                by_audience.setdefault(aud, []).append(alert)

            audience_labels = {
                "general_public": "General Public",
                "sensitive_groups": "Sensitive Groups",
                "outdoor_workers": "Outdoor Workers",
            }
            for aud_key, label in audience_labels.items():
                aud_alerts = by_audience.get(aud_key, [])
                if aud_alerts:
                    summary_parts = [
                        f"{a['metric']} ({a['severity'].replace('_', ' ')}): {a['recommended_action']}"
                        for a in aud_alerts
                    ]
                    lines.append(f"- {label}: " + " ".join(summary_parts))
        else:
            lines.append("")
            lines.append(
                "No hazardous weather or air-quality thresholds are breached for the "
                "upcoming 24-hour target window. Standard outdoor precautions apply for "
                "the general public, sensitive groups, and outdoor workers."
            )

        return "\n".join(lines)

    def run_node(self, state: AgentWeatherState) -> AgentWeatherState:
        """LangGraph node entrypoint for the Weather Report Agent."""
        run_id = state.get("run_id", "run_default")
        forecasts = state.get("forecasts", {})
        alerts = state.get("alerts", [])
        target_ts = state.get("target_timestamp", "")
        node_statuses = dict(state.get("node_statuses", {}))
        errors = list(state.get("errors", []))
        call_logs = list(state.get("agent_call_logs", []))

        try:
            system_prompt = (
                "You are a meteorological and air-quality news correspondent for "
                "AgentWeather in Karachi. Write one coherent, factual, news-style "
                "24-hour weather and AQI report using ONLY the supplied forecast values "
                "and hazard alerts. Include clear guidance for the general public, "
                "sensitive groups, and outdoor workers. Never invent numbers."
            )
            forecasts_map = (
                {str(e["metric"]): e for e in forecasts if "metric" in e}
                if isinstance(forecasts, list)
                else forecasts
            )
            compact_forecasts = {
                k: {
                    "value": v.get("forecast_value"),
                    "unit": v.get("unit"),
                    "target_timestamp": v.get("target_timestamp"),
                    "model": v.get("model_name"),
                    "metadata": v.get("metadata", {}),
                }
                for k, v in forecasts_map.items()
            }
            user_prompt = (
                f"Target Timestamp: {target_ts}\n"
                f"24-Hour Forecasts: {json.dumps(compact_forecasts)}\n"
                f"Triggered Alerts: {json.dumps(alerts)}"
            )

            report_text, report_source, log_entry = (
                self.llm_client.generate_with_fallback(
                    run_id=run_id,
                    agent_name="weather_report_agent",
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    fallback_fn=lambda: self.build_deterministic_report(
                        forecasts=forecasts,
                        alerts=alerts,
                        target_timestamp=target_ts,
                    ),
                )
            )
            persist_result = self.ledger_store.record_agent_calls([log_entry])
            call_logs.append(log_entry)

            remote_err = persist_result.get("remote", {}).get("error")
            if remote_err:
                err_msg = f"WeatherReportAgent remote write error: {remote_err}"
                errors.append(err_msg)
                node_status = "FAILED_REMOTE_WRITE"
            else:
                node_status = "SUCCESS"

            node_statuses["weather_report_agent"] = node_status
            exec_log = list(state.get("agent_execution_log", []))
            exec_log.append(
                {
                    "agent": "weather_report_agent",
                    "status": node_status,
                    "source": report_source,
                }
            )

            return {
                **state,
                "weather_report": report_text,
                "report_status": node_status,
                "weather_report_source": report_source,
                "weather_report_generated": True,
                "agent_call_logs": call_logs,
                "node_statuses": node_statuses,
                "agent_execution_log": exec_log,
                "errors": errors,
            }
        except Exception as exc:
            err_msg = f"WeatherReportAgent error: {exc}"
            errors.append(err_msg)
            node_statuses["weather_report_agent"] = "FAILED"
            exec_log = list(state.get("agent_execution_log", []))
            exec_log.append(
                {"agent": "weather_report_agent", "status": "FAILED", "error": err_msg}
            )
            return {
                **state,
                "weather_report": "",
                "report_status": "FAILED",
                "weather_report_source": "error",
                "weather_report_generated": False,
                "node_statuses": node_statuses,
                "agent_execution_log": exec_log,
                "errors": errors,
            }
