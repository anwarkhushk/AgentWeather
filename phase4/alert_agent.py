from copy import deepcopy
from typing import Any

from phase4.config import DEFAULT_ALERT_THRESHOLDS
from phase4.ledger_store import LedgerStore
from phase4.llm_client import LLMClient
from phase4.state import AgentWeatherState, AlertEntry, ForecastEntry

REQUIRED_AUDIENCES = (
    "general_public",
    "sensitive_groups",
    "outdoor_workers",
)


class AlertAgent:
    """
    Phase 4 Alert Agent:
    - Evaluates fixed, configurable hazard threshold rules across all required metrics:
      AQI, Temperature, Precipitation, Rain probability, Humidity, UV, Wind speed,
      and Wind direction.
    - Generates audience-specific alerts for:
      1. general_public
      2. sensitive_groups
      3. outdoor_workers
    - Each alert includes metric, predicted_value, unit, severity, reason,
      audience, recommended_action, forecast_timestamp, and threshold_source.
    """

    def __init__(
        self,
        thresholds: dict[str, Any] | None = None,
        llm_client: LLMClient | None = None,
        ledger_store: LedgerStore | None = None,
        use_llm_enrichment: bool = False,
    ):
        self.thresholds = deepcopy(thresholds or DEFAULT_ALERT_THRESHOLDS)
        self.llm_client = llm_client or LLMClient()
        self.ledger_store = ledger_store or LedgerStore()
        self.use_llm_enrichment = bool(use_llm_enrichment)

    @staticmethod
    def _match_threshold_level(
        metric: str,
        value: float,
        levels: list[dict[str, Any]],
        all_forecasts: dict[str, ForecastEntry],
    ) -> dict[str, Any] | None:
        """
        Return the highest-severity triggered threshold level for a metric,
        or None if the forecast is within normal bounds.
        """
        for level in levels:
            if metric == "Wind direction":
                s_min = level.get("sector_min_deg")
                s_max = level.get("sector_max_deg")
                min_ws = level.get("min_wind_speed_ms", 0.0)
                ws_val = float(
                    all_forecasts.get("Wind speed", {}).get("forecast_value", 0.0)
                )
                if (
                    s_min is not None
                    and s_max is not None
                    and s_min <= (value % 360.0) <= s_max
                    and ws_val >= min_ws
                ):
                    return level
                continue

            min_val = level.get("min_value")
            max_val = level.get("max_value")
            if min_val is not None and value >= float(min_val):
                return level
            if max_val is not None and value <= float(max_val):
                return level
        return None

    def evaluate_forecasts(
        self,
        run_id: str,
        forecasts: dict[str, ForecastEntry] | list[ForecastEntry],
    ) -> list[AlertEntry]:
        """Evaluate all forecast metrics against configured hazard thresholds."""
        alerts: list[AlertEntry] = []
        if not forecasts:
            return alerts

        if isinstance(forecasts, list):
            forecasts_map = {str(e["metric"]): e for e in forecasts if "metric" in e}
        else:
            forecasts_map = forecasts

        for metric, config in self.thresholds.items():
            if metric not in forecasts_map:
                continue

            entry = forecasts_map[metric]
            predicted_value = float(entry["forecast_value"])
            forecast_ts = str(entry.get("target_timestamp", ""))
            unit = str(entry.get("unit", config.get("unit", "")))
            source = str(config.get("source", "Configurable project threshold"))
            levels = config.get("levels", [])

            matched_level = self._match_threshold_level(
                metric=metric,
                value=predicted_value,
                levels=levels,
                all_forecasts=forecasts_map,
            )
            if matched_level is None:
                continue

            severity = str(matched_level["severity"])
            reason = str(matched_level["reason"])
            actions_by_audience = matched_level.get("actions", {})

            for audience in REQUIRED_AUDIENCES:
                action = str(
                    actions_by_audience.get(
                        audience,
                        "Monitor local advisories and take precautionary measures.",
                    )
                )
                alerts.append(
                    {
                        "run_id": run_id,
                        "metric": metric,
                        "predicted_value": predicted_value,
                        "unit": unit,
                        "severity": severity,
                        "reason": reason,
                        "audience": audience,
                        "recommended_action": action,
                        "forecast_timestamp": forecast_ts,
                        "threshold_source": source,
                    }
                )

        return alerts

    def run_node(self, state: AgentWeatherState) -> AgentWeatherState:
        """LangGraph node entrypoint for the Alert Agent."""
        run_id = state.get("run_id", "run_default")
        forecasts = state.get("forecasts", {})
        node_statuses = dict(state.get("node_statuses", {}))
        errors = list(state.get("errors", []))
        call_logs = list(state.get("agent_call_logs", []))

        try:
            alerts = self.evaluate_forecasts(run_id=run_id, forecasts=forecasts)
            # An active hazard can move to a different forecast hour without becoming a new incident.
            previous = {
                (alert["metric"], alert["severity"], alert["audience"])
                for alert in state.get("previous_alerts", [])
            }
            new_alerts = [
                alert for alert in alerts
                if (alert["metric"], alert["severity"], alert["audience"]) not in previous
            ]
            new_alerts_triggered = bool(new_alerts)

            remote_err = None
            if self.use_llm_enrichment and new_alerts:
                sys_prompt = (
                    "You are the AgentWeather Alert Agent. Summarize the active "
                    "weather and AQI hazard alerts concisely for general public, "
                    "sensitive groups, and outdoor workers."
                )
                user_prompt = f"New alerts: {new_alerts}"
                _text, _src, log_entry = self.llm_client.generate_with_fallback(
                    run_id=run_id,
                    agent_name="alert_agent",
                    system_prompt=sys_prompt,
                    user_prompt=user_prompt,
                    fallback_fn=lambda: f"{len(new_alerts)} new audience-specific hazard alerts triggered.",
                )
                persist_result = self.ledger_store.record_agent_calls([log_entry])
                remote_err = persist_result.get("remote", {}).get("error")
                call_logs.append(log_entry)

            if remote_err:
                err_msg = f"AlertAgent remote write error: {remote_err}"
                errors.append(err_msg)
                node_status = "FAILED_REMOTE_WRITE"
            else:
                node_status = "SUCCESS"

            node_statuses["alert_agent"] = node_status
            is_daily = bool(
                state.get("is_daily_run")
                or str(state.get("run_type", "hourly")).strip().lower() == "daily"
            )
            exec_log = list(state.get("agent_execution_log", []))
            exec_log.append(
                {
                    "agent": "alert_agent",
                    "status": node_status,
                    "active_alerts": len(alerts),
                    "new_alerts": len(new_alerts),
                }
            )
            return {
                **state,
                "alerts": alerts,
                "alert_status": node_status,
                "new_alerts_triggered": new_alerts_triggered,
                "new_alerts": new_alerts,
                "run_report": bool(is_daily or new_alerts_triggered),
                "agent_call_logs": call_logs,
                "node_statuses": node_statuses,
                "agent_execution_log": exec_log,
                "errors": errors,
            }
        except Exception as exc:
            err_msg = f"AlertAgent error: {exc}"
            errors.append(err_msg)
            node_statuses["alert_agent"] = "FAILED"
            exec_log = list(state.get("agent_execution_log", []))
            exec_log.append(
                {"agent": "alert_agent", "status": "FAILED", "error": err_msg}
            )
            return {
                **state,
                "alerts": [],
                "alert_status": "FAILED",
                "new_alerts_triggered": False,
                "node_statuses": node_statuses,
                "agent_execution_log": exec_log,
                "errors": errors,
            }
