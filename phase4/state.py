from typing import Any, TypedDict


class ForecastEntry(TypedDict, total=False):
    run_id: str
    metric: str
    forecast_value: float
    unit: str
    feature_timestamp: str
    target_timestamp: str
    forecast_horizon_hours: int
    model_name: str
    model_version: Any
    model_family: str
    promotion_candidate: bool
    selection_status: str
    metadata: dict[str, Any]


class AlertEntry(TypedDict, total=False):
    run_id: str
    metric: str
    predicted_value: float
    unit: str
    severity: str
    reason: str
    audience: str
    recommended_action: str
    forecast_timestamp: str
    threshold_source: str


class AgentCallLogEntry(TypedDict, total=False):
    run_id: str
    timestamp: str
    agent_name: str
    prompt: str
    response: str
    latency_ms: float
    status: str
    error: str
    model: str


class DriftLogEntry(TypedDict, total=False):
    run_id: str
    timestamp: str
    metric: str
    drift_type: str
    method: str
    score: Any
    threshold: float
    drift_detected: bool
    status: str
    action_taken: str
    details: dict[str, Any]


class WeatherAgentState(TypedDict, total=False):
    # Run information
    run_id: str
    run_timestamp: str
    run_type: str
    is_daily_run: bool
    feature_source: str
    feature_timestamp: str
    target_timestamp: str

    # Previous shared state loaded from Forecast Ledger
    previous_run_id: str
    previous_forecasts: Any
    previous_alerts: list[AlertEntry]

    # Input data
    live_features_df: Any
    latest_features: dict[str, Any]
    latest_features_summary: dict[str, Any]

    # Forecast Agent output
    forecasts: Any  # Supports dict[str, ForecastEntry] or list[ForecastEntry]
    forecast_list: list[ForecastEntry]
    forecast_status: str

    # Alert Agent output
    alerts: list[AlertEntry]
    alert_status: str
    new_alerts_triggered: bool
    new_alerts: list[AlertEntry]

    # Drift Agent output
    drift_events: list[DriftLogEntry]
    drift_status: str
    data_drift: dict[str, DriftLogEntry]
    model_drift: dict[str, DriftLogEntry]
    drift_detected: bool
    retrain_triggered: bool
    retrain_action_details: dict[str, Any]
    team_notifications: list[str]
    forecast_history_source: str

    # Weather Report Agent output
    weather_report: str
    report_status: str
    weather_report_source: str
    weather_report_generated: bool

    # Persistent Feature Store / Ledger log records
    forecast_ledger_entries: list[ForecastEntry]
    agent_call_logs: list[AgentCallLogEntry]
    drift_logs: list[DriftLogEntry]

    # Shared execution information
    node_statuses: dict[str, str]
    errors: list[str]
    agent_execution_log: list[dict[str, Any]]
    run_report: bool


AgentWeatherState = WeatherAgentState
