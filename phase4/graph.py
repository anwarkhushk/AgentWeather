from datetime import datetime, timezone
import uuid
import pandas as pd
from langgraph.graph import END, START, StateGraph

from phase4.alert_agent import AlertAgent
from phase4.drift_agent import DriftAgent
from phase4.forecast_agent import ForecastAgent
from phase4.ledger_store import LedgerStore
from phase4.state import AgentWeatherState
from phase4.weather_report_agent import WeatherReportAgent


def should_run_weather_report(state: AgentWeatherState) -> str:
    """
    Official brief rule (Section 6, Page 4):
    "The Forecast Agent runs every hour, after ingestion, followed by the Alert
    Agent and the Drift Agent; the Weather Report Agent runs daily and after a
    new alert."
    """
    run_type = str(state.get("run_type", "hourly")).strip().lower()
    is_daily = bool(state.get("is_daily_run", False) or run_type == "daily")
    new_alerts = bool(state.get("new_alerts_triggered", False))
    run_report_flag = bool(state.get("run_report", False))
    if is_daily or new_alerts or run_report_flag:
        return "weather_report_agent"
    return END


def build_agentweather_graph(
    forecast_agent: ForecastAgent | None = None,
    alert_agent: AlertAgent | None = None,
    drift_agent: DriftAgent | None = None,
    weather_report_agent: WeatherReportAgent | None = None,
    ledger_store: LedgerStore | None = None,
    live_df: pd.DataFrame | None = None,
    reference_df: pd.DataFrame | None = None,
    actual_observations_df: pd.DataFrame | None = None,
    remote_forecast_history: list | None = None,
):
    """
    Construct and compile the single LangGraph StateGraph containing all four
    AgentWeather nodes sharing one `AgentWeatherState`.
    """
    store = ledger_store or LedgerStore()
    f_agent = forecast_agent or ForecastAgent(ledger_store=store)
    a_agent = alert_agent or AlertAgent(ledger_store=store)
    d_agent = drift_agent or DriftAgent(ledger_store=store)
    w_agent = weather_report_agent or WeatherReportAgent(ledger_store=store)

    def forecast_node(state: AgentWeatherState) -> AgentWeatherState:
        return f_agent.run_node(state, raw_df=live_df)

    def alert_node(state: AgentWeatherState) -> AgentWeatherState:
        return a_agent.run_node(state)

    def drift_node(state: AgentWeatherState) -> AgentWeatherState:
        next_state = d_agent.run_node(
            state,
            live_df=live_df,
            reference_df=reference_df,
            actual_observations_df=actual_observations_df,
            remote_forecast_history=remote_forecast_history,
        )
        if should_run_weather_report(next_state) == END:
            statuses = dict(next_state.get("node_statuses", {}))
            statuses["weather_report_agent"] = "SKIPPED_HOURLY_NO_NEW_ALERT"
            next_state = {
                **next_state,
                "report_status": "SKIPPED_HOURLY_NO_NEW_ALERT",
                "weather_report_generated": False,
                "node_statuses": statuses,
            }
        return next_state

    def weather_report_node(state: AgentWeatherState) -> AgentWeatherState:
        return w_agent.run_node(state)

    graph_builder = StateGraph(AgentWeatherState)
    graph_builder.add_node("forecast_agent", forecast_node)
    graph_builder.add_node("alert_agent", alert_node)
    graph_builder.add_node("drift_agent", drift_node)
    graph_builder.add_node("weather_report_agent", weather_report_node)

    graph_builder.add_edge(START, "forecast_agent")
    graph_builder.add_edge("forecast_agent", "alert_agent")
    graph_builder.add_edge("alert_agent", "drift_agent")
    graph_builder.add_conditional_edges(
        "drift_agent",
        should_run_weather_report,
        {
            "weather_report_agent": "weather_report_agent",
            END: END,
        },
    )
    graph_builder.add_edge("weather_report_agent", END)

    return graph_builder.compile()


def run_agentweather_pipeline(
    run_type: str = "daily",
    run_id: str | None = None,
    ledger_store: LedgerStore | None = None,
    forecast_agent: ForecastAgent | None = None,
    alert_agent: AlertAgent | None = None,
    drift_agent: DriftAgent | None = None,
    weather_report_agent: WeatherReportAgent | None = None,
    live_df: pd.DataFrame | None = None,
    reference_df: pd.DataFrame | None = None,
    actual_observations_df: pd.DataFrame | None = None,
) -> AgentWeatherState:
    """
    Execute the compiled LangGraph workflow, loading prior shared state from
    the Forecast Ledger before execution and persisting the resulting shared
    state after completion.
    """
    normalized_run_type = run_type.strip().lower()
    if normalized_run_type not in ("hourly", "daily"):
        raise ValueError("run_type must be 'hourly' or 'daily'")

    store = ledger_store or LedgerStore()
    use_remote = bool(getattr(forecast_agent, "use_remote_hopsworks", False))
    history = store.read_forecast_ledger(use_remote_hopsworks=True) if use_remote else []
    history_source = "hopsworks:forecast_ledger_v1" if use_remote else "local_forecast_ledger_jsonl"
    if use_remote:
        if getattr(store, "fallback_history", None):
            history = history + store.fallback_history
            history_source = "hopsworks_and_github_fallback"
        prev_state = store.read_remote_shared_state()
        if not prev_state:
            prev_state = store.reconstruct_shared_state_from_ledger_records(history, source=history_source)
            if prev_state:
                prev_state["alerts"] = store.recover_legacy_alerts(prev_state["run_id"])
        print(f"Previous agent state: {prev_state.get('state_source', 'unavailable')} ({prev_state.get('run_id', 'none')})")
    else:
        prev_state = store.load_previous_shared_state()
    print(f"Forecast history source: {history_source}" + (f" ({len(history)} rows)" if use_remote else ""))

    effective_run_id = run_id or f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"

    initial_state: AgentWeatherState = {
        "run_id": effective_run_id,
        "run_type": normalized_run_type,
        "is_daily_run": normalized_run_type == "daily",
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "previous_run_id": str(prev_state.get("run_id", "")),
        "previous_forecasts": dict(prev_state.get("forecasts", {})),
        "previous_alerts": list(prev_state.get("alerts") or []),
        "latest_features": {},
        "forecasts": {},
        "forecast_list": [],
        "forecast_status": "PENDING",
        "alerts": [],
        "alert_status": "PENDING",
        "new_alerts_triggered": False,
        "weather_report": "",
        "report_status": "PENDING",
        "weather_report_source": "",
        "weather_report_generated": False,
        "drift_events": [],
        "drift_status": "PENDING",
        "data_drift": {},
        "model_drift": {},
        "drift_detected": False,
        "retrain_triggered": False,
        "retrain_action_details": {},
        "team_notifications": [],
        "forecast_ledger_entries": [],
        "forecast_history_source": history_source,
        "agent_call_logs": [],
        "drift_logs": [],
        "node_statuses": {},
        "agent_execution_log": [],
        "run_report": normalized_run_type == "daily",
        "errors": [],
    }

    compiled_graph = build_agentweather_graph(
        forecast_agent=forecast_agent,
        alert_agent=alert_agent,
        drift_agent=drift_agent,
        weather_report_agent=weather_report_agent,
        ledger_store=store,
        live_df=live_df,
        reference_df=reference_df,
        actual_observations_df=actual_observations_df,
        remote_forecast_history=history if use_remote else None,
    )

    final_state: AgentWeatherState = compiled_graph.invoke(initial_state)
    store.save_shared_state(final_state)
    return final_state
