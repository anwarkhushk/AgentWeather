import argparse
import json

from phase4.forecast_agent import ForecastAgent
from phase4.graph import run_agentweather_pipeline
from phase4.ledger_store import LedgerStore


def main():
    parser = argparse.ArgumentParser(
        description="Run AgentWeather Phase 4 LangGraph Multi-Agent System."
    )
    parser.add_argument(
        "--run-type",
        choices=["hourly", "daily"],
        default="daily",
        help="Execution schedule type: 'hourly' or 'daily' (default: daily).",
    )
    parser.add_argument(
        "--use-remote-hopsworks",
        action="store_true",
        help="Fetch live features directly from Hopsworks weather_features v2.",
    )
    parser.add_argument(
        "--enable-remote-writes",
        action="store_true",
        help="Enable remote Hopsworks Feature Store writes for logs (requires approval).",
    )
    parser.add_argument("--hourly-storage", choices=["primary", "fallback"])
    args = parser.parse_args()

    live_df = None
    if args.hourly_storage:
        from weather_fallback import prepare_agents
        store, live_df = prepare_agents(args.hourly_storage)
    else:
        store = LedgerStore(enable_remote_writes=args.enable_remote_writes)
    f_agent = ForecastAgent(
        ledger_store=store,
        use_remote_hopsworks=args.use_remote_hopsworks,
    )

    final_state = run_agentweather_pipeline(
        run_type=args.run_type,
        ledger_store=store,
        forecast_agent=f_agent,
        live_df=live_df,
    )

    print("=" * 72)
    print(f"AGENTWEATHER PHASE 4 LANGGRAPH RUN COMPLETED ({final_state['run_id']})")
    print("=" * 72)
    print("Run Type:         ", final_state["run_type"])
    print("Feature Source:   ", final_state.get("feature_source"))
    print("Feature Timestamp:", final_state.get("feature_timestamp"))
    print("Target Timestamp: ", final_state.get("target_timestamp"))
    print("Node Statuses:    ", json.dumps(final_state.get("node_statuses", {})))
    print("\n24-Hour-Ahead Forecasts:")
    for metric, entry in final_state.get("forecasts", {}).items():
        print(
            f"  - {metric:16s}: {entry['forecast_value']} {entry['unit']} "
            f"(model={entry['model_name']} v{entry['model_version']}, "
            f"status={entry['selection_status']}, "
            f"promotion_candidate={entry['promotion_candidate']})"
        )

    alerts = final_state.get("alerts", [])
    print(f"\nAlerts Triggered: {len(alerts)} (new_alerts_triggered={final_state.get('new_alerts_triggered')})")
    for alert in alerts:
        print(
            f"  - [{alert['audience']}] {alert['metric']}={alert['predicted_value']} "
            f"({alert['severity']}): {alert['recommended_action']}"
        )

    print(
        f"\nDrift Summary: drift_detected={final_state.get('drift_detected')} | "
        f"retrain_triggered={final_state.get('retrain_triggered')}"
    )
    if final_state.get("weather_report_generated"):
        print(
            f"\nWeather Report (source={final_state.get('weather_report_source')}):\n"
            + "-" * 72
            + f"\n{final_state.get('weather_report')}\n"
            + "-" * 72
        )
    else:
        print("\nWeather Report: Skipped (hourly run with no new alerts).")

    has_failed_node = any(
        str(status).startswith("FAILED")
        for status in final_state.get("node_statuses", {}).values()
    )
    if final_state.get("errors") or has_failed_node:
        print("\nErrors:", final_state.get("errors", []))
        raise SystemExit(1)
    if args.hourly_storage == "fallback":
        from weather_fallback import publish
        publish(store, live_df)


if __name__ == "__main__":
    main()
