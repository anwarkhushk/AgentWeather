import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
import pandas as pd

from phase4.alert_agent import AlertAgent, REQUIRED_AUDIENCES
from phase4.config import PROJECT_ROOT
from phase4.drift_agent import DriftAgent
from phase4.feature_adapter import (
    degrees_to_compass,
    transform_live_features_in_memory,
    validate_model_feature_schemas,
)
from phase4.forecast_agent import ForecastAgent
from phase4.graph import run_agentweather_pipeline
from phase4.ledger_store import LedgerStore
from phase4.llm_client import LLMClient
from phase4.weather_report_agent import WeatherReportAgent


class TestPhase4MultiAgentSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.live_df = pd.read_csv(PROJECT_ROOT / "merged_data.csv")
        cls.ref_df = pd.read_csv(
            PROJECT_ROOT / "multi_metric_training_data.csv", nrows=500
        )

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.storage_path = Path(self.temp_dir.name)
        self.ledger = LedgerStore(
            storage_dir=self.storage_path,
            enable_remote_writes=False,
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    # 1. Feature transformation and schema alignment
    def test_01_feature_transformation_and_schema_alignment(self):
        transformed = transform_live_features_in_memory(self.live_df)
        checks = validate_model_feature_schemas(transformed)
        for check_name, passed in checks.items():
            self.assertTrue(passed, f"Schema check failed: {check_name}")
        self.assertEqual(len(transformed), len(self.live_df))
        self.assertTrue(transformed["timestamp"].is_monotonic_increasing)
        self.assertEqual(degrees_to_compass(0.0), "N")
        self.assertEqual(degrees_to_compass(90.0), "E")
        self.assertEqual(degrees_to_compass(225.0), "SW")

    # 2. Model loading and inference & 3. Forecast output validation
    def test_02_forecast_agent_model_loading_and_24h_horizon_validation(self):
        agent = ForecastAgent(ledger_store=self.ledger, use_remote_hopsworks=False)
        forecasts, summary, source = agent.generate_forecasts(
            run_id="test_run_forecast", raw_df=self.live_df
        )

        expected_metrics = {
            "AQI",
            "Temperature",
            "Precipitation",
            "Rain probability",
            "Humidity",
            "UV",
            "Wind speed",
            "Wind direction",
        }
        self.assertEqual(set(forecasts.keys()), expected_metrics)
        self.assertEqual(source, "injected_dataframe")

        feat_ts = pd.to_datetime(summary["feature_timestamp"])
        targ_ts = pd.to_datetime(summary["target_timestamp"])
        self.assertEqual(targ_ts - feat_ts, pd.Timedelta(hours=24))

        for metric, entry in forecasts.items():
            self.assertEqual(entry["forecast_horizon_hours"], 24)
            self.assertEqual(entry["feature_timestamp"], summary["feature_timestamp"])
            self.assertEqual(entry["target_timestamp"], summary["target_timestamp"])
            self.assertTrue(
                np.isfinite(entry["forecast_value"]),
                f"Non-finite forecast for {metric}",
            )

        # Verify model selection & promotion_candidate truthfulness
        self.assertEqual(forecasts["AQI"]["model_name"], "aqi_lstm")
        self.assertTrue(forecasts["AQI"]["promotion_candidate"])

        self.assertEqual(forecasts["Temperature"]["model_name"], "temperature_sarimax")
        self.assertTrue(forecasts["Temperature"]["promotion_candidate"])

        self.assertEqual(forecasts["Humidity"]["model_name"], "humidity_sarimax")
        self.assertTrue(forecasts["Humidity"]["promotion_candidate"])

        self.assertEqual(forecasts["Wind direction"]["model_name"], "weather_multimetric_lstm")
        self.assertTrue(forecasts["Wind direction"]["promotion_candidate"])
        self.assertTrue(0.0 <= forecasts["Wind direction"]["forecast_value"] < 360.0)

        for baseline_metric in ("Precipitation", "UV", "Wind speed"):
            self.assertEqual(
                forecasts[baseline_metric]["model_name"], "naive_baseline_24h"
            )
            self.assertFalse(forecasts[baseline_metric]["promotion_candidate"])
            self.assertEqual(
                forecasts[baseline_metric]["selection_status"], "RETAIN_BASELINE"
            )

        self.assertEqual(
            forecasts["Rain probability"]["model_name"], "rain_probability_rf"
        )
        self.assertFalse(forecasts["Rain probability"]["promotion_candidate"])
        self.assertTrue(0.0 <= forecasts["Rain probability"]["forecast_value"] <= 1.0)

    # 4. Alert threshold rules & 5. Audience-specific alerts
    def test_03_alert_threshold_rules_and_audiences(self):
        alert_agent = AlertAgent(ledger_store=self.ledger)
        synthetic_forecasts = {
            "AQI": {
                "forecast_value": 165.0,
                "unit": "US AQI",
                "target_timestamp": "2026-11-26T23:00:00",
            },
            "Temperature": {
                "forecast_value": 37.5,
                "unit": "°C",
                "target_timestamp": "2026-11-26T23:00:00",
            },
            "Precipitation": {
                "forecast_value": 0.0,
                "unit": "mm",
                "target_timestamp": "2026-11-26T23:00:00",
            },
            "Rain probability": {
                "forecast_value": 0.25,
                "unit": "probability",
                "target_timestamp": "2026-11-26T23:00:00",
            },
            "Humidity": {
                "forecast_value": 55.0,
                "unit": "%",
                "target_timestamp": "2026-11-26T23:00:00",
            },
            "UV": {
                "forecast_value": 9.0,
                "unit": "UV Index",
                "target_timestamp": "2026-11-26T23:00:00",
            },
            "Wind speed": {
                "forecast_value": 12.0,
                "unit": "m/s",
                "target_timestamp": "2026-11-26T23:00:00",
            },
            "Wind direction": {
                "forecast_value": 45.0,
                "unit": "degrees",
                "target_timestamp": "2026-11-26T23:00:00",
            },
        }
        alerts = alert_agent.evaluate_forecasts("run_alert_test", synthetic_forecasts)
        # 6 metrics triggered (AQI, Temperature, Rain probability, UV, Wind speed, Wind direction) * 3 audiences = 18 alerts
        self.assertEqual(len(alerts), 18)

        audiences_found = {a["audience"] for a in alerts}
        self.assertEqual(audiences_found, set(REQUIRED_AUDIENCES))

        required_fields = {
            "metric",
            "predicted_value",
            "severity",
            "reason",
            "audience",
            "recommended_action",
            "forecast_timestamp",
        }
        for alert in alerts:
            self.assertTrue(required_fields.issubset(alert.keys()))

    # 6. LLM success and fallback behavior
    def test_04_llm_client_success_and_fallback_logging(self):
        # Case A: Mocked HTTP 200 success
        mock_resp_ok = MagicMock()
        mock_resp_ok.status_code = 200
        mock_resp_ok.json.return_value = {
            "choices": [{"message": {"content": "Mocked Groq news weather report."}}]
        }
        client_ok = LLMClient(
            api_key="test_key",
            http_post_fn=lambda *args, **kwargs: mock_resp_ok,
        )
        text_ok, src_ok, log_ok = client_ok.generate_with_fallback(
            run_id="run_llm_ok",
            agent_name="weather_report_agent",
            system_prompt="sys",
            user_prompt="usr",
            fallback_fn=lambda: "fallback report",
        )
        self.assertEqual(src_ok, "llm")
        self.assertEqual(text_ok, "Mocked Groq news weather report.")
        self.assertEqual(log_ok["status"], "SUCCESS")
        self.assertGreaterEqual(log_ok["latency_ms"], 0.0)

        # Case B: Mocked HTTP 503 failure -> deterministic fallback + failure log
        mock_resp_err = MagicMock()
        mock_resp_err.status_code = 503
        mock_resp_err.text = "Service Unavailable"
        client_err = LLMClient(
            api_key="test_key",
            max_retries=0,
            http_post_fn=lambda *args, **kwargs: mock_resp_err,
        )
        text_fb, src_fb, log_fb = client_err.generate_with_fallback(
            run_id="run_llm_fail",
            agent_name="weather_report_agent",
            system_prompt="sys",
            user_prompt="usr",
            fallback_fn=lambda: "deterministic fallback report",
        )
        self.assertEqual(src_fb, "deterministic_fallback")
        self.assertEqual(text_fb, "deterministic fallback report")
        self.assertEqual(log_fb["status"], "FAILED")
        self.assertIn("503", log_fb["error"])

        self.ledger.record_agent_calls([log_ok, log_fb])
        self.assertEqual(len(self.ledger.read_agent_call_logs()), 2)
        self.assertEqual(len(self.ledger.read_failure_logs()), 1)

    # 7. Data drift calculation & 8. Model drift with insufficient actual observations
    def test_05_data_drift_and_model_drift_insufficient_observations(self):
        retrain_triggered_for = []
        drift_agent = DriftAgent(
            ledger_store=self.ledger,
            retrain_callback=lambda items: {
                "triggered": True,
                "captured": list(items),
            },
        )

        # Data drift with extreme shifted temperature (+40 °C)
        shifted_live = self.live_df.copy()
        shifted_live["temperature"] = shifted_live["temperature"] + 40.0
        data_drift = drift_agent.evaluate_data_drift(
            run_id="run_drift_test",
            live_df=shifted_live,
            reference_df=self.ref_df,
        )
        self.assertTrue(data_drift["temperature_2m"]["drift_detected"])
        self.assertEqual(
            data_drift["temperature_2m"]["action_taken"],
            "alert_team_and_schedule_extra_training_run",
        )

        # Model drift with NO future actual observations -> must report insufficient_observations
        sample_ledger = [
            {
                "run_id": "run_1",
                "metric": "Temperature",
                "forecast_value": 25.0,
                "target_timestamp": "2099-01-01T00:00:00",
            }
        ]
        model_drift_pending = drift_agent.evaluate_model_drift(
            run_id="run_drift_test",
            actual_observations_df=self.live_df,
            forecast_ledger_records=sample_ledger,
        )
        self.assertEqual(
            model_drift_pending["Temperature"]["status"], "insufficient_observations"
        )
        self.assertIsNone(model_drift_pending["Temperature"]["score"])
        self.assertFalse(model_drift_pending["Temperature"]["drift_detected"])

        # Model drift WHEN actual observations exist for target timestamps and error exceeds threshold
        matched_ts = pd.to_datetime(self.live_df["timestamp"].iloc[-3:]).dt.strftime(
            "%Y-%m-%dT%H:%M:%S"
        )
        matched_ledger = [
            {
                "run_id": f"past_{i}",
                "metric": "Temperature",
                "forecast_value": float(self.live_df["temperature"].iloc[-3 + i]) + 10.0,
                "target_timestamp": ts,
            }
            for i, ts in enumerate(matched_ts)
        ]
        model_drift_eval = drift_agent.evaluate_model_drift(
            run_id="run_drift_eval",
            actual_observations_df=self.live_df,
            forecast_ledger_records=matched_ledger,
        )
        self.assertEqual(model_drift_eval["Temperature"]["status"], "evaluated")
        self.assertTrue(model_drift_eval["Temperature"]["drift_detected"])

    # 9. Shared state propagation, 10. LangGraph execution, & 11. Logging behavior
    def test_06_langgraph_execution_shared_state_and_logging(self):
        mock_llm_resp = MagicMock()
        mock_llm_resp.status_code = 200
        mock_llm_resp.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": "KARACHI DAILY BULLETIN: All 24-hour forecasts verified."
                    }
                }
            ]
        }
        llm_client = LLMClient(
            api_key="mock_groq_key",
            http_post_fn=lambda *args, **kwargs: mock_llm_resp,
        )
        f_agent = ForecastAgent(ledger_store=self.ledger, use_remote_hopsworks=False)
        a_agent = AlertAgent(ledger_store=self.ledger)
        d_agent = DriftAgent(ledger_store=self.ledger)
        w_agent = WeatherReportAgent(llm_client=llm_client, ledger_store=self.ledger)

        # Run 1: Daily run -> executes all 4 nodes and persists state
        state_run1 = run_agentweather_pipeline(
            run_type="daily",
            run_id="run_langgraph_1",
            ledger_store=self.ledger,
            forecast_agent=f_agent,
            alert_agent=a_agent,
            drift_agent=d_agent,
            weather_report_agent=w_agent,
            live_df=self.live_df,
            reference_df=self.ref_df,
        )

        self.assertEqual(state_run1["node_statuses"]["forecast_agent"], "SUCCESS")
        self.assertEqual(state_run1["node_statuses"]["alert_agent"], "SUCCESS")
        self.assertEqual(state_run1["node_statuses"]["drift_agent"], "SUCCESS")
        self.assertEqual(state_run1["node_statuses"]["weather_report_agent"], "SUCCESS")
        self.assertTrue(state_run1["weather_report_generated"])
        self.assertEqual(state_run1["weather_report_source"], "llm")
        self.assertEqual(len(state_run1["forecasts"]), 8)

        # Verify logs persisted to Forecast Ledger, Agent Call Log, and Drift Log
        self.assertEqual(len(self.ledger.read_forecast_ledger()), 8)
        self.assertEqual(len(self.ledger.read_agent_call_logs()), 1)
        self.assertGreater(len(self.ledger.read_drift_logs()), 0)

        # Run 2: Hourly run with high-threshold alert agent (no new alerts) -> skips weather_report_agent
        # and verifies previous shared state (`previous_run_id`) was loaded from Forecast Ledger
        no_alert_thresholds = {
            "AQI": {"unit": "US AQI", "source": "test", "levels": [{"severity": "high", "min_value": 9999.0, "reason": "test", "actions": {}}]}
        }
        quiet_alert_agent = AlertAgent(
            thresholds=no_alert_thresholds, ledger_store=self.ledger
        )
        state_run2 = run_agentweather_pipeline(
            run_type="hourly",
            run_id="run_langgraph_2",
            ledger_store=self.ledger,
            forecast_agent=f_agent,
            alert_agent=quiet_alert_agent,
            drift_agent=d_agent,
            weather_report_agent=w_agent,
            live_df=self.live_df,
            reference_df=self.ref_df,
        )
        self.assertEqual(state_run2["previous_run_id"], "run_langgraph_1")
        self.assertEqual(len(state_run2["previous_forecasts"]), 8)
        self.assertFalse(state_run2["new_alerts_triggered"])
        self.assertFalse(state_run2["weather_report_generated"])
        self.assertEqual(
            state_run2["node_statuses"]["weather_report_agent"],
            "SKIPPED_HOURLY_NO_NEW_ALERT",
        )
        self.assertEqual(state_run1["forecast_status"], "SUCCESS")
        self.assertEqual(state_run1["alert_status"], "SUCCESS")
        self.assertEqual(state_run1["drift_status"], "SUCCESS")
        self.assertEqual(state_run1["report_status"], "SUCCESS")
        self.assertEqual(len(state_run1["agent_execution_log"]), 4)

    def test_07_agents_package_exports_and_default_disabled_remote_writes(self):
        from agents.state import WeatherAgentState
        from agents.forecast_agent import ForecastAgent as AForecastAgent
        from agents.alert_agent import AlertAgent as AAlertAgent
        from agents.drift_agent import DriftAgent as ADriftAgent
        from agents.weather_report_agent import WeatherReportAgent as AWeatherReportAgent
        from agents.graph import build_agentweather_graph

        self.assertIsNotNone(WeatherAgentState)
        self.assertIs(AForecastAgent, ForecastAgent)
        self.assertIs(AAlertAgent, AlertAgent)
        self.assertIs(ADriftAgent, DriftAgent)
        self.assertIs(AWeatherReportAgent, WeatherReportAgent)
        self.assertIsNotNone(build_agentweather_graph)

        # Verify remote writes are disabled by default
        default_ledger = LedgerStore(storage_dir=self.storage_path)
        self.assertFalse(default_ledger.enable_remote_writes)
        res = default_ledger.record_forecasts(
            [
                {
                    "run_id": "r1",
                    "metric": "Temperature",
                    "forecast_value": 25.0,
                    "target_timestamp": "2026-11-26T23:00:00",
                }
            ]
        )
        self.assertFalse(res["remote"]["executed"])
        self.assertEqual(
            res["remote"]["reason"],
            "remote_writes_disabled_pending_user_approval",
        )

    def test_08_bug1_remote_model_registry_no_silent_local_fallback(self):
        # When use_remote_hopsworks=True and remote registry lookup fails,
        # ForecastAgent must raise RuntimeError and never silently use local artifacts.
        failing_mr = MagicMock()
        failing_mr.get_model.return_value = None
        dummy_fs = MagicMock()

        remote_agent = ForecastAgent(
            ledger_store=self.ledger,
            use_remote_hopsworks=True,
            feature_store=dummy_fs,
            model_registry=failing_mr,
        )
        with self.assertRaises(RuntimeError) as ctx:
            remote_agent._resolve_registry_artifact_dir("aqi_lstm", 1)
        self.assertIn("aqi_lstm", str(ctx.exception))
        failing_mr.get_model.assert_called_once_with(name="aqi_lstm", version=1)

    def test_09_bug2_drift_agent_uses_live_features_df_from_shared_state(self):
        f_agent = ForecastAgent(ledger_store=self.ledger, use_remote_hopsworks=False)
        d_agent = DriftAgent(ledger_store=self.ledger)

        custom_live = self.live_df.copy()
        custom_live["temperature"] = custom_live["temperature"] + 42.0

        state_after_forecast = f_agent.run_node(
            {"run_id": "run_bug2", "node_statuses": {}, "errors": []},
            raw_df=custom_live,
        )
        self.assertIn("live_features_df", state_after_forecast)
        self.assertEqual(len(state_after_forecast["live_features_df"]), len(custom_live))

        # Mock load_default_live_df to raise if called: DriftAgent must use state["live_features_df"]
        d_agent.load_default_live_df = MagicMock(
            side_effect=AssertionError("Should not read merged_data.csv when state has live_features_df")
        )
        state_after_drift = d_agent.run_node(
            state_after_forecast,
            reference_df=self.ref_df,
        )
        d_agent.load_default_live_df.assert_not_called()
        self.assertEqual(state_after_drift["drift_status"], "SUCCESS")
        self.assertTrue(state_after_drift["data_drift"]["temperature_2m"]["drift_detected"])

    def test_10_bug3_bug4_bug5_schema_types_timezone_and_error_surfacing(self):
        # Bug 3: All forecast records have string model_version ("1", "2", "baseline")
        f_agent = ForecastAgent(ledger_store=self.ledger, use_remote_hopsworks=False)
        forecasts, _, _ = f_agent.generate_forecasts(
            run_id="run_bug3", raw_df=self.live_df
        )
        for metric, entry in forecasts.items():
            self.assertIsInstance(
                entry["model_version"],
                str,
                f"Expected str model_version for {metric}, got {type(entry['model_version'])}",
            )
        self.assertEqual(forecasts["AQI"]["model_version"], "1")
        self.assertEqual(forecasts["Temperature"]["model_version"], "2")
        self.assertEqual(forecasts["Precipitation"]["model_version"], "baseline")

        # Bug 4 & Bug 5: _prepare_remote_dataframe enforces float64 on all-None score,
        # str on model_version, and converts naive Asia/Karachi timestamps (23:00) to UTC (18:00).
        prepared_forecasts_df = LedgerStore._prepare_remote_dataframe(
            list(forecasts.values()), event_time="target_timestamp"
        )
        self.assertEqual(prepared_forecasts_df["forecast_value"].dtype, np.float64)
        self.assertTrue(
            all(isinstance(v, str) for v in prepared_forecasts_df["model_version"])
        )
        # 2026-11-26T23:00:00 Asia/Karachi == 2026-11-26 18:00:00+00:00 UTC
        expected_utc = pd.Timestamp("2026-11-26 18:00:00+00:00")
        self.assertEqual(prepared_forecasts_df["target_timestamp"].iloc[0], expected_utc)

        # Tz-aware timestamp converts directly to UTC without double-shifting
        tz_series = pd.Series(["2026-11-26T23:00:00+05:00", "2026-11-26T18:00:00Z"])
        utc_series = LedgerStore._normalize_timestamp_series_to_utc(tz_series)
        self.assertEqual(utc_series.iloc[0], expected_utc)
        self.assertEqual(utc_series.iloc[1], expected_utc)

        # All-None score column in drift records becomes float64 (NaN), not object
        pending_drift_records = [
            {
                "run_id": "run_bug4",
                "timestamp": "2026-11-26T23:00:00",
                "metric": "Temperature",
                "drift_type": "model_drift",
                "method": "recent_rmse_to_validation_rmse_ratio",
                "score": None,
                "threshold": 1.35,
                "drift_detected": False,
                "status": "insufficient_observations",
                "action_taken": "pending",
                "details": {"matched": 0},
            }
        ]
        prepared_drift_df = LedgerStore._prepare_remote_dataframe(
            pending_drift_records, event_time="timestamp"
        )
        self.assertEqual(prepared_drift_df["score"].dtype, np.float64)
        self.assertTrue(np.isnan(prepared_drift_df["score"].iloc[0]))

        # Bug 4: Surfacing persistence errors in shared state
        err_ledger = MagicMock()
        err_ledger.record_forecasts.return_value = {
            "local_saved": 8,
            "remote": {"executed": False, "error": "Simulated remote persistence failure"},
        }
        f_agent_err = ForecastAgent(ledger_store=err_ledger, use_remote_hopsworks=False)
        err_state = f_agent_err.run_node(
            {"run_id": "run_err", "node_statuses": {}, "errors": []},
            raw_df=self.live_df,
        )
        self.assertEqual(err_state["forecast_status"], "FAILED_REMOTE_WRITE")
        self.assertEqual(
            err_state["node_statuses"]["forecast_agent"], "FAILED_REMOTE_WRITE"
        )
        self.assertTrue(
            any("Simulated remote persistence failure" in e for e in err_state["errors"])
        )

    def test_11_gap1_shared_state_reconstruction_from_local_and_remote_forecast_ledger(self):
        f_agent = ForecastAgent(ledger_store=self.ledger, use_remote_hopsworks=False)
        forecasts, _, _ = f_agent.generate_forecasts(
            run_id="run_remote_1", raw_df=self.live_df
        )
        entries_run1 = list(forecasts.values())

        # Case A: Local forecast_ledger.jsonl fallback when shared_state.json is absent
        self.ledger.record_forecasts(entries_run1)
        self.assertFalse(self.ledger.shared_state_path.exists())
        recovered_local = self.ledger.load_previous_shared_state()
        self.assertEqual(recovered_local["run_id"], "run_remote_1")
        self.assertEqual(len(recovered_local["forecasts"]), 8)
        self.assertEqual(
            recovered_local["state_source"], "local_forecast_ledger_jsonl"
        )

        # Case B: Stateless runner (no local shared_state.json or forecast_ledger.jsonl)
        # recovering previous shared state from Hopsworks forecast_ledger v1
        stateless_dir = self.storage_path / "stateless_runner"
        older_entries = [
            {
                **rec,
                "run_id": "run_20261125T180000Z_older",
                "target_timestamp": "2026-11-25T18:00:00Z",
                "metadata": json.dumps(rec.get("metadata", {})),
            }
            for rec in entries_run1
        ]
        latest_entries = [
            {
                **rec,
                "run_id": "run_20261126T182805Z_b871f22c",
                "target_timestamp": "2026-11-26T18:00:00Z",
                "metadata": json.dumps(rec.get("metadata", {})),
            }
            for rec in entries_run1
        ]
        remote_df = pd.DataFrame(older_entries + latest_entries)

        mock_fg = MagicMock()
        mock_fg.read.return_value = remote_df
        mock_fs = MagicMock()
        mock_fs.get_feature_group.return_value = mock_fg

        remote_ledger = LedgerStore(
            storage_dir=stateless_dir,
            enable_remote_writes=False,
            feature_store=mock_fs,
        )
        recovered_remote = remote_ledger.load_previous_shared_state(
            use_remote_hopsworks=True
        )
        self.assertEqual(
            recovered_remote["run_id"], "run_20261126T182805Z_b871f22c"
        )
        self.assertEqual(len(recovered_remote["forecasts"]), 8)
        self.assertIsInstance(
            recovered_remote["forecasts"]["Wind direction"]["metadata"], dict
        )
        self.assertEqual(
            recovered_remote["state_source"], "hopsworks:forecast_ledger_v1"
        )
        mock_fs.get_feature_group.assert_called_once_with(
            name="forecast_ledger", version=1
        )

    def test_12_gap2_model_drift_wind_direction_rain_probability_and_default_live_window(self):
        drift_agent = DriftAgent(ledger_store=self.ledger)
        transformed_obs = transform_live_features_in_memory(self.live_df)
        matched_rows = transformed_obs.iloc[-4:]
        matched_ts = pd.to_datetime(matched_rows["timestamp"]).dt.strftime(
            "%Y-%m-%dT%H:%M:%S"
        )

        # Build historical forecast ledger entries for Wind direction and Rain probability
        # with large errors at matched timestamps
        wind_and_rain_ledger = []
        for idx, (_, row) in enumerate(matched_rows.iterrows()):
            ts_str = matched_ts.iloc[idx]
            # Opposite wind direction vector (-sin, -cos) -> high 2D vector error
            opp_sin = -float(row["wind_direction_sin"])
            opp_cos = -float(row["wind_direction_cos"])
            opp_deg = float((np.degrees(np.arctan2(opp_sin, opp_cos)) + 360.0) % 360.0)
            wind_and_rain_ledger.append(
                {
                    "run_id": f"hist_run_{idx}",
                    "metric": "Wind direction",
                    "forecast_value": opp_deg,
                    "target_timestamp": ts_str,
                    "metadata": {
                        "predicted_sin": opp_sin,
                        "predicted_cos": opp_cos,
                    },
                }
            )
            # Invert binary rain occurrence -> high Brier probability error
            actual_rain = 1.0 if float(row["precipitation"]) > 0.1 else 0.0
            bad_prob = 0.95 if actual_rain == 0.0 else 0.05
            wind_and_rain_ledger.append(
                {
                    "run_id": f"hist_run_{idx}",
                    "metric": "Rain probability",
                    "forecast_value": bad_prob,
                    "target_timestamp": ts_str,
                }
            )

        self.ledger.record_forecasts(wind_and_rain_ledger)

        # Run DriftAgent.run_node WITHOUT passing actual_observations_df explicitly;
        # it must default to state["live_features_df"] and evaluate Wind direction & Rain probability
        state_in = {
            "run_id": "run_gap2_node",
            "live_features_df": self.live_df,
            "forecast_ledger_entries": [],
            "node_statuses": {},
            "errors": [],
        }
        state_out = drift_agent.run_node(
            state_in,
            reference_df=self.ref_df,
        )
        model_drift = state_out["model_drift"]
        self.assertEqual(model_drift["Wind direction"]["status"], "evaluated")
        self.assertTrue(model_drift["Wind direction"]["drift_detected"])
        self.assertEqual(
            model_drift["Wind direction"]["details"]["matched_observations"], 4
        )

        self.assertEqual(model_drift["Rain probability"]["status"], "evaluated")
        self.assertTrue(model_drift["Rain probability"]["drift_detected"])
        self.assertEqual(
            model_drift["Rain probability"]["details"]["matched_observations"], 4
        )

        # Future unmatched timestamps must continue reporting insufficient_observations
        future_only = drift_agent.evaluate_model_drift(
            run_id="run_future_only",
            actual_observations_df=self.live_df,
            forecast_ledger_records=[
                {
                    "run_id": "fut_1",
                    "metric": "Wind direction",
                    "forecast_value": 180.0,
                    "target_timestamp": "2099-01-01T00:00:00",
                },
                {
                    "run_id": "fut_1",
                    "metric": "Rain probability",
                    "forecast_value": 0.5,
                    "target_timestamp": "2099-01-01T00:00:00",
                },
            ],
        )
        self.assertEqual(
            future_only["Wind direction"]["status"], "insufficient_observations"
        )
        self.assertEqual(
            future_only["Rain probability"]["status"], "insufficient_observations"
        )

    def test_13_gap3_cli_exits_nonzero_on_error_and_zero_on_success(self):
        import run_phase4_agents

        failed_state = {
            "run_id": "run_cli_fail",
            "run_type": "hourly",
            "feature_source": "local_offline_backup:merged_data.csv",
            "feature_timestamp": "2026-11-25T23:00:00",
            "target_timestamp": "2026-11-26T23:00:00",
            "node_statuses": {"forecast_agent": "FAILED_REMOTE_WRITE"},
            "forecasts": {},
            "alerts": [],
            "new_alerts_triggered": False,
            "drift_detected": False,
            "retrain_triggered": False,
            "weather_report_generated": False,
            "errors": ["ForecastAgent remote write error: simulated failure"],
        }
        with patch("sys.argv", ["run_phase4_agents.py", "--run-type", "hourly"]):
            with patch(
                "run_phase4_agents.run_agentweather_pipeline",
                return_value=failed_state,
            ):
                with self.assertRaises(SystemExit) as ctx:
                    run_phase4_agents.main()
                self.assertEqual(ctx.exception.code, 1)

        ok_state = {
            **failed_state,
            "run_id": "run_cli_ok",
            "node_statuses": {"forecast_agent": "SUCCESS"},
            "errors": [],
        }
        with patch("sys.argv", ["run_phase4_agents.py", "--run-type", "hourly"]):
            with patch(
                "run_phase4_agents.run_agentweather_pipeline",
                return_value=ok_state,
            ):
                # Must not raise SystemExit on clean runs
                run_phase4_agents.main()


if __name__ == "__main__":
    unittest.main()
