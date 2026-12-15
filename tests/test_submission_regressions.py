from datetime import date
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import pandas as pd

from forecast_ledger_state import STATE_FEATURE_GROUP, latest_checkpoint
from ingest_features import ingest_backfill
from model_registry_champions import (
    ACTIVE_CHAMPION_CONTRACT,
    APPROVAL_FILENAME,
    APPROVED_DESCRIPTION_PREFIX,
    artifact_digests,
    resolve_registry_champion,
)
from phase4.alert_agent import AlertAgent
from phase4.graph import should_run_weather_report
from phase4.ledger_store import LedgerStore


class SubmissionRegressionTests(unittest.TestCase):
    def test_backfill_keeps_exact_future_labels_and_separate_unlabelled_hours(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            ingest_backfill(date(2025, 12, 28), date(2025, 12, 31), output)
            features = pd.read_csv(output / "backfill_features.csv", index_col="timestamp")
            training = pd.read_csv(output / "backfill_training.csv", index_col="timestamp")
            forecast_only = pd.read_csv(output / "backfill_forecast_only.csv", index_col="timestamp")
            self.assertEqual((len(features), len(training), len(forecast_only)), (96, 72, 24))
            self.assertEqual(training.iloc[0]["target_aqi_24h"], features.iloc[24]["us_aqi"])
            self.assertTrue(forecast_only.filter(regex="^target_").isna().all().all())
            self.assertFalse(training.index.intersection(forecast_only.index).size)

    def test_state_checkpoint_restores_data_and_agent_decisions_in_a_fresh_store(self):
        with tempfile.TemporaryDirectory() as directory:
            fs = Mock()
            group = fs.get_or_create_feature_group.return_value
            fs.get_feature_group.return_value = group
            writer = LedgerStore(Path(directory) / "writer", enable_remote_writes=True, feature_store=fs)
            graph_state = {
                "run_id": "run_20261215T100000Z_fixture",
                "run_timestamp": "2026-12-15T10:00:00+00:00",
                "alerts": [{"metric": "AQI", "severity": "unhealthy", "audience": "general_public"}],
                "weather_report": "Weather bulletin",
                "live_features_df": pd.DataFrame({"timestamp": [pd.Timestamp("2026-12-15")], "us_aqi": [155]}),
                "drift_events": [{"metric": "AQI", "score": 0.5}],
                "agent_execution_log": [{"agent": "alert_agent", "status": "SUCCESS"}],
                "node_statuses": {"alert_agent": "SUCCESS"},
                "errors": [],
            }
            with patch("phase4.ledger_store.insert_and_materialize") as write:
                writer.save_shared_state(graph_state)
            group.read.return_value = write.call_args.args[1]
            reader = LedgerStore(Path(directory) / "reader", feature_store=fs)
            self.assertFalse(reader.shared_state_path.exists())
            remote = reader.read_remote_shared_state()
            fs.get_feature_group.assert_called_with(name=STATE_FEATURE_GROUP[0], version=1)
            self.assertEqual(remote["alerts"], graph_state["alerts"])
            self.assertEqual(remote["agent_execution_log"], graph_state["agent_execution_log"])
            self.assertEqual(remote["drift_events"], graph_state["drift_events"])
            pd.testing.assert_frame_equal(remote["live_features_df"], graph_state["live_features_df"])
            failed = group.read.return_value.assign(completed=False)
            self.assertEqual(latest_checkpoint(failed), {})

    def test_model_approval_uses_manifest_and_never_selects_a_corrupt_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model.keras").write_bytes(b"validated candidate artifact")
            approval = {
                "metric": "AQI", "model_name": "aqi_lstm", "incumbent_version": 1,
                "evaluation_metric": "RMSE", "direction": "lower", "candidate": 12.0,
                "incumbent": 17.0, "baseline": 20.0, "validation_rmse": 12.0,
                "artifact_sha256": artifact_digests(root),
            }
            (root / APPROVAL_FILENAME).write_text(json.dumps(approval))
            promoted = Mock(version=2, description=APPROVED_DESCRIPTION_PREFIX)
            promoted.download.return_value = directory
            orphan = Mock(version=3, description="Model registered without an approval manifest")
            registry = Mock()
            registry.get_models.return_value = [orphan, promoted]
            config = ACTIVE_CHAMPION_CONTRACT["AQI"]
            self.assertEqual(resolve_registry_champion(registry, "AQI", config)[0], 2)
            orphan.download.assert_not_called()
            (root / "model.keras").write_bytes(b"artifact no longer matches")
            self.assertEqual(resolve_registry_champion(registry, "AQI", config), (1, None))

    def test_alert_episode_stays_active_without_another_hourly_report(self):
        agent = AlertAgent()

        def evaluate(value, previous=(), run_type="hourly", hour="23"):
            return agent.run_node({
                "run_id": "fixture",
                "run_type": run_type,
                "forecasts": {"AQI": {"forecast_value": value, "target_timestamp": f"2026-12-16T{hour}:00:00"}},
                "previous_alerts": list(previous),
            })

        first = evaluate(110)
        self.assertTrue(first["new_alerts_triggered"])
        self.assertEqual(should_run_weather_report(first), "weather_report_agent")
        continuing = evaluate(115, first["alerts"], hour="22")
        self.assertEqual(len(continuing["alerts"]), 3)
        self.assertEqual(continuing["new_alerts"], [])
        self.assertNotEqual(should_run_weather_report(continuing), "weather_report_agent")
        self.assertEqual(should_run_weather_report(evaluate(115, first["alerts"], "daily")), "weather_report_agent")
        self.assertTrue(evaluate(170, continuing["alerts"])["new_alerts_triggered"])
        cleared = evaluate(40, continuing["alerts"])
        self.assertTrue(evaluate(110, cleared["alerts"])["new_alerts_triggered"])


if __name__ == "__main__":
    unittest.main()
