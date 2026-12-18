import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import yaml

from phase4.forecast_agent import ForecastAgent, ForecastOriginMismatch
from upload_to_hopworks import verified_feature_batch


class LockedHourTests(unittest.TestCase):
    hour = pd.Timestamp("2026-12-18T18:00Z")

    def setUp(self):
        self.frame = pd.DataFrame({
            "timestamp": pd.date_range(end=self.hour, periods=74, freq="h"),
            "location": "karachi",
            "temperature": range(74),
        })

    def test_refresh_keeps_prior_values_and_recovers_only_gaps(self):
        for gap in (1, 10, 24, 30):
            with self.subTest(gap=gap):
                stored = self.frame.iloc[:-gap].copy()
                stored["temperature"] = -3
                result = verified_feature_batch(self.frame, stored, self.hour)
                self.assertEqual(len(result), max(gap, 24))
                self.assertEqual(result.temperature.tolist(),
                                 [-3] * max(24-gap, 0) + list(range(74-gap, 74)))
                self.assertEqual(result.timestamp.tolist(), self.frame.timestamp.tail(len(result)).tolist())

    def test_refuses_missing_hour_in_required_window(self):
        with self.assertRaisesRegex(RuntimeError, "Incomplete"):
            verified_feature_batch(self.frame.drop(index=68), self.frame.iloc[:-10], self.hour)

    def test_existing_current_row_is_not_duplicated(self):
        result = verified_feature_batch(self.frame, self.frame, self.hour)
        self.assertEqual(result.timestamp.nunique(), 24)
        self.assertEqual(len(result), 24)

    def test_workflow_passes_same_lock_to_agents_and_ingestion(self):
        path = Path(__file__).resolve().parents[1] / ".github/workflows/hourly_ingestion.yml"
        steps = yaml.load(path.read_text(), Loader=yaml.BaseLoader)["jobs"]["hourly_pipeline"]["steps"]
        self.assertEqual([s["env"]["EXPECTED_FORECAST_HOUR"] for s in steps
                          if "EXPECTED_FORECAST_HOUR" in s.get("env", {})],
                         ["${{ steps.slot.outputs.hour }}"] * 2)

    @patch.dict(os.environ, EXPECTED_FORECAST_HOUR="2026-12-18T18:00:00+00:00")
    def test_stale_or_mixed_forecasts_never_reach_ledger(self):
        store = Mock()
        agent = ForecastAgent(ledger_store=store)
        entries = {"AQI": {"feature_timestamp": "2026-12-18T13:00:00"},
                   "Humidity": {"feature_timestamp": "2026-12-18T23:00:00"}}
        with patch.object(agent, "generate_forecasts", return_value=(entries, {}, "remote")):
            with self.assertRaises(ForecastOriginMismatch):
                agent.run_node({})
        store.record_forecasts.assert_not_called()

    @patch.dict(os.environ, EXPECTED_FORECAST_HOUR="2026-12-18T18:00:00+00:00")
    def test_karachi_time_matches_utc_lock(self):
        store = Mock()
        store.record_forecasts.return_value = {}
        agent = ForecastAgent(ledger_store=store)
        entry = {"feature_timestamp":"2026-12-18T23:00:00", "target_timestamp":"2026-12-19T23:00:00"}
        with patch.object(agent, "generate_forecasts", return_value=(
                {"AQI": entry}, dict(entry, latest_observations={}), "remote")):
            self.assertEqual(agent.run_node({})["forecast_status"], "SUCCESS")
        store.record_forecasts.assert_called_once()
