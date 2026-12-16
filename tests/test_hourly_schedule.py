import unittest
from unittest.mock import Mock, patch
import os

import pandas as pd

from forecast_ledger_state import encode_checkpoint
from hourly_schedule import decide, METRICS
from ingest_features import ingest_live


class HourlyScheduleTests(unittest.TestCase):
    def setUp(self):
        self.hour = pd.Timestamp("2026-12-16 02:00Z")
        self.rows = pd.DataFrame({
            "metric": sorted(METRICS), "run_id": "previous",
            "feature_timestamp": self.hour, "target_timestamp": self.hour + pd.Timedelta(hours=24),
        })
        self.states = pd.DataFrame([{
            "run_id": "previous", "completed": True,
            "checkpoint": encode_checkpoint({"run_type": "daily", "weather_report_generated": True}),
        }])
        self.fs = Mock()
        self.fs.get_feature_group.side_effect = lambda name, version: Mock(
            read=Mock(return_value=self.rows if name == "forecast_ledger" else self.states)
        )

    def test_repeated_tick_or_manual_dispatch_skips_completed_origin(self):
        for requested in ("hourly", "daily", "auto"):
            self.assertEqual(decide(self.fs, self.hour, requested), "skip")

    def test_partial_or_failed_run_does_not_replay(self):
        self.states["completed"] = False
        with self.assertRaises(RuntimeError):
            decide(self.fs, self.hour)
        self.states["completed"] = True
        self.rows = self.rows.iloc[:-1]
        with self.assertRaises(RuntimeError):
            decide(self.fs, self.hour)

    def test_delayed_tick_carries_bulletin_once(self):
        later = self.hour + pd.Timedelta(hours=5)
        self.assertEqual(decide(self.fs, later), "hourly")
        self.states["checkpoint"] = encode_checkpoint({"run_type": "hourly", "weather_report_generated": True})
        self.assertEqual(decide(self.fs, later), "daily")
        self.assertEqual(decide(self.fs, later, "hourly"), "hourly")

    def test_next_day(self):
        midnight = self.hour.normalize() + pd.Timedelta(days=1)
        self.assertEqual(decide(self.fs, midnight), "hourly")
        self.assertEqual(decide(self.fs, midnight + pd.Timedelta(hours=2)), "daily")

    def test_ledger_error_blocks_writes(self):
        self.fs.get_feature_group.side_effect = RuntimeError("unavailable")
        with self.assertRaises(RuntimeError):
            decide(self.fs, self.hour)

    @patch.dict(os.environ, EXPECTED_FORECAST_HOUR="2026-12-16T02:00:00+00:00")
    @patch("ingest_features.run_script")
    @patch("ingest_features.read_csv")
    @patch("ingest_features.normalize_aqi")
    @patch("ingest_features.construct_features")
    def test_stale_or_shifted_batch_cannot_publish(self, features, normalize, read, run):
        for hour in (6, 8):
            features.return_value = pd.DataFrame({"timestamp": [pd.Timestamp(2026, 12, 16, hour)]})
            with self.assertRaisesRegex(RuntimeError, "Refusing upload"):
                ingest_live(True)
        self.assertNotIn("upload_to_hopworks.py", [call.args[0] for call in run.call_args_list])
