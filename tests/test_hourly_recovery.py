import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
import yaml

from hourly_schedule import record_delivery
from phase6.dashboard.data_loader import freshness_status
from upload_to_hopworks import observation_batch


def workflow(name):
    path = Path(__file__).resolve().parents[1] / ".github" / "workflows" / (name + ".yml")
    return yaml.load(path.read_text(), Loader=yaml.BaseLoader)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.hour = pd.Timestamp("2026-12-18T08:00:00Z")
        self.live = pd.DataFrame({"timestamp": [self.hour]})
        self.meta = {"feature_timestamp": "2026-12-18T13:00", "target_timestamp": "2026-12-19T13:00"}

    def test_observations_only_missing_within_lookback_and_current(self):
        stamps = pd.date_range(end=self.hour, periods=75, freq="h")
        batch = pd.DataFrame({"timestamp": stamps, "temperature": range(75)})
        known = batch.iloc[3:-1]
        result = observation_batch(batch, known, self.hour)
        self.assertEqual(result.temperature.tolist(), [2, 74])
        self.assertEqual(len(observation_batch(batch, batch, self.hour)), 1)

    def test_invalid_input_and_unknown_history_block_writes(self):
        for data, stored in [(self.live, self.live.iloc[:0]), (self.live, pd.DataFrame({"timestamp":[None]})),
                             (pd.concat([self.live]*2), self.live),
                             (self.live + pd.Timedelta(hours=1), self.live)]:
            with self.assertRaises(RuntimeError):
                observation_batch(data, stored, self.hour)

    def test_dashboard_converts_utc_and_flags_each_stale_source(self):
        labels, warning = freshness_status(self.live, self.meta, self.hour)
        self.assertIn("Observation 2026-12-18 13:00", labels)
        self.assertIn("Target (+24h) 2026-12-19 13:00", labels)
        self.assertFalse(warning)
        later = self.hour + pd.Timedelta(hours=5)
        _, warning = freshness_status(self.live, self.meta, later)
        self.assertEqual(warning.count("5 h behind"), 2)
        _, warning = freshness_status(pd.DataFrame({"timestamp":[later]}), self.meta, later)
        self.assertIn("Forecast origin is stale", warning)
        self.assertNotIn("Observation is stale", warning)

    def test_unknown_and_expired_are_not_fresh(self):
        _, warning = freshness_status(None, {}, self.hour)
        self.assertEqual(warning.count("unavailable"), 3)
        _, warning = freshness_status(self.live, self.meta, self.hour + pd.Timedelta(days=1))
        self.assertIn("target has passed", warning)

    def test_delivery_classified_by_completion_not_trigger(self):
        state = {"run_id":"sample","forecasts":{"AQI":self.meta}}
        for elapsed, expected in [(59, "on-time"), (60, "delayed")]:
            with patch("hourly_schedule.pd.Timestamp", wraps=pd.Timestamp) as stamp, patch("builtins.print") as log:
                stamp.now.return_value = self.hour + pd.Timedelta(minutes=elapsed)
                record_delivery(state)
                self.assertIn("delivery=" + expected, log.call_args.args[0])

    def test_ingestion_lock_stops_before_training(self):
        hourly = workflow("hourly_ingestion")
        self.assertNotIn("concurrency", hourly)
        lock = hourly["jobs"]["hourly_pipeline"]["concurrency"]
        self.assertEqual(lock, {"group":"agentweather-hourly-ingestion", "cancel-in-progress":"false"})
        self.assertNotEqual(lock["group"], workflow("daily_training")["concurrency"]["group"])
        self.assertIn("workflow_call", hourly["on"])
        self.assertEqual(hourly["on"]["schedule"], [{"cron":"6,26,46 * * * *"}])

    def test_only_one_followup_on_crossing_utc_hour(self):
        recovery = workflow("hourly_recovery")
        trigger = recovery["on"]["workflow_run"]
        self.assertEqual(trigger["branches"], ["main"])
        self.assertEqual(trigger["types"], ["completed"])
        self.assertEqual(set(trigger["workflows"]), {workflow(n)["name"] for n in ("hourly_ingestion","daily_training")})
        gate = recovery["jobs"]["boundary"]
        self.assertIn("event == 'schedule'", gate["if"])
        self.assertIn("head_repository.full_name == github.repository", gate["if"])
        follow = recovery["jobs"]["current_hour"]
        self.assertEqual(follow["permissions"], {"contents":"write","issues":"write"})
        self.assertEqual(follow["uses"], "./.github/workflows/hourly_ingestion.yml")
        self.assertEqual(follow["if"], "needs.boundary.outputs.crossed == 'true'")
        for end, expected in [("2026-12-18T23:59:59Z", ""), ("2026-12-19T00:00:00Z", "crossed=true")]:
            with tempfile.NamedTemporaryFile() as out:
                env = dict(os.environ, START="2026-12-18T23:42:00Z", END=end, GITHUB_OUTPUT=out.name)
                subprocess.run(["bash","-e","-c",gate["steps"][0]["run"]],env=env,check=True)
                self.assertEqual(out.read().decode().strip(),expected)
