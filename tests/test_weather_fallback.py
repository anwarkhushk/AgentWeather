import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, Mock

import pandas as pd

from phase6.dashboard.data_loader import prefer_live_snapshot, REQUIRED_LIVE_OBSERVATION_COLUMNS
from weather_fallback import (fallback_decision, fetch_snapshot, inputs, publish, ingest,
                              public_snapshot, FrozenQuota)
from weather_snapshot import METRICS, validate


class QuotaFallbackTests(unittest.TestCase):
    def setUp(self):
        self.hour = pd.Timestamp.now(tz="UTC").floor("h")
        origin = self.hour.tz_convert("Asia/Karachi").tz_localize(None)
        self.timestamps = pd.date_range(end=origin, periods=24, freq="h")
        self.frame = pd.DataFrame({k: 1.0 for k in REQUIRED_LIVE_OBSERVATION_COLUMNS},
                                  index=range(24))
        self.frame["timestamp"] = self.timestamps
        common = dict(run_id="test", feature_timestamp=origin.isoformat(),
                      target_timestamp=(origin + pd.Timedelta(hours=24)).isoformat())
        self.state = dict(**common, run_timestamp=self.hour.isoformat(), run_type="daily",
                          forecasts={m:dict(**common, metric=m, forecast_value=1) for m in METRICS},
                          alerts=[], new_alerts_triggered=False, weather_report="Bulletin",
                          weather_report_source="test", weather_report_generated=True,
                          drift_detected=False, retrain_triggered=False, drift_logs=[],
                          agent_call_logs=[dict(agent_name="alert_agent", prompt="private-example",
                                                error="sensitive-example", status="FAILED")],
                          node_statuses={k+"_agent":"SUCCESS" for k in ("forecast","alert","drift","weather_report")})
        env = patch.dict(os.environ, EXPECTED_FORECAST_HOUR=self.hour.isoformat(),
                         INPUT_RUN_TYPE="auto", GITHUB_RUN_ID="test", HOPSWORKS_API_KEY="test-credential")
        env.start()
        self.addCleanup(env.stop)

    def test_snapshot_precedence_and_locked_hour(self):
        snap = public_snapshot(self.state, self.frame, {})
        self.assertEqual(fallback_decision(snap, self.hour, "daily"), "skip")
        primary = {"shared_state": self.state}
        self.assertIs(prefer_live_snapshot(primary,snap),primary)
        bundle = prefer_live_snapshot({},snap)
        self.assertEqual(bundle["data_source"],"github_fallback")
        self.assertEqual(len(bundle["agent_failure_log"]),1)
        with self.assertRaises(ValueError):
            public_snapshot(self.state,self.frame,snap)
        with self.assertRaises(ValueError):
            fallback_decision(snap,self.hour - pd.Timedelta(hours=1),"daily")

    def test_missing_hour_incomplete_and_invalid_outputs(self):
        with patch("weather_fallback.pd.read_csv",return_value=self.frame.iloc[:-1]):
            with self.assertRaises(ValueError):
                inputs(self.hour)
        for change in (dict(target_timestamp=self.hour.isoformat()), dict(node_statuses={}),
                       dict(forecasts={}), dict(errors=["failure"])):
            with self.assertRaises(ValueError):
                validate(dict(self.state,**change))
        self.state["forecasts"]["AQI"]["forecast_value"] = float("nan")
        with self.assertRaises(ValueError):
            validate(self.state)

    def test_git_roundtrip_no_prompts_or_files_from_checkout(self):
        previous = Path.cwd()
        with TemporaryDirectory() as tmp, patch.dict(os.environ,RUNNER_TEMP=tmp):
            try:
                os.chdir(tmp)
                subprocess.run(["git","init","--bare","-q","test.git"],check=True)
                subprocess.run(["git","init","-q"],check=True)
                subprocess.run(["git","remote","add","origin",str(Path(tmp)/"test.git")],check=True)
                store = Mock(snapshot=fetch_snapshot(),shared_state_path=Path("state.json"))
                store.shared_state_path.write_text(json.dumps(self.state))
                publish(store,self.frame)
                snap = fetch_snapshot()
                self.assertEqual(validate(snap["state"]),self.hour)
                self.assertNotIn("private-example",json.dumps(snap))
                self.assertNotIn("sensitive-example",json.dumps(snap))
                paths = subprocess.check_output(["git","ls-tree","--name-only",snap["parent"]])
                self.assertEqual(paths.splitlines(),[b"checkpoint.enc",b"live.json"])
            finally:
                os.chdir(previous)

    @patch("weather_fallback.inputs")
    @patch("ingest_features.ingest_live")
    @patch("upload_to_hopworks.main")
    @patch("hopsworks.login")
    def test_only_frozen_quota_selects_fallback(self, login, upload, live, check):
        job = login.return_value.get_jobs_api.return_value.get_job.return_value
        last = Mock(state="FAILED", submission_time=self.hour.isoformat(), id=1)
        job.get_executions.return_value = [last]
        with TemporaryDirectory() as tmp, patch.dict(os.environ,GITHUB_OUTPUT=tmp+"/result"):
            with patch("weather_fallback._frozen_quota",return_value=True):
                ingest()
                upload.assert_not_called()
            last.state="FINISHED"
            upload.side_effect = [RuntimeError("schema"), FrozenQuota("frozen"), None]
            with self.assertRaisesRegex(RuntimeError, "schema"):
                ingest()
            ingest()
            ingest()
            self.assertEqual(Path(tmp+"/result").read_text().splitlines(),
                             ["storage=fallback","storage=fallback","storage=primary"])
