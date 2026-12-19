import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import materialization as m


def execution(state, success=None, number=328700):
    return SimpleNamespace(id=number, state=state, final_status=state, success=success,
                           submission_time="2026-12-17T01:14:30.000Z")


class MaterializationSafety(unittest.TestCase):
    def setUp(self):
        self.project = Mock()
        self.job = Mock(config={})
        self.job.name = "weather_features_2_offline_fg_materialization"
        self.group = Mock()
        self.group.insert.return_value = self.job, None
        self.job.run.return_value = execution("NEW")
        self.project.get_jobs_api.return_value.get_jobs.return_value = [self.job]

    def wait(self):
        m.wait_for_materializations(self.project, ("weather_features_2",), timeout=0)

    def test_killed_no_longer_blocks(self):
        self.job.get_executions.return_value = [execution("KILLED", False)]
        self.wait()

    def test_old_active_beyond_first_three_is_never_ignored(self):
        self.job.get_executions.return_value = [execution("FINISHED", True)] * 3 + [execution("INITIALIZING")]
        with self.assertRaisesRegex((RuntimeError, TimeoutError), "328700"):
            self.wait()
        self.job.run.assert_not_called()
        self.job.stop.assert_not_called()

    def test_unavailable_or_missing_job_fails_closed(self):
        self.job.get_executions.side_effect = ConnectionError()
        with self.assertRaises(ConnectionError):
            self.wait()
        with self.assertRaisesRegex(RuntimeError, "Cannot verify"):
            m.wait_for_materializations(self.project, m.TRAINING)

    def test_training_checks_both_historical_groups_only(self):
        jobs = [self.job]
        for group in m.TRAINING:
            job = Mock()
            job.name = group + "_offline_fg_materialization"
            job.get_executions.return_value = [execution("FINISHED", True)]
            jobs.append(job)
        self.project.get_jobs_api.return_value.get_jobs.return_value = jobs
        m.wait_for_materializations(self.project, m.TRAINING)
        self.job.get_executions.assert_not_called()
        jobs[-1].get_executions.return_value = [execution("RUNNING")]
        with self.assertRaises(TimeoutError):
            m.wait_for_materializations(self.project, m.TRAINING, timeout=0)

    @patch("materialization.sleep")
    def test_retry_only_failed_id_without_restaging(self, sleep):
        self.job.run.side_effect = [execution("NEW"), execution("NEW", number=2)]
        self.job.get_executions.side_effect = [[execution("FAILED", False)], [execution("FINISHED", True, 2)]]
        m.insert_and_materialize(self.group, [])
        self.group.insert.assert_called_once()
        self.assertEqual(self.job.run.call_count, 2)
        sleep.assert_called_once_with(15)

    @patch("materialization.WAIT_SECONDS", 0)
    def test_other_execution_success_cannot_mask_timeout(self):
        self.job.get_executions.return_value = [execution("FINISHED", True, 2), execution("INITIALIZING")]
        with self.assertRaisesRegex(TimeoutError, "328700"):
            m.insert_and_materialize(self.group, [])
        self.job.run.assert_called_once()
        self.job.stop.assert_not_called()

    def test_no_restart_after_kill(self):
        self.job.get_executions.return_value = [execution("KILLED", False)]
        with self.assertRaisesRegex(RuntimeError, "KILLED"):
            m.insert_and_materialize(self.group, [])
        self.job.run.assert_called_once()

    @patch("materialization.sleep")
    def test_aggregating_failed_logs_waits_for_terminal_state_before_retry(self, sleep):
        pending = execution("AGGREGATING_LOGS", False)
        pending.final_status = "FAILED"
        self.job.run.side_effect = [execution("NEW"), execution("NEW", number=2)]
        self.job.get_executions.side_effect = [
            [pending], [execution("FAILED", False)], [execution("FINISHED", True, 2)]
        ]
        m.insert_and_materialize(self.group, [])
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [8, 15])
        self.group.insert.assert_called_once()
        self.assertEqual(self.job.run.call_count, 2)

    @patch("materialization.sleep")
    def test_two_terminal_failures_recover_without_reinserting(self, sleep):
        self.job.run.side_effect = [execution("NEW", number=i) for i in range(3)]
        self.job.get_executions.side_effect = [
            [execution("FAILED", False, 0)], [execution("FAILED", False, 1)],
            [execution("FINISHED", True, 2)]
        ]
        m.insert_and_materialize(self.group, [])
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [15, 60])
        self.group.insert.assert_called_once()

    @patch("materialization.sleep")
    def test_never_launch_fourth_attempt(self, sleep):
        self.job.get_executions.return_value = [execution("FAILED", False)]
        with self.assertRaisesRegex(RuntimeError, "ended in FAILED"):
            m.insert_and_materialize(self.group, [])
        self.assertEqual(self.job.run.call_count, 3)
        self.group.insert.assert_called_once()

    def test_conflicting_active_execution_prevents_retry(self):
        self.job.get_executions.return_value = [execution("FAILED", False), execution("RUNNING", number=9)]
        with self.assertRaisesRegex(RuntimeError, "Concurrent"):
            m.insert_and_materialize(self.group, [])
        self.job.run.assert_called_once()

    @patch("materialization.sleep")
    def test_frozen_quota_stops_only_matching_execution_and_cleans_logs(self, sleep):
        failed = execution("FAILED", False)
        other = execution("FAILED", False, 20)
        other.download_logs = Mock()
        self.job.get_executions.return_value = [other, failed]
        paths = []

        def logs(path):
            stderr = m.Path(path) / "stderr.log"
            stderr.write_text('Spark submission failed: pods "driver" is forbidden: '
                              'exceeded quota: frozen, requested: requests.cpu=1')
            paths.append(stderr)
            return None, stderr

        failed.download_logs = logs
        with self.assertRaisesRegex(RuntimeError, "328700.*compute quota frozen"):
            m.insert_and_materialize(self.group, [])
        self.assertFalse(paths[0].exists())
        other.download_logs.assert_not_called()
        self.group.insert.assert_called_once()
        self.job.run.assert_called_once()
        sleep.assert_not_called()
        self.job.stop.assert_not_called()

    @patch("materialization.sleep")
    def test_non_frozen_or_missing_evidence_keeps_bounded_retry(self, sleep):
        for reason in ("is forbidden: exceeded quota: throttled,", "code=403", None):
            with self.subTest(reason=reason):
                def logs(path):
                    if reason is None:
                        raise OSError("archive unavailable")
                    stderr = m.Path(path) / "stderr.log"
                    stderr.write_text(reason)
                    return None, stderr

                failed = execution("FAILED", False)
                failed.download_logs = logs
                self.job.run.side_effect = [execution("NEW"), execution("NEW", number=2)]
                self.job.get_executions.side_effect = [[failed], [execution("FINISHED", True, 2)]]
                m.insert_and_materialize(self.group, [])
                sleep.assert_called_once_with(15)
                sleep.reset_mock()
