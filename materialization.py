from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

# Only these versioned groups are consumed or written by each pipeline.
HOURLY = ("raw_aqi_2", "raw_weather_2", "raw_uv_1", "weather_features_2",
          "forecast_ledger_1", "forecast_ledger_state_1", "agent_call_log_1", "drift_log_1")
TRAINING = ("historical_aqi_features_1", "historical_multimetric_features_1")
WAIT_SECONDS = 600


def _terminal(ex):
    # Spark can publish a final status while still AGGREGATING_LOGS.
    return ex.state in {"FINISHED", "FAILED", "KILLED", "INITIALIZATION_FAILED",
                        "APP_MASTER_START_FAILED", "FRAMEWORK_FAILURE"} and ex.success is not None


def wait_for_materializations(project, groups, timeout=WAIT_SECONDS):
    names = {f"{group}_offline_fg_materialization" for group in groups}
    api = project.get_jobs_api()
    deadline = monotonic() + timeout
    while True:
        active = []
        jobs = {job.name: job for job in api.get_jobs()}
        if missing := names.difference(jobs):
            raise RuntimeError(f"Cannot verify materialization jobs: {sorted(missing)}")
        for name in sorted(names):
            job = jobs[name]
            # A failed status read must not be mistaken for an idle job.
            for ex in job.get_executions():
                if _terminal(ex):
                    continue
                label = f"{job.name} id={ex.id} state={ex.state} submitted={ex.submission_time}"
                if ex.state == "INITIALIZING" and ex.submission_time:
                    submitted = datetime.fromisoformat(ex.submission_time.replace("Z", "+00:00"))
                    if (datetime.now(timezone.utc) - submitted).total_seconds() >= WAIT_SECONDS:
                        raise RuntimeError(f"Stalled startup: {label}. Check pod logs. No cancellation or replay.")
                active.append(label)
        if not active:
            print("No conflicting materializations.")
            return
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Materialization wait expired: {active}. No cancellation or replay.")
        print(f"Waiting for {active}", flush=True)
        sleep(min(20, remaining))


class FrozenQuota(RuntimeError):
    """A confirmed frozen Spark quota, distinct from permission or data errors."""


def _frozen_quota(execution):
    """Inspect only the failed attempt. Never print or retain raw Spark logs."""
    try:
        with TemporaryDirectory() as folder:
            _, stderr = execution.download_logs(path=folder)
            if stderr:
                with Path(stderr).open(encoding="utf-8", errors="replace") as stream:
                    return any("is forbidden: exceeded quota: frozen," in line for line in stream)
    except Exception:
        # Unavailable archives are inconclusive. Keep the bounded retry policy.
        print(f"Could not check quota in archived logs for execution {execution.id}.")
    return False


def insert_and_materialize(feature_group, dataframe):
    """Stage once. Retry only an explicitly failed execution, never an ambiguous one."""
    job, _ = feature_group.insert(
        dataframe,
        write_options={"start_offline_materialization": False, "wait_for_job": True},
    )
    if job is None:
        raise RuntimeError(f"No materialization job returned for {feature_group.name}")

    args = job.config.get("defaultArgs", "")
    # One more bounded chance for consecutive terminal failures (330568, 330574).
    delays = (15, 60)
    for attempt in range(len(delays) + 1):
        execution = job.run(args=args, await_termination=False)
        if execution is None:
            raise RuntimeError(f"No execution started for {job.name}. Check for a concurrent run.")
        label = f"{job.name} id={execution.id}"
        print(f"Waiting for {label}", flush=True)
        deadline = monotonic() + WAIT_SECONDS
        while True:
            # Match the submitted ID, never the most recent job by position.
            executions = job.get_executions()
            current = next((ex for ex in executions if ex.id == execution.id), None)
            if current is not None and _terminal(current):
                break
            remaining = deadline - monotonic()
            if remaining <= 0:
                state = current.state if current is not None else "unknown"
                raise TimeoutError(f"{label} state={state}. Check pod logs. No cancellation or replay.")
            sleep(min(8, remaining))
        if current.success is True:
            return
        retryable = current.state in {"FAILED", "INITIALIZATION_FAILED", "APP_MASTER_START_FAILED"}
        if retryable and _frozen_quota(current):
            raise FrozenQuota(
                f"{label} ended in {current.state}. Hopsworks compute quota frozen. "
                "Check the usage dashboard. No materialization retry."
            )
        if attempt == len(delays) or not retryable:
            raise RuntimeError(f"{label} ended in {current.state}, final status {current.final_status}")
        delay = delays[attempt]
        if any(not _terminal(ex) for ex in executions if ex.id != execution.id):
            raise RuntimeError(f"Concurrent materialization for {job.name}. Refusing retry.")
        print(f"{label} failed. Retrying materialization in {delay} seconds.", flush=True)
        sleep(delay)
