from time import sleep


def insert_and_materialize(feature_group, dataframe):
    """Stage a batch once and retry its Hopsworks materialization once."""
    from hopsworks.client.exceptions import JobExecutionException

    # The SDK can still run a bootstrap job for a new Kafka topic.
    job, _ = feature_group.insert(
        dataframe,
        write_options={"start_offline_materialization": False, "wait_for_job": True},
    )
    if job is None:
        raise RuntimeError(f"No materialization job returned for {feature_group.name}")

    args = job.config.get("defaultArgs", "")
    try:
        execution = job.run(args=args, await_termination=True)
    except JobExecutionException:
        print(
            f"{job.name} failed. Retrying materialization in 15 seconds.",
            flush=True,
        )
        sleep(15)
        execution = job.run(args=args, await_termination=True)
    if execution is None or execution.success is not True:
        raise RuntimeError(f"Materialization success was not confirmed for {job.name}")
