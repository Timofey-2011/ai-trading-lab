from contextlib import contextmanager
import os


@contextmanager
def tracked_run(root, enabled, params):
    if not enabled:
        yield None
        return
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    import mlflow

    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(root / 'mlflow.sqlite3').as_posix()}")
    name = "AI Trading Lab Walk-Forward"
    experiment = mlflow.get_experiment_by_name(name)
    experiment_id = experiment.experiment_id if experiment else mlflow.create_experiment(
        name, artifact_location=(root / "mlflow-artifacts").as_uri()
    )
    with mlflow.start_run(experiment_id=experiment_id) as run:
        mlflow.log_params(params)
        yield run
