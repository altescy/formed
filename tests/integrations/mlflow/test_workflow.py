from pathlib import Path

import pytest

mlflow = pytest.importorskip("mlflow")

from formed.integrations.mlflow.utils import get_execution_params  # noqa: E402
from formed.integrations.mlflow.workflow import MlflowWorkflowCallback, MlflowWorkflowOrganizer, use_mlflow_logger  # noqa: E402
from formed.workflow import (  # noqa: E402
    DefaultWorkflowExecutor,
    FilesystemWorkflowOrganizer,
    Metrics,
    MultiWorkflowCallback,
    WorkflowExecutionStatus,
    WorkflowCallback,
    WorkflowExecutionID,
    WorkflowExecutionInfo,
    WorkflowExecutionMetadata,
    WorkflowGraph,
    WorkflowSessionID,
    WorkflowSessionMetadata,
    WorkflowSessionStatus,
    step,
    use_reporter,
)


def test_annotations_without_graph_config() -> None:
    metadata = WorkflowExecutionMetadata(annotations={"items": [{"label": "a"}, None], "empty": [], "flag": False})
    info = WorkflowExecutionInfo(WorkflowGraph({}), metadata=metadata)
    assert get_execution_params(info) == {
        "annotations.items.0.label": "a",
        "annotations.items.1": None,
        "annotations.flag": False,
    }


@pytest.mark.parametrize("annotations", [{"a.b": 1, "a": {"b": 1}}, {"a": [1], "a.0": 2}])
def test_ambiguous_annotations(annotations) -> None:
    metadata = WorkflowExecutionMetadata(annotations=annotations)
    with pytest.raises(ValueError, match=r"Duplicate MLflow parameter.*annotations\.a\."):
        get_execution_params(WorkflowExecutionInfo(WorkflowGraph({}), metadata=metadata))


def test_annotation_logging_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session_id = WorkflowSessionID("group")
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())
    try:
        organizer = MlflowWorkflowOrganizer("annotations")
        ambiguous = WorkflowSessionMetadata(annotations={"a.b": 1, "a": {"b": 2}})
        with (
            pytest.raises(ValueError, match=r"annotations\.a\.b"),
            organizer.session(session_id, metadata=ambiguous),
        ):
            pass
        assert not organizer.exists(session_id)

        def reject_param(self, run_id, key, value):
            raise RuntimeError(key)

        with organizer.session(session_id):
            info = WorkflowExecutionInfo(WorkflowGraph({}), metadata=WorkflowExecutionMetadata(annotations={"x": 1}))
            with monkeypatch.context() as patch:
                patch.setattr(mlflow.MlflowClient, "log_param", reject_param)
                with pytest.raises(RuntimeError, match=r"annotations\.x"):
                    organizer.run(DefaultWorkflowExecutor(), info)
            organizer.run(DefaultWorkflowExecutor(), WorkflowGraph({}))
        client = mlflow.MlflowClient()
        experiment = client.get_experiment_by_name("annotations")
        assert experiment
        runs = client.search_runs([experiment.experiment_id])
        assert sorted(run.info.status for run in runs) == ["FAILED", "FINISHED", "FINISHED"]
    finally:
        mlflow.set_tracking_uri(previous)


def test_logs_metrics_from_non_cached_step(tmp_path: Path) -> None:
    previous_tracking_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(tmp_path.as_uri())
    try:

        @step("test_mlflow_workflow::non_cached_metrics", cacheable=False)
        def _() -> Metrics:
            return Metrics({"loss": 0.5})

        @step("test_mlflow_workflow::plain", cacheable=False)
        def plain() -> dict[str, float]:
            return {"unmarked": 1.0}

        graph = WorkflowGraph.from_json(
            {
                "steps": {
                    "metrics": {"type": "test_mlflow_workflow::non_cached_metrics"},
                    "plain": {"type": "test_mlflow_workflow::plain"},
                }
            }
        )
        experiment_name = "non-cached-metrics"

        DefaultWorkflowExecutor()(graph, callback=MlflowWorkflowCallback(experiment_name))

        client = mlflow.MlflowClient()
        experiment = client.get_experiment_by_name(experiment_name)
        assert experiment is not None
        runs = client.search_runs(experiment_ids=[experiment.experiment_id])
        assert any(run.data.metrics.get("loss") == 0.5 for run in runs)
        assert all("unmarked" not in run.data.metrics for run in runs)
    finally:
        mlflow.set_tracking_uri(previous_tracking_uri)


@step("test_mlflow_workflow::session", cacheable=False)
def session_step() -> int:
    return 1


@step("test_mlflow_workflow::reports", format="json")
def reported_score() -> Metrics:
    report = use_reporter()
    report("ignore me")
    report(Metrics({"loss": 1.0}, step=7))
    return Metrics({"score": 0.8})


class ReportSize(WorkflowCallback):
    def on_execution_start(self, execution_context):
        report = use_reporter()
        report(Metrics({"size": 3}))


def test_report_scopes_and_cached_final_metrics(tmp_path: Path) -> None:
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())
    try:
        organizer = FilesystemWorkflowOrganizer(
            tmp_path / "formed", callbacks=MlflowWorkflowCallback("reporting", log_execution_metrics=True)
        )
        graph = WorkflowGraph.from_json({"steps": {"evaluate": {"type": "test_mlflow_workflow::reports"}}})
        with organizer.session(WorkflowSessionID("scores")):
            report = use_reporter()
            report(Metrics({"best": 0.8}, step=3))
            for name in ("first", "second"):
                info = WorkflowExecutionInfo(graph, id=WorkflowExecutionID(name))
                organizer.run(DefaultWorkflowExecutor(), info, callback=ReportSize() if name == "first" else None)

        client = mlflow.MlflowClient()
        experiment = client.get_experiment_by_name("reporting")
        assert experiment
        runs = client.search_runs([experiment.experiment_id])
        assert len(runs) == 4
        by_name = {run.info.run_name: run for run in runs}
        assert by_name["scores"].data.metrics == {"best": 0.8}
        assert by_name["first"].data.metrics == {"size": 3, "evaluate/score": 0.8}
        assert by_name["second"].data.metrics == {"evaluate/score": 0.8}
        run_id = by_name["evaluate"].info.run_id
        assert len(client.get_metric_history(run_id, "score")) == 1
        assert [m.step for m in client.get_metric_history(run_id, "loss")] == [7]
    finally:
        mlflow.set_tracking_uri(previous)


@pytest.mark.parametrize("filesystem", [False, True])
def test_session_parent_and_resume(tmp_path: Path, filesystem: bool) -> None:
    session_id = WorkflowSessionID("example")
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())
    try:

        def make_organizer():
            if filesystem:
                return FilesystemWorkflowOrganizer(tmp_path / "formed", callbacks=MlflowWorkflowCallback("grouping"))
            return MlflowWorkflowOrganizer("grouping")

        graph = WorkflowGraph.from_json({"steps": {"value": {"type": "test_mlflow_workflow::session"}}})
        executor = DefaultWorkflowExecutor()
        organizer = make_organizer()
        metadata = WorkflowSessionMetadata(tags=["example"], annotations={"model": {"size": 5}})
        with (
            pytest.raises(RuntimeError, match="stop"),
            organizer.session(session_id, metadata=metadata),
        ):
            organizer.run(executor, WorkflowExecutionInfo(graph, id=WorkflowExecutionID("first")))
            raise RuntimeError("stop")
        organizer = make_organizer()
        saved = organizer.get(session_id)
        assert saved and saved.state.status == WorkflowSessionStatus.FAILURE
        assert saved.info.metadata == metadata
        execution_metadata = WorkflowExecutionMetadata(
            annotations={"model": {"size": 7}, "steps": {"value": {"type": "description"}}}
        )
        with organizer.session(session_id, resume=True) as session:
            organizer.run(
                executor, WorkflowExecutionInfo(graph, id=WorkflowExecutionID("example"), metadata=execution_metadata)
            )
        with pytest.raises(ValueError, match="already exists"):
            organizer.run(executor, WorkflowExecutionInfo(graph, id=WorkflowExecutionID("first")))
        assert organizer.get(session_id) == session
        assert session.state.resume_count == 1
        assert organizer.exists(session_id)
        assert organizer.exists(WorkflowExecutionID("first"))
        restored = organizer.get(WorkflowExecutionID("example"))
        assert restored and isinstance(restored.info.session_id, WorkflowSessionID)
        assert organizer.get(restored.info.session_id) == session
        assert restored.info.metadata.annotations == execution_metadata.annotations

        client = mlflow.MlflowClient()
        experiment = client.get_experiment_by_name("grouping")
        assert experiment
        runs = client.search_runs([experiment.experiment_id])
        (parent,) = [r for r in runs if r.data.tags["formed.workflow.run_type"] == "session"]
        assert parent.info.status == "FINISHED"
        assert parent.data.params == {"annotations.model.size": "5"}
        executions = [r for r in runs if r.data.tags["formed.workflow.run_type"] == "execution"]
        assert len(executions) == 2
        assert all("model.size" not in r.data.params for r in executions)
        by_name = {run.info.run_name: run.data.params for run in executions}
        assert "annotations.model.size" not in by_name["first"]
        assert by_name["example"]["annotations.model.size"] == "7"
        assert by_name["example"]["annotations.steps.value.type"] == "description"
        assert by_name["example"]["steps.value.type"] == "test_mlflow_workflow::session"
        assert all(r.data.tags["mlflow.parentRunId"] == parent.info.run_id for r in executions)
        steps = [r for r in runs if r.data.tags["formed.workflow.run_type"] == "step"]
        assert all("annotations.model.size" not in r.data.params for r in steps)
        assert {r.data.tags["mlflow.parentRunId"] for r in steps} == {r.info.run_id for r in executions}
        organizer.remove(session_id)
        assert not organizer.exists(session_id)
        assert organizer.exists(WorkflowExecutionID("example"))
        if not filesystem:
            with organizer.session(session_id) as fresh:
                assert fresh.info.instance_id != session.info.instance_id
                with pytest.raises(RuntimeError, match="active"):
                    make_organizer().remove(session_id)
                organizer.run(executor, WorkflowExecutionInfo(graph, id=WorkflowExecutionID("other")))
            organizer.remove(session_id)
            assert organizer.exists(WorkflowExecutionID("other"))
            assert organizer.exists(WorkflowExecutionID("example"))
    finally:
        mlflow.set_tracking_uri(previous)


@pytest.mark.parametrize("remote", [False, True])
def test_session_cache_replaces_whole_entry(tmp_path, monkeypatch, remote):
    from formed.integrations.mlflow import MlflowRunCache, workflow
    from formed.workflow import JsonFormat, MappingFormat

    class Key:
        fingerprint = "mapping"
        format = MappingFormat(JsonFormat[int]())

    # Exercise the remote upload/download path against a real file artifact store.
    if remote:
        monkeypatch.setattr(workflow.mlflow_utils, "get_mlflow_local_artifact_storage_path", lambda run: None)
        monkeypatch.setattr(workflow, "DEFAULT_MLFLOW_DIRECTORY", tmp_path / "downloads")
    client = mlflow.MlflowClient(tracking_uri=(tmp_path / "mlruns").as_uri())
    # SQLite tracking also uses plain absolute paths for local artifacts.
    experiment = client.create_experiment("updates", artifact_location=str(tmp_path / "artifacts"))
    run_id = client.create_run(experiment).info.run_id
    cache = MlflowRunCache(run_id, client)
    key = Key()
    for index in range(5):
        value = {str(index): index}
        cache[key] = value
        assert cache[key] == value

    paths = {item.path for item in client.list_artifacts(run_id, "cache/mapping")}
    assert paths == ({"cache/mapping/0.zip", "cache/mapping/1.zip"} if remote else {"cache/mapping/0"})

    method = "log_artifact" if remote else "log_artifacts"
    upload = getattr(client, method)

    def fail(*args, **kwargs):
        upload(*args, **kwargs)
        raise OSError("upload failed")

    with monkeypatch.context() as patch:
        patch.setattr(client, method, fail)
        with pytest.raises(OSError, match="upload failed"):
            cache[key] = {"stale": 5}
    assert cache[key] == {"4": 4}
    cache[key] = {}
    assert MlflowRunCache(run_id, client)[key] == {}
    del cache[key]
    assert key not in cache
    if not remote:
        assert not client.list_artifacts(run_id, "cache/mapping")


@pytest.mark.parametrize("remove", [False, True])
def test_local_session_cache_read_during_update(tmp_path, remove):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from formed.integrations.mlflow import MlflowRunCache
    from formed.workflow import Format

    reading, updating, finish = Event(), Event(), Event()

    class Pair(Format[str]):
        def write(self, artifact, directory):
            (directory / "first").write_text(artifact)
            (directory / "second").write_text(artifact)

        def read(self, directory):
            first = (directory / "first").read_text()
            reading.set()
            assert finish.wait(5)
            assert first == (directory / "second").read_text()
            return first

    class Key:
        fingerprint = "pair"
        format = Pair()

    client = mlflow.MlflowClient(tracking_uri=(tmp_path / "mlruns").as_uri())
    run_id = client.create_run(client.create_experiment("concurrent")).info.run_id
    reader = MlflowRunCache(run_id, client)
    writer = MlflowRunCache(run_id, client)
    key = Key()
    writer[key] = "old"

    def update():
        updating.set()
        if remove:
            del writer[key]
        else:
            writer[key] = "new"

    with ThreadPoolExecutor(max_workers=2) as pool:
        read = pool.submit(reader.__getitem__, key)
        try:
            assert reading.wait(5)
            write = pool.submit(update)
            assert updating.wait(5)
            with pytest.raises(TimeoutError):
                write.result(timeout=0.2)
        finally:
            finish.set()
        assert read.result() == "old"
        write.result()
    if remove:
        assert key not in reader
    else:
        assert reader[key] == "new"


def test_session_cache_and_publish_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from formed.workflow import JsonFormat

    class Key:
        format = JsonFormat[int]()

        def __init__(self, name: str):
            self.fingerprint = name

    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())
    try:
        org = MlflowWorkflowOrganizer("run-cache")
        key = Key("check")
        with org.session(WorkflowSessionID("s")) as session:
            session.cache[key] = 1
            session.cache[Key("other")] = 2
            assert key not in org.cache

            def fail(*args, **kwargs):
                raise OSError("tag update failed")

            with monkeypatch.context() as m:
                m.setattr(mlflow.MlflowClient, "set_tag", fail)
                with pytest.raises(OSError, match="tag update"):
                    session.cache[key] = 3
            assert session.cache[key] == 1
        org = MlflowWorkflowOrganizer("run-cache")
        with org.session(WorkflowSessionID("s"), resume=True) as session:
            assert session.cache[Key("check")] == 1
            assert session.cache[Key("other")] == 2
            session.cache[key] = 4
            assert session.cache[key] == 4
            del session.cache[key]
            with pytest.raises(KeyError):
                session.cache[key]
            with pytest.raises(ValueError, match="fingerprint"):
                session.cache[Key("../outside")] = 1
        with org.session(WorkflowSessionID("another")) as session:
            assert Key("other") not in session.cache
    finally:
        mlflow.set_tracking_uri(previous)


def test_filesystem_recreated_session_uses_new_parent(tmp_path: Path) -> None:
    session_id = WorkflowSessionID("same")
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())
    try:

        def make():
            return FilesystemWorkflowOrganizer(tmp_path / "data", callbacks=MlflowWorkflowCallback("reuse"))

        with make().session(session_id) as old:
            pass
        make().remove(session_id)
        with make().session(session_id) as new:
            assert old.info.instance_id != new.info.instance_id
        with make().session(session_id, resume=True) as resumed:
            assert resumed.info == new.info
        client = mlflow.MlflowClient()
        experiment = client.get_experiment_by_name("reuse")
        assert experiment
        runs = client.search_runs([experiment.experiment_id])
        assert len(runs) == 2
        assert {r.data.tags["formed.workflow.session.instance"] for r in runs} == {
            old.info.instance_id,
            new.info.instance_id,
        }
    finally:
        mlflow.set_tracking_uri(previous)


def test_step_cache_shared_across_session_runs(tmp_path: Path) -> None:
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())
    try:
        graph = WorkflowGraph.from_json({"steps": {"score": {"type": "test_mlflow_workflow::reports"}}})
        for name in ("one", "two"):
            org = MlflowWorkflowOrganizer("shared")
            with org.session(WorkflowSessionID(name)) as session:
                assert (graph["score"] in org.cache) == (name == "two")
                org.run(DefaultWorkflowExecutor(), graph)
                assert org.cache[graph["score"]] == {"score": 0.8}
                assert graph["score"] not in session.cache
        client = mlflow.MlflowClient()
        experiment = client.get_experiment_by_name("shared")
        assert experiment
        runs = client.search_runs([experiment.experiment_id])
        assert len([r for r in runs if r.info.run_name == "score"]) == 1
    finally:
        mlflow.set_tracking_uri(previous)


def test_remove_session_preserves_shared_results(tmp_path):
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())
    try:
        org = MlflowWorkflowOrganizer("shared-cache")
        graph = WorkflowGraph.from_json(
            {
                "steps": {
                    "score": {"type": "test_mlflow_workflow::reports"},
                    "other": {"type": "test_mlflow_workflow::session"},
                }
            }
        )
        with org.session(WorkflowSessionID("one")):
            first = org.run(DefaultWorkflowExecutor(), graph)
        with org.session(WorkflowSessionID("two")):
            second = org.run(DefaultWorkflowExecutor(), graph)
        org.remove(WorkflowSessionID("one"))
        assert first.info.id is not None and second.info.id is not None
        assert org.exists(first.info.id)
        org.remove(first.info.id)
        assert not org.exists(first.info.id)
        saved = org.get(second.info.id)
        assert saved and saved.cache[saved.info.graph["score"]] == {"score": 0.8}
        org.remove(WorkflowSessionID("two"))
        org.remove(second.info.id)
        client = mlflow.MlflowClient()
        runs = client.search_runs([client.get_experiment_by_name("shared-cache").experiment_id])
        assert [r.info.run_name for r in runs] == ["score"]
        assert "mlflow.parentRunId" not in runs[0].data.tags
    finally:
        mlflow.set_tracking_uri(previous)


def test_log_capture_between_executions(tmp_path):
    import logging

    from formed.common.logutils import get_current_log_capture

    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())
    try:
        org = FilesystemWorkflowOrganizer(tmp_path / "formed", callbacks=MlflowWorkflowCallback("logs"))
        graph = WorkflowGraph.from_json({"steps": {"value": {"type": "test_mlflow_workflow::session"}}})
        with org.session(WorkflowSessionID("logs")):
            capture = get_current_log_capture()
            for _ in range(2):
                org.run(DefaultWorkflowExecutor(), graph)
                assert get_current_log_capture() is capture
                logging.getLogger(__name__).warning("between executions")
        assert (org.sessions_directory / "logs/out.log").read_text().count("between executions") == 2
    finally:
        mlflow.set_tracking_uri(previous)


def test_failed_session_publish_allows_retry(tmp_path, monkeypatch):
    session_id = WorkflowSessionID("retry")
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())
    try:
        org = MlflowWorkflowOrganizer("retry")

        def fail(*args, **kwargs):
            raise RuntimeError("log failed")

        metadata = WorkflowSessionMetadata(annotations={"x": 42})
        with monkeypatch.context() as patch:
            patch.setattr(mlflow.MlflowClient, "log_param", fail)
            with (
                pytest.raises(RuntimeError, match="log failed"),
                org.session(session_id, metadata=metadata),
            ):
                pass
        assert org.get(session_id) is None
        with org.session(session_id, metadata=metadata):
            pass
        org.remove(session_id)
    finally:
        mlflow.set_tracking_uri(previous)


@pytest.mark.parametrize("failure", ["metrics", "history", "state"])
def test_final_upload_failure_marks_mlflow_run_failed(tmp_path, monkeypatch, failure):
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())
    try:
        organizer = MlflowWorkflowOrganizer("final-upload")
        graph = WorkflowGraph.from_json({"steps": {"evaluate": {"type": "test_mlflow_workflow::reports"}}})
        client = organizer._client
        log_metric = client.log_metric
        log_dict = client.log_dict
        set_tag = client.set_tag

        def tag(run_id, key, value, *args, **kwargs):
            if failure == "state" and key == "formed.workflow.session.state" and "completed" in value:
                raise RuntimeError("upload failed")
            return set_tag(run_id, key, value, *args, **kwargs)

        def metric(run_id, name, *args, **kwargs):
            if failure == "metrics" and name == "score":
                raise RuntimeError("upload failed")
            return log_metric(run_id, name, *args, **kwargs)

        def artifact(run_id, dictionary, artifact_file):
            if failure == "history" and artifact_file.startswith("history/"):
                raise RuntimeError("upload failed")
            return log_dict(run_id, dictionary, artifact_file)

        monkeypatch.setattr(client, "set_tag", tag)
        monkeypatch.setattr(client, "log_metric", metric)
        monkeypatch.setattr(client, "log_dict", artifact)
        with pytest.raises(RuntimeError, match="upload failed"), organizer.session(WorkflowSessionID("group")):
            organizer.run(DefaultWorkflowExecutor(), graph)
        session = organizer.get(WorkflowSessionID("group"))
        assert session and session.state.status == WorkflowSessionStatus.FAILURE
        experiment = client.get_experiment_by_name("final-upload")
        assert experiment
        statuses = sorted(r.info.status for r in client.search_runs([experiment.experiment_id]))
        assert statuses == (["FAILED"] * 3 if failure == "metrics" else ["FAILED", "FINISHED", "FINISHED"])
    finally:
        mlflow.set_tracking_uri(previous)


def test_filesystem_session_can_resume_after_mlflow_start_failure(tmp_path, monkeypatch):
    session_id = WorkflowSessionID("retry")
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())
    try:
        org = FilesystemWorkflowOrganizer(tmp_path / "formed", callbacks=MlflowWorkflowCallback("retry"))
        metadata = WorkflowSessionMetadata(annotations={"x": 42})

        def fail(*args, **kwargs):
            raise RuntimeError("upload failed")

        with monkeypatch.context() as patch:
            patch.setattr(mlflow.MlflowClient, "log_dict", fail)
            with (
                pytest.raises(RuntimeError, match="upload failed"),
                org.session(session_id, metadata=metadata),
            ):
                pass
        saved = org.get(session_id)
        assert saved and saved.state.status == WorkflowSessionStatus.FAILURE
        with org.session(session_id, resume=True):
            org.run(DefaultWorkflowExecutor(), WorkflowGraph.from_json({"steps": {}}))
        with org.session(session_id, resume=True):
            pass
        client = mlflow.MlflowClient()
        experiment = client.get_experiment_by_name("retry")
        assert experiment
        runs = client.search_runs([experiment.experiment_id])
        (parent,) = [r for r in runs if r.data.tags["formed.workflow.run_type"] == "session"]
        (child,) = [r for r in runs if r.data.tags["formed.workflow.run_type"] == "execution"]
        assert child.data.tags["mlflow.parentRunId"] == parent.info.run_id
        assert parent.data.params == {"annotations.x": "42"}
        assert {a.path for a in client.list_artifacts(parent.info.run_id, "history")} == {
            "history/1.json",
            "history/2.json",
        }
    finally:
        mlflow.set_tracking_uri(previous)


def test_explicit_recorder_observes_end_failure(tmp_path):
    class Fail(WorkflowCallback):
        def on_execution_end(self, execution_context):
            raise RuntimeError("end failed")

    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())
    try:
        callbacks = MultiWorkflowCallback([Fail(), MlflowWorkflowCallback("explicit")])
        org = MlflowWorkflowOrganizer("explicit", callbacks=callbacks)
        graph = WorkflowGraph.from_json({"steps": {}})
        with pytest.raises(RuntimeError, match="end failed"), org.session(WorkflowSessionID("group")):
            org.run(DefaultWorkflowExecutor(), WorkflowExecutionInfo(graph, id=WorkflowExecutionID("job")))
        execution = org.get(WorkflowExecutionID("job"))
        assert execution and execution.state.status == WorkflowExecutionStatus.FAILURE
        session = org.get(WorkflowSessionID("group"))
        assert session and session.state.status == WorkflowSessionStatus.FAILURE
        experiment = org._client.get_experiment_by_name("explicit")
        assert experiment
        assert len(org._client.search_runs([experiment.experiment_id])) == 2
    finally:
        mlflow.set_tracking_uri(previous)


def test_overlapping_step_runs_write_to_their_own_run(tmp_path):
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())
    try:
        first = MlflowWorkflowOrganizer("parallel")
        second = MlflowWorkflowOrganizer("parallel")
        graph = WorkflowGraph.from_json({"steps": {"evaluate": {"type": "test_mlflow_workflow::reports"}}})

        class StartOther(WorkflowCallback):
            def on_step_start(self, step_context, execution_context):
                logger = use_mlflow_logger()
                assert logger
                second.run(DefaultWorkflowExecutor(), graph)
                restored = use_mlflow_logger()
                assert restored and restored.run.info.run_id == logger.run.info.run_id

        first.run(DefaultWorkflowExecutor(), graph, callback=StartOther())
        client = mlflow.MlflowClient()
        experiment = client.get_experiment_by_name("parallel")
        assert experiment
        runs = client.search_runs([experiment.experiment_id])
        steps = [r for r in runs if r.data.tags["formed.workflow.run_type"] == "step"]
        assert len(steps) == 2
        assert all(r.info.status == "FINISHED" for r in steps)
        assert all(r.data.tags["formed.workflow.step.cache_status"] == "active" for r in steps)
        key = graph["evaluate"]
        assert key in first.cache
        del first.cache[key]
        assert key not in second.cache
    finally:
        mlflow.set_tracking_uri(previous)


@pytest.mark.parametrize("session_id", ["group-1", "group's run"])
def test_session_lookup_and_reserved_tags(tmp_path, monkeypatch, session_id):
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())
    try:
        organizer = MlflowWorkflowOrganizer("reserved")
        client = organizer._client
        filters = []
        search = client.search_runs

        def track_search(*args, **kwargs):
            filters.append(kwargs.get("filter_string", ""))
            return search(*args, **kwargs)

        monkeypatch.setattr(client, "search_runs", track_search)
        key = WorkflowExecutionID("job")
        metadata = WorkflowExecutionMetadata(tags=["formed.workflow.run_type", "formed.workflow.session.id", "user"])
        with organizer.session(WorkflowSessionID(session_id)) as session:
            info = WorkflowExecutionInfo(WorkflowGraph({}), id=key, metadata=metadata)
            organizer.run(DefaultWorkflowExecutor(), info)
        if session_id == "group-1":
            assert any("tags.formed.workflow.session.id = 'group-1'" in query for query in filters)
        assert organizer.exists(key)
        restored = organizer.get(key)
        assert restored and restored.info.session_id == session_id
        with organizer.session(WorkflowSessionID(session_id), resume=True) as resumed:
            assert resumed.info.instance_id == session.info.instance_id
        experiment = client.get_experiment_by_name("reserved")
        assert experiment
        (job,) = [run for run in client.search_runs([experiment.experiment_id]) if run.info.run_name == "job"]
        assert job.data.tags["formed.workflow.run_type"] == "execution"
        assert job.data.tags["formed.workflow.session.id"] == session_id
        assert job.data.tags["user"] == ""
    finally:
        mlflow.set_tracking_uri(previous)


def test_step_cache_works_with_delegated_callback(tmp_path):
    from formed.integrations.mlflow.workflow import MlflowWorkflowCache

    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())
    try:
        recorder = MlflowWorkflowCallback("delegated")

        class Delegate(WorkflowCallback):
            def on_execution_start(self, execution_context):
                recorder.on_execution_start(execution_context)

            def on_execution_end(self, execution_context):
                recorder.on_execution_end(execution_context)

            def on_step_start(self, step_context, execution_context):
                recorder.on_step_start(step_context, execution_context)

            def on_step_end(self, step_context, execution_context):
                recorder.on_step_end(step_context, execution_context)

        cache = MlflowWorkflowCache("delegated", directory=tmp_path / "cache")
        graph = WorkflowGraph.from_json({"steps": {"evaluate": {"type": "test_mlflow_workflow::reports"}}})
        DefaultWorkflowExecutor()(graph, cache=cache, callback=Delegate())
        assert cache[graph["evaluate"]] == {"score": 0.8}
        with pytest.raises(RuntimeError, match="No active MLflow step"):
            cache[graph["evaluate"]] = Metrics({"score": 0.2})
    finally:
        mlflow.set_tracking_uri(previous)
