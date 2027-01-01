import asyncio
import contextvars
import dataclasses
import json
import logging
from pathlib import Path
from typing import Any, assert_type

import pytest

from formed.workflow import (
    AsyncWorkflowExecutor,
    DefaultWorkflowExecutor,
    FilesystemWorkflowOrganizer,
    MemoryWorkflowOrganizer,
    WorkflowCallback,
    WorkflowExecutionContext,
    WorkflowExecutionID,
    WorkflowExecutionInfo,
    WorkflowExecutionMetadata,
    WorkflowExecutionStatus,
    WorkflowGraph,
    WorkflowOrganizer,
    WorkflowSessionContext,
    WorkflowSessionID,
    WorkflowSessionMetadata,
    WorkflowSessionStatus,
    step,
    use_session_context,
)


@step("session_test::current", cacheable=False)
def current() -> None:
    context = use_session_context()
    assert context is not None and context.info.id == "group"
    logging.getLogger(__name__).warning("inside session step")


@step("session_test::fail")
def fail() -> None:
    raise RuntimeError("step failed")


@step("session_test::constant")
def constant() -> int:
    return 42


def graph(name: str) -> WorkflowGraph:
    return WorkflowGraph.from_json({"steps": {"result": {"type": f"session_test::{name}"}}})


@pytest.fixture(params=["memory", "filesystem"])
def organizer(request: pytest.FixtureRequest, tmp_path: Path) -> WorkflowOrganizer:
    if request.param == "memory":
        return MemoryWorkflowOrganizer()
    return FilesystemWorkflowOrganizer(tmp_path)


@pytest.mark.parametrize("executor", [DefaultWorkflowExecutor(), AsyncWorkflowExecutor()])
def test_session_runs(organizer: WorkflowOrganizer, executor: DefaultWorkflowExecutor | AsyncWorkflowExecutor) -> None:
    session_id = WorkflowSessionID("group")
    assert not organizer.exists(session_id)
    outside = organizer.run(executor, graph("constant"))
    assert outside.info.session_id is None
    key = WorkflowExecutionID("check")
    definition = WorkflowExecutionInfo(graph("current"), id=key)
    with organizer.session(session_id) as session:
        assert session.state.status == WorkflowSessionStatus.RUNNING
        assert use_session_context() is session
        assert organizer.get(session_id) == session
        first = organizer.run(executor, definition)
        assert first.info.session_id == "group"
        assert definition.session_id is None
        with pytest.raises(RuntimeError, match="step failed"):
            organizer.run(executor, WorkflowExecutionInfo(graph("fail"), id=WorkflowExecutionID("failure")))
        assert session.state.status == WorkflowSessionStatus.RUNNING
    assert session.state.status == WorkflowSessionStatus.COMPLETED
    assert session.state.finished_at is not None
    assert use_session_context() is None
    assert organizer.exists(session_id)
    organizer.remove(session_id)
    assert not organizer.exists(session_id)
    organizer.remove(session_id)


def test_memory_only_keeps_session_and_cache() -> None:
    import gc
    import weakref

    organizer = MemoryWorkflowOrganizer()
    key = WorkflowExecutionID("check")
    with organizer.session(WorkflowSessionID("group")):
        context = organizer.run(DefaultWorkflowExecutor(), WorkflowExecutionInfo(graph("constant"), id=key))
        ref = weakref.ref(context)
        assert context.info.session_id == "group"
        del context
        gc.collect()
        assert ref() is None
    assert organizer.get(key) is None
    assert organizer.exists(WorkflowSessionID("group"))


def test_saved_executions_survive_session_removal(tmp_path: Path) -> None:
    session_id = WorkflowSessionID("group")
    organizer = FilesystemWorkflowOrganizer(tmp_path)
    executor = DefaultWorkflowExecutor()
    key = WorkflowExecutionID("check")
    definition = WorkflowExecutionInfo(graph("current"), id=key)
    with organizer.session(session_id):
        organizer.run(executor, definition)
        with pytest.raises(RuntimeError, match="step failed"):
            organizer.run(executor, WorkflowExecutionInfo(graph("fail"), id=WorkflowExecutionID("failure")))
    assert not (organizer.sessions_directory / "group" / "executions").exists()
    organizer.remove(session_id)
    with organizer.session(session_id):
        with pytest.raises(ValueError, match="already exists"):
            organizer.run(executor, definition)
    restored = organizer.get(key)
    assert restored and restored.info.session_id == "group"
    failed = organizer.get(WorkflowExecutionID("failure"))
    assert failed and failed.state.status == WorkflowExecutionStatus.FAILURE
    assert failed.info.session_id == "group"


@pytest.mark.parametrize("metadata_cls", [WorkflowSessionMetadata, WorkflowExecutionMetadata])
def test_annotations_are_json_snapshots(
    metadata_cls: type[WorkflowSessionMetadata] | type[WorkflowExecutionMetadata],
) -> None:
    assert metadata_cls().annotations == {}
    source: dict[str, Any] = {"nested": {"values": [1, True, None, "text"]}}
    metadata = metadata_cls(annotations=source)
    source["nested"]["values"].append(2)
    assert metadata.annotations == {"nested": {"values": [1, True, None, "text"]}}
    with pytest.raises(TypeError):
        metadata_cls(annotations={1: "invalid"})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        metadata_cls(annotations={"invalid": float("nan")})
    with pytest.raises(TypeError):
        metadata_cls(annotations={"invalid": object()})  # type: ignore[arg-type]


def test_annotations_do_not_change_step_cache(organizer: WorkflowOrganizer) -> None:
    hits = []

    class Callback(WorkflowCallback):
        def on_step_end(self, step_context, execution_context):
            hits.append(step_context.state.cached)

    with organizer.session(
        WorkflowSessionID("group"), metadata=WorkflowSessionMetadata(annotations={"source": "session"})
    ):
        for label in ("first", "second"):
            metadata = WorkflowExecutionMetadata(annotations={"source": label, "steps": {"result": {"type": "note"}}})
            execution = WorkflowExecutionInfo(graph("constant"), id=WorkflowExecutionID(label), metadata=metadata)
            result = organizer.run(DefaultWorkflowExecutor(), execution, callback=Callback())
            assert result.info.metadata.annotations == metadata.annotations
            assert result.cache[result.info.graph["result"]] == 42
    assert hits == [False, True]


def test_metadata_and_resume(organizer: WorkflowOrganizer) -> None:
    with pytest.raises(ValueError, match="requires a session ID"), organizer.session(resume=True):
        pass
    with (
        pytest.raises(ValueError, match="does not exist"),
        organizer.session(WorkflowSessionID("missing"), resume=True),
    ):
        pass
    metadata = WorkflowSessionMetadata(tags=["a"], annotations={"model": {"size": 3}})
    with organizer.session(metadata=metadata) as session:
        key = session.info.id
        assert not session.resumed
        assert session.info.metadata.annotations == {"model": {"size": 3}}
        with pytest.raises(RuntimeError, match="Nested"), organizer.session(WorkflowSessionID("nested")):
            pass
        with pytest.raises(RuntimeError, match="active"):
            organizer.remove(key)
    with pytest.raises(ValueError, match="already exists"), organizer.session(key):
        pass
    with (
        pytest.raises(ValueError, match="metadata"),
        organizer.session(key, resume=True, metadata=WorkflowSessionMetadata()),
    ):
        pass
    with organizer.session(key, resume=True) as resumed:
        assert resumed.info == session.info
        assert resumed.state.resume_count == 1
        assert resumed.resumed
        assert resumed.state.finished_at is None
    with organizer.session(key, resume=True, metadata=metadata) as again:
        assert again.state.resume_count == 2
    assert organizer.get(key) == again


@pytest.mark.parametrize("metadata_type", [WorkflowSessionMetadata, WorkflowExecutionMetadata])
def test_replace_metadata(metadata_type):
    original = metadata_type(tags=["old"], annotations={"trial": {"number": 3}})
    updated = dataclasses.replace(original, tags=["new"])
    assert updated.tags == ("new",)
    assert updated.annotations == original.annotations
    updated.annotations["trial"]["number"] = 5
    assert original.annotations["trial"]["number"] == 3


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (RuntimeError, WorkflowSessionStatus.FAILURE),
        (KeyboardInterrupt, WorkflowSessionStatus.CANCELED),
        (asyncio.CancelledError, WorkflowSessionStatus.CANCELED),
    ],
)
def test_resume_after_error(
    organizer: WorkflowOrganizer, error: type[BaseException], status: WorkflowSessionStatus
) -> None:
    session_id = WorkflowSessionID("s")
    with pytest.raises(error), organizer.session(session_id):
        raise error()
    assert use_session_context() is None
    saved = organizer.get(session_id)
    assert saved and saved.state.status == status
    with organizer.session(session_id, resume=True) as resumed:
        assert resumed.resumed
    assert resumed.state.status == WorkflowSessionStatus.COMPLETED


def test_scope_and_cache(organizer: WorkflowOrganizer) -> None:
    session_id = WorkflowSessionID("s")

    class Check(WorkflowCallback):
        def on_execution_start(self, execution_context):
            assert use_session_context() is None

    other = MemoryWorkflowOrganizer(callbacks=Check())
    executor = DefaultWorkflowExecutor()
    with organizer.session(session_id) as session:
        unrelated = other.run(executor, graph("constant"))
        assert unrelated.info.session_id is None
        assert use_session_context() is session
        execution = organizer.run(executor, graph("constant"))
    assert execution.info.session_id == "s"
    organizer.remove(session_id)
    with organizer.session(session_id) as new:
        assert new.info.instance_id != session.info.instance_id
    organizer.remove(session_id)
    with organizer.session(WorkflowSessionID("another")):
        assert organizer.cache[graph("constant")["result"]] == 42


def test_resume_keeps_executions_and_reuses_cache(tmp_path: Path) -> None:
    organizer = FilesystemWorkflowOrganizer(tmp_path)
    executor = DefaultWorkflowExecutor()
    first = WorkflowExecutionID("a")
    second = WorkflowExecutionID("b")
    calls = []

    @step("session_test::count", version="1", exist_ok=True)
    def count() -> int:
        calls.append(1)
        return len(calls)

    with organizer.session(WorkflowSessionID("comparison")):
        organizer.run(executor, WorkflowExecutionInfo(graph("count"), id=first))
    with organizer.session(WorkflowSessionID("comparison"), resume=True):
        with pytest.raises(ValueError, match="already exists"):
            organizer.run(executor, WorkflowExecutionInfo(graph("count"), id=first))
        organizer.run(executor, WorkflowExecutionInfo(graph("count"), id=second))
    assert len(calls) == 1
    assert organizer.exists(first) and organizer.exists(second)
    organizer.remove(first)
    assert not organizer.exists(first) and organizer.exists(second)


def test_session_callback_cleanup() -> None:
    session_id = WorkflowSessionID("s")
    calls = []

    class Record(WorkflowCallback):
        def on_session_end(self, session_context: WorkflowSessionContext) -> None:
            calls.append(session_context.state.status)

    class Broken(WorkflowCallback):
        def on_session_start(self, session_context: WorkflowSessionContext) -> None:
            if not session_context.resumed:
                raise RuntimeError("start")

        def on_session_end(self, session_context: WorkflowSessionContext) -> None:
            raise RuntimeError("end")

    organizer = MemoryWorkflowOrganizer(callbacks=[Record(), Broken()])
    with pytest.raises(RuntimeError, match="start"), organizer.session(session_id):
        pass
    assert use_session_context() is None
    assert calls == [WorkflowSessionStatus.FAILURE]
    with pytest.raises(RuntimeError, match="end"), organizer.session(session_id, resume=True):
        pass
    assert use_session_context() is None
    assert calls == [WorkflowSessionStatus.FAILURE, WorkflowSessionStatus.FAILURE]
    saved = organizer.get(session_id)
    assert saved and saved.state.status == WorkflowSessionStatus.FAILURE


def test_filesystem_restore_lock_and_logs(tmp_path: Path) -> None:
    session_id = WorkflowSessionID("group")
    first = FilesystemWorkflowOrganizer(tmp_path)
    second = FilesystemWorkflowOrganizer(tmp_path)

    def concurrent() -> None:
        with pytest.raises(RuntimeError, match="active"):
            second.remove(session_id)
        with pytest.raises(RuntimeError, match="active"), second.session(session_id, resume=True):
            pass

    with first.session(session_id, metadata=WorkflowSessionMetadata(annotations={"x": 1})) as session:
        contextvars.Context().run(concurrent)
        first.run(DefaultWorkflowExecutor(), graph("current"))
        path = first.sessions_directory / "group" / "session.json"
        running = path.read_text()
    assert second.get(session_id) == session
    # Simulate a process that exited without dispatching session end.
    path.write_text(running)
    with second.session(session_id, resume=True) as resumed:
        assert resumed.info == session.info
        logging.getLogger(__name__).warning("after resume")
    messages = (path.parent / "out.log").read_text()
    assert "inside session step" in messages and "after resume" in messages
    history = [json.loads(line) for line in (path.parent / "history.jsonl").read_text().splitlines()]
    assert [state["status"] for state in history] == ["running", "completed"] * 2


def test_session_paths_and_legacy_records(tmp_path: Path) -> None:
    organizer = FilesystemWorkflowOrganizer(tmp_path)
    with pytest.raises(ValueError), organizer.session(WorkflowSessionID("../invalid")):
        pass
    organizer.sessions_directory.mkdir()
    (organizer.sessions_directory / "unsafe").symlink_to(tmp_path)
    with pytest.raises(ValueError), organizer.session(WorkflowSessionID("unsafe")):
        pass
    record = WorkflowExecutionInfo(graph("constant")).json()
    del record["session_id"]
    assert WorkflowExecutionInfo.from_json(record).session_id is None


def test_saved_session_annotations_are_independent(organizer: WorkflowOrganizer) -> None:
    session_id = WorkflowSessionID("group")
    metadata = WorkflowSessionMetadata(annotations={"model": {"size": 3}})
    with organizer.session(session_id, metadata=metadata) as session:
        model = session.info.metadata.annotations["model"]
        assert isinstance(model, dict)
        model["size"] = 4
    assert metadata.annotations == {"model": {"size": 3}}
    saved = organizer.get(session_id)
    assert saved and saved.info.metadata.annotations == {"model": {"size": 3}}
    model = saved.info.metadata.annotations["model"]
    assert isinstance(model, dict)
    model["size"] = 5
    expected = WorkflowSessionMetadata(annotations={"model": {"size": 3}})
    with organizer.session(session_id, metadata=expected, resume=True) as resumed:
        assert resumed.info.metadata == expected


def test_read_only_organizer_does_not_require_removal() -> None:
    from formed.workflow import MemoryWorkflowCache

    owner = MemoryWorkflowOrganizer()
    with owner.session(WorkflowSessionID("group")):
        pass

    class ReadOnly(WorkflowOrganizer):
        def _get_session(self, session_id: WorkflowSessionID) -> WorkflowSessionContext | None:
            return owner.get(session_id)

    reader = ReadOnly(MemoryWorkflowCache(), callbacks=None)
    reader.remove(WorkflowSessionID("group"))
    assert reader.exists(WorkflowSessionID("group"))


def test_session_cache_lifetime(organizer: WorkflowOrganizer) -> None:
    from formed.workflow import Format, JsonFormat

    session_id = WorkflowSessionID("first")

    class Info:
        def __init__(self, fingerprint: str):
            self.fingerprint = fingerprint
            self.format: Format[int] = JsonFormat()

    with organizer.session(session_id) as session:
        organizer.run(DefaultWorkflowExecutor(), graph("constant"))
        session.cache[Info("abc")] = 1
        session.cache[Info("abc")] = 2
        assert Info("abc") not in organizer.cache
        assert graph("constant")["result"] not in session.cache
    with organizer.session(WorkflowSessionID("second")) as session:
        assert Info("abc") not in session.cache
        session.cache[Info("abc")] = 3
    if isinstance(organizer, FilesystemWorkflowOrganizer):
        organizer = FilesystemWorkflowOrganizer(organizer.directory)
    with organizer.session(session_id, resume=True) as session:
        assert session.cache[Info("abc")] == 2
        del session.cache[Info("abc")]
        with pytest.raises(KeyError):
            session.cache[Info("abc")]
        session.cache[Info("abc")] = 4
    organizer.remove(session_id)
    with organizer.session(session_id) as session:
        assert Info("abc") not in session.cache
        assert organizer.cache[graph("constant")["result"]] == 42
    saved = organizer.get(WorkflowSessionID("second"))
    assert saved is not None and saved.cache[Info("abc")] == 3


@pytest.mark.parametrize("opened", [False, True])
def test_removed_context_cannot_write_new_session_cache(organizer, opened):
    session_id = WorkflowSessionID("same")
    key = graph("constant")["result"]
    with organizer.session(session_id) as old:
        previous = old.cache if opened else None
    organizer.remove(session_id)
    with organizer.session(session_id) as new:
        new.cache[key] = 2
        if previous is None:
            with pytest.raises(KeyError):
                old.cache[key] = 3
        else:
            assert key not in previous
            previous[key] = 3
        assert new.cache[key] == 2


def test_organizer_without_session_storage_can_group_executions():
    from formed.workflow import MemoryWorkflowCache

    session_id = WorkflowSessionID("group")
    organizer = WorkflowOrganizer(MemoryWorkflowCache(), callbacks=None)
    with organizer.session(session_id) as session:
        execution = organizer.run(DefaultWorkflowExecutor(), graph("current"))
        assert execution.info.session_id == session.info.id
    assert organizer.get(session_id) is None
    with pytest.raises(ValueError, match="does not exist"), organizer.session(session_id, resume=True):
        pass


def test_same_id_selects_correct_record_after_reload(tmp_path: Path) -> None:
    session_id = WorkflowSessionID("same")
    execution_id = WorkflowExecutionID(session_id)
    organizer = FilesystemWorkflowOrganizer(tmp_path)
    with organizer.session(session_id):
        organizer.run(DefaultWorkflowExecutor(), WorkflowExecutionInfo(graph("constant"), id=execution_id))

    organizer = FilesystemWorkflowOrganizer(tmp_path)
    session = assert_type(organizer.get(session_id), WorkflowSessionContext | None)
    execution = assert_type(organizer.get(execution_id), WorkflowExecutionContext | None)
    assert session and execution
    assert isinstance(execution.info.id, WorkflowExecutionID)
    assert isinstance(execution.state.execution_id, WorkflowExecutionID)
    assert isinstance(session.info.id, WorkflowSessionID)
    assert isinstance(session.state.session_id, WorkflowSessionID)
    assert isinstance(execution.info.session_id, WorkflowSessionID)
    assert organizer.get(execution.info.session_id) == session
    organizer.remove(execution_id)
    assert not organizer.exists(execution_id)
    assert organizer.exists(session_id)
    with organizer.session(session_id, resume=True):
        organizer.run(DefaultWorkflowExecutor(), WorkflowExecutionInfo(graph("constant"), id=execution_id))
    organizer.remove(session_id)
    assert not organizer.exists(session_id)
    assert organizer.exists(execution_id)
