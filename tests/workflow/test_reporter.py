from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from formed import workflow


class Recorder(workflow.WorkflowCallback):
    def __init__(self) -> None:
        self.reports: list[workflow.WorkflowReport[object]] = []
        self.started: list[workflow.WorkflowStepContext] = []
        self.ended: list[workflow.WorkflowStepContext] = []

    def on_report(self, report: workflow.WorkflowReport[object]) -> None:
        assert report.session is workflow.use_session_context()
        assert report.execution is workflow.use_execution_context()
        assert report.step is workflow.use_step_context()
        self.reports.append(report)

    def on_step_start(self, step_context, execution_context) -> None:
        self.started.append(step_context)

    def on_step_end(self, step_context, execution_context) -> None:
        self.ended.append(step_context)


@pytest.fixture(params=[workflow.DefaultWorkflowExecutor, workflow.AsyncWorkflowExecutor])
def executor(request: pytest.FixtureRequest) -> workflow.WorkflowExecutor:
    return request.param()


@workflow.step("reports::evaluate", format="json")
async def evaluate(score: float) -> dict[str, float]:
    report = workflow.use_reporter()
    await asyncio.sleep(0)
    report(score)
    return {"score": score, "loss": 1 - score}


@workflow.step("reports::consume", cacheable=False)
def consume(score: float) -> float:
    return score


def test_reporter_outside_workflow_is_a_noop() -> None:
    report = workflow.use_reporter()
    assert callable(report)
    assert report(object()) is None


def test_report_origin_and_dispatch(executor: workflow.WorkflowExecutor) -> None:
    shared, local = Recorder(), Recorder()
    organizer = workflow.MemoryWorkflowOrganizer(callbacks=shared)
    payload = object()

    class Hooks(workflow.WorkflowCallback):
        def on_execution_start(self, execution_context):
            assert workflow.use_execution_context() is execution_context
            report("execution start")

        def on_step_start(self, step_context, execution_context):
            assert workflow.use_step_context() is step_context
            report("step start")

        def on_step_end(self, step_context, execution_context):
            assert workflow.use_step_context() is step_context
            report("step end")

        def on_execution_end(self, execution_context):
            assert workflow.use_execution_context() is execution_context
            report("execution end")

    assert workflow.use_execution_context() is None
    with organizer.session(workflow.WorkflowSessionID("group")) as session:
        report = workflow.use_reporter()
        report(payload)
        graph = workflow.WorkflowGraph.from_json({"steps": {"eval": {"type": "reports::evaluate", "score": 0.5}}})
        execution = organizer.run(executor, graph, callback=workflow.MultiWorkflowCallback([local, Hooks()]))
        report("session")
        assert workflow.use_execution_context() is None
        assert workflow.use_step_context() is None

    assert workflow.use_execution_context() is None
    report("outside")

    assert shared.reports[0].value is payload
    assert all(r.session is session for r in shared.reports)
    assert shared.reports[0].execution is shared.reports[-1].execution is None
    assert shared.reports[1:-1] == local.reports
    assert [r.value for r in local.reports] == ["execution start", "step start", 0.5, "step end", "execution end"]
    assert all(r.execution is execution for r in local.reports)
    assert [r.step.info.name if r.step else None for r in local.reports] == [None, "eval", "eval", "eval", None]
    assert local.reports[3].step is not None and local.reports[3].step.result == {"score": 0.5, "loss": 0.5}


@pytest.mark.parametrize("backend", ["memory", "filesystem"])
def test_cached_lifecycle_and_field_references(
    executor: workflow.WorkflowExecutor, backend: str, tmp_path: Path
) -> None:
    organizer = (
        workflow.MemoryWorkflowOrganizer() if backend == "memory" else workflow.FilesystemWorkflowOrganizer(tmp_path)
    )
    consumer = {"type": "reports::consume", "score": {"type": "ref", "ref": "evaluation.score"}}
    graph = workflow.WorkflowGraph.from_json(
        {
            "steps": {
                "left": consumer,
                "right": consumer.copy(),
                "evaluation": {"type": "reports::evaluate", "score": 0.75},
            }
        }
    )
    for cached in (False, True):
        recorder = Recorder()
        execution = organizer.run(executor, graph, callback=recorder)
        assert sorted(c.info.name for c in recorder.started) == ["evaluation", "left", "right"]
        assert sorted(c.info.name for c in recorder.ended) == ["evaluation", "left", "right"]
        for context in recorder.started + recorder.ended:
            assert context.state.cached is (cached and context.info.name == "evaluation")
        for context in recorder.ended:
            assert context.state.status == workflow.WorkflowStepStatus.COMPLETED
            assert context.result == ({"score": 0.75, "loss": 0.25} if context.info.name == "evaluation" else 0.75)
        assert [r.value for r in recorder.reports] == ([] if cached else [0.75])
        assert all(r.session is None and r.execution is execution for r in recorder.reports)


def test_concurrent_reports_and_no_subscribers(executor: workflow.WorkflowExecutor) -> None:
    graph = workflow.WorkflowGraph.from_json(
        {
            "steps": {
                "a": {"type": "reports::evaluate", "score": 0.25},
                "b": {"type": "reports::evaluate", "score": 0.75},
            }
        }
    )
    executor(graph)
    recorder = Recorder()
    executor(graph, callback=recorder)
    assert {r.step.info.name: r.value for r in recorder.reports if r.step} == {"a": 0.25, "b": 0.75}


@pytest.mark.parametrize("error", [RuntimeError, workflow.WorkflowExecutionAborted])
def test_report_exception_propagates(executor: workflow.WorkflowExecutor, error: type[Exception]) -> None:
    class Reject(workflow.WorkflowCallback):
        def on_report(self, report):
            raise error("stop")

    graph = workflow.WorkflowGraph.from_json({"steps": {"eval": {"type": "reports::evaluate", "score": 1.0}}})
    recorder = Recorder()
    with pytest.raises(error, match="stop"):
        executor(graph, callback=workflow.MultiWorkflowCallback([recorder, Reject()]))
    (ended,) = recorder.ended
    expected = (
        workflow.WorkflowStepStatus.CANCELED
        if error is workflow.WorkflowExecutionAborted
        else workflow.WorkflowStepStatus.FAILURE
    )
    assert ended.state.status == expected
    assert workflow.use_execution_context() is None
    assert workflow.use_step_context() is None


def test_failed_cache_read_finishes_step(executor: workflow.WorkflowExecutor) -> None:
    class BrokenCache(workflow.MemoryWorkflowCache):
        def __getitem__(self, key, /):
            raise RuntimeError("unreadable cache")

    graph = workflow.WorkflowGraph.from_json({"steps": {"eval": {"type": "reports::evaluate", "score": 0.5}}})
    cache = BrokenCache()
    cache[graph["eval"]] = {"score": 0.5}
    recorder = Recorder()
    with pytest.raises(RuntimeError, match="unreadable cache"):
        executor(graph, cache=cache, callback=recorder)
    (started,) = recorder.started
    (ended,) = recorder.ended
    assert started.state.cached and ended.state.cached
    assert ended.state.status == workflow.WorkflowStepStatus.FAILURE
    assert ended.result is None
    assert recorder.reports == []
    assert workflow.use_execution_context() is None


@workflow.step("reports::score", format="json")
def score() -> workflow.Metrics:
    report = workflow.use_reporter()
    report(workflow.Metrics({"score": 0.1}, step=2))
    return workflow.Metrics({"score": 0.5})


def test_report_and_metrics_result(executor: workflow.WorkflowExecutor, tmp_path: Path) -> None:
    graph = workflow.WorkflowGraph.from_json(
        {
            "steps": {
                "eval": {"type": "reports::score"},
                "consumer": {"type": "reports::consume", "score": {"type": "ref", "ref": "eval.score"}},
            }
        }
    )
    for cached in (False, True):
        recorder = Recorder()
        organizer = workflow.FilesystemWorkflowOrganizer(tmp_path)
        organizer.run(executor, graph, callback=recorder)
        if cached:
            assert not recorder.reports
        else:
            (report,) = recorder.reports
            assert isinstance(report.value, workflow.Metrics)
            assert report.value["score"] == 0.1 and report.value.step == 2
        results = {context.info.name: context for context in recorder.ended}
        assert results["eval"].state.cached is cached
        assert isinstance(results["eval"].result, workflow.Metrics)
        assert results["eval"].result["score"] == 0.5
        assert results["consumer"].result == 0.5


@pytest.mark.parametrize("scope", ["execution", "step"])
def test_partial_start_unwinds_only_started_callbacks(executor, tmp_path, scope):
    from formed.common.logutils import get_current_log_capture

    events = []

    class Watch(workflow.WorkflowCallback):
        def __init__(self, name):
            self.name = name

        def start(self):
            events.append(self.name)
            if self.name == "broken":
                raise ValueError("start failed")

        def end(self, context):
            assert context.state.status.value == "failure"
            events.append("end " + self.name)
            if self.name == "second":
                raise RuntimeError("cleanup failed")

        def on_execution_start(self, execution_context):
            if scope == "execution":
                self.start()

        def on_execution_end(self, execution_context):
            if scope == "execution":
                self.end(execution_context)

        def on_step_start(self, step_context, execution_context):
            if scope == "step":
                self.start()

        def on_step_end(self, step_context, execution_context):
            if scope == "step":
                self.end(step_context)

    organizer = workflow.FilesystemWorkflowOrganizer(tmp_path, callbacks=Watch("first"))
    graph = workflow.WorkflowGraph.from_json({"steps": {"eval": {"type": "reports::score"}}})
    local = workflow.MultiWorkflowCallback([Watch("second"), Watch("broken"), Watch("last")])
    before = get_current_log_capture()
    key = workflow.WorkflowExecutionID("partial")
    with pytest.raises(ValueError, match="start failed"):
        organizer.run(executor, workflow.WorkflowExecutionInfo(graph, id=key), callback=local)
    assert events == ["first", "second", "broken", "end second", "end first"]
    saved = organizer.get(key)
    assert saved and saved.state.status == workflow.WorkflowExecutionStatus.FAILURE
    assert saved.state.execution_id == key and saved.state.finished_at
    assert get_current_log_capture() is before


def test_async_abort_on_cache_hit_stops_independent_steps():
    class Abort(Recorder):
        def on_step_start(self, step_context, execution_context):
            super().on_step_start(step_context, execution_context)
            if step_context.state.cached:
                raise workflow.WorkflowExecutionAborted("cached")

    graph = workflow.WorkflowGraph.from_json(
        {
            "steps": {
                "first": {"type": "reports::score"},
                "second": {"type": "reports::score"},
            }
        }
    )
    recorder = Abort()
    cache = workflow.MemoryWorkflowCache()
    cache[graph["first"]] = workflow.Metrics({"score": 1})
    with pytest.raises(workflow.WorkflowExecutionAborted, match="cached"):
        workflow.AsyncWorkflowExecutor()(graph, cache=cache, callback=recorder)
    assert [c.info.name for c in recorder.started] == ["first"]
    assert graph["second"] not in cache


@pytest.mark.parametrize("cached", [False, True])
def test_async_failure_is_shared_by_all_dependents(cached: bool) -> None:
    attempts = []

    class FailOnce(workflow.WorkflowCallback):
        def on_step_start(self, step_context, execution_context):
            attempts.append((step_context.info.name, step_context.state.cached))
            if len(attempts) == 1:
                raise RuntimeError("first attempt")

    graph = workflow.WorkflowGraph.from_json(
        {
            "steps": {
                "source": {"type": "reports::score"},
                "consumer": {"type": "reports::consume", "score": {"type": "ref", "ref": "source.score"}},
            }
        }
    )
    cache = workflow.MemoryWorkflowCache()
    if cached:
        cache[graph["source"]] = workflow.Metrics({"score": 1.0})
    with pytest.raises(RuntimeError, match="first attempt"):
        workflow.AsyncWorkflowExecutor()(graph, callback=FailOnce(), cache=cache)
    assert attempts == [("source", cached)]
    assert (graph["source"] in cache) == cached


@pytest.mark.parametrize(
    "error, status",
    [
        (RuntimeError, workflow.WorkflowExecutionStatus.FAILURE),
        (workflow.WorkflowExecutionAborted, workflow.WorkflowExecutionStatus.CANCELED),
    ],
)
def test_failed_end_hook_updates_record(executor, tmp_path, error, status):
    class Stop(workflow.WorkflowCallback):
        def on_execution_end(self, execution_context):
            raise error("end failed")

    organizer = workflow.FilesystemWorkflowOrganizer(tmp_path, callbacks=Stop())
    key = workflow.WorkflowExecutionID("end")
    with pytest.raises(error, match="end failed"):
        organizer.run(executor, workflow.WorkflowExecutionInfo(workflow.WorkflowGraph({}), id=key))
    record = organizer.get(key)
    assert record and record.state.status == status
    assert workflow.use_execution_context() is None


@pytest.mark.parametrize(
    "first, later, status",
    [
        (workflow.WorkflowExecutionAborted, RuntimeError, workflow.WorkflowExecutionStatus.CANCELED),
        (RuntimeError, workflow.WorkflowExecutionAborted, workflow.WorkflowExecutionStatus.FAILURE),
    ],
)
def test_first_end_error_wins(executor, tmp_path, first, later, status):
    class Fail(workflow.WorkflowCallback):
        def __init__(self, error):
            self.error = error

        def on_execution_end(self, execution_context):
            raise self.error

    organizer = workflow.FilesystemWorkflowOrganizer(
        tmp_path, callbacks=[Fail(later("secondary")), Fail(first("primary"))]
    )
    key = workflow.WorkflowExecutionID("first")
    with pytest.raises(first, match="primary") as caught:
        organizer.run(executor, workflow.WorkflowExecutionInfo(workflow.WorkflowGraph({}), id=key))
    assert any("secondary" in note for note in caught.value.__notes__)
    saved = organizer.get(key)
    assert saved and saved.state.status == status
