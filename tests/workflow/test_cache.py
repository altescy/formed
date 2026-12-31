import asyncio
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any

import pytest

from formed.types import JsonValue
from formed.workflow import (
    AsyncWorkflowExecutor,
    DefaultWorkflowExecutor,
    FilesystemWorkflowCache,
    MemoryWorkflowCache,
    WorkflowCallback,
    WorkflowExecutionStatus,
    WorkflowExecutor,
    WorkflowGraph,
    step,
    use_step_context,
)
from formed.workflow.cache import EmptyWorkflowCache
from formed.workflow.step import WorkflowStepArgFlag


@step("cache_test::stream", format="pickle")
def stream() -> Iterator[int]:
    ctx = use_step_context()
    assert ctx is not None and ctx.info.name == "source"
    yield 10
    yield 20


@step("cache_test::sum")
def collect(values: Iterator[int]) -> int:
    total = sum(values)
    ctx = use_step_context()
    assert ctx is not None and ctx.info.name in ("a", "b")
    return total


def test_only_publish_completed_artifacts(tmp_path: Path) -> None:
    graph = WorkflowGraph.from_config({"steps": {"source": {"type": "cache_test::stream"}}})
    source = graph["source"]
    cache = FilesystemWorkflowCache(tmp_path)

    def interrupted() -> Iterator[int]:
        yield 1
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        cache[source] = interrupted()
    assert source not in cache
    with pytest.raises(KeyError):
        cache[source]

    DefaultWorkflowExecutor()(graph, cache=cache)
    with pytest.raises(RuntimeError, match="interrupted"):
        cache[source] = interrupted()
    assert list(cache[source]) == [10, 20]
    cache[source] = iter([30])
    assert list(cache[source]) == [30]
    del cache[source]
    assert source not in cache


@pytest.mark.parametrize("executor", [DefaultWorkflowExecutor, AsyncWorkflowExecutor])
@pytest.mark.parametrize("backend", ["empty", "memory", "filesystem"])
def test_stream_fanout(tmp_path: Path, executor: type[WorkflowExecutor], backend: str) -> None:
    outputs = {}

    class Results(WorkflowCallback):
        def on_step_end(self, step_context, execution_context):
            if step_context.info.name != "source":
                outputs[step_context.info.name] = step_context.result

    cache = {
        "empty": EmptyWorkflowCache(),
        "memory": MemoryWorkflowCache(),
        "filesystem": FilesystemWorkflowCache(tmp_path),
    }[backend]
    consumer = {"type": "cache_test::sum", "values": {"type": "ref", "ref": "source"}}
    graph = WorkflowGraph.from_config(
        {
            "steps": {
                "source": {"type": "cache_test::stream"},
                "a": consumer,
                "b": consumer,
            }
        }
    )
    executor()(graph, cache=cache, callback=Results())
    assert outputs == {"a": 30, "b": 30}
    assert use_step_context() is None
    if not isinstance(cache, EmptyWorkflowCache):
        first, second = cache[graph["source"]], cache[graph["source"]]
        assert next(first) == next(second) == 10
        assert list(first) == list(second) == [20]


@pytest.mark.parametrize("executor", [DefaultWorkflowExecutor, AsyncWorkflowExecutor])
def test_volatile_inputs_propagate_through_graph(executor: type[WorkflowExecutor]) -> None:
    values = iter([1, 2])
    seen = []
    prefix = executor.__name__

    @step(prefix + "::changing", deterministic=False)
    def changing() -> int:
        return next(values)

    @step(prefix + "::observe")
    def observe(x: int) -> int:
        seen.append(x)
        return 2 * x

    nodes: dict[str, Any] = {"input": {"type": prefix + "::changing"}}
    for name, upstream in [("middle", "input"), ("output", "middle")]:
        nodes[name] = {"type": prefix + "::observe", "x": {"type": "ref", "ref": upstream}}
    graph = WorkflowGraph.from_config({"steps": nodes})
    cache = MemoryWorkflowCache()
    for _ in range(2):
        executor()(graph, cache=cache)
    assert seen == [1, 2, 2, 4]
    assert graph["output"] not in cache


def test_cache_policy_distinguishes_persistence_from_determinism() -> None:
    @step("cache_test::transient", cacheable=False)
    def transient() -> int:
        return 1

    @step("cache_test::volatile", deterministic=False)
    def volatile() -> int:
        return 2

    @step("cache_test::snapshot", cacheable=True)
    def snapshot(x: int) -> int:
        return x

    @step("cache_test::stable")
    def stable(x: int, diagnostic: Annotated[int, WorkflowStepArgFlag.IGNORE]) -> int:
        return x

    changing: dict[str, JsonValue] = {"type": "ref", "ref": "changing"}
    graph = WorkflowGraph.from_config(
        {
            "steps": {
                "transient": {"type": "cache_test::transient"},
                "changing": {"type": "cache_test::volatile"},
                "snapshot": {"type": "cache_test::snapshot", "x": changing},
                "stable": {
                    "type": "cache_test::stable",
                    "x": {"type": "ref", "ref": "transient"},
                    "diagnostic": changing,
                },
            }
        }
    )
    assert not graph["transient"].should_be_cached
    assert not graph["changing"].should_be_cached
    assert graph["snapshot"].should_be_cached
    assert graph["stable"].should_be_cached


@pytest.mark.parametrize("executor", [DefaultWorkflowExecutor, AsyncWorkflowExecutor])
def test_child_cancellation_ends_execution_once(executor: type[WorkflowExecutor]) -> None:
    ended = []

    class Status(WorkflowCallback):
        def on_execution_end(self, execution_context):
            ended.append(execution_context.state.status)

    name = executor.__name__ + "::cancel"

    @step(name)
    async def cancel() -> int:
        raise asyncio.CancelledError()

    graph = WorkflowGraph.from_config({"steps": {"child": {"type": name}}})
    with pytest.raises(asyncio.CancelledError):
        executor()(graph, callback=Status())
    assert ended == [WorkflowExecutionStatus.CANCELED]


def test_interrupted_replacement_keeps_previous_revision(tmp_path, monkeypatch):
    graph = WorkflowGraph.from_config({"steps": {"source": {"type": "cache_test::stream"}}})
    source = graph["source"]
    cache = FilesystemWorkflowCache(tmp_path)
    cache[source] = iter([1])
    target = cache.get_cache_dir(source)
    replace = Path.replace

    def interrupt(path, destination):
        if destination == target:
            raise KeyboardInterrupt
        return replace(path, destination)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(KeyboardInterrupt):
            cache[source] = iter([2])
    reopened = FilesystemWorkflowCache(tmp_path)
    assert list(reopened[source]) == [1]
    reopened[source] = iter([3])
    assert list(reopened[source]) == [3]


@pytest.mark.parametrize("mode", ["full", "partial", "failed"])
def test_lazy_producer_lifetime(tmp_path, mode):
    from formed import workflow

    events = []
    prefix = "lazy_" + mode

    @step(prefix + "::source", cacheable=False)
    def source() -> Iterator[int]:
        report = workflow.use_reporter()
        try:
            report("first")
            yield 1
            if mode == "failed":
                raise RuntimeError("source failed")
            assert mode != "partial", "the executor forced a lazy stream"
            yield 2
        finally:
            report("closed")

    @step(prefix + "::sink", cacheable=False)
    def sink(values: Iterator[int]) -> int:
        result = next(values) if mode == "partial" else sum(values)
        context = use_step_context()
        assert context and context.info.name == "sink"
        return result

    class Watch(WorkflowCallback):
        def on_report(self, report):
            assert report.step is use_step_context()
            assert report.step and report.step.info.name == "source"
            events.append(report.value)

        def on_step_end(self, step_context, execution_context):
            if step_context.info.name == "source":
                events.append(step_context.state.status.value)

        def on_execution_end(self, execution_context):
            events.append("execution end")

    graph = WorkflowGraph.from_json(
        {
            "steps": {
                "source": {"type": prefix + "::source"},
                "sink": {"type": prefix + "::sink", "values": {"type": "ref", "ref": "source"}},
            }
        }
    )
    organizer = workflow.FilesystemWorkflowOrganizer(tmp_path, callbacks=Watch())
    if mode == "failed":
        with pytest.raises(RuntimeError, match="source failed"):
            organizer.run(DefaultWorkflowExecutor(), graph)
    else:
        organizer.run(DefaultWorkflowExecutor(), graph)
    assert events == ["first", "closed", "failure" if mode == "failed" else "completed", "execution end"]
    assert use_step_context() is None


def test_async_persisted_dependencies_are_reopened_on_first_run(tmp_path: Path) -> None:
    observed = []

    @step("cache_test::make_list", format="json")
    def make() -> list[int]:
        return [1]

    @step("cache_test::mutate", cacheable=False)
    def mutate(value: list[int]) -> int:
        value.append(2)
        return len(value)

    @step("cache_test::read", cacheable=False)
    def read(value: list[int], after: int) -> None:
        assert after == 2
        observed.append(value)

    source: dict[str, JsonValue] = {"type": "ref", "ref": "source"}
    graph = WorkflowGraph.from_json(
        {
            "steps": {
                "source": {"type": "cache_test::make_list"},
                "mutate": {"type": "cache_test::mutate", "value": source},
                "read": {"type": "cache_test::read", "value": source, "after": {"type": "ref", "ref": "mutate"}},
            }
        }
    )
    cache = FilesystemWorkflowCache(tmp_path)
    for _ in range(2):
        AsyncWorkflowExecutor()(graph, cache=cache)
    assert observed == [[1], [1]]
