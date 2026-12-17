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
    WorkflowExecutor,
    WorkflowGraph,
    step,
)
from formed.workflow.step import WorkflowStepArgFlag


@step("cache_test::stream", format="pickle")
def stream() -> Iterator[int]:
    yield 10
    yield 20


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
