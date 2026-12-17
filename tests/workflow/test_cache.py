from collections.abc import Iterator
from pathlib import Path

import pytest

from formed.workflow import (
    DefaultWorkflowExecutor,
    FilesystemWorkflowCache,
    WorkflowGraph,
    step,
)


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
