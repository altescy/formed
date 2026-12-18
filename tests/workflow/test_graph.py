from typing import Any

from formed.workflow import WorkflowGraph, step


def test_get_subgraph_preserves_filtered_json_config() -> None:
    @step(name="test_graph_value", exist_ok=True)
    def value(value: int) -> int:
        return value

    @step(name="test_graph_add", exist_ok=True)
    def add(left: int, right: int) -> int:
        return left + right

    config: dict[str, Any] = {
        "steps": {
            "dependency": {"type": "test_graph_value", "value": 1},
            "target": {
                "type": "test_graph_add",
                "left": {"type": "ref", "ref": "dependency"},
                "right": 2,
            },
            "unrelated": {"type": "test_graph_value", "value": 3},
        }
    }

    graph = WorkflowGraph.from_json(config)
    subgraph = graph.get_subgraph("target")

    assert list(step_info.name for step_info in subgraph) == ["dependency", "target"]
    assert subgraph.json() == {
        "steps": {
            "dependency": config["steps"]["dependency"],
            "target": config["steps"]["target"],
        }
    }
    assert graph.json() == config


def test_get_subgraph_without_json_config_remains_supported() -> None:
    @step(name="test_graph_programmatic", exist_ok=True)
    def value(value: int) -> int:
        return value

    graph = WorkflowGraph.from_config(
        {"steps": {"target": {"type": "test_graph_programmatic", "value": 1}}}  # type: ignore[typeddict-item]
    )

    subgraph = graph.get_subgraph("target")

    assert [step_info.name for step_info in subgraph] == ["target"]


def test_shared_subgraph_builds_once_and_roundtrips() -> None:
    from unittest.mock import patch

    @step("shared_sum")
    def add(x: int, y: int) -> int:
        return x + y

    nodes: dict[str, Any] = {"n0": {"type": "shared_sum", "x": 1, "y": 2}}
    for i in range(1, 9):
        ref = {"type": "ref", "ref": f"n{i - 1}"}
        nodes[f"n{i}"] = {"type": "shared_sum", "x": ref, "y": ref.copy()}
    graph = WorkflowGraph.from_config({"steps": nodes})
    with patch.object(WorkflowGraph, "_build_step_info", wraps=WorkflowGraph._build_step_info) as builds:
        subgraph = graph.get_subgraph("n8")
    assert builds.call_count == 1
    loaded = WorkflowGraph.from_archive(subgraph.to_archive())
    current = loaded["n8"]
    for i in reversed(range(8)):
        assert {dep.name for _, dep in current.dependencies} == {f"n{i}"}
        current = next(iter(current.dependencies))[1]
