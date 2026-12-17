import json
from pathlib import Path

import pytest

from formed.workflow import (
    DefaultWorkflowExecutor,
    FilesystemWorkflowOrganizer,
    WorkflowExecutionID,
    WorkflowExecutionInfo,
    WorkflowGraph,
    step,
)


@step("organizer_test::constant")
def constant() -> int:
    return 1


def test_read_execution_without_restoring_objects(tmp_path: Path) -> None:
    organizer = FilesystemWorkflowOrganizer(tmp_path)
    key = WorkflowExecutionID("run-1")
    assert organizer.get_execution_json(key) is None
    graph = WorkflowGraph.from_config({"steps": {"number": {"type": "organizer_test::constant"}}})
    organizer.run(DefaultWorkflowExecutor(), WorkflowExecutionInfo(graph, id=key))
    record = organizer.get_execution_json(key)
    assert record is not None and record["id"] == key
    restored = organizer.get(key)
    assert restored is not None
    assert restored.cache[restored.info.graph["number"]] == 1

    (organizer.executions_directory / key / "execution.json").write_text(json.dumps(record))
    assert organizer.get(key) is not None

    # Inspection should not attempt to interpret metadata as a Python object.
    record["metadata"] = {"__python_type__": "unknown"}
    (organizer.executions_directory / key / "execution.json").write_text(json.dumps(record))
    assert organizer.get_execution_json(key) == record


@pytest.mark.parametrize("name", ["", ".", "..", "one/two"])
def test_managed_names_are_single_components(tmp_path: Path, name: str) -> None:
    organizer = FilesystemWorkflowOrganizer(tmp_path)
    key = WorkflowExecutionID(name)
    for operation in (organizer.get, organizer.exists, organizer.remove):
        with pytest.raises(ValueError, match="single directory name"):
            operation(key)


def test_invalid_step_name_is_rejected_before_creating_run(tmp_path: Path) -> None:
    organizer = FilesystemWorkflowOrganizer(tmp_path)
    graph = WorkflowGraph.from_config({"steps": {"one/two": {"type": "organizer_test::constant"}}})
    with pytest.raises(ValueError, match="single directory name"):
        organizer.run(DefaultWorkflowExecutor(), graph)
    assert not organizer.executions_directory.exists()
