from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest

from formed import workflow
from formed.workflow.format import AutoFormat, JsonFormat, PickleFormat
from formed.workflow.outputs import Metrics


def test_metrics_snapshot() -> None:
    data = {"loss": 2, "step": 1}
    metrics = workflow.Metrics(values=data, step=3)
    data["loss"] = 0
    assert isinstance(metrics, Metrics)
    assert isinstance(metrics, Mapping)
    assert metrics.step == 3
    assert metrics["step"] == 1
    assert isinstance(metrics["loss"], float)
    assert metrics.get("loss") == 2.0
    assert dict(metrics) == {"loss": 2.0, "step": 1.0}
    assert list(metrics.values()) == [2.0, 1.0]
    assert len(metrics) == 2
    with pytest.raises(KeyError):
        _ = metrics["missing"]
    with pytest.raises(TypeError):
        cast(Any, metrics)["loss"] = 4.0


@pytest.mark.parametrize("result", [3, {"score": "bad"}, {42: 1.0}, {"score": True}])
def test_invalid_metrics(result: Any) -> None:
    with pytest.raises(TypeError, match="metric"):
        Metrics(result)


@pytest.mark.parametrize("step", [True, False, 1.5, "1"])
def test_metrics_validate_step_on_construction_and_restore(step: Any) -> None:
    with pytest.raises(TypeError, match="integer iteration"):
        Metrics({}, step=step)
    with pytest.raises(TypeError, match="integer iteration"):
        Metrics.from_json({"values": {}, "step": step})


@pytest.mark.parametrize("format", [AutoFormat(), JsonFormat(), PickleFormat()])
def test_metrics_round_trip(format: workflow.Format, tmp_path: Path) -> None:
    metrics = Metrics({"accuracy": 0.75, "loss": 0.25}, step=2)
    format.write(metrics, tmp_path)
    restored = format.read(tmp_path)
    assert isinstance(restored, Metrics)
    assert dict(restored) == dict(metrics)
    assert restored.step == 2
