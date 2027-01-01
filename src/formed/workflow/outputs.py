"""Workflow outputs recognized by integrations.

Callbacks can interpret these values in both intermediate reports and final
step results. Custom reports and results can still use any Python type.
"""

import dataclasses
from collections.abc import Iterator, Mapping
from numbers import Real
from types import MappingProxyType
from typing import Self, cast

from formed.types import JsonValue


@dataclasses.dataclass(frozen=True, eq=False, init=False)
class Metrics(Mapping[str, float]):
    """Read-only snapshot of named numbers for step results and explicit reports.

    The optional iteration index `step` is metadata, separate from the mapping.
    """

    _values: Mapping[str, float]
    step: int | None

    def __init__(self, values: Mapping[str, float], step: int | None = None) -> None:
        if step is not None and (isinstance(step, bool) or not isinstance(step, int)):
            raise TypeError("Expected an integer iteration index")
        if not isinstance(values, Mapping):
            raise TypeError(f"Expected a mapping of metrics, got {type(values)}")
        snapshot: dict[str, float] = {}
        for key, value in values.items():
            if not isinstance(key, str) or isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"Expected a string metric name and numeric value, got {key!r}: {value!r}")
            snapshot[key] = float(value)
        object.__setattr__(self, "_values", MappingProxyType(snapshot))
        object.__setattr__(self, "step", step)

    def __getitem__(self, key: str) -> float:
        return self._values[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def json(self) -> JsonValue:
        return {"values": dict(self), "step": self.step}

    @classmethod
    def from_json(cls, data: JsonValue, /) -> Self:
        if not isinstance(data, dict) or not isinstance(values := data.get("values"), dict):
            raise ValueError("Expected a metrics mapping")
        return cls(cast(Mapping[str, float], values), step=cast(int | None, data.get("step")))
