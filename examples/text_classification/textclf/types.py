import dataclasses
from collections.abc import Sequence
from typing import Any

from typing_extensions import TypeVar

InputT = TypeVar("InputT", default=Any)


@dataclasses.dataclass
class ClassificationExample:
    id: str
    text: str | Sequence[str]
    label: int | str | None = None
