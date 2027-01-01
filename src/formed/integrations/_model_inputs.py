"""Select model inputs on the host, before backend-specific processing."""

from collections.abc import Callable
from typing import Protocol, Self, TypeVar, overload

_BatchT = TypeVar("_BatchT")
_ModelInputT = TypeVar("_ModelInputT")


class _SupportsModelInputs(Protocol[_ModelInputT]):
    @property
    def model_inputs(self) -> Callable[[], _ModelInputT] | Callable[[Self], _ModelInputT]: ...


@overload
def default_model_inputs(batch: _SupportsModelInputs[_ModelInputT]) -> _ModelInputT: ...


@overload
def default_model_inputs(batch: _BatchT) -> _BatchT: ...


def default_model_inputs(batch: object) -> object:
    """Use the batch's model_inputs method when defined, otherwise pass it through."""
    # Access the class so both instance methods and static converters take the batch once.
    convert = getattr(type(batch), "model_inputs", None)
    return convert(batch) if callable(convert) else batch
