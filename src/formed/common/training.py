"""Backend-independent model input selection and early stopping."""

from collections.abc import Callable, Mapping
from enum import IntEnum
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


class EarlyStoppingDecision(IntEnum):
    CONTINUE = 0
    SAVE = 1
    STOP = 2


class EarlyStoppingMonitor:
    """Track a prefixed metric and signal when to save a checkpoint or stop training."""

    def __init__(self, metric: str, patience: int) -> None:
        self.name = metric.lstrip("-+")
        self._minimize = metric.startswith("-")
        self._patience = patience
        self.reset()

    def reset(self) -> None:
        self.best = float("inf") if self._minimize else -float("inf")
        self._counter = 0

    def update(self, metrics: Mapping[str, float], prefix: str) -> EarlyStoppingDecision:
        if not self.name.startswith(prefix):
            return EarlyStoppingDecision.CONTINUE
        value = metrics.get(self.name.removeprefix(prefix))
        if value is None:
            return EarlyStoppingDecision.CONTINUE
        improved = value < self.best if self._minimize else value > self.best
        if improved:
            self.best = value
            self._counter = 0
            return EarlyStoppingDecision.SAVE

        self._counter += 1
        if self._counter >= self._patience:
            return EarlyStoppingDecision.STOP
        return EarlyStoppingDecision.CONTINUE
