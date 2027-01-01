"""Backend-independent model input selection and early stopping."""

from collections.abc import Callable, Mapping
from enum import IntEnum
from typing import Protocol, TypeVar, overload, runtime_checkable

_BatchT = TypeVar("_BatchT")
_ModelInputT_co = TypeVar("_ModelInputT_co", covariant=True)


@runtime_checkable
class SupportsModelInputs(Protocol[_ModelInputT_co]):
    """A batch that selects the inputs consumed by the model."""

    # Describe the bound callable so methods and callable attributes agree at runtime.
    @property
    def model_inputs(self) -> Callable[[], _ModelInputT_co]: ...


@overload
def default_model_inputs(batch: SupportsModelInputs[_ModelInputT_co]) -> _ModelInputT_co: ...


@overload
def default_model_inputs(batch: _BatchT) -> _BatchT: ...


def default_model_inputs(batch: object) -> object:
    """Use the batch's model_inputs method when defined, otherwise pass it through."""
    # A runtime protocol can also match a data field with the same name.
    if isinstance(batch, SupportsModelInputs):
        convert = batch.model_inputs
        if callable(convert):
            return convert()
    return batch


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
