"""Backend-independent model input selection and early stopping."""

from collections.abc import Mapping
from enum import IntEnum
from typing import TypeVar

T = TypeVar("T")


def identity(batch: T) -> T:
    """Pass the original batch through when no input conversion is requested."""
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
