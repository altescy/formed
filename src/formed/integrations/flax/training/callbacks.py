"""Training callbacks for monitoring and controlling Flax model training.

This module provides a callback system for Flax training, allowing custom
logic to be executed at various points in the training loop. Callbacks can
monitor metrics, save checkpoints, implement early stopping, and integrate
with experiment tracking systems.

Key Components:
    - FlaxTrainingCallback: Base class for all callbacks
    - EvaluationCallback: Computes metrics using custom evaluators
    - EarlyStoppingCallback: Stops training based on metric improvements

Features:
    - Hook points at training/epoch/batch start and end
    - Metric computation and logging
    - Model checkpointing
    - Early stopping with patience
    - Extensible for custom callbacks

Examples:
    >>> from formed.integrations.flax import (
    ...     FlaxTrainer,
    ...     EarlyStoppingCallback,
    ...     EvaluationCallback,
    ... )
    >>>
    >>> trainer = FlaxTrainer(
    ...     train_dataloader=train_loader,
    ...     val_dataloader=val_loader,
    ...     callbacks=[
    ...         EvaluationCallback(my_evaluator),
    ...         EarlyStoppingCallback(patience=5, metric="-train/loss"),
    ...     ]
    ... )

"""

import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Generic, cast

import orbax.checkpoint
from colt import Registrable
from typing_extensions import Self

from formed.integrations._early_stopping import EarlyStoppingDecision, EarlyStoppingMonitor
from formed.workflow import use_step_logger, use_step_workdir

from ..model import BaseFlaxModel
from ..types import BatchT, IEvaluator, ItemT, ModelInputT, ModelOutputT, ModelParamsT
from .exceptions import StopEarly
from .state import TrainState

if TYPE_CHECKING:
    from .trainer import FlaxTrainer


class FlaxTrainingCallback(Registrable, Generic[BatchT, ModelOutputT]):
    """Base class for training callbacks.

    Callbacks provide hooks to execute custom logic at various points
    during training. Subclasses can override any hook method to implement
    custom behavior such as logging, checkpointing, or early stopping.

    The trainer calls `on_training_start` in registration order. Each successful
    start guarantees one `on_training_cleanup` call in reverse order, including
    on interruption or failure. If start fails, the callback must release any
    resources it acquired before raising.

    `on_training_end` runs in registration order after normal completion or
    early stopping. Each callback receives the state returned by the previous
    callback. An exception stops this chain and triggers cleanup.

    Examples:
        >>> @FlaxTrainingCallback.register("my_callback")
        ... class MyCallback(FlaxTrainingCallback):
        ...     def on_epoch_end(self, trainer, model, state, epoch):
        ...         print(f"Completed epoch {epoch} at step {state.step}")

    """

    def on_training_start(
        self,
        trainer: "FlaxTrainer[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]",
        model: BaseFlaxModel[ModelInputT, ModelOutputT, ModelParamsT],
        state: TrainState,
    ) -> None:
        pass

    def on_training_end(
        self,
        trainer: "FlaxTrainer[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]",
        model: BaseFlaxModel[ModelInputT, ModelOutputT, ModelParamsT],
        state: TrainState,
    ) -> TrainState:
        return state

    def on_training_cleanup(self) -> None:
        """Release resources owned by this callback without changing the training result."""
        pass

    def on_epoch_start(
        self,
        trainer: "FlaxTrainer[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]",
        model: BaseFlaxModel[ModelInputT, ModelOutputT, ModelParamsT],
        state: TrainState,
        epoch: int,
    ) -> None:
        pass

    def on_epoch_end(
        self,
        trainer: "FlaxTrainer[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]",
        model: BaseFlaxModel[ModelInputT, ModelOutputT, ModelParamsT],
        state: TrainState,
        epoch: int,
    ) -> None:
        pass

    def on_batch_start(
        self,
        trainer: "FlaxTrainer[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]",
        model: BaseFlaxModel[ModelInputT, ModelOutputT, ModelParamsT],
        state: TrainState,
        epoch: int,
    ) -> None:
        pass

    def on_batch_end(
        self,
        trainer: "FlaxTrainer[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]",
        model: BaseFlaxModel[ModelInputT, ModelOutputT, ModelParamsT],
        state: TrainState,
        epoch: int,
        output: ModelOutputT,
    ) -> None:
        pass

    def on_eval_start(
        self,
        trainer: "FlaxTrainer[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]",
        model: BaseFlaxModel[ModelInputT, ModelOutputT, ModelParamsT],
        state: TrainState,
    ) -> IEvaluator[BatchT, ModelOutputT]:
        class DummyMetric(IEvaluator):
            def update(self, inputs, output, /) -> None:
                pass

            def compute(self) -> dict[str, float]:
                return {}

            def reset(self) -> None:
                pass

            def clone(self) -> Self:
                return self

        return DummyMetric()

    def on_eval_end(
        self,
        trainer: "FlaxTrainer[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]",
        model: BaseFlaxModel[ModelInputT, ModelOutputT, ModelParamsT],
        state: TrainState,
        metrics: Mapping[str, float],
        prefix: str = "",
    ) -> None:
        pass

    def on_log(
        self,
        trainer: "FlaxTrainer[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]",
        model: BaseFlaxModel[ModelInputT, ModelOutputT, ModelParamsT],
        state: TrainState,
        metrics: Mapping[str, float],
        prefix: str = "",
    ) -> None:
        pass


@FlaxTrainingCallback.register("evaluation")
class EvaluationCallback(FlaxTrainingCallback[BatchT, ModelOutputT]):
    """Callback for computing metrics using a custom evaluator.

    This callback integrates a custom evaluator into the training loop,
    resetting it before each evaluation phase and returning it for
    metric accumulation.

    Args:
        evaluator: Evaluator implementing the IEvaluator protocol.

    Examples:
        >>> from formed.integrations.ml.metrics import MulticlassAccuracy
        >>>
        >>> evaluator = MulticlassAccuracy()
        >>> callback = EvaluationCallback(evaluator)

    """

    def __init__(self, evaluator: IEvaluator[BatchT, ModelOutputT]) -> None:
        self._evaluator = evaluator

    def on_eval_start(
        self,
        trainer: "FlaxTrainer[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]",
        model: BaseFlaxModel[ModelInputT, ModelOutputT, ModelParamsT],
        state: TrainState,
    ) -> IEvaluator[BatchT, ModelOutputT]:
        evaluator = self._evaluator.clone()
        evaluator.reset()
        return evaluator


@FlaxTrainingCallback.register("early_stopping")
class EarlyStoppingCallback(FlaxTrainingCallback):
    """Callback for early stopping based on metric improvements.

    This callback monitors a specified metric and stops training if it
    doesn't improve for a given number of evaluations (patience). It restores
    the best checkpoint on normal completion or early stopping. Cleanup removes
    the temporary checkpoint even if training or restoration fails.

    Args:
        patience: Number of evaluations without improvement before stopping.
        metric: Metric to monitor. Prefix with "-" to minimize (e.g., "-val/loss"),
            or "+" to maximize (e.g., "+val/accuracy"). Default is "-train/loss".

    Examples:
        >>> # Stop if validation loss doesn't improve for 5 evaluations
        >>> callback = EarlyStoppingCallback(patience=5, metric="-val/loss")
        >>>
        >>> # Stop if accuracy doesn't improve for 3 evaluations
        >>> callback = EarlyStoppingCallback(patience=3, metric="+val/accuracy")

    Note:
        Cleanup closes the Orbax checkpoint manager before removing its directory.

    """

    def __init__(
        self,
        patience: int = 5,
        metric: str = "-train/loss",
    ) -> None:
        self._monitor = EarlyStoppingMonitor(metric, patience)
        self._best_step: int | None = None
        self._directory: tempfile.TemporaryDirectory[str] | None = None
        self._checkpointer: orbax.checkpoint.CheckpointManager | None = None

    def _create_checkpointer(self) -> orbax.checkpoint.CheckpointManager:
        try:
            workdir = use_step_workdir()
        except RuntimeError:
            workdir = None
        self._directory = tempfile.TemporaryDirectory(prefix="best-", dir=workdir)
        return orbax.checkpoint.CheckpointManager(
            Path(self._directory.name).resolve(),
            orbax.checkpoint.PyTreeCheckpointer(),
            options=orbax.checkpoint.CheckpointManagerOptions(max_to_keep=1, create=True),
        )

    def on_training_start(
        self,
        trainer: "FlaxTrainer[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]",
        model: BaseFlaxModel[ModelInputT, ModelOutputT, ModelParamsT],
        state: TrainState,
    ) -> None:
        self._monitor.reset()
        self._best_step = None

    def on_eval_end(
        self,
        trainer: "FlaxTrainer[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]",
        model: BaseFlaxModel[ModelInputT, ModelOutputT, ModelParamsT],
        state: TrainState,
        metrics: Mapping[str, float],
        prefix: str = "",
    ) -> None:
        logger = use_step_logger(__name__)
        decision = self._monitor.update(metrics, prefix)
        if decision == EarlyStoppingDecision.SAVE:
            if self._checkpointer is None:
                self._checkpointer = self._create_checkpointer()
            self._checkpointer.save(int(state.step), state)
            self._best_step = int(state.step)
            logger.info("New best %s=%s", self._monitor.name, self._monitor.best)
        elif decision == EarlyStoppingDecision.STOP:
            raise StopEarly()

    def on_training_end(
        self,
        trainer: "FlaxTrainer[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]",
        model: BaseFlaxModel[ModelInputT, ModelOutputT, ModelParamsT],
        state: TrainState,
    ) -> TrainState:
        logger = use_step_logger(__name__)
        if self._best_step is not None and self._checkpointer is not None:
            logger.info("Restoring best state from early stopping checkpoint.")
            self._checkpointer.wait_until_finished()
            state = cast(TrainState, self._checkpointer.restore(self._best_step, items=state))
        else:
            logger.warning(
                "No checkpoint saved for %s. Check the metric name and evaluation interval.", self._monitor.name
            )
        return state

    def on_training_cleanup(self) -> None:
        checkpointer, self._checkpointer = self._checkpointer, None
        directory, self._directory = self._directory, None
        self._best_step = None
        try:
            if checkpointer is not None:
                checkpointer.close()
        finally:
            if directory is not None:
                directory.cleanup()
