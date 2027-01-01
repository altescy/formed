"""Training callbacks for monitoring and controlling PyTorch model training.

This module provides a callback system for PyTorch training, allowing custom
logic to be executed at various points in the training loop. Callbacks can
monitor metrics, save checkpoints, implement early stopping, and integrate
with experiment tracking systems.

Key Components:
    - `TorchTrainingCallback`: Base class for all callbacks
    - `EvaluationCallback`: Computes metrics using custom evaluators
    - `EarlyStoppingCallback`: Stops training based on metric improvements
    - `GradientNormCallback`: Reports the gradient norm at training logs

Features:
    - Hook points at training/epoch/batch start and end
    - Metric computation and logging
    - Model checkpointing
    - Early stopping with patience
    - Extensible for custom callbacks

Examples:
    >>> from formed.integrations.torch import (
    ...     TorchTrainer,
    ...     EarlyStoppingCallback,
    ...     EvaluationCallback,
    ...     GradientNormCallback
    ... )
    >>>
    >>> trainer = TorchTrainer(
    ...     train_dataloader=train_loader,
    ...     val_dataloader=val_loader,
    ...     callbacks=[
    ...         EvaluationCallback(my_evaluator),
    ...         EarlyStoppingCallback(patience=5, metric="-val/loss"),
    ...         GradientNormCallback()
    ...     ]
    ... )

"""

import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Generic

from colt import Registrable
from typing_extensions import Self

from formed.integrations._early_stopping import EarlyStoppingDecision, EarlyStoppingMonitor
from formed.workflow import (
    Metrics,
    use_execution_context,
    use_reporter,
    use_session_context,
    use_step_logger,
    use_step_workdir,
)

from ..model import BaseTorchModel
from ..types import BatchT, IEvaluator, ItemT, ModelInputT, ModelOutputT, ModelParamsT
from .exceptions import StopEarly
from .state import TrainState

if TYPE_CHECKING:
    from .trainer import TorchTrainer


class TorchTrainingCallback(Registrable, Generic[BatchT, ModelOutputT]):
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
        >>> @TorchTrainingCallback.register("my_callback")
        ... class MyCallback(TorchTrainingCallback):
        ...     def on_epoch_end(self, trainer, model, state, epoch):
        ...         print(f"Completed epoch {epoch} at step {state.step}")

    """

    def on_training_start(
        self,
        trainer: "TorchTrainer[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]",
        model: BaseTorchModel[ModelInputT, ModelOutputT, ModelParamsT],
        state: TrainState,
    ) -> None:
        pass

    def on_training_end(
        self,
        trainer: "TorchTrainer[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]",
        model: BaseTorchModel[ModelInputT, ModelOutputT, ModelParamsT],
        state: TrainState,
    ) -> TrainState:
        return state

    def on_training_cleanup(self) -> None:
        """Release resources owned by this callback without changing the training result."""
        pass

    def on_epoch_start(
        self,
        trainer: "TorchTrainer[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]",
        model: BaseTorchModel[ModelInputT, ModelOutputT, ModelParamsT],
        state: TrainState,
        epoch: int,
    ) -> None:
        pass

    def on_epoch_end(
        self,
        trainer: "TorchTrainer[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]",
        model: BaseTorchModel[ModelInputT, ModelOutputT, ModelParamsT],
        state: TrainState,
        epoch: int,
    ) -> None:
        pass

    def on_batch_start(
        self,
        trainer: "TorchTrainer[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]",
        model: BaseTorchModel[ModelInputT, ModelOutputT, ModelParamsT],
        state: TrainState,
        epoch: int,
    ) -> None:
        pass

    def on_batch_end(
        self,
        trainer: "TorchTrainer[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]",
        model: BaseTorchModel[ModelInputT, ModelOutputT, ModelParamsT],
        state: TrainState,
        epoch: int,
        output: ModelOutputT,
    ) -> None:
        pass

    def on_eval_start(
        self,
        trainer: "TorchTrainer[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]",
        model: BaseTorchModel[ModelInputT, ModelOutputT, ModelParamsT],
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
        trainer: "TorchTrainer[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]",
        model: BaseTorchModel[ModelInputT, ModelOutputT, ModelParamsT],
        state: TrainState,
        metrics: Mapping[str, float],
        prefix: str = "",
    ) -> None:
        pass

    def on_log(
        self,
        trainer: "TorchTrainer[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]",
        model: BaseTorchModel[ModelInputT, ModelOutputT, ModelParamsT],
        state: TrainState,
        metrics: Mapping[str, float],
        prefix: str = "",
    ) -> None:
        pass


@TorchTrainingCallback.register("evaluation")
class EvaluationCallback(TorchTrainingCallback[BatchT, ModelOutputT]):
    """Callback for computing metrics using a custom evaluator.

    This callback integrates a custom evaluator into the training loop,
    resetting it before each evaluation phase and returning it for
    metric accumulation.

    Args:
        evaluator: Evaluator implementing the `IEvaluator` protocol.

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
        trainer: "TorchTrainer[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]",
        model: BaseTorchModel[ModelInputT, ModelOutputT, ModelParamsT],
        state: TrainState,
    ) -> IEvaluator[BatchT, ModelOutputT]:
        evaluator = self._evaluator.clone()
        evaluator.reset()
        return evaluator


@TorchTrainingCallback.register("early_stopping")
class EarlyStoppingCallback(TorchTrainingCallback):
    """Callback for early stopping based on metric improvements.

    This callback monitors a specified metric and stops training if it
    doesn't improve for a given number of evaluations (patience). It restores
    the best checkpoint on normal completion or early stopping. Cleanup removes
    the temporary checkpoint even if training or restoration fails.

    Args:
        patience: Number of evaluations without improvement before stopping.
        metric: Metric to monitor. Prefix with `-` to minimize (e.g., `"-val/loss"`),
            or `+` to maximize (e.g., `"+val/accuracy"`). Default is `"-train/loss"`.

    Examples:
        >>> # Stop if validation loss doesn't improve for 5 evaluations
        >>> callback = EarlyStoppingCallback(patience=5, metric="-val/loss")
        >>>
        >>> # Stop if accuracy doesn't improve for 3 evaluations
        >>> callback = EarlyStoppingCallback(patience=3, metric="+val/accuracy")

    Note:
        Each rank keeps a temporary checkpoint for this training run only.
        Rank zero selects the best step for every rank.

    """

    def __init__(
        self,
        patience: int = 5,
        metric: str = "-train/loss",
    ) -> None:
        self._monitor = EarlyStoppingMonitor(metric, patience)

        self._checkpoint: tempfile.TemporaryDirectory[str] | None = None

    def _save_best(self, state: TrainState) -> None:
        import torch

        if self._checkpoint is None:
            try:
                directory = use_step_workdir()
            except RuntimeError:
                directory = None
            self._checkpoint = tempfile.TemporaryDirectory(prefix="best-", dir=directory)
        torch.save(state.state_dict(), Path(self._checkpoint.name) / "state.pth")

    def on_training_start(
        self,
        trainer: "TorchTrainer[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]",
        model: BaseTorchModel[ModelInputT, ModelOutputT, ModelParamsT],
        state: TrainState,
    ) -> None:
        self._monitor.reset()

    def on_eval_end(
        self,
        trainer: "TorchTrainer[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]",
        model: BaseTorchModel[ModelInputT, ModelOutputT, ModelParamsT],
        state: TrainState,
        metrics: Mapping[str, float],
        prefix: str = "",
    ) -> None:
        import torch
        import torch.distributed as dist

        logger = use_step_logger(__name__)

        decision = EarlyStoppingDecision.CONTINUE
        if trainer.distributor.is_main_process:
            decision = self._monitor.update(metrics, prefix)
            if decision == EarlyStoppingDecision.SAVE:
                logger.info("New best %s=%s", self._monitor.name, self._monitor.best)

        # Even an unrelated notification must enter the same collective on
        # every rank. No shared filesystem is required for restoration.
        if trainer.distributor.world_size > 1 and dist.is_initialized():
            device = next(state.model.parameters(), torch.empty(0)).device
            message = torch.tensor(decision.value, dtype=torch.int, device=device)
            dist.broadcast(message, src=0)
            decision = EarlyStoppingDecision(int(message.item()))

        if decision == EarlyStoppingDecision.SAVE:
            self._save_best(state)
        elif decision == EarlyStoppingDecision.STOP:
            raise StopEarly()

    def on_training_end(
        self,
        trainer: "TorchTrainer[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]",
        model: BaseTorchModel[ModelInputT, ModelOutputT, ModelParamsT],
        state: TrainState,
    ) -> TrainState:
        import torch

        logger = use_step_logger(__name__)

        if self._checkpoint is None:
            if trainer.distributor.is_main_process:
                logger.warning(
                    "No checkpoint saved for %s. Check the metric name and evaluation interval.", self._monitor.name
                )
            return state

        logger.info("Loading best state from early stopping checkpoint.")
        state.load_state_dict(torch.load(Path(self._checkpoint.name) / "state.pth", map_location="cpu"))
        return state

    def on_training_cleanup(self) -> None:
        checkpoint, self._checkpoint = self._checkpoint, None
        if checkpoint is not None:
            checkpoint.cleanup()


@TorchTrainingCallback.register("gradient_norm")
class GradientNormCallback(TorchTrainingCallback):
    """Report the L2 norm of the gradients present at each training log.

    The value reflects any accumulation, scaling or clipping already applied
    by the training engine. Skip validation and steps without gradients.
    """

    def on_log(
        self,
        trainer: "TorchTrainer[ItemT, BatchT, ModelInputT, ModelOutputT, ModelParamsT]",
        model: BaseTorchModel[ModelInputT, ModelOutputT, ModelParamsT],
        state: TrainState,
        metrics: Mapping[str, float],
        prefix: str = "",
    ) -> None:
        if not model.training or not trainer.distributor.is_main_process:
            return
        if use_execution_context() is None and use_session_context() is None:
            return
        if (norm := state.get_gradient_norm()) is not None:
            report = use_reporter()
            report(Metrics({"gradient_norm": norm}, step=int(state.step)))
