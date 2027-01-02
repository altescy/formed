"""High-level trainer for PyTorch models.

This module provides the TorchTrainer class, which orchestrates the complete
training process for PyTorch models including data loading, optimization,
evaluation, callbacks, and distributed training.

Key Features:
    - Flexible training loop with epoch and step-based logging/evaluation
    - Support for callbacks at various training stages
    - Distributed training via data parallelism
    - Integration with PyTorch optimizers
    - Rich progress bars with training metrics
    - Early stopping and checkpointing
    - Automatic reporting of metrics to the active workflow

Examples:
    >>> from formed.integrations.torch import (
    ...     TorchTrainer,
    ...     EvaluationCallback,
    ...     EarlyStoppingCallback
    ... )
    >>> from formed.integrations.ml import DataLoader, BasicBatchSampler
    >>> import torch.optim as optim
    >>>
    >>> # Setup data loaders and engine
    >>> train_dataloader = DataLoader(
    ...     sampler=BasicBatchSampler(batch_size=32, shuffle=True),
    ...     collator=datamodule.batch
    ... )
    >>> engine = DefaultTorchTrainingEngine(
    ...     optimizer=optim.Adam,
    ...     lr_scheduler=optim.lr_scheduler.StepLR
    ... )
    >>>
    >>> # Create trainer
    >>> trainer = TorchTrainer(
    ...     train_dataloader=train_dataloader,
    ...     val_dataloader=val_dataloader,
    ...     engine=engine,
    ...     max_epochs=10,
    ...     callbacks=[
    ...         EvaluationCallback(my_evaluator),
    ...         EarlyStoppingCallback(patience=3)
    ...     ]
    ... )
    >>>
    >>> # Train model
    >>> state = trainer.train(model, train_dataset, val_dataset)

"""

import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Generic, Literal, Optional, cast

import torch
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeRemainingColumn

from formed.common.ctxutils import cleanup_stack, closing
from formed.common.rich import STDERR_CONSOLE
from formed.workflow import Metrics, WorkflowExecutionAborted, use_reporter, use_step_logger

from ..context import use_device
from ..distributors import BaseDistributor, SingleDeviceDistributor
from ..model import BaseTorchModel
from ..types import (
    BatchT,
    IDataLoader,
    IEvaluator,
    ItemT,
    ModelInputT,
    ModelOutputT,
    ModelParamsT,
)
from ..utils import move_to_device
from .callbacks import TorchTrainingCallback
from .engine import DefaultTorchTrainingEngine, TorchTrainingEngine
from .exceptions import StopEarly
from .state import TrainState


def _identity(batch: BatchT) -> BatchT:
    return batch


def get_default_max_epochs() -> int:
    """Get a default maximum number of training epochs."""
    return 10


def get_default_distributor() -> BaseDistributor:
    """Get a default single-device distributor."""
    return SingleDeviceDistributor()


class TorchTrainer(
    Generic[
        ItemT,
        BatchT,
        ModelInputT,
        ModelOutputT,
        ModelParamsT,
    ]
):
    """High-level trainer for PyTorch models.

    TorchTrainer provides a complete training loop with support for
    distributed training, callbacks, evaluation, and metric logging.
    It handles the coordination of data loading, model training,
    evaluation, and callback execution.

    Type Parameters:
        ItemT: Type of raw dataset items.
        BatchT: Type of the complete batch seen by evaluators.
        ModelInputT: Type of the inputs passed to the model.
        ModelOutputT: Type of model outputs.
        ModelParamsT: Type of additional model parameters.

    Args:
        train_dataloader: Data loader for training dataset.
        val_dataloader: Optional data loader for validation dataset.
        batch_to_inputs: Optional conversion from the full batch to model inputs. Defaults to identity.
        engine: Training engine (defaults to `DefaultTorchTrainingEngine`).
        callbacks: Sequence of training callbacks.
        distributor: Device distributor (defaults to `SingleDeviceDistributor`).
        max_epochs: Maximum number of training epochs.
        eval_strategy: When to evaluate - `"epoch"` or `"step"`.
        eval_interval: Evaluation interval (epochs or steps).
        logging_strategy: When to log - `"epoch"` or `"step"`.
        logging_interval: Logging interval (epochs or steps).
        logging_first_step: Whether to log after the first training step.
        train_prefix: Prefix for training metrics logging. Default is `"train/"`.
        val_prefix: Prefix for validation metrics logging. Default is `"val/"`.

    Examples:
        >>> engine = DefaultTorchTrainingEngine(
        ...     optimizer=torch.optim.Adam,
        ...     lr_scheduler=torch.optim.lr_scheduler.StepLR
        ... )
        >>> trainer = TorchTrainer(
        ...     train_dataloader=train_loader,
        ...     val_dataloader=val_loader,
        ...     engine=engine,
        ...     max_epochs=10,
        ...     eval_strategy="epoch",
        ...     logging_strategy="step",
        ...     logging_interval=100
        ... )

    """

    def __init__(
        self,
        *,
        train_dataloader: IDataLoader[ItemT, BatchT],
        val_dataloader: Optional[IDataLoader[ItemT, BatchT]] = None,
        batch_to_inputs: Callable[[BatchT], ModelInputT] = _identity,
        engine: Optional[TorchTrainingEngine[ModelInputT, ModelOutputT, ModelParamsT]] = None,
        callbacks: Sequence[TorchTrainingCallback[BatchT, ModelOutputT]] = (),
        distributor: Optional[BaseDistributor] = None,
        max_epochs: Optional[int] = None,
        eval_strategy: Literal["epoch", "step"] = "epoch",
        eval_interval: int = 1,
        logging_strategy: Literal["epoch", "step"] = "epoch",
        logging_interval: int = 1,
        logging_first_step: bool = True,
        train_prefix: str = "train/",
        val_prefix: str = "val/",
    ) -> None:
        self._batch_to_inputs = batch_to_inputs
        self._train_dataloader = train_dataloader
        self._val_dataloader = val_dataloader
        self._engine = engine or DefaultTorchTrainingEngine[ModelInputT, ModelOutputT, ModelParamsT]()
        self._distributor = distributor or get_default_distributor()
        self._max_epochs = max_epochs or get_default_max_epochs()
        self._eval_strategy = eval_strategy
        self._eval_interval = eval_interval
        self._logging_strategy = logging_strategy
        self._logging_interval = logging_interval
        self._logging_first_step = logging_first_step
        self._callbacks = callbacks
        self._train_prefix = train_prefix
        self._val_prefix = val_prefix

    @property
    def distributor(self) -> BaseDistributor:
        return self._distributor

    @contextmanager
    def _reporting(self) -> Iterator[bool]:
        """Agree on the reporting outcome before any rank enters the next collective."""
        main = self._distributor.is_main_process
        if self._distributor.world_size <= 1:
            yield main
            return

        # on_log runs on every rank. Count each outcome separately so that
        # concurrent interruptions cannot add up to a different outcome.
        error: BaseException | None = None
        outcome = torch.zeros(3, dtype=torch.int, device=self._distributor.device)
        try:
            yield main
        except BaseException as exc:
            error = exc
            if isinstance(exc, StopEarly):
                outcome[0] = 1
            elif isinstance(exc, WorkflowExecutionAborted):
                outcome[1] = 1
            else:
                outcome[2] = 1

        stopped, aborted, failed = self._distributor.reduce(outcome, op="sum").tolist()
        if failed:
            if error is not None and not isinstance(error, (StopEarly, WorkflowExecutionAborted)):
                raise error
            raise RuntimeError("Reporting failed on another rank") from error
        if aborted:
            if isinstance(error, WorkflowExecutionAborted):
                raise error
            raise WorkflowExecutionAborted("Reporting aborted on another rank") from error
        if stopped:
            raise error if error is not None else StopEarly()

    def train(
        self,
        model: BaseTorchModel[ModelInputT, ModelOutputT, ModelParamsT],
        train_dataset: Sequence[ItemT],
        val_dataset: Optional[Sequence[ItemT]] = None,
        state: Optional[TrainState] = None,
    ) -> TrainState:
        """Train a model on the provided datasets.

        Args:
            model: Model to train.
            train_dataset: Sequence of training items.
            val_dataset: Optional sequence of validation items.
            state: Optional pre-initialized training state (for resuming).

        Returns:
            Final training state with trained parameters.

        Raises:
            ValueError: If `val_dataset` is provided but `val_dataloader` is not.

        Examples:
            >>> state = trainer.train(
            ...     model, train_items, val_items
            ... )
            >>> # Load trained parameters
            >>> model.load_state_dict(state.model_state)

        """
        if val_dataset is not None and self._val_dataloader is None:
            raise ValueError("Validation dataloader is not provided.")

        logger = use_step_logger(__name__)

        # Set device context for ensure_torch_tensor
        with cleanup_stack() as stack:
            stack.callback(self._distributor.cleanup)
            with use_device(self._distributor.device):
                return self._train_impl(model, train_dataset, val_dataset, state, logger)

    def _train_impl(
        self,
        model: BaseTorchModel[ModelInputT, ModelOutputT, ModelParamsT],
        train_dataset: Sequence[ItemT],
        val_dataset: Optional[Sequence[ItemT]],
        state: Optional[TrainState],
        logger: logging.Logger,
    ) -> TrainState:
        """Internal training implementation within device context."""
        # Move model to device and wrap if needed
        model = model.to(self._distributor.device)
        model = cast(
            BaseTorchModel[ModelInputT, ModelOutputT, ModelParamsT],
            self._distributor.wrap_model(model),
        )

        if state is None:
            state = self._engine.create_state(self, model)

        report = use_reporter()

        def new_epoch(epoch: int) -> None:
            assert state is not None
            if self._distributor.is_main_process:
                logger.info(f"Starting epoch {epoch}/{self._max_epochs}")
            for callback in self._callbacks:
                callback.on_epoch_start(self, model, state, epoch)

        def finalize_epoch(epoch: int) -> None:
            assert state is not None
            for callback in self._callbacks:
                callback.on_epoch_end(self, model, state, epoch)
            with self._reporting() as main:
                if main:
                    report(Metrics({"epoch": epoch}, step=int(state.step)))

        def new_batch(epoch: int) -> None:
            assert state is not None
            for callback in self._callbacks:
                callback.on_batch_start(self, model, state, epoch)

        def finalize_batch(epoch: int, output: ModelOutputT) -> None:
            assert state is not None
            for callback in self._callbacks:
                callback.on_batch_end(self, model, state, epoch, output)

        def new_evaluators() -> list[IEvaluator[BatchT, ModelOutputT]]:
            assert state is not None
            return [callback.on_eval_start(self, model, state) for callback in self._callbacks]

        def update_metrics(
            evaluators: list[IEvaluator[BatchT, ModelOutputT]],
            batch: BatchT,
            output: ModelOutputT,
        ) -> None:
            assert state is not None
            for evaluator in evaluators:
                evaluator.update(batch, output)

        def compute_metrics(evaluators: list[IEvaluator[BatchT, ModelOutputT]]) -> dict[str, float]:
            assert state is not None
            metrics = {}
            for evaluator in evaluators:
                metrics.update(evaluator.compute())
            return metrics

        def finalize_evaluation(metrics: Mapping[str, float], prefix: str) -> None:
            assert state is not None
            for callback in self._callbacks:
                callback.on_eval_end(self, model, state, metrics, prefix)

        def log(metrics: Mapping[str, float], *, training: bool) -> None:
            assert state is not None
            prefix = self._train_prefix if training else self._val_prefix
            if metrics and self._distributor.is_main_process:
                logger.info("%s", ", ".join(f"{prefix}{k}={v:.4f}" for k, v in metrics.items()))
            with self._reporting() as main:
                if metrics or training:
                    for callback in self._callbacks:
                        callback.on_log(self, model, state, metrics, prefix=prefix)
                if main:
                    values = {prefix + key: value for key, value in metrics.items()}
                    if training and (lr := state.get_learning_rate()) is not None:
                        values["learning_rate"] = float(lr)
                    if values:
                        report(Metrics(values, step=int(state.step)))

        def do_evaluation(progress: Progress) -> None:
            if not val_dataset:
                return

            assert state is not None
            assert self._val_dataloader is not None

            evaluators = new_evaluators()

            # Restore the previous mode before any subsequent training log.
            with cleanup_stack() as stack:
                stack.callback(model.train, model.training)
                model.eval()

                with (
                    torch.inference_mode(),
                    closing(self._val_dataloader(val_dataset)) as val_dataloader,
                ):
                    task = progress.add_task("Evaluation", total=len(val_dataloader))
                    for batch in val_dataloader:
                        batch, inputs = move_to_device((batch, self._batch_to_inputs(batch)), self._distributor.device)
                        output = self._engine.eval_step(inputs, state, self)
                        update_metrics(evaluators, batch, output)
                        progress.advance(task)
                progress.remove_task(task)

                computed_metrics = compute_metrics(evaluators)
                log(computed_metrics, training=False)
                finalize_evaluation(computed_metrics, prefix=self._val_prefix)

        def is_logging_step(step: int) -> bool:
            return (self._logging_strategy == "step" and step % self._logging_interval == 0) or (
                self._logging_first_step and step == 1
            )

        def is_logging_epoch(epoch: int) -> bool:
            return self._logging_strategy == "epoch" and epoch % self._logging_interval == 0

        def is_eval_step(step: int) -> bool:
            return self._eval_strategy == "step" and step % self._eval_interval == 0

        def is_eval_eopch(epoch: int) -> bool:
            return self._eval_strategy == "epoch" and epoch % self._eval_interval == 0

        with cleanup_stack() as stack:
            for callback in self._callbacks:
                callback.on_training_start(self, model, state)
                stack.callback(callback.on_training_cleanup)

            evaluators = new_evaluators()

            try:
                with Progress(
                    SpinnerColumn(),
                    TextColumn("{task.description}"),
                    BarColumn(),
                    MofNCompleteColumn(),
                    TimeRemainingColumn(),
                    console=STDERR_CONSOLE,
                ) as progress:
                    task = progress.add_task("Training", total=None)
                    for epoch in range(1, self._max_epochs + 1):
                        assert state is not None
                        new_epoch(epoch)

                        with closing(self._train_dataloader(train_dataset)) as train_dataloader:
                            batch_count = len(train_dataloader)
                            if epoch == 1:
                                progress.update(task, total=batch_count * self._max_epochs)
                            for index, batch in enumerate(train_dataloader, start=1):
                                new_batch(epoch)

                                model.train()

                                batch, inputs = move_to_device(
                                    (batch, self._batch_to_inputs(batch)), self._distributor.device
                                )
                                last_batch = index == batch_count
                                if (
                                    not last_batch
                                    and isinstance(state.model, torch.nn.parallel.DistributedDataParallel)
                                    and not self._engine.should_sync_gradients(state)
                                ):
                                    # DDP must see both forward and backward inside no_sync().
                                    with state.model.no_sync():
                                        output = self._engine.train_step(inputs, state, self)
                                else:
                                    output = self._engine.train_step(inputs, state, self)
                                if last_batch:
                                    self._engine.flush_gradients(state)

                                update_metrics(evaluators, batch, output)

                                if is_logging_step(int(state.step)):
                                    train_metrics = compute_metrics(evaluators)
                                    log(train_metrics, training=True)
                                    finalize_evaluation(train_metrics, prefix=self._train_prefix)
                                    evaluators = new_evaluators()

                                finalize_batch(epoch, output)

                                progress.advance(task)

                                if is_eval_step(int(state.step)):
                                    do_evaluation(progress)

                        if is_logging_epoch(epoch) and not is_logging_step(int(state.step)):
                            train_metrics = compute_metrics(evaluators)
                            log(train_metrics, training=True)
                            finalize_evaluation(train_metrics, prefix=self._train_prefix)
                            evaluators = new_evaluators()

                        if is_eval_eopch(epoch):
                            do_evaluation(progress)

                        finalize_epoch(epoch)
            except StopEarly:
                assert state is not None
                if self._distributor.is_main_process:
                    logger.info(f"Training stopped early at {state.step} steps.")

            for callback in self._callbacks:
                state = callback.on_training_end(self, model, state)

            return state
