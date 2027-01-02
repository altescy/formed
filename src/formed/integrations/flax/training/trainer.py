"""High-level trainer for Flax models.

This module provides the FlaxTrainer class, which orchestrates the complete
training process for Flax models including data loading, optimization,
evaluation, callbacks, and distributed training.

Key Features:
    - Flexible training loop with epoch and step-based logging/evaluation
    - Support for callbacks at various training stages
    - Distributed training via data parallelism
    - Rich progress bars with training metrics
    - Early stopping and checkpointing
    - Automatic reporting of metrics to the active workflow

Examples:
    >>> from formed.integrations.flax import (
    ...     FlaxTrainer,
    ...     EvaluationCallback,
    ...     EarlyStoppingCallback
    ... )
    >>> from formed.integrations.ml import DataLoader, BasicBatchSampler
    >>> import optax
    >>>
    >>> # Setup data loaders
    >>> train_dataloader = DataLoader(
    ...     sampler=BasicBatchSampler(batch_size=32, shuffle=True),
    ...     collator=datamodule.batch
    ... )
    >>>
    >>> # Create trainer
    >>> trainer = FlaxTrainer(
    ...     train_dataloader=train_dataloader,
    ...     val_dataloader=val_dataloader,
    ...     optimizer=optax.adamw(learning_rate=1e-3),
    ...     max_epochs=10,
    ...     callbacks=[
    ...         EvaluationCallback(my_evaluator),
    ...         EarlyStoppingCallback(patience=3)
    ...     ]
    ... )
    >>>
    >>> # Train model
    >>> rngs = nnx.Rngs(42)
    >>> state = trainer.train(rngs, model, train_dataset, val_dataset)

"""

from collections.abc import Callable, Mapping, Sequence
from typing import Generic, Literal

from flax import nnx
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeRemainingColumn

from formed.common.ctxutils import cleanup_stack, closing
from formed.common.rich import STDERR_CONSOLE
from formed.workflow import Metrics, use_reporter, use_step_logger

from ..distributors import BaseDistributor, DataParallelDistributor, SingleDeviceDistributor
from ..model import BaseFlaxModel
from ..random import require_rngs
from ..types import BatchT, IDataLoader, IEvaluator, ItemT, ModelInputT, ModelOutputT, ModelParamsT
from .callbacks import FlaxTrainingCallback
from .engine import DefaultFlaxTrainingEngine, FlaxTrainingEngine
from .exceptions import StopEarly
from .state import TrainState


def _identity(batch: BatchT) -> BatchT:
    return batch


class FlaxTrainer(
    Generic[
        ItemT,
        BatchT,
        ModelInputT,
        ModelOutputT,
        ModelParamsT,
    ]
):
    """High-level trainer for Flax models.

    FlaxTrainer provides a complete training loop with support for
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
        engine: Training engine (defaults to DefaultFlaxTrainingEngine).
        callbacks: Sequence of training callbacks.
        distributor: Device distributor (defaults to SingleDeviceDistributor).
        max_epochs: Maximum number of training epochs.
        eval_strategy: When to evaluate - "epoch" or "step".
        eval_interval: Evaluation interval (epochs or steps).
        logging_strategy: When to log - "epoch" or "step".
        logging_interval: Logging interval (epochs or steps).
        logging_first_step: Whether to log after the first training step.

    Examples:
        >>> trainer = FlaxTrainer(
        ...     train_dataloader=train_loader,
        ...     val_dataloader=val_loader,
        ...     max_epochs=10,
        ...     eval_strategy="epoch",
        ...     logging_strategy="step",
        ...     logging_interval=100
        ...     engine=DefaultFlaxTrainingEngine(
        ...         optimizer=optax.adamw(1e-3),
        ...     ),
        ... )

    """

    def __init__(
        self,
        *,
        train_dataloader: IDataLoader[ItemT, BatchT],
        val_dataloader: IDataLoader[ItemT, BatchT] | None = None,
        batch_to_inputs: Callable[[BatchT], ModelInputT] = _identity,
        engine: FlaxTrainingEngine[ModelInputT, ModelOutputT, ModelParamsT] | None = None,
        callbacks: Sequence[FlaxTrainingCallback[BatchT, ModelOutputT]] = (),
        distributor: BaseDistributor | None = None,
        max_epochs: int = 10,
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
        self._engine = engine or DefaultFlaxTrainingEngine[ModelInputT, ModelOutputT, ModelParamsT]()
        self._distributor = distributor or SingleDeviceDistributor()
        self._max_epochs = max_epochs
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

    def train(
        self,
        model: BaseFlaxModel[ModelInputT, ModelOutputT, ModelParamsT],
        train_dataset: Sequence[ItemT],
        val_dataset: Sequence[ItemT] | None = None,
        state: TrainState | None = None,
        rngs: nnx.Rngs | None = None,
    ) -> TrainState:
        """Train a model on the provided datasets.

        Args:
            model: Model to train.
            train_dataset: Sequence of training items.
            val_dataset: Optional sequence of validation items.
            state: Optional pre-initialized training state (for resuming).
            rngs: Optional random number generators for initialization.

        Returns:
            Final training state with trained parameters.

        Raises:
            ValueError: If val_dataset is provided but val_dataloader is not.

        Examples:
            >>> state = trainer.train(
            ...     model, train_items, val_items
            ... )
            >>> # Reconstruct trained model
            >>> trained_model = nnx.merge(
            ...     state.graphdef, state.params, *state.additional_states
            ... )

        """
        if val_dataset is not None and self._val_dataloader is None:
            raise ValueError("Validation dataloader is not provided.")

        rngs = rngs or require_rngs()
        logger = use_step_logger(__name__)

        if state is None:
            state = self._engine.create_state(rngs, self, model)

        train_step = self._distributor.map(self._engine.train_step, static_argnums=(2,))
        if isinstance(self._distributor, SingleDeviceDistributor):
            eval_step = self._distributor.map(self._engine.eval_step, static_argnums=(2,))
        else:
            eval_step = nnx.jit(self._engine.eval_step, static_argnums=(2,))

        keep_replicated = isinstance(self._distributor, DataParallelDistributor) and self._distributor.keep_replicated
        replicated_state: TrainState | None = None
        # Only the default engine guarantees one step per batch, including on resume.
        count_steps = type(self._engine) is DefaultFlaxTrainingEngine
        step = int(state.step)

        report = use_reporter()

        def new_epoch(epoch: int) -> None:
            assert state is not None
            logger.info(f"Starting epoch {epoch}/{self._max_epochs}")
            for callback in self._callbacks:
                callback.on_epoch_start(self, model, state, epoch)

        def finalize_epoch(epoch: int) -> None:
            assert state is not None
            for callback in self._callbacks:
                callback.on_epoch_end(self, model, state, epoch)
            report(Metrics({"epoch": epoch}, step=step))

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

        def log(metrics: Mapping[str, float], prefix: str) -> None:
            assert state is not None
            if not metrics:
                return
            logger.info("%s", ", ".join(f"{prefix}{k}={v:.4f}" for k, v in metrics.items()))
            for callback in self._callbacks:
                callback.on_log(self, model, state, metrics, prefix=prefix)
            values = {prefix + key: value for key, value in metrics.items()}
            report(Metrics(values, step=step))

        def do_evaluation(progress: Progress) -> None:
            if not val_dataset:
                return

            assert state is not None
            assert self._val_dataloader is not None

            evaluators = new_evaluators()

            with closing(self._val_dataloader(val_dataset)) as val_dataloader:
                task = progress.add_task("Evaluation", total=len(val_dataloader))
                for batch in val_dataloader:
                    output = eval_step(self._batch_to_inputs(batch), state, self)
                    update_metrics(evaluators, batch, output)
                    progress.advance(task)
            progress.remove_task(task)

            computed_metrics = compute_metrics(evaluators)
            log(computed_metrics, prefix=self._val_prefix)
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
                            if epoch == 1:
                                progress.update(task, total=len(train_dataloader) * self._max_epochs)
                            for batch in train_dataloader:
                                new_batch(epoch)

                                sharded_inputs = self._distributor.shard(self._batch_to_inputs(batch))
                                if not keep_replicated or replicated_state is None:
                                    replicated_state = self._distributor.replicate(state)
                                elif any(state.additional_states):
                                    # Preserve first-replica semantics for batch statistics and RNGs.
                                    replicated_state = replicated_state.replace(
                                        additional_states=self._distributor.replicate(state.additional_states)
                                    )

                                replicated_state, sharded_output = train_step(sharded_inputs, replicated_state, self)

                                state = self._distributor.unreplicate(replicated_state)
                                step = step + 1 if count_steps else int(state.step)
                                output = self._distributor.gather(sharded_output)

                                update_metrics(evaluators, batch, output)

                                if is_logging_step(step):
                                    train_metrics = compute_metrics(evaluators)
                                    log(train_metrics, prefix=self._train_prefix)
                                    finalize_evaluation(train_metrics, prefix=self._train_prefix)
                                    evaluators = new_evaluators()

                                finalize_batch(epoch, output)

                                progress.advance(task)

                                if is_eval_step(step):
                                    do_evaluation(progress)

                        if is_logging_epoch(epoch) and not is_logging_step(step):
                            train_metrics = compute_metrics(evaluators)
                            log(train_metrics, prefix=self._train_prefix)
                            finalize_evaluation(train_metrics, prefix=self._train_prefix)
                            evaluators = new_evaluators()

                        if is_eval_eopch(epoch):
                            do_evaluation(progress)

                        finalize_epoch(epoch)
            except StopEarly:
                assert state is not None
                logger.info(f"Training stopped early at {state.step} steps.")

            for callback in self._callbacks:
                state = callback.on_training_end(self, model, state)

            return state
