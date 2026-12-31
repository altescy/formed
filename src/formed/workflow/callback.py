"""Callback system for workflow execution monitoring.

This module provides a callback interface for monitoring and responding to
workflow execution events. Callbacks can be used for logging, metrics collection,
checkpointing, or custom workflow orchestration logic.

Key Components:

    - `WorkflowCallback`: Abstract base class for all callbacks
    - `EmptyWorkflowCallback`: No-op callback
    - `MultiWorkflowCallback`: Combines multiple callbacks

Features:
    - Hook points at execution and step start/end
    - Access to execution and step contexts
    - Composable callback system
    - Registrable for configuration-based instantiation

Examples:
    >>> from formed.workflow import WorkflowCallback
    >>>
    >>> @WorkflowCallback.register("custom")
    ... class CustomCallback(WorkflowCallback):
    ...     def on_step_start(self, step_context, execution_context):
    ...         print(f"Starting step: {step_context.info.name}")
    ...
    ...     def on_step_end(self, step_context, execution_context):
    ...         print(f"Finished step: {step_context.info.name}")

"""

from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING

from colt import Registrable


if TYPE_CHECKING:
    from .executor import WorkflowExecutionContext
    from .reporter import WorkflowReport
    from .session import WorkflowSessionContext
    from .step import WorkflowStepContext


class WorkflowCallback(Registrable):
    """Abstract base class for workflow execution callbacks.

    Callbacks provide hooks to execute custom logic at various points
    during workflow execution. Subclasses can override hook methods to
    implement custom monitoring, logging, or orchestration behavior.

    Hook execution order:
        1. on_execution_start - once at workflow start
        2. on_step_start - before each step execution
        3. on_step_end - after each step execution
        4. on_execution_end - once at workflow end

    Examples:
        >>> class LoggingCallback(WorkflowCallback):
        ...     def on_execution_start(self, execution_context):
        ...         print("Workflow started")
        ...
        ...     def on_step_end(self, step_context, execution_context):
        ...         print(f"Step {step_context.info.name} completed")

    """

    def on_report(self, report: "WorkflowReport[object]") -> None:
        """Receive a value explicitly reported from any active workflow context."""

    def on_session_start(self, session_context: "WorkflowSessionContext") -> None:
        """Called when a session starts or resumes, before any executions."""

    def on_session_end(self, session_context: "WorkflowSessionContext") -> None:
        """Called with the final state for this opening of the session."""

    def on_execution_start(
        self,
        execution_context: "WorkflowExecutionContext",
    ) -> None:
        """Called once at the start of workflow execution.

        Args:
            execution_context: Context containing execution metadata and state.

        """
        pass

    def on_execution_end(
        self,
        execution_context: "WorkflowExecutionContext",
    ) -> None:
        """Called once at the end of workflow execution.

        Args:
            execution_context: Context containing execution metadata and state.

        """
        pass

    def on_step_start(
        self,
        step_context: "WorkflowStepContext",
        execution_context: "WorkflowExecutionContext",
    ) -> None:
        """Called before computing a step or restoring its result from cache.

        Args:
            step_context: Context for the step about to execute.
            execution_context: Context for the overall execution.

        """
        pass

    def on_step_end(
        self,
        step_context: "WorkflowStepContext",
        execution_context: "WorkflowExecutionContext",
    ) -> None:
        """Called after computing or restoring a step, including on failure.

        Args:
            step_context: Context for the step that just executed.
            execution_context: Context for the overall execution.

        """
        pass


@WorkflowCallback.register("empty")
class EmptyWorkflowCallback(WorkflowCallback):
    """No-op callback that does nothing.

    This callback can be used as a placeholder or default when no
    callback behavior is needed.

    """

    ...


@WorkflowCallback.register("multi")
class MultiWorkflowCallback(WorkflowCallback):
    """Callback that executes multiple callbacks in sequence.

    This callback allows composing multiple callbacks together, calling
    each start hook in order and each end hook in reverse order.

    Args:
        callbacks: Sequence of callbacks to execute.

    Examples:
        >>> callback1 = LoggingCallback()
        >>> callback2 = MetricsCallback()
        >>> multi = MultiWorkflowCallback([callback1, callback2])
        >>> # Both callbacks will be called for each hook

    """

    def __init__(self, callbacks: Sequence["WorkflowCallback"]) -> None:
        self._callbacks = tuple(child for callback in callbacks for child in _iter_callbacks(callback))

    def __iter__(self) -> Iterator[WorkflowCallback]:
        return iter(self._callbacks)

    def on_report(self, report: "WorkflowReport[object]") -> None:
        for callback in self._callbacks:
            callback.on_report(report)

    def on_session_start(self, session_context: "WorkflowSessionContext") -> None:
        for callback in self._callbacks:
            callback.on_session_start(session_context)

    def on_session_end(self, session_context: "WorkflowSessionContext") -> None:
        with ExitStack() as stack:
            for callback in self._callbacks:
                stack.callback(callback.on_session_end, session_context)

    def on_execution_start(
        self,
        execution_context: "WorkflowExecutionContext",
    ) -> None:
        for callback in self._callbacks:
            callback.on_execution_start(execution_context)

    def on_execution_end(
        self,
        execution_context: "WorkflowExecutionContext",
    ) -> None:
        with ExitStack() as stack:
            for callback in self._callbacks:
                stack.callback(callback.on_execution_end, execution_context)

    def on_step_start(
        self,
        step_context: "WorkflowStepContext",
        execution_context: "WorkflowExecutionContext",
    ) -> None:
        for callback in self._callbacks:
            callback.on_step_start(step_context, execution_context)

    def on_step_end(
        self,
        step_context: "WorkflowStepContext",
        execution_context: "WorkflowExecutionContext",
    ) -> None:
        with ExitStack() as stack:
            for callback in self._callbacks:
                stack.callback(callback.on_step_end, step_context, execution_context)


def _iter_callbacks(callback: WorkflowCallback) -> Iterator[WorkflowCallback]:
    # Keep cleanup local to each execution or step, including concurrent steps.
    # Respect subclasses that override hook dispatch.
    if type(callback) is MultiWorkflowCallback:
        yield from callback
    else:
        yield callback


@contextmanager
def _callback_scope(
    callback: WorkflowCallback,
    start: Callable[[WorkflowCallback], None],
    end: Callable[[WorkflowCallback], None],
    finish: Callable[[BaseException | None], None],
) -> Iterator[None]:
    """Unwind successful starts, updating the state before each remaining observer."""
    failure: BaseException | None = None

    def close(child: WorkflowCallback) -> None:
        nonlocal failure
        try:
            end(child)
        except BaseException as exc:
            if failure is not None:
                failure.add_note(f"Cleanup also failed: {exc!r}")
                return
            failure = exc
            finish(exc)
            raise

    with ExitStack() as stack:
        try:
            for child in _iter_callbacks(callback):
                start(child)
                stack.callback(close, child)
            yield
        except BaseException as exc:
            failure = exc
            finish(exc)
            raise
        else:
            finish(None)
