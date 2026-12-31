"""Report arbitrary values to callbacks in the current workflow context."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Generic, TypeVar

from .executor import WorkflowExecutionContext, use_execution_context
from .session import WorkflowSessionContext, use_session_context
from .step import WorkflowStepContext, use_step_context

T = TypeVar("T", covariant=True)


@dataclasses.dataclass(frozen=True)
class WorkflowReport(Generic[T]):
    """A reported value and references to the contexts active at the time of reporting."""

    value: T
    session: WorkflowSessionContext | None = None
    execution: WorkflowExecutionContext | None = None
    step: WorkflowStepContext | None = None


def _report(value: object) -> None:
    session = use_session_context()
    execution = use_execution_context()
    if execution is not None:
        callback = execution.callback
    elif session is not None:
        callback = session.organizer.callback
    else:
        return
    callback.on_report(WorkflowReport(value, session, execution, use_step_context()))


def use_reporter() -> Callable[[object], None]:
    """Return a callable that sends values synchronously to workflow callbacks.

    Each call resolves the active session, execution and step. Outside a session
    or execution, the call does nothing. Callback exceptions propagate to the caller.

    Examples:
        >>> report = use_reporter()
        >>> report({"progress": 0.5})
    """
    return _report
