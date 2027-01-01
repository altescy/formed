"""Shared types for workflow configuration and execution."""

import asyncio
import json
from collections.abc import Mapping
from enum import Enum
from typing import Union

from formed.types import JsonValue


class WorkflowExecutionID(str):
    """An execution identifier, distinguishable from session IDs at runtime."""


class WorkflowSessionID(str):
    """A session identifier, distinguishable from execution IDs at runtime."""


StepConfig = dict[str, JsonValue]
StrictParamPath = tuple[Union[int, str], ...]


class WorkflowExecutionAborted(Exception):
    """Signal intentional early termination of the current execution."""


class WorkflowExecutionStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    FAILURE = "failure"
    CANCELED = "canceled"
    COMPLETED = "completed"

    @classmethod
    def from_error(cls, error: BaseException | None) -> "WorkflowExecutionStatus":
        """Classify the outcome of a workflow operation, including teardown."""
        if error is None:
            return cls.COMPLETED
        if isinstance(error, (asyncio.CancelledError, KeyboardInterrupt, WorkflowExecutionAborted)):
            return cls.CANCELED
        return cls.FAILURE


def _snapshot_annotations(annotations: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """Validate and copy plain JSON without interpreting workflow configuration keys."""
    if not isinstance(annotations, Mapping) or not all(isinstance(key, str) for key in annotations):
        raise TypeError("Expected a mapping of string keys to JSON values")
    return json.loads(json.dumps(dict(annotations), allow_nan=False))
