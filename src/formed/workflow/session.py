"""Session metadata and runtime context shared by workflow organizers."""

import contextvars
import dataclasses
import datetime
import uuid
from collections.abc import Mapping, Sequence
from functools import cached_property
from typing import TYPE_CHECKING, Any

from formed.types import JsonValue

from .types import WorkflowExecutionStatus
from .types import WorkflowSessionID as WorkflowSessionID
from .types import _snapshot_annotations

if TYPE_CHECKING:
    from .cache import WorkflowCache
    from .organizer import WorkflowOrganizer

WorkflowSessionStatus = WorkflowExecutionStatus


@dataclasses.dataclass(frozen=True)
class WorkflowSessionMetadata:
    """Tags and descriptive JSON annotations shared across openings of a session.

    Annotations are copied at construction and are independent of the
    annotations on individual executions.
    """

    tags: Sequence[str] = ()
    annotations: Mapping[str, JsonValue] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "tags", tuple(self.tags))
        object.__setattr__(self, "annotations", _snapshot_annotations(self.annotations))


@dataclasses.dataclass(frozen=True)
class WorkflowSessionInfo:
    id: WorkflowSessionID
    metadata: WorkflowSessionMetadata = dataclasses.field(default_factory=WorkflowSessionMetadata)

    # A display ID may be reused after removal. Keep external records distinct.
    instance_id: str = dataclasses.field(default_factory=lambda: uuid.uuid4().hex)

    def json(self) -> dict[str, Any]:
        return {
            "id": str(self.id),
            "instance_id": self.instance_id,
            "metadata": {"tags": list(self.metadata.tags), "annotations": dict(self.metadata.annotations)},
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "WorkflowSessionInfo":
        return cls(WorkflowSessionID(data["id"]), WorkflowSessionMetadata(**data["metadata"]), data["instance_id"])


@dataclasses.dataclass(frozen=True)
class WorkflowSessionState:
    """Status of the current or most recent opening of a session."""

    session_id: WorkflowSessionID
    status: WorkflowSessionStatus = WorkflowSessionStatus.PENDING
    started_at: datetime.datetime | None = None
    finished_at: datetime.datetime | None = None
    resume_count: int = 0

    def json(self) -> dict[str, Any]:
        return {
            "session_id": str(self.session_id),
            "status": self.status.value,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "resume_count": self.resume_count,
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "WorkflowSessionState":
        return cls(
            session_id=WorkflowSessionID(data["session_id"]),
            status=WorkflowSessionStatus(data["status"]),
            started_at=datetime.datetime.fromisoformat(data["started_at"]) if data["started_at"] else None,
            finished_at=datetime.datetime.fromisoformat(data["finished_at"]) if data["finished_at"] else None,
            resume_count=data["resume_count"],
        )


@dataclasses.dataclass
class WorkflowSessionContext:
    info: WorkflowSessionInfo
    state: WorkflowSessionState
    organizer: "WorkflowOrganizer" = dataclasses.field(repr=False, compare=False)

    @cached_property
    def cache(self) -> "WorkflowCache":
        """Cache scoped to this session, shared across its openings."""
        return self.organizer._session_cache(self.info)

    @property
    def resumed(self) -> bool:
        return self.state.resume_count > 0

    def _finish(self, status: WorkflowSessionStatus) -> None:
        self.state = dataclasses.replace(self.state, status=status, finished_at=datetime.datetime.now())


_SESSION_CONTEXT = contextvars.ContextVar[WorkflowSessionContext | None]("_SESSION_CONTEXT", default=None)


def use_session_context() -> WorkflowSessionContext | None:
    """Return the active session, or None outside its scope."""
    return _SESSION_CONTEXT.get()
