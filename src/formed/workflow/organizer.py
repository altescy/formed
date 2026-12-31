"""Workflow organizers for managing execution state and artifacts.

This module provides organizers that coordinate workflow execution,
managing caches, callbacks, and persistent storage of execution state.

Key Components:
    - `WorkflowOrganizer`: Abstract base class for organizers
    - `MemoryWorkflowOrganizer`: In-memory organizer for testing
    - `FilesystemWorkflowOrganizer`: Persistent filesystem-based organizer

Features:
    - Execution lifecycle management
    - Integration with caches and callbacks
    - Persistent storage of execution metadata and results
    - Thread-safe execution with file locking
    - Automatic log capture and organization

Examples:
    >>> from formed.workflow import FilesystemWorkflowOrganizer, DefaultWorkflowExecutor
    >>>
    >>> # Create filesystem organizer
    >>> organizer = FilesystemWorkflowOrganizer(
    ...     directory=".formed",
    ...     callbacks=[my_callback]
    ... )
    >>>
    >>> # Run workflow
    >>> executor = DefaultWorkflowExecutor()
    >>> context = organizer.run(executor, workflow_graph)
    >>>
    >>> # Access results
    >>> print(context.state)

"""

import contextvars
import copy
import dataclasses
import datetime
import json
import shutil
import tempfile
import threading
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from logging import getLogger
from os import PathLike
from pathlib import Path
from typing import ClassVar, Optional, TextIO, TypeVar, Union, overload

from colt import Registrable
from filelock import FileLock, Timeout

from formed.common.logutils import (
    LogCapture,
    _current_log_capture,
    install_log_capture,
)
from formed.types import JsonValue

from .cache import EmptyWorkflowCache, FilesystemWorkflowCache, MemoryWorkflowCache, WorkflowCache
from .callback import MultiWorkflowCallback, WorkflowCallback, _callback_scope
from .constants import WORKFLOW_DEFAULT_DIRECTORY
from .executor import (
    WorkflowExecutionContext,
    WorkflowExecutionID,
    WorkflowExecutionInfo,
    WorkflowExecutionState,
    WorkflowExecutor,
)
from .graph import WorkflowGraph
from .session import (
    _SESSION_CONTEXT,
    WorkflowSessionContext,
    WorkflowSessionID,
    WorkflowSessionInfo,
    WorkflowSessionMetadata,
    WorkflowSessionState,
    WorkflowSessionStatus,
    use_session_context,
)
from .step import WorkflowStepContext, WorkflowStepInfo
from .utils import WorkflowJSONDecoder, WorkflowJSONEncoder

logger = getLogger(__name__)

T_WorkflowOrganizer = TypeVar("T_WorkflowOrganizer", bound="WorkflowOrganizer")


class ExecutionAlreadyExistsError(ValueError):
    """The organizer already has a record with this execution ID."""


class WorkflowOrganizer(Registrable):
    def __init__(
        self,
        cache: "WorkflowCache",
        callbacks: Optional[Union[WorkflowCallback, Sequence[WorkflowCallback]]],
    ) -> None:
        if isinstance(callbacks, WorkflowCallback):
            callbacks = [callbacks]

        self.cache = cache
        self.callback = MultiWorkflowCallback(callbacks or [])
        self._session_guard = threading.Lock()

    def _session_cache(self, info: WorkflowSessionInfo) -> WorkflowCache:
        """Organizers without session storage can still run uncached."""
        return EmptyWorkflowCache()

    @contextmanager
    def _session_lock(self, session_id: WorkflowSessionID) -> Iterator[None]:
        # Callbacks on a single organizer own resources for one opening at a time.
        if not self._session_guard.acquire(blocking=False):
            raise RuntimeError("This organizer already has an active session")
        try:
            yield
        finally:
            self._session_guard.release()

    @contextmanager
    def session(
        self,
        session_id: WorkflowSessionID | None = None,
        *,
        resume: bool = False,
        metadata: WorkflowSessionMetadata | None = None,
    ) -> Iterator[WorkflowSessionContext]:
        """Group runs on this organizer. Resume explicitly, including after normal completion."""
        if use_session_context() is not None:
            raise RuntimeError("Nested workflow sessions are not supported")
        if session_id is None and resume:
            raise ValueError("Resuming requires a session ID")
        key = WorkflowSessionID(uuid.uuid4().hex if session_id is None else session_id)
        if not key:
            raise ValueError("Expected a non-empty session ID")

        with self._session_lock(key):
            previous = self.get(key)
            if resume:
                if previous is None:
                    raise ValueError(f"Session {key!r} does not exist")
                if metadata is not None and metadata != previous.info.metadata:
                    raise ValueError(f"Session metadata does not match {key!r}")
                info = previous.info
            else:
                if previous is not None:
                    raise ValueError(f"Session {key!r} already exists")
                info = WorkflowSessionInfo(
                    key, dataclasses.replace(metadata) if metadata is not None else WorkflowSessionMetadata()
                )

            state = WorkflowSessionState(
                key,
                WorkflowSessionStatus.RUNNING,
                started_at=datetime.datetime.now(),
                resume_count=previous.state.resume_count + 1 if previous else 0,
            )
            context = WorkflowSessionContext(info, state, self)
            token = _SESSION_CONTEXT.set(context)
            try:
                with _callback_scope(
                    self.callback,
                    lambda cb: cb.on_session_start(context),
                    lambda cb: cb.on_session_end(context),
                    lambda error: context._finish(WorkflowSessionStatus.from_error(error)),
                ):
                    yield context
            finally:
                _SESSION_CONTEXT.reset(token)

    def run(
        self,
        executor: "WorkflowExecutor",
        execution: Union[WorkflowGraph, WorkflowExecutionInfo],
        *,
        callback: WorkflowCallback | None = None,
    ) -> WorkflowExecutionContext:
        session = use_session_context()
        if session is not None and session.organizer is not self:
            session = None
        if isinstance(execution, WorkflowExecutionInfo) and execution.id is not None and self.exists(execution.id):
            raise ExecutionAlreadyExistsError(f"Execution {execution.id!r} already exists")
        if session is not None:
            if isinstance(execution, WorkflowGraph):
                execution = WorkflowExecutionInfo(execution)
            # Keep caller-owned definitions reusable outside this session.
            execution = dataclasses.replace(execution, session_id=session.info.id)
        elif isinstance(execution, WorkflowExecutionInfo) and execution.session_id is not None:
            raise ValueError("A session execution requires an active session")

        token = _SESSION_CONTEXT.set(session)
        try:
            with executor:
                callbacks = self.callback if callback is None else MultiWorkflowCallback([self.callback, callback])
                return executor(execution, cache=self.cache, callback=callbacks)
        finally:
            _SESSION_CONTEXT.reset(token)

    @overload
    def get(self, key: WorkflowExecutionID, /) -> WorkflowExecutionContext | None: ...

    @overload
    def get(self, key: WorkflowSessionID, /) -> WorkflowSessionContext | None: ...

    def get(
        self, key: WorkflowExecutionID | WorkflowSessionID, /
    ) -> WorkflowExecutionContext | WorkflowSessionContext | None:
        """Look up a saved execution or session by its typed ID."""
        if isinstance(key, WorkflowSessionID):
            return self._get_session(key)
        return self._get_execution(key)

    def _get_execution(self, execution_id: WorkflowExecutionID) -> WorkflowExecutionContext | None:
        return None

    def _get_session(self, session_id: WorkflowSessionID) -> WorkflowSessionContext | None:
        return None

    def exists(self, key: WorkflowExecutionID | WorkflowSessionID, /) -> bool:
        return self.get(key) is not None

    def remove(self, key: WorkflowExecutionID | WorkflowSessionID, /) -> None:
        """Remove only the specified record and any cache scoped to that session."""


@WorkflowOrganizer.register("memory")
class MemoryWorkflowOrganizer(WorkflowOrganizer):
    class _Callback(WorkflowCallback):
        def __init__(self) -> None:
            self.sessions: dict[WorkflowSessionID, WorkflowSessionContext] = {}
            self.caches: dict[str, MemoryWorkflowCache] = {}

        def on_session_start(self, session_context: WorkflowSessionContext) -> None:
            info = session_context.info
            self.sessions[info.id] = dataclasses.replace(session_context, info=copy.deepcopy(info))
            if not session_context.resumed:
                self.caches[info.instance_id] = MemoryWorkflowCache()

        def on_session_end(self, session_context: WorkflowSessionContext) -> None:
            self.sessions[session_context.info.id].state = session_context.state

    def __init__(
        self,
        callbacks: Optional[Union[WorkflowCallback, Sequence[WorkflowCallback]]] = None,
    ) -> None:
        self._records = self._Callback()
        if isinstance(callbacks, WorkflowCallback):
            callbacks = [callbacks]
        super().__init__(MemoryWorkflowCache(), [self._records, *(callbacks or [])])

    def _get_session(self, session_id: WorkflowSessionID) -> WorkflowSessionContext | None:
        context = self._records.sessions.get(session_id)
        if context is None:
            return None
        return dataclasses.replace(context, info=copy.deepcopy(context.info))

    def _session_cache(self, info: WorkflowSessionInfo) -> WorkflowCache:
        return self._records.caches[info.instance_id]

    def remove(self, key: WorkflowExecutionID | WorkflowSessionID, /) -> None:
        if not isinstance(key, WorkflowSessionID):
            return
        with self._session_lock(key):
            session = self._records.sessions.pop(key, None)
            if session is not None:
                del self._records.caches[session.info.instance_id]


def _child_directory(parent: Path, name: str) -> Path:
    """Keep managed names within their parent directory."""
    if not name or name in (".", "..") or "/" in name or "\\" in name or Path(name).name != name:
        raise ValueError(f"Expected a single directory name, got {name!r}")
    child = parent / name
    if child.is_symlink():
        raise ValueError(f"Managed directory cannot be a symlink: {child}")
    return child


@WorkflowOrganizer.register("filesystem")
class FilesystemWorkflowOrganizer(WorkflowOrganizer):
    _CACHE_DIRNAME: ClassVar[str] = "cache"
    _EXECUTIONS_DIRNAME: ClassVar[str] = "executions"
    _DEFAULT_DIRECTORY: ClassVar[Path] = WORKFLOW_DEFAULT_DIRECTORY

    class _Callback(WorkflowCallback):
        _LOG_FILENAME: ClassVar[str] = "out.log"
        _STEPS_DIRNAME: ClassVar[str] = "steps"
        _LOCK_FILENAME: ClassVar[str] = "__lock__"
        _STEP_FILENAME: ClassVar[str] = "step.json"
        _STATE_FILENAME: ClassVar[str] = "state.json"
        _RESULT_FILENAME: ClassVar[str] = "result"
        _EXECUTION_FILENAME: ClassVar[str] = "execution.json"
        _TAGS_FILENAME: ClassVar[str] = "tags.json"

        def __init__(self, organizer: "FilesystemWorkflowOrganizer") -> None:
            self._organizer = organizer
            self._session_log_file: TextIO | None = None
            self._session_log_token: contextvars.Token | None = None
            self._execution_log: Optional[LogCapture] = None
            self._execution_log_token: Optional[contextvars.Token] = None
            self._execution_log_file: Optional[TextIO] = None
            self._step_log: dict[WorkflowStepInfo, LogCapture] = {}
            self._step_log_tokens: dict[WorkflowStepInfo, contextvars.Token] = {}
            self._step_log_files: dict[WorkflowStepInfo, TextIO] = {}

        def _write_session(self, context: WorkflowSessionContext) -> None:
            directory = self._organizer._session_directory(context.info.id)
            path = _child_directory(directory, "session.json")
            # End hooks update only the state. Keep the definition saved at opening.
            info = (
                context.info.json()
                if context.state.status == WorkflowSessionStatus.RUNNING
                else json.loads(path.read_text())["info"]
            )
            data = {"info": info, "state": context.state.json()}
            # Publish the definition and state together, including on the first opening.
            with tempfile.NamedTemporaryFile(dir=directory, mode="w", delete=False) as stream:
                json.dump(data, stream, indent=2)
            Path(stream.name).replace(path)
            history = _child_directory(directory, "history.jsonl")
            with history.open("a") as stream:
                print(json.dumps(context.state.json()), file=stream)

        def on_session_start(self, session_context: WorkflowSessionContext) -> None:
            directory = self._organizer._session_directory(session_context.info.id)
            directory.mkdir(parents=True, exist_ok=True)
            install_log_capture()
            log = _child_directory(directory, self._LOG_FILENAME).open("a")
            try:
                self._write_session(session_context)
            except BaseException:
                log.close()
                raise
            self._session_log_file = log
            self._session_log_token = _current_log_capture.set(LogCapture(sink=log, retain=False))

        def on_session_end(self, session_context: WorkflowSessionContext) -> None:
            assert self._session_log_token is not None and self._session_log_file is not None
            _current_log_capture.reset(self._session_log_token)
            self._session_log_file.close()
            self._session_log_file = self._session_log_token = None
            self._write_session(session_context)

        def _generate_new_execution_id(self) -> WorkflowExecutionID:
            execution_id = uuid.uuid4().hex[:8]
            while (self._organizer.executions_directory / execution_id).exists():
                execution_id = uuid.uuid4().hex[:8]
            return WorkflowExecutionID(execution_id)

        def _get_execution_directory(self, execution_info: "WorkflowExecutionInfo") -> Path:
            if execution_info.id is None:
                raise ValueError("Execution ID is not set")
            return self._organizer._execution_directory(execution_info.id)

        def _get_step_directory(
            self,
            execution_info: "WorkflowExecutionInfo",
            step_info: "WorkflowStepInfo",
        ) -> Path:
            execution_directory = self._get_execution_directory(execution_info)
            steps = _child_directory(execution_directory, self._STEPS_DIRNAME)
            return _child_directory(steps, step_info.name)

        def on_execution_start(
            self,
            execution_context: "WorkflowExecutionContext",
        ) -> None:
            execution_info = execution_context.info
            if execution_info.id is None:
                execution_info.id = self._generate_new_execution_id()

            execution_directory = self._get_execution_directory(execution_info)
            for step_info in execution_info.graph:
                self._get_step_directory(execution_info, step_info)
            execution_directory.mkdir(parents=True, exist_ok=False)

            with FileLock(execution_directory / self._LOCK_FILENAME):
                # Use helper method to save execution info
                with (execution_directory / self._EXECUTION_FILENAME).open("w") as jsonfile:
                    json.dump(
                        execution_info,
                        jsonfile,
                        cls=WorkflowJSONEncoder,
                        indent=2,
                        ensure_ascii=False,
                    )

                # Use helper method to save execution state
                with (execution_directory / self._STATE_FILENAME).open("w") as jsonfile:
                    json.dump(
                        execution_context.state,
                        jsonfile,
                        cls=WorkflowJSONEncoder,
                        indent=2,
                        ensure_ascii=False,
                    )

                # Save execution tags for easy discovery/filtering
                with (execution_directory / self._TAGS_FILENAME).open("w") as jsonfile:
                    json.dump(
                        list(execution_info.metadata.tags),
                        jsonfile,
                        indent=2,
                        ensure_ascii=False,
                    )

            install_log_capture()
            execution_log_file = (execution_directory / self._LOG_FILENAME).open("w")
            self._execution_log_file = execution_log_file
            self._execution_log = LogCapture(
                parent=_current_log_capture.get() if execution_info.session_id is not None else None,
                sink=execution_log_file,
                retain=False,
            )
            self._execution_log_token = _current_log_capture.set(self._execution_log)

        def on_execution_end(
            self,
            execution_context: "WorkflowExecutionContext",
        ) -> None:
            execution_info = execution_context.info
            execution_directory = self._get_execution_directory(execution_info)

            if self._execution_log_token is not None:
                _current_log_capture.reset(self._execution_log_token)
                self._execution_log_token = None

            # The log has been streamed to disk incrementally; just close it.
            if self._execution_log_file is not None:
                self._execution_log_file.close()
                self._execution_log_file = None
            self._execution_log = None

            with FileLock(execution_directory / self._LOCK_FILENAME):
                # Use helper method to save execution state
                with (execution_directory / self._STATE_FILENAME).open("w") as jsonfile:
                    json.dump(
                        execution_context.state,
                        jsonfile,
                        cls=WorkflowJSONEncoder,
                        indent=2,
                        ensure_ascii=False,
                    )

        def on_step_start(
            self,
            step_context: "WorkflowStepContext",
            execution_context: "WorkflowExecutionContext",
        ) -> None:
            step_info = step_context.info
            execution_info = execution_context.info

            step_directory = self._get_step_directory(execution_info, step_info)
            step_directory.mkdir(parents=True, exist_ok=True)

            with FileLock(step_directory / self._LOCK_FILENAME):
                with open(step_directory / self._STEP_FILENAME, "w") as jsonfile:
                    json.dump(
                        step_info,
                        jsonfile,
                        cls=WorkflowJSONEncoder,
                        indent=2,
                        ensure_ascii=False,
                    )
                with open(step_directory / self._STATE_FILENAME, "w") as jsonfile:
                    json.dump(
                        step_context.state,
                        jsonfile,
                        cls=WorkflowJSONEncoder,
                        indent=2,
                        ensure_ascii=False,
                    )
                with open(step_directory / self._TAGS_FILENAME, "w") as jsonfile:
                    json.dump(
                        list(step_info.tags),
                        jsonfile,
                        indent=2,
                        ensure_ascii=False,
                    )

            install_log_capture()
            parent_capture = _current_log_capture.get()
            step_log_file = (step_directory / self._LOG_FILENAME).open("w")
            self._step_log_files[step_info] = step_log_file
            self._step_log[step_info] = LogCapture(
                parent=parent_capture,
                sink=step_log_file,
                retain=False,
            )
            self._step_log_tokens[step_info] = _current_log_capture.set(self._step_log[step_info])

        def on_step_end(
            self,
            step_context: "WorkflowStepContext",
            execution_context: "WorkflowExecutionContext",
        ) -> None:
            step_info = step_context.info
            execution_info = execution_context.info
            cache = execution_context.cache

            step_directory = self._get_step_directory(execution_info, step_info)
            result_path = step_directory / self._RESULT_FILENAME

            if (token := self._step_log_tokens.pop(step_info, None)) is not None:
                _current_log_capture.reset(token)

            # The log has been streamed to disk incrementally; just close it.
            self._step_log.pop(step_info, None)
            if (step_log_file := self._step_log_files.pop(step_info, None)) is not None:
                step_log_file.close()

            with FileLock(step_directory / self._LOCK_FILENAME):
                with open(step_directory / self._STATE_FILENAME, "w") as jsonfile:
                    json.dump(
                        step_context.state,
                        jsonfile,
                        cls=WorkflowJSONEncoder,
                        indent=2,
                        ensure_ascii=False,
                    )
                if isinstance(cache, FilesystemWorkflowCache) and step_info in cache and not result_path.exists():
                    result_path.symlink_to(cache.get_cache_dir(step_info))

    def __init__(
        self,
        directory: Optional[Union[str, PathLike]] = None,
        callbacks: Optional[Union[WorkflowCallback, Sequence[WorkflowCallback]]] = None,
    ) -> None:
        self._directory = Path(directory or self._DEFAULT_DIRECTORY).expanduser().resolve().absolute()

        if isinstance(callbacks, WorkflowCallback):
            callbacks = [callbacks]
        callbacks = [self._Callback(self)] + list(callbacks or [])

        super().__init__(FilesystemWorkflowCache(self.cache_directory), callbacks)

    @property
    def directory(self) -> Path:
        return self._directory

    @property
    def cache_directory(self) -> Path:
        return self._directory / self._CACHE_DIRNAME

    @property
    def executions_directory(self) -> Path:
        return _child_directory(self._directory, self._EXECUTIONS_DIRNAME)

    @property
    def sessions_directory(self) -> Path:
        return _child_directory(self._directory, "sessions")

    def _session_directory(self, session_id: WorkflowSessionID) -> Path:
        return _child_directory(self.sessions_directory, session_id)

    def _session_cache(self, info: WorkflowSessionInfo) -> WorkflowCache:
        current = self.get(info.id)
        if current is None or current.info.instance_id != info.instance_id:
            raise KeyError(info.id)
        root = _child_directory(self._session_directory(info.id), self._CACHE_DIRNAME)
        return FilesystemWorkflowCache(_child_directory(root, info.instance_id))

    @contextmanager
    def _session_lock(self, session_id: WorkflowSessionID) -> Iterator[None]:
        # Keep locks outside session directories so removal cannot unlink a held lock.
        self._session_directory(session_id)
        locks = _child_directory(self.directory, "session_locks")
        lock = FileLock(_child_directory(locks, session_id))
        with super()._session_lock(session_id):
            try:
                lock.acquire(timeout=0)
            except Timeout as error:
                raise RuntimeError(f"Session {session_id!r} is already active") from error
            try:
                yield
            finally:
                lock.release()

    def _get_session(self, session_id: WorkflowSessionID) -> WorkflowSessionContext | None:
        path = _child_directory(self._session_directory(session_id), "session.json")
        if not path.is_file():
            return None
        record = json.loads(path.read_text())
        info = WorkflowSessionInfo.from_json(record["info"])
        state = WorkflowSessionState.from_json(record["state"])
        if info.id != session_id or state.session_id != session_id:
            raise ValueError(f"Invalid record for session {session_id!r}")
        return WorkflowSessionContext(info, state, self)

    def _execution_directory(self, execution_id: WorkflowExecutionID) -> Path:
        return _child_directory(self.executions_directory, execution_id)

    def get_execution_json(self, execution_id: WorkflowExecutionID) -> dict[str, JsonValue] | None:
        """Inspect an execution record without importing modules or restoring Python objects."""
        path = self._execution_directory(execution_id) / self._Callback._EXECUTION_FILENAME
        if path.is_symlink():
            raise ValueError("Execution record cannot be a symlink")
        if not path.is_file():
            return None
        data = json.loads(path.read_text())
        # The workflow encoder can wrap execution.json in a typed container.
        # Unwrap only the outer record, leaving all nested values as JSON.
        if isinstance(data, dict) and data.get("__python_type__") == "container":
            data = data.get("__python_value__")
        if not isinstance(data, dict):
            raise ValueError("Invalid workflow execution record")
        return data

    def _get_execution(self, execution_id: WorkflowExecutionID) -> Optional[WorkflowExecutionContext]:
        """Restore a trusted execution, including its serialized Python objects."""
        data = self.get_execution_json(execution_id)
        if data is None:
            return None
        execution_directory = self._execution_directory(execution_id)
        execution_info = WorkflowExecutionInfo.from_json(data)

        # Use helper method to load execution state
        state_path = execution_directory / self._Callback._STATE_FILENAME
        if state_path.exists():
            with state_path.open("r") as jsonfile:
                execution_state = json.load(jsonfile, cls=WorkflowJSONDecoder)
        else:
            logger.warning(f"State file not found for execution {execution_id}")
            execution_state = WorkflowExecutionState(execution_id=execution_info.id)

        return WorkflowExecutionContext(execution_info, execution_state, self.cache, self.callback)

    def exists(self, key: WorkflowExecutionID | WorkflowSessionID, /) -> bool:
        if isinstance(key, WorkflowSessionID):
            return super().exists(key)
        execution_directory = self._execution_directory(key)
        return execution_directory.exists()

    def remove(self, key: WorkflowExecutionID | WorkflowSessionID, /) -> None:
        if isinstance(key, WorkflowSessionID):
            with self._session_lock(key):
                directory = self._session_directory(key)
                if _child_directory(directory, "session.json").is_file():
                    shutil.rmtree(directory)
            return

        execution_directory = self._execution_directory(key)
        if not execution_directory.exists():
            return

        shutil.rmtree(execution_directory)
