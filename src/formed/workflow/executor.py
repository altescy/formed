"""Workflow execution engine and context management.

This module provides the execution engine for workflows, coordinating step execution,
caching, callbacks, and state management.

Key Components:
    - `WorkflowExecutor`: Abstract base for execution engines
    - `DefaultWorkflowExecutor`: Default sequential execution implementation
    - `WorkflowExecutionContext`: Runtime context for workflow execution
    - `WorkflowExecutionInfo`: Metadata about workflow execution

Features:
    - Sequential step execution with dependency resolution
    - Cache integration for step results
    - Callback hooks for monitoring and logging
    - Execution state tracking
    - Git and environment metadata capture

Examples:
    >>> from formed.workflow import WorkflowGraph, DefaultWorkflowExecutor
    >>> from formed.workflow.cache import FilesystemWorkflowCache
    >>>
    >>> # Load workflow and create executor
    >>> graph = WorkflowGraph.from_jsonnet("workflow.jsonnet")
    >>> executor = DefaultWorkflowExecutor()
    >>> cache = FilesystemWorkflowCache(".formed/cache")
    >>>
    >>> # Execute workflow
    >>> with executor:
    ...     context = executor(graph, cache=cache)
    >>> print(context.state.status)  # "completed"

"""

import asyncio
import contextvars
import dataclasses
import datetime
import inspect
from collections import Counter
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from importlib.metadata import version
from itertools import tee
from logging import getLogger
from types import TracebackType
from typing import Any, Optional, TypeVar, Union, cast

from colt import Lazy, Registrable
from colt.constructed import Constructed
from typing_extensions import Self

from formed.common.attributeutils import xgetattr
from formed.common.ctxutils import cleanup_stack
from formed.common.git import GitInfo, get_git_info
from formed.common.pkgutils import PackageInfo, get_installed_packages
from formed.types import JsonValue

from .cache import EmptyWorkflowCache, WorkflowCache
from .callback import EmptyWorkflowCallback, WorkflowCallback, _callback_scope
from .graph import WorkflowGraph, WorkflowGraphArchive
from .step import (
    WorkflowStep,
    WorkflowStepContext,
    WorkflowStepInfo,
    WorkflowStepState,
    WorkflowStepStatus,
    _set_step_context,
)
from .types import WorkflowExecutionID as WorkflowExecutionID
from .types import WorkflowSessionID, _snapshot_annotations
from .types import WorkflowExecutionAborted as WorkflowExecutionAborted
from .types import WorkflowExecutionStatus as WorkflowExecutionStatus
from .utils import (
    BufferedAsyncIteratorState,
    BufferedSyncIteratorState,
    as_jsonvalue,
    buffer_async_iterator,
    from_jsonvalue,
    restore_stream,
)

logger = getLogger(__name__)

T = TypeVar("T")
WorkflowExecutorT = TypeVar("WorkflowExecutorT", bound="WorkflowExecutor")

_EXECUTION_CONTEXT = contextvars.ContextVar[Optional["WorkflowExecutionContext"]]("_EXECUTION_CONTEXT", default=None)


@dataclasses.dataclass
class WorkflowExecutionState:
    execution_id: Optional[WorkflowExecutionID] = None
    status: WorkflowExecutionStatus = WorkflowExecutionStatus.PENDING
    started_at: Optional[datetime.datetime] = None
    finished_at: Optional[datetime.datetime] = None

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Self:
        return cls(
            execution_id=WorkflowExecutionID(data["execution_id"]) if data["execution_id"] is not None else None,
            status=WorkflowExecutionStatus(data["status"]),
            started_at=data["started_at"],
            finished_at=data["finished_at"],
        )


@dataclasses.dataclass(frozen=True)
class WorkflowExecutionMetadata:
    """Execution provenance, tags and descriptive JSON annotations.

    Pass a mapping of string keys to JSON values as `annotations` or omit it
    for an empty dictionary. Annotations are copied at construction. They
    do not configure steps or participate in their cache keys.
    """

    version: str = version("formed")
    git: Optional[GitInfo] = dataclasses.field(default_factory=get_git_info)
    environment: Mapping[str, str] = dataclasses.field(default_factory=dict)
    required_modules: Sequence[str] = dataclasses.field(default_factory=list)
    dependent_packages: Sequence[PackageInfo] = dataclasses.field(default_factory=get_installed_packages)
    tags: Sequence[str] = dataclasses.field(default_factory=tuple)
    annotations: Mapping[str, JsonValue] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "tags", tuple(self.tags))
        object.__setattr__(self, "annotations", _snapshot_annotations(self.annotations))

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Self:
        # Annotations are plain JSON. Keys such as "type" and "__python_type__"
        # must not trigger configuration building or Python object restoration.
        return cls(**{k: v if k == "annotations" else from_jsonvalue(v) for k, v in data.items()})


@dataclasses.dataclass
class WorkflowExecutionInfo:
    graph: WorkflowGraph

    id: Optional[WorkflowExecutionID] = None
    metadata: WorkflowExecutionMetadata = dataclasses.field(default_factory=WorkflowExecutionMetadata)
    session_id: WorkflowSessionID | None = None

    def json(self) -> dict[str, JsonValue]:
        """Archive the graph and execution metadata as JSON.

        Examples:
            >>> json.dump(execution_info.json(), file)
        """
        return {
            "format_version": "2.0",
            "id": str(self.id) if self.id is not None else "",
            "session_id": str(self.session_id) if self.session_id is not None else None,
            "graph": self.graph.to_archive().json(),
            "metadata": as_jsonvalue(self.metadata),
        }

    @classmethod
    def from_json(cls, data: dict[str, JsonValue], /) -> Self:
        """Reconstruct from JSON-serializable dict.

        Validates format version and reconstructs all fields.

        Examples:
            >>> execution_info = WorkflowExecutionInfo.from_json(json.load(file))
        """

        if data.get("format_version") != "2.0":
            raise ValueError(f"Unsupported format version '{data.get('format_version')}'. Expected '2.0'.")

        execution_id = WorkflowExecutionID(cast(str, data["id"])) if data["id"] else None
        graph = WorkflowGraph.from_archive(WorkflowGraphArchive.from_json(cast(dict[str, JsonValue], data["graph"])))
        metadata = data["metadata"]
        if isinstance(metadata, dict):
            fields = metadata["__python_value__"]
            assert isinstance(fields, dict)
            metadata = WorkflowExecutionMetadata.from_json(fields)
        assert isinstance(metadata, WorkflowExecutionMetadata)

        return cls(
            graph=graph,
            id=execution_id,
            metadata=metadata,
            session_id=WorkflowSessionID(cast(str, data["session_id"])) if data.get("session_id") is not None else None,
        )


@dataclasses.dataclass
class WorkflowExecutionContext:
    info: WorkflowExecutionInfo
    state: WorkflowExecutionState
    cache: WorkflowCache = dataclasses.field(default_factory=EmptyWorkflowCache)
    callback: WorkflowCallback = dataclasses.field(default_factory=EmptyWorkflowCallback)


class WorkflowExecutor(Registrable):
    def __call__(
        self,
        graph_or_execution: Union[WorkflowGraph, WorkflowExecutionInfo],
        *,
        cache: Optional[WorkflowCache] = None,
        callback: Optional[WorkflowCallback] = None,
    ) -> WorkflowExecutionContext:
        raise NotImplementedError

    def __enter__(self: WorkflowExecutorT) -> WorkflowExecutorT:
        return self

    def __exit__(
        self,
        exc_type: Optional[type[BaseException]],
        exc_value: Optional[BaseException],
        traceback: Optional[TracebackType],
    ) -> None:
        pass


@contextmanager
def _execution_lifecycle(context: WorkflowExecutionContext) -> Iterator[None]:
    def finish(error: BaseException | None) -> None:
        context.state = dataclasses.replace(
            context.state,
            execution_id=context.info.id,
            status=WorkflowExecutionStatus.from_error(error),
            finished_at=datetime.datetime.now(),
        )

    token = _EXECUTION_CONTEXT.set(context)
    try:
        with (
            _set_step_context(None),
            _callback_scope(
                context.callback,
                lambda cb: cb.on_execution_start(context),
                lambda cb: cb.on_execution_end(context),
                finish,
            ),
        ):
            context.state = dataclasses.replace(context.state, execution_id=context.info.id)
            yield
    finally:
        _EXECUTION_CONTEXT.reset(token)


@dataclasses.dataclass
class _StepRun:
    context: WorkflowStepContext
    result: Any = None


@contextmanager
def _step_lifecycle(
    execution: WorkflowExecutionContext, info: WorkflowStepInfo, *, cached: bool = False
) -> Iterator[_StepRun]:
    state = WorkflowStepState(
        fingerprint=info.fingerprint,
        status=WorkflowStepStatus.RUNNING,
        started_at=datetime.datetime.now(),
        cached=cached,
    )
    run = _StepRun(WorkflowStepContext(info, state))

    def finish(error: BaseException | None) -> None:
        status = WorkflowStepStatus(WorkflowExecutionStatus.from_error(error).value)
        final = dataclasses.replace(state, status=status, finished_at=datetime.datetime.now())
        run.context = WorkflowStepContext(info, final, run.result)

    def end(callback: WorkflowCallback) -> None:
        with _set_step_context(run.context):
            callback.on_step_end(run.context, execution)

    with (
        _set_step_context(run.context),
        _callback_scope(execution.callback, lambda cb: cb.on_step_start(run.context, execution), end, finish),
    ):
        yield run


def _read_cached_step(execution: WorkflowExecutionContext, info: WorkflowStepInfo, resolved: set[str]) -> Any:
    # A step may be referenced repeatedly, including via different fields.
    # Reopen the cache for each consumer without replaying the lifecycle.
    if info.fingerprint in resolved:
        return restore_stream(execution.cache[info])
    logger.info("Cached value found for step %s", info.name)
    with _step_lifecycle(execution, info, cached=True) as run:
        run.result = restore_stream(execution.cache[info])
    resolved.add(info.fingerprint)
    return run.result


def _lazy_stream(iterator: Iterator[T], context: contextvars.Context, lifetime: ExitStack) -> Iterator[T]:
    """Resume and finish the producer in the context that opened its callbacks."""

    def advance() -> T:
        try:
            return next(iterator)
        except StopIteration:
            lifetime.close()
            raise
        except BaseException:
            with lifetime:
                raise

    while True:
        try:
            item = context.run(advance)
        except StopIteration:
            return
        yield item


@WorkflowExecutor.register("default")
class DefaultWorkflowExecutor(WorkflowExecutor):
    """Sequential executor with transparent support for async steps.

    Steps run one at a time in dependency order. A step that returns an awaitable
    or async iterator is driven to completion via ``asyncio.run`` in its own
    fresh event loop for that step; async iterators are materialized eagerly.

    Because each async step runs on a separate short-lived event loop, async
    resources bound to one step's loop (e.g. an ``aiohttp`` session or an
    ``asyncio.Lock``) cannot be shared with another step, and no steps run
    concurrently. Use ``AsyncWorkflowExecutor`` when steps must share an event
    loop or run in parallel.
    """

    def __call__(
        self,
        graph_or_execution: Union[WorkflowGraph, WorkflowExecutionInfo],
        *,
        cache: Optional[WorkflowCache] = None,
        callback: Optional[WorkflowCallback] = None,
    ) -> WorkflowExecutionContext:
        cache = cache if cache is not None else EmptyWorkflowCache()
        callback = callback if callback is not None else EmptyWorkflowCallback()
        execution_info = (
            graph_or_execution
            if isinstance(graph_or_execution, WorkflowExecutionInfo)
            else WorkflowExecutionInfo(graph_or_execution)
        )

        execution_state = WorkflowExecutionState(
            execution_id=execution_info.id,
            status=WorkflowExecutionStatus.RUNNING,
            started_at=datetime.datetime.now(),
        )
        execution_context = WorkflowExecutionContext(execution_info, execution_state, cache, callback)

        resolved: set[str] = set()
        temporary_cache: dict[WorkflowStepInfo, Any] = {}
        consumers = Counter(dep.name for node in execution_info.graph for _, dep in node.dependencies)
        streams: dict[str, list[Iterator[Any]]] = {}

        def _resolve_awaitable(result: Any, step_name: str) -> Any:
            if not inspect.isawaitable(result):
                return result
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                # Propagate context variables (e.g. the active log capture) into
                # the short-lived event loop used for this async step.
                ctx = contextvars.copy_context()
                with asyncio.Runner() as runner:
                    return runner.run(cast(Any, result), context=ctx)
            raise RuntimeError(
                f"Step '{step_name}' returned an awaitable while an event loop is already running. "
                "Use AsyncWorkflowExecutor in async contexts."
            )

        def _materialize_async_iterator_sync(result: Any, step_name: str) -> Any:
            if not isinstance(result, AsyncIterator):
                return result
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                ctx = contextvars.copy_context()
                with asyncio.Runner() as runner:
                    return runner.run(buffer_async_iterator(result), context=ctx)
            raise RuntimeError(
                f"Step '{step_name}' returned an async iterator while an event loop is already running. "
                "Use AsyncWorkflowExecutor in async contexts."
            )

        def _compute(step_info: WorkflowStepInfo, context: contextvars.Context) -> Any:
            assert cache is not None
            dependencies: Mapping[int | str | Sequence[int | str], Any] = {
                path: Constructed(_run_step(dep)) for path, dep in step_info.dependencies
            }
            if not isinstance(step_info.step, Lazy):
                raise TypeError(f"Cannot execute archived step '{step_info.name}'.")

            with ExitStack() as lifetime:
                run = lifetime.enter_context(_step_lifecycle(execution_context, step_info))
                step = step_info.step.construct(dependencies)
                result = _resolve_awaitable(step(run.context), step_info.name)
                result = _materialize_async_iterator_sync(result, step_info.name)
                if step_info.should_be_cached and not isinstance(cache, EmptyWorkflowCache):
                    cache[step_info] = result
                    resolved.add(step_info.fingerprint)
                    if isinstance(result, (Iterator, BufferedAsyncIteratorState)):
                        result = restore_stream(cache[step_info])
                elif isinstance(result, Iterator):
                    # An unconsumed or partially consumed stream is closed at
                    # execution exit. Never force an unbounded source to finish.
                    run.result = result
                    if close := getattr(result, "close", None):
                        lifetime.callback(close)
                    pending = lifetime.pop_all()
                    cleanup.callback(context.run, pending.close)
                    result = _lazy_stream(result, context, pending)
                    count = consumers[step_info.name]
                    if count and not step_info.name.endswith("!"):
                        streams[step_info.name] = list(tee(result, count))
                    return result
                elif not step_info.name.endswith("!"):
                    temporary_cache[step_info] = result
                    result = restore_stream(result)
                run.result = result
                return result

        def _run_step(step_info: WorkflowStepInfo[WorkflowStep[T]]) -> T:
            assert cache is not None
            if step_info.should_be_cached and step_info in cache:
                result = _read_cached_step(execution_context, step_info, resolved)
            elif streams.get(step_info.name):
                result = streams[step_info.name].pop()
            elif step_info in temporary_cache:
                result = restore_stream(temporary_cache[step_info])
            else:
                context = contextvars.copy_context()
                result = context.run(_compute, step_info, context)
            if step_info.fieldref is not None:
                result = xgetattr(result, step_info.fieldref)
            return cast(T, result)

        with _execution_lifecycle(execution_context), cleanup_stack() as cleanup:
            logger.info("Starting workflow execution %s...", execution_info.id)
            for step_info in execution_info.graph:
                logger.info("Running step %s...", step_info.name)
                _run_step(step_info)
        return execution_context


def use_execution_context() -> Optional[WorkflowExecutionContext]:
    return _EXECUTION_CONTEXT.get()


@WorkflowExecutor.register("async")
class AsyncWorkflowExecutor(WorkflowExecutor):
    """Executor that runs independent steps concurrently on a single event loop.

    Steps whose dependencies are satisfied are scheduled concurrently, optionally
    bounded by ``max_concurrency``. Awaitable and non-awaitable steps may be mixed
    freely.

    Notes:
        - Callbacks are invoked concurrently from multiple step tasks and their
          ``on_step_start``/``on_step_end`` calls may interleave across steps.
          Callback implementations must therefore be concurrency-safe.
        - Streaming results (sync and async iterators) are fully buffered in
          memory so they can be replayed independently by every consumer.
          Steps returning unbounded/infinite iterators are not supported here;
          use ``DefaultWorkflowExecutor`` for lazy streaming.

    """

    def __init__(self, *, max_concurrency: int | None = None) -> None:
        if max_concurrency is not None and max_concurrency <= 0:
            raise ValueError("max_concurrency must be a positive integer")
        self._max_concurrency = max_concurrency

    def __call__(
        self,
        graph_or_execution: Union[WorkflowGraph, WorkflowExecutionInfo],
        *,
        cache: Optional[WorkflowCache] = None,
        callback: Optional[WorkflowCallback] = None,
    ) -> WorkflowExecutionContext:
        return asyncio.run(self._run_workflow(graph_or_execution, cache=cache, callback=callback))

    async def _run_workflow(
        self,
        graph_or_execution: WorkflowGraph | WorkflowExecutionInfo,
        *,
        cache: Optional[WorkflowCache] = None,
        callback: Optional[WorkflowCallback] = None,
    ) -> WorkflowExecutionContext:
        cache = cache if cache is not None else EmptyWorkflowCache()
        callback = callback if callback is not None else EmptyWorkflowCallback()

        execution_info = (
            graph_or_execution
            if isinstance(graph_or_execution, WorkflowExecutionInfo)
            else WorkflowExecutionInfo(graph_or_execution)
        )

        execution_state = WorkflowExecutionState(
            execution_id=execution_info.id,
            status=WorkflowExecutionStatus.RUNNING,
            started_at=datetime.datetime.now(),
        )
        execution_context = WorkflowExecutionContext(execution_info, execution_state, cache, callback)

        semaphore = asyncio.Semaphore(self._max_concurrency) if self._max_concurrency is not None else None
        tasks: dict[str, asyncio.Task[None]] = {}
        transient: dict[str, Any] = {}
        aborted: WorkflowExecutionAborted | None = None

        async def compute(context: WorkflowStepContext, step: WorkflowStep) -> Any:
            output = step(context)
            if inspect.isawaitable(output):
                output = await output
            if isinstance(output, AsyncIterator):
                return await buffer_async_iterator(output)
            if isinstance(output, Iterator):
                return BufferedSyncIteratorState(output)
            return output

        async def execute(info: WorkflowStepInfo) -> None:
            nonlocal aborted
            assert cache is not None
            try:
                # The graph is topologically ordered. Every consumer observes the
                # same completed task, including a failed cache read or hook.
                for _, dep in info.dependencies:
                    await tasks[dep.name]
                if info.should_be_cached and info in cache:
                    with _step_lifecycle(execution_context, info, cached=True) as run:
                        run.result = restore_stream(cache[info])
                    return

                dependencies = {}
                for path, dep in info.dependencies:
                    # Every consumer reopens persisted results, including on
                    # the first execution. Only transient values are shared.
                    value = transient[dep.name] if dep.name in transient else cache[dep]
                    value = restore_stream(value)
                    if dep.fieldref is not None:
                        value = xgetattr(value, dep.fieldref)
                    dependencies[path] = Constructed(value)

                with _step_lifecycle(execution_context, info) as run:
                    if not isinstance(info.step, Lazy):
                        raise TypeError(f"Cannot execute archived step '{info.name}'.")
                    step = info.step.construct(dependencies)
                    if semaphore is None:
                        result = await compute(run.context, step)
                    else:
                        async with semaphore:
                            result = await compute(run.context, step)
                    if info.should_be_cached and not isinstance(cache, EmptyWorkflowCache):
                        cache[info] = result
                    else:
                        transient[info.name] = result
                    run.result = restore_stream(result)
            except WorkflowExecutionAborted as exc:
                aborted = exc
                for task in tasks.values():
                    if task is not asyncio.current_task():
                        task.cancel()
                raise

        with _execution_lifecycle(execution_context):
            for info in execution_info.graph:
                tasks[info.name] = asyncio.create_task(execute(info))
            await asyncio.gather(*tasks.values(), return_exceptions=True)
            for task in tasks.values():
                if not task.cancelled() and (error := task.exception()) is not None:
                    if not isinstance(error, WorkflowExecutionAborted):
                        raise error
            if aborted is not None:
                raise aborted
            if any(task.cancelled() for task in tasks.values()):
                raise asyncio.CancelledError()
        return execution_context
