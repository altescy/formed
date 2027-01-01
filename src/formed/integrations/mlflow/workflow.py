import contextvars
import dataclasses
import json
import os
import shutil
import tempfile
import zipfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext, suppress
from logging import getLogger
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Optional, TypeVar, Union, cast, overload

import mlflow
import mlflow.artifacts
from filelock import BaseFileLock, FileLock
from mlflow.entities import Experiment as MlflowExperiment
from mlflow.tracking.client import MlflowClient

from formed.common.ctxutils import cleanup_stack
from formed.common.logutils import (
    LogCapture,
    _current_log_capture,
    install_log_capture,
)
from formed.types import JsonValue
from formed.workflow import (
    ICacheKey,
    Metrics,
    WorkflowCache,
    WorkflowCallback,
    MultiWorkflowCallback,
    WorkflowExecutionStatus,
    WorkflowExecutionContext,
    WorkflowExecutionID,
    WorkflowExecutionInfo,
    WorkflowExecutor,
    WorkflowGraph,
    WorkflowOrganizer,
    WorkflowReport,
    WorkflowSessionContext,
    WorkflowSessionID,
    WorkflowSessionInfo,
    WorkflowSessionState,
    WorkflowStepContext,
    WorkflowStepInfo,
    use_execution_context,
    use_step_context,
)
from formed.workflow.utils import restore_stream

from . import utils as mlflow_utils
from .constants import DEFAULT_MLFLOW_DIRECTORY, DEFAULT_MLFLOW_EXPERIMENT_NAME
from .utils import (
    MlflowRun,
    MlflowRunStatus,
    MlflowTag,
    WorkflowCacheStatus,
    WorkflowRunType,
    get_mlflow_experiment,
)

if TYPE_CHECKING:
    with suppress(ImportError):
        from matplotlib.figure import Figure as MatplotlibFigure
    with suppress(ImportError):
        from mlflow import Image as MlflowImage
    with suppress(ImportError):
        from numpy import ndarray as NumpyArray
    with suppress(ImportError):
        from pandas import DataFrame as PandasDataFrame
    with suppress(ImportError):
        from PIL.Image import Image as PILImage
    with suppress(ImportError):
        from plotly.graph_objs import Figure as PlotlyFigure

logger = getLogger(__name__)

T = TypeVar("T")

_MLFLOW_EXPERIMENT = contextvars.ContextVar[Optional[MlflowExperiment]]("_MLFLOW_EXPERIMENT", default=None)
_STEP_RUNS = contextvars.ContextVar[dict[str, tuple[WorkflowExecutionContext, MlflowClient, str]]](
    "_STEP_RUNS", default={}
)


@WorkflowCache.register("mlflow")
class MlflowWorkflowCache(WorkflowCache):
    _CACHE_DIRNAME: ClassVar[str] = "cache"
    _DEFAULT_DIRECTORY: ClassVar[Path] = DEFAULT_MLFLOW_DIRECTORY / "cache"

    def __init__(
        self,
        experiment_name: str = DEFAULT_MLFLOW_EXPERIMENT_NAME,
        directory: Optional[Union[str, PathLike]] = None,
        mlflow_client: Optional[MlflowClient] = None,
    ) -> None:
        self._client = mlflow_client or MlflowClient()
        self._experiment_name = experiment_name
        self._directory = Path(directory or self._DEFAULT_DIRECTORY)
        self._directory.mkdir(parents=True, exist_ok=True)

    def _cached_runs(self, key: ICacheKey[Any]) -> Iterator[MlflowRun]:
        if not key.fingerprint.isalnum():
            raise ValueError("Invalid cache fingerprint")
        runs = mlflow_utils.fetch_mlflow_runs(
            self._client, self._experiment_name, run_type=WorkflowRunType.STEP, step_info=key.fingerprint
        )
        for run in runs:
            if run.data.tags.get(MlflowTag.MLFACTORY_STEP_CACHE_STATUS.value) == WorkflowCacheStatus.ACTIVE.value:
                yield run

    def _directory_for(self, run: MlflowRun, key: ICacheKey[Any]) -> Path:
        local = mlflow_utils.get_mlflow_local_artifact_storage_path(run)
        if local is not None:
            return local / self._CACHE_DIRNAME
        return self._directory / run.info.run_id / key.fingerprint

    def __getitem__(self, key: ICacheKey[T], /) -> T:
        run = next(self._cached_runs(key), None)
        if run is None:
            raise KeyError(key)
        directory = self._directory_for(run, key)
        with FileLock(directory.with_suffix(".lock")):
            if not directory.exists():
                if mlflow_utils.is_mlflow_using_local_artifact_storage(run):
                    raise KeyError(key)
                with tempfile.TemporaryDirectory(dir=self._directory) as tmp:
                    path = self._client.download_artifacts(run.info.run_id, self._CACHE_DIRNAME, tmp)
                    Path(path).rename(directory)
            return cast(T, restore_stream(key.format.read(directory)))

    def __setitem__(self, key: ICacheKey[T], value: T, /) -> None:
        run = _current_step_run(self._experiment_name)
        if run is None or run.data.tags.get(MlflowTag.MLFACTORY_STEP_FINGERPRINT.value) != key.fingerprint:
            raise RuntimeError(f"No active MLflow step for cache key {key}")
        if run.info.status != MlflowRunStatus.RUNNING.value:
            raise ValueError(f"Run {run.info.run_id} is not running")
        directory = self._directory_for(run, key)
        with FileLock(directory.with_suffix(".lock")):
            tag = MlflowTag.MLFACTORY_STEP_CACHE_STATUS
            mlflow_utils.update_mlflow_tags(self._client, run, {tag: WorkflowCacheStatus.PENDING.value})
            try:
                directory.mkdir(parents=True, exist_ok=True)
                key.format.write(value, directory)
                if not mlflow_utils.is_mlflow_using_local_artifact_storage(run):
                    self._client.log_artifacts(run.info.run_id, str(directory), self._CACHE_DIRNAME)
            except BaseException:
                mlflow_utils.update_mlflow_tags(self._client, run, {tag: WorkflowCacheStatus.INACTIVE.value})
                raise
            mlflow_utils.update_mlflow_tags(self._client, run, {tag: WorkflowCacheStatus.ACTIVE.value})

    def __delitem__(self, key: ICacheKey[Any], /) -> None:
        # Overlapping producers can publish more than one copy of a key.
        runs = list(self._cached_runs(key))
        if not runs:
            raise KeyError(key)
        for run in runs:
            mlflow_utils.update_mlflow_tags(
                self._client, run, {MlflowTag.MLFACTORY_STEP_CACHE_STATUS: WorkflowCacheStatus.INACTIVE.value}
            )
            if not mlflow_utils.is_mlflow_using_local_artifact_storage(run):
                directory = self._directory_for(run, key)
                with FileLock(directory.with_suffix(".lock")):
                    shutil.rmtree(directory, ignore_errors=True)

    def __contains__(self, key: ICacheKey[Any], /) -> bool:
        return next(self._cached_runs(key), None) is not None


class MlflowRunCache(WorkflowCache):
    """Publish one value per key in the session run, with one spare slot for updates."""

    def __init__(self, run_id: str, mlflow_client: MlflowClient | None = None) -> None:
        self._client = mlflow_client or MlflowClient()
        self._run_id = run_id
        self._local = mlflow_utils.get_mlflow_local_artifact_storage_path(self._client.get_run(run_id))

    @staticmethod
    def _tag(key: ICacheKey[Any]) -> str:
        if not key.fingerprint.isalnum():
            raise ValueError("Invalid cache fingerprint")
        return f"formed.workflow.cache.{key.fingerprint}"

    def _slot(self, tag: str) -> str | None:
        slot = self._client.get_run(self._run_id).data.tags.get(tag)
        return slot if slot in ("0", "1") else None

    def __contains__(self, key: ICacheKey[Any], /) -> bool:
        return self._slot(self._tag(key)) is not None

    def _lock(self, tag: str) -> BaseFileLock | nullcontext[None]:
        if self._local is None:
            return nullcontext()
        # Keep the lock outside the entry, which can be removed as a unit.
        return FileLock(self._local / "cache" / f"{tag}.lock")

    def __getitem__(self, key: ICacheKey[T], /) -> T:
        tag = self._tag(key)
        with self._lock(tag):
            slot = self._slot(tag)
            if slot is None:
                raise KeyError(key)
            location = f"cache/{key.fingerprint}/{slot}"
            if self._local is not None:
                return cast(T, restore_stream(key.format.read(self._local / location)))

        # Some formats return lazy values backed by the extracted files.
        directory = DEFAULT_MLFLOW_DIRECTORY / self._run_id / location
        directory.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(directory.with_suffix(".lock")), tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
            path = self._client.download_artifacts(self._run_id, f"{location}.zip", tmp)
            staged = Path(tmp) / "data"
            staged.mkdir()
            with zipfile.ZipFile(path) as archive:
                archive.extractall(staged)
            if directory.exists():
                shutil.rmtree(directory)
            staged.rename(directory)
            return cast(T, restore_stream(key.format.read(directory)))

    def __setitem__(self, key: ICacheKey[T], value: T, /) -> None:
        tag = self._tag(key)
        location = f"cache/{key.fingerprint}"
        with tempfile.TemporaryDirectory() as tmp:
            staged = Path(tmp) / "data"
            staged.mkdir()
            key.format.write(value, staged)
            with self._lock(tag):
                current = self._slot(tag)
                slot = "1" if current == "0" else "0"
                if self._local is not None:
                    target = self._local / location / slot
                    if target.exists():
                        shutil.rmtree(target)
                    self._client.log_artifacts(self._run_id, str(staged), f"{location}/{slot}")
                else:
                    # A remote directory upload merges old files with new ones.
                    # Replace a single object even when the format changes filenames.
                    archive = shutil.make_archive(str(Path(tmp) / slot), "zip", staged)
                    self._client.log_artifact(self._run_id, archive, location)
                self._client.set_tag(self._run_id, tag, slot)
                if self._local is not None and current is not None:
                    shutil.rmtree(self._local / location / current, ignore_errors=True)

    def __delitem__(self, key: ICacheKey[Any], /) -> None:
        tag = self._tag(key)
        with self._lock(tag):
            if self._slot(tag) is None:
                raise KeyError(key)
            self._client.delete_tag(self._run_id, tag)
            if self._local is not None:
                shutil.rmtree(self._local / "cache" / key.fingerprint, ignore_errors=True)


def _find_session_run(
    client: MlflowClient, experiment_name: str, session_id: WorkflowSessionID, instance_id: str | None = None
) -> MlflowRun | None:
    # Keep exact matching for IDs that cannot be used as MLflow string literals.
    filters = []
    for tag, value in ((MlflowTag.SESSION_ID, session_id), (MlflowTag.SESSION_INSTANCE, instance_id)):
        if value is not None and "'" not in value and "\\" not in value:
            filters.append(f"tags.{tag.value} = '{value}'")
    runs = mlflow_utils.fetch_mlflow_runs(
        client, experiment_name, run_type=WorkflowRunType.SESSION, additional_filters=" AND ".join(filters) or None
    )
    return next(
        (
            run
            for run in runs
            if run.data.tags.get(MlflowTag.SESSION_ID.value) == session_id
            and (instance_id is None or run.data.tags.get(MlflowTag.SESSION_INSTANCE.value) == instance_id)
        ),
        None,
    )


@WorkflowCallback.register("mlflow")
class MlflowWorkflowCallback(WorkflowCallback):
    _LOG_FILENAME: ClassVar[str] = "out.log"
    _STEP_METADATA_ARTIFACT_FILENAME: ClassVar[str] = "step.json"
    _EXECUTION_METADATA_ARTIFACT_FILENAME: ClassVar[str] = "execution.json"

    def __init__(
        self,
        experiment_name: str = DEFAULT_MLFLOW_EXPERIMENT_NAME,
        mlflow_client: Optional[MlflowClient] = None,
        log_execution_metrics: bool = False,
    ) -> None:
        self._client = mlflow_client or MlflowClient()
        self._experiment_name = experiment_name
        self._execution_run: Optional[MlflowRun] = None
        self._session_run: MlflowRun | None = None
        self._session_step_offset: int | None = None
        self._execution_log: Optional[LogCapture] = None
        self._execution_log_token: Optional[contextvars.Token] = None
        self._step_log: dict[WorkflowStepInfo, LogCapture] = {}
        self._step_tokens: dict[WorkflowStepInfo, tuple[contextvars.Token, contextvars.Token]] = {}
        self._log_execution_metrics = log_execution_metrics
        self._step_run_ids: dict[str, str] = {}
        self._dependents_map: dict[str, set[str]] = {}

    def on_session_start(self, session_context: WorkflowSessionContext) -> None:
        info = session_context.info
        run = _find_session_run(self._client, self._experiment_name, info.id, info.instance_id)
        params: mlflow_utils.MlflowParams = {}
        # The organizer validates resumes. An external recorder may have failed
        # before persisting its first run, even though the session exists.
        creating = run is None
        if run is not None:
            if not session_context.resumed:
                raise ValueError(f"MLflow session {info.id!r} already exists")
            if run.info.status == MlflowRunStatus.RUNNING.value:
                raise RuntimeError(f"MLflow session {info.id!r} is already active")
            self._client.update_run(run.info.run_id, status=MlflowRunStatus.RUNNING.value)
        else:
            params = mlflow_utils.flatten_params({"annotations": dict(info.metadata.annotations)})
            experiment = get_mlflow_experiment(self._experiment_name)
            run = self._client.create_run(
                experiment.experiment_id,
                run_name=str(info.id),
                tags={
                    **dict.fromkeys(info.metadata.tags, ""),
                    MlflowTag.MLFACTORY_RUN_TYPE.value: WorkflowRunType.SESSION.value,
                    MlflowTag.SESSION_ID.value: str(info.id),
                    MlflowTag.SESSION_INSTANCE.value: info.instance_id,
                },
            )

        run_id = run.info.run_id
        try:
            if creating:
                self._client.log_dict(run_id, info.json(), "session.json")
                for name, value in params.items():
                    self._client.log_param(run_id, name, value)
            self._client.set_tag(run_id, MlflowTag.SESSION_STATE.value, json.dumps(session_context.state.json()))
        except BaseException:
            with cleanup_stack() as stack:
                if creating:
                    stack.callback(self._client.delete_run, run_id)
                else:
                    stack.callback(self._client.set_terminated, run_id, status=MlflowRunStatus.FAILED.value)
                raise
        self._session_run = run
        self._session_step_offset = 0 if creating else None

    @contextmanager
    def _finish_run(self, run_id: str, status: MlflowRunStatus) -> Iterator[None]:
        """Terminate the run after its final artifacts and metrics have been logged."""
        with cleanup_stack() as stack:
            stack.callback(lambda: self._client.set_terminated(run_id, status=status.value))
            try:
                yield
            except BaseException as exc:
                if status == MlflowRunStatus.FINISHED:
                    status = MlflowRunStatus.from_execution_status(WorkflowExecutionStatus.from_error(exc))
                raise

    def on_session_end(self, session_context: WorkflowSessionContext) -> None:
        assert self._session_run is not None
        run_id = self._session_run.info.run_id
        self._session_run = None
        state = session_context.state
        with self._finish_run(run_id, MlflowRunStatus.from_execution_status(state.status)):
            try:
                self._client.log_dict(run_id, state.json(), f"history/{state.resume_count}.json")
                self._client.set_tag(run_id, MlflowTag.SESSION_STATE.value, json.dumps(state.json()))
            except BaseException as exc:
                if state.status == WorkflowExecutionStatus.COMPLETED:
                    state = dataclasses.replace(state, status=WorkflowExecutionStatus.from_error(exc))
                with cleanup_stack() as stack:
                    stack.callback(
                        self._client.set_tag, run_id, MlflowTag.SESSION_STATE.value, json.dumps(state.json())
                    )
                    raise

    def on_execution_start(
        self,
        execution_context: WorkflowExecutionContext,
    ) -> None:
        assert self._execution_run is None
        execution_info = execution_context.info
        if execution_info.id is None:
            execution_info.id = mlflow_utils.generate_new_execution_id(self._client, self._experiment_name)
        execution_run = mlflow_utils.add_mlflow_run(
            self._client,
            self._experiment_name,
            execution_info,
            parent_run_id=self._session_run.info.run_id if self._session_run and execution_info.session_id else None,
        )
        try:
            self._client.log_dict(
                run_id=execution_run.info.run_id,
                dictionary=execution_info.json(),
                artifact_file=self._EXECUTION_METADATA_ARTIFACT_FILENAME,
            )

            # Initialize tracking for notes
            self._dependents_map = self._build_dependents_map(execution_info.graph)
            self._step_run_ids = {}

            # Register run IDs for steps that are already cached so that dependency
            # links in notes still point to the existing MLflow runs.
            cache = execution_context.cache
            if cache is not None:
                for step_name, step_info in execution_info.graph._step_info.items():
                    if isinstance(cache, MlflowWorkflowCache) and cache._experiment_name == self._experiment_name:
                        run = next(cache._cached_runs(step_info), None)
                    elif step_info in cache:
                        run = mlflow_utils.fetch_mlflow_run(self._client, self._experiment_name, step_info=step_info)
                    else:
                        continue
                    if run is not None:
                        self._step_run_ids[step_name] = run.info.run_id

            # Set initial execution note
            initial_note = self._generate_execution_note_markdown(
                execution_info,
                self._step_run_ids,
                self._dependents_map,
            )
            self._update_run_note(execution_run.info.run_id, initial_note)
        except BaseException:
            self._client.set_terminated(execution_run.info.run_id, status=MlflowRunStatus.FAILED.value)
            raise
        self._execution_run = execution_run
        install_log_capture()
        self._execution_log = LogCapture(parent=_current_log_capture.get() if execution_info.session_id else None)
        self._execution_log_token = _current_log_capture.set(self._execution_log)

    def on_execution_end(
        self,
        execution_context: "WorkflowExecutionContext",
    ) -> None:
        run, self._execution_run = self._execution_run, None
        log, self._execution_log = self._execution_log, None
        assert run is not None
        if self._execution_log_token is not None:
            _current_log_capture.reset(self._execution_log_token)
            self._execution_log_token = None
        status = MlflowRunStatus.from_execution_status(execution_context.state.status)
        with self._finish_run(run.info.run_id, status):
            if log is not None:
                self._client.log_text(run.info.run_id, log.format_records(), self._LOG_FILENAME)

    def on_step_start(
        self,
        step_context: WorkflowStepContext,
        execution_context: WorkflowExecutionContext,
    ) -> None:
        if step_context.state.cached:
            return
        assert self._execution_run is not None
        step_info = step_context.info
        run = mlflow_utils.add_mlflow_run(
            self._client,
            self._experiment_name,
            step_info,
            parent_run_id=self._execution_run.info.run_id,
        )
        try:
            self._client.log_dict(
                run_id=run.info.run_id,
                dictionary=step_info.json(),
                artifact_file=self._STEP_METADATA_ARTIFACT_FILENAME,
            )

            # Store step run ID
            self._step_run_ids[step_info.name] = run.info.run_id

            # Set step note
            step_note = self._generate_step_note_markdown(
                step_info,
                execution_context.info,
                self._step_run_ids,
                self._dependents_map,
            )
            self._update_run_note(run.info.run_id, step_note)

            # Update execution note with new run ID
            execution_note = self._generate_execution_note_markdown(
                execution_context.info,
                self._step_run_ids,
                self._dependents_map,
            )
            self._update_run_note(self._execution_run.info.run_id, execution_note)
        except BaseException:
            self._client.set_terminated(run.info.run_id, status=MlflowRunStatus.FAILED.value)
            raise
        install_log_capture()
        parent_capture = _current_log_capture.get()
        self._step_log[step_info] = LogCapture(parent=parent_capture)
        # Each recorder binds its own experiment for the duration of this step.
        self._step_tokens[step_info] = (
            _current_log_capture.set(self._step_log[step_info]),
            _STEP_RUNS.set(
                {**_STEP_RUNS.get(), self._experiment_name: (execution_context, self._client, run.info.run_id)}
            ),
        )

    def _build_dependents_map(self, graph: WorkflowGraph) -> dict[str, set[str]]:
        """Build reverse dependency map: step_name -> set of steps that depend on it."""
        dependents: dict[str, set[str]] = {name: set() for name in graph._step_info.keys()}
        for step_name, step_info in graph._step_info.items():
            for _, dep_info in step_info.dependencies:
                dependents[dep_info.name].add(step_name)
        return dependents

    def _get_mlflow_run_url(self, run_id: str) -> str:
        """Generate MLflow UI URL for a run."""
        experiment = get_mlflow_experiment(self._experiment_name)
        experiment_id = experiment.experiment_id
        return f"/#/experiments/{experiment_id}/runs/{run_id}"

    def _update_run_note(self, run_id: str, markdown: str) -> None:
        """Update MLFLOW_RUN_NOTE tag for a run."""
        self._client.set_tag(run_id, MlflowTag.MLFLOW_RUN_NOTE.value, markdown)

    def _generate_execution_note_markdown(
        self,
        execution_info: WorkflowExecutionInfo,
        step_run_ids: dict[str, str],
        dependents_map: dict[str, set[str]],
    ) -> str:
        """Generate markdown note for execution run.

        Args:
            execution_info: Execution information
            step_run_ids: Map of step names to their MLflow run IDs (may be incomplete)
            dependents_map: Reverse dependency map

        Returns:
            Markdown string with execution summary
        """
        lines = []
        lines.append(f"# Workflow Execution: {execution_info.id}")
        lines.append("")
        lines.append("## Steps")
        lines.append("")
        lines.append("| Step | Dependencies | Dependents |")
        lines.append("|------|--------------|------------|")

        for step_name, step_info in execution_info.graph._step_info.items():
            # Step name with link if available
            if step_name in step_run_ids:
                step_link = f"[{step_name}]({self._get_mlflow_run_url(step_run_ids[step_name])})"
            else:
                step_link = step_name

            # Dependencies (use set to avoid duplicates)
            dep_names = {dep_info.name for _, dep_info in step_info.dependencies}
            if dep_names:
                dep_links = []
                for dep_name in sorted(dep_names):
                    if dep_name in step_run_ids:
                        dep_links.append(f"[{dep_name}]({self._get_mlflow_run_url(step_run_ids[dep_name])})")
                    else:
                        dep_links.append(dep_name)
                dependencies_str = ", ".join(dep_links)
            else:
                dependencies_str = "-"

            # Dependents
            dependent_names = dependents_map.get(step_name, set())
            if dependent_names:
                dependent_links = []
                for dependent_name in sorted(dependent_names):
                    if dependent_name in step_run_ids:
                        dependent_links.append(
                            f"[{dependent_name}]({self._get_mlflow_run_url(step_run_ids[dependent_name])})"
                        )
                    else:
                        dependent_links.append(dependent_name)
                dependents_str = ", ".join(dependent_links)
            else:
                dependents_str = "-"

            lines.append(f"| {step_link} | {dependencies_str} | {dependents_str} |")

        lines.append("")
        lines.append("## Dependency Graph")
        lines.append("")
        lines.append("```")

        # Use DAG.visualize for text-based graph
        from io import StringIO

        from formed.common.dag import DAG

        dag = DAG(
            {
                step_name: {dep.name for _, dep in info.dependencies}
                for step_name, info in execution_info.graph._step_info.items()
            }
        )
        graph_output = StringIO()
        dag.visualize(output=graph_output)
        lines.append(graph_output.getvalue().rstrip())

        lines.append("```")
        lines.append("")

        return "\n".join(lines)

    def _generate_step_note_markdown(
        self,
        step_info: WorkflowStepInfo,
        execution_info: WorkflowExecutionInfo,
        step_run_ids: dict[str, str],
        dependents_map: dict[str, set[str]],
    ) -> str:
        """Generate markdown note for step run.

        Args:
            step_info: Step information
            execution_info: Execution information
            step_run_ids: Map of step names to their MLflow run IDs (may be incomplete)
            dependents_map: Reverse dependency map

        Returns:
            Markdown string with step details
        """
        lines = []
        lines.append(f"# Step: {step_info.name}")
        lines.append("")

        # Link to parent execution
        if self._execution_run is not None:
            execution_url = self._get_mlflow_run_url(self._execution_run.info.run_id)
            lines.append(f"**Execution:** [{execution_info.id}]({execution_url})")
            lines.append("")

        # Dependencies (upstream) - use set to avoid duplicates
        dep_names = {dep_info.name for _, dep_info in step_info.dependencies}
        if dep_names:
            lines.append("## Dependencies (Upstream)")
            lines.append("")
            for dep_name in sorted(dep_names):
                if dep_name in step_run_ids:
                    dep_url = self._get_mlflow_run_url(step_run_ids[dep_name])
                    lines.append(f"- [{dep_name}]({dep_url})")
                else:
                    lines.append(f"- {dep_name}")
            lines.append("")

        # Dependents (downstream)
        dependent_names = dependents_map.get(step_info.name, set())
        if dependent_names:
            lines.append("## Dependents (Downstream)")
            lines.append("")
            for dependent_name in sorted(dependent_names):
                if dependent_name in step_run_ids:
                    dependent_url = self._get_mlflow_run_url(step_run_ids[dependent_name])
                    lines.append(f"- [{dependent_name}]({dependent_url})")
                else:
                    lines.append(f"- {dependent_name}")
            lines.append("")

        lines.append("")

        return "\n".join(lines)

    def on_step_end(
        self,
        step_context: WorkflowStepContext,
        execution_context: WorkflowExecutionContext,
    ) -> None:
        step_info = step_context.info
        # Cache hits only contribute to execution metrics. The original
        # producer's run has already been closed.
        run_id = None if step_context.state.cached else self._step_run_ids[step_info.name]
        status = MlflowRunStatus.from_step_status(step_context.state.status)
        with self._finish_run(run_id, status) if run_id is not None else nullcontext():
            if run_id is not None:
                log_token, run_token = self._step_tokens.pop(step_info)
                _STEP_RUNS.reset(run_token)
                _current_log_capture.reset(log_token)
                if (log := self._step_log.pop(step_info, None)) is not None:
                    self._client.log_text(run_id, log.format_records(), self._LOG_FILENAME)
            metrics = step_context.result
            if status == MlflowRunStatus.FINISHED and isinstance(metrics, Metrics):
                if run_id is not None:
                    self._log_metrics(run_id, metrics)
                if self._log_execution_metrics:
                    assert self._execution_run is not None
                    self._log_metrics(self._execution_run.info.run_id, metrics, prefix=f"{step_info.name}/")

    def _log_metrics(self, run_id: str, metrics: Metrics, prefix: str = "") -> None:
        for key, value in metrics.items():
            self._client.log_metric(run_id, prefix + key, value, step=metrics.step)

    def on_report(self, report: WorkflowReport[object]) -> None:
        if not isinstance(report.value, Metrics):
            return
        if report.step is not None:
            # Never append to a previous execution's step run on cache hits.
            if not report.step.state.cached:
                run_id = self._step_run_ids.get(report.step.info.name)
                if run_id is not None:
                    self._log_metrics(run_id, report.value)
        elif report.execution is not None:
            if self._execution_run is not None:
                self._log_metrics(self._execution_run.info.run_id, report.value)
        elif self._session_run is not None:
            metrics = report.value
            if metrics.step is not None:
                # A checkpoint can predate the last reported step. MLflow selects
                # the highest step as the current value, even across resumptions.
                if self._session_step_offset is None:
                    previous = self._session_run.data.to_proto().metrics
                    last = max((metric.step for metric in previous), default=-1)
                    self._session_step_offset = max(0, last + 1 - metrics.step)
                if self._session_step_offset:
                    metrics = Metrics(metrics, step=metrics.step + self._session_step_offset)
            self._log_metrics(self._session_run.info.run_id, metrics)


@WorkflowOrganizer.register("mlflow")
class MlflowWorkflowOrganizer(WorkflowOrganizer):
    def __init__(
        self,
        experiment_name: str = DEFAULT_MLFLOW_EXPERIMENT_NAME,
        cache: Optional[WorkflowCache] = None,
        callbacks: Optional[Union[WorkflowCallback, Sequence[WorkflowCallback]]] = None,
        log_execution_metrics: Optional[bool] = None,
    ) -> None:
        self._client = MlflowClient()
        self._experiment_name = experiment_name

        cache = (
            cache
            if cache is not None
            else MlflowWorkflowCache(
                experiment_name=experiment_name,
                mlflow_client=self._client,
            )
        )
        super().__init__(cache, callbacks)
        # The organizer's recorder opens first and closes last, even when
        # configured explicitly inside a composite callback.
        others = list(self.callback)
        recorders = [
            cb for cb in others if isinstance(cb, MlflowWorkflowCallback) and cb._experiment_name == experiment_name
        ]
        if len(recorders) > 1:
            raise ValueError(f"Multiple MLflow callbacks for experiment {experiment_name!r}")
        if recorders:
            recorder = recorders[0]
            others.remove(recorder)
            if log_execution_metrics is not None:
                logger.warning(
                    "Ignoring `log_execution_metrics` parameter because `MlflowWorkflowCallback` is already present"
                )
        else:
            recorder = MlflowWorkflowCallback(
                experiment_name,
                mlflow_client=self._client,
                log_execution_metrics=log_execution_metrics or False,
            )
        self.callback = MultiWorkflowCallback([recorder, *others])

    def run(
        self,
        executor: WorkflowExecutor,
        execution: Union[WorkflowGraph, WorkflowExecutionInfo],
        *,
        callback: WorkflowCallback | None = None,
    ) -> WorkflowExecutionContext:
        cxt = contextvars.copy_context()

        super_run = super().run

        def _run() -> WorkflowExecutionContext:
            experiment = get_mlflow_experiment(self._experiment_name)
            _MLFLOW_EXPERIMENT.set(experiment)
            return super_run(executor, execution, callback=callback)

        return cxt.run(_run)

    def _session_cache(self, info: WorkflowSessionInfo) -> WorkflowCache:
        run = _find_session_run(self._client, self._experiment_name, info.id, info.instance_id)
        if run is None:
            raise KeyError(info.id)
        return MlflowRunCache(run.info.run_id, self._client)

    def _get_session(self, session_id: WorkflowSessionID) -> WorkflowSessionContext | None:
        run = _find_session_run(self._client, self._experiment_name, session_id)
        if run is None:
            return None
        info = WorkflowSessionInfo.from_json(mlflow.artifacts.load_dict(f"runs:/{run.info.run_id}/session.json"))
        state = WorkflowSessionState.from_json(json.loads(run.data.tags[MlflowTag.SESSION_STATE.value]))
        if info.id != session_id or state.session_id != session_id:
            raise ValueError(f"Invalid record for session {session_id!r}")
        return WorkflowSessionContext(info, state, self)

    def _get_execution(self, execution_id: WorkflowExecutionID) -> Optional[WorkflowExecutionContext]:
        run = mlflow_utils.fetch_mlflow_run(
            self._client,
            self._experiment_name,
            execution_info=execution_id,
        )
        if run is None:
            return None
        artifact_uri = run.info.artifact_uri
        if not artifact_uri:
            raise RuntimeError(f"Run {run.info.run_id} has no artifact URI")

        # Load execution data using proper deserialization
        # Download artifact to temporary file
        execution_data = mlflow.artifacts.load_dict(
            artifact_uri + "/" + MlflowWorkflowCallback._EXECUTION_METADATA_ARTIFACT_FILENAME
        )
        execution_info = WorkflowExecutionInfo.from_json(execution_data)

        execution_state = mlflow_utils.get_execution_state_from_run(run)
        return WorkflowExecutionContext(execution_info, execution_state, self.cache, self.callback)

    def exists(self, key: WorkflowExecutionID | WorkflowSessionID, /) -> bool:
        if isinstance(key, WorkflowSessionID):
            return super().exists(key)
        run = mlflow_utils.fetch_mlflow_run(
            self._client,
            self._experiment_name,
            execution_info=key,
        )
        return run is not None

    def remove(self, key: WorkflowExecutionID | WorkflowSessionID, /) -> None:
        if isinstance(key, WorkflowSessionID):
            with self._session_lock(key):
                run = _find_session_run(self._client, self._experiment_name, key)
                if run is None:
                    return
                if run.info.status == MlflowRunStatus.RUNNING.value:
                    raise RuntimeError(f"MLflow session {key!r} is already active")
                self._client.delete_run(run.info.run_id)
            return

        for run in mlflow_utils.fetch_mlflow_runs(
            self._client,
            self._experiment_name,
            execution_info=key,
        ):
            logger.info(f"Removing run {run.info.run_id}")
            for child in list(mlflow_utils.fetch_child_mlflow_runs(self._client, self._experiment_name, run)):
                tags = child.data.tags
                if (
                    tags.get(MlflowTag.MLFACTORY_RUN_TYPE.value) == WorkflowRunType.STEP.value
                    and tags.get(MlflowTag.MLFACTORY_STEP_CACHE_STATUS.value) == WorkflowCacheStatus.ACTIVE.value
                ):
                    # A cache hit in another execution references this exact run.
                    self._client.delete_tag(child.info.run_id, MlflowTag.MLFLOW_PARENT_RUN_ID.value)
                else:
                    self._client.delete_run(child.info.run_id)
            self._client.delete_run(run.info.run_id)


class MlflowLogger:
    _ARTIFACT_PATH: ClassVar[str] = "artifacts"

    def __init__(self, run: MlflowRun):
        self.run = run

    @overload
    def _get_artifact_path(self, artifact_path: None) -> None: ...

    @overload
    def _get_artifact_path(self, artifact_path: str) -> str: ...

    def _get_artifact_path(self, artifact_path: Optional[str]) -> Optional[str]:
        if artifact_path is None:
            return None
        return os.path.join(self._ARTIFACT_PATH, artifact_path)

    @property
    def mlflow_client(self) -> MlflowClient:
        return MlflowClient()

    def log_metric(
        self,
        key: str,
        value: float,
        timestamp: Optional[int] = None,
        step: Optional[int] = None,
    ) -> None:
        self.mlflow_client.log_metric(
            run_id=self.run.info.run_id,
            key=key,
            value=value,
            timestamp=timestamp,
            step=step,
        )

    def log_metrics(self, metrics: dict[str, float]) -> None:
        for key, value in metrics.items():
            self.log_metric(key, value)

    def log_table(
        self,
        data: Union[dict[str, Sequence[Union[str, bool, int, float]]], "PandasDataFrame"],
        artifact_path: str,
    ) -> None:
        self.mlflow_client.log_table(
            run_id=self.run.info.run_id,
            data=data,
            artifact_file=self._get_artifact_path(artifact_path),
        )

    def log_text(
        self,
        text: str,
        artifact_path: str,
    ) -> None:
        self.mlflow_client.log_text(
            run_id=self.run.info.run_id,
            text=text,
            artifact_file=self._get_artifact_path(artifact_path),
        )

    def log_dict(
        self,
        dictionary: dict[str, JsonValue],
        artifact_path: str,
    ) -> None:
        self.mlflow_client.log_dict(
            run_id=self.run.info.run_id,
            dictionary=dictionary,
            artifact_file=self._get_artifact_path(artifact_path),
        )

    def log_figure(
        self,
        figure: Union["MatplotlibFigure", "PlotlyFigure"],
        artifact_path: str,
    ) -> None:
        self.mlflow_client.log_figure(
            run_id=self.run.info.run_id,
            figure=figure,
            artifact_file=self._get_artifact_path(artifact_path),
        )

    def log_image(
        self,
        image: Union["NumpyArray", "PILImage", "MlflowImage"],
        artifact_path: Optional[str] = None,
    ) -> None:
        self.mlflow_client.log_image(
            run_id=self.run.info.run_id,
            image=image,
            artifact_file=self._get_artifact_path(artifact_path),
        )

    def log_artifact(
        self,
        local_path: Union[str, PathLike],
        artifact_path: Optional[str] = None,
    ) -> None:
        self.mlflow_client.log_artifact(
            run_id=self.run.info.run_id,
            local_path=local_path,
            artifact_path=self._get_artifact_path(artifact_path),
        )

    def log_artifacts(
        self,
        local_dir: Union[str, PathLike],
        artifact_path: Optional[str] = None,
    ) -> None:
        self.mlflow_client.log_artifacts(
            run_id=self.run.info.run_id,
            local_dir=str(local_dir),
            artifact_path=self._get_artifact_path(artifact_path),
        )


def use_mlflow_experiment() -> Optional[MlflowExperiment]:
    return _MLFLOW_EXPERIMENT.get()


def _current_step_run(experiment_name: str) -> MlflowRun | None:
    """Resolve the producer by execution and step, never by the latest matching fingerprint."""
    binding = _STEP_RUNS.get().get(experiment_name)
    step = use_step_context()
    if binding is None or step is None or step.state.cached:
        return None
    execution, client, run_id = binding
    return client.get_run(run_id) if execution is use_execution_context() else None


def use_mlflow_logger() -> Optional[MlflowLogger]:
    if (experiment := use_mlflow_experiment()) is None:
        return None
    run = _current_step_run(experiment.name)
    return MlflowLogger(run) if run is not None else None
