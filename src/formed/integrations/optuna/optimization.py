"""Single-objective optimization of Jsonnet workflows with Optuna."""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
import math
import tempfile
import uuid
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Literal, Self, TypeVar

import optuna
from colt import Constructed
from optuna.trial import FrozenTrial, Trial, TrialState

from formed.common.ctxutils import cleanup_stack
from formed.common.jsonnet import load_jsonnet
from formed.types import JsonValue
from formed.workflow import (
    Format,
    Metrics,
    WorkflowCallback,
    WorkflowExecutionAborted,
    WorkflowExecutionContext,
    WorkflowExecutionID,
    WorkflowExecutionInfo,
    WorkflowExecutionMetadata,
    WorkflowExecutor,
    WorkflowGraph,
    WorkflowOrganizer,
    WorkflowReport,
    WorkflowSessionID,
    WorkflowSessionMetadata,
    WorkflowStepContext,
    WorkflowStepStatus,
    use_reporter,
)
from formed.workflow.cache import EmptyWorkflowCache
from formed.workflow.colt import COLT_BUILDER
from formed.workflow.utils import object_fingerprint

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class Objective:
    """Select a metric from a step returning Metrics and its optimization direction."""

    step: str
    metric: str
    direction: Literal["minimize", "maximize"]

    def __post_init__(self) -> None:
        if not self.step or not self.metric or self.direction not in ("minimize", "maximize"):
            raise ValueError("Expected an objective step, metric and direction ('minimize' or 'maximize')")


@dataclasses.dataclass(frozen=True)
class Pruning:
    """Select one intermediate time series in the objective's direction."""

    step: str
    metric: str
    pruner: Mapping[str, Any] = dataclasses.field(default_factory=lambda: {"type": "median"})


_Component = TypeVar("_Component", optuna.samplers.BaseSampler, optuna.pruners.BasePruner)


def _build(config: Mapping[str, Any], base: type[_Component], aliases: Mapping[str, str], default: str) -> _Component:
    options = dict(config)
    kind = options.get("type", default)
    options["type"] = aliases.get(kind, kind)
    # Optuna has unresolved type hints for some mappings (e.g. GridSampler).
    # Pass literal data through and let Colt build nested components.
    for key, value in options.items():
        if isinstance(value, Mapping) and "type" not in value:
            options[key] = Constructed(value)
    return COLT_BUILDER(options, base)


# Keep short names local to the Optuna configuration. Registering these
# third-party types in Colt's default registry would affect unrelated graphs.
_SAMPLERS = {"random": "optuna.samplers:RandomSampler", "tpe": "optuna.samplers:TPESampler"}
_PRUNERS = {
    "median": "optuna.pruners:MedianPruner",
    "threshold": "optuna.pruners:ThresholdPruner",
    "successive_halving": "optuna.pruners:SuccessiveHalvingPruner",
    "hyperband": "optuna.pruners:HyperbandPruner",
}


@contextmanager
def _storage(database: bytes | None) -> Iterator[tuple[Path, optuna.storages.RDBStorage]]:
    # Work on a private copy so even an interrupted trial cannot change the cache.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "optuna.db"
        if database is not None:
            path.write_bytes(database)
        storage = optuna.storages.RDBStorage(f"sqlite:///{path.as_posix()}")
        try:
            yield path, storage
        finally:
            storage.remove_session()
            storage.engine.dispose()


def _detach(study: optuna.Study, storage: optuna.storages.RDBStorage) -> optuna.Study:
    """Keep the returned study usable after the temporary database is closed."""
    memory = optuna.storages.InMemoryStorage()
    optuna.copy_study(from_study_name=study.study_name, from_storage=storage, to_storage=memory)
    return optuna.load_study(study_name=study.study_name, storage=memory, sampler=study.sampler, pruner=study.pruner)


def _summary(study: optuna.Study, counts: Counter[TrialState] | None = None) -> dict[str, Any]:
    if counts is None:
        counts = Counter(t.state for t in study.get_trials(deepcopy=False))
    best = None
    if counts[TrialState.COMPLETE]:
        trial = study.best_trial
        best = {
            "number": trial.number,
            "value": trial.value,
            "params": trial.params,
            "execution_id": trial.user_attrs["formed.execution_id"],
        }
    return {
        "session_id": study.user_attrs["formed.session_id"],
        "n_trials": counts.total(),
        "completed_trials": counts[TrialState.COMPLETE],
        "pruned_trials": counts[TrialState.PRUNED],
        "failed_trials": counts[TrialState.FAIL],
        "best_trial": best,
    }


@dataclasses.dataclass(frozen=True)
class OptimizationState:
    """A detached SQLite snapshot of one Optuna study."""

    database: bytes = dataclasses.field(repr=False)
    # Reuse the live study's summary when publishing a checkpoint. A restored
    # snapshot needs only SQLite, even if the human-readable export is missing.
    _summary: dict[str, Any] | None = dataclasses.field(default=None, repr=False, compare=False)

    @property
    def summary(self) -> dict[str, Any]:
        """Return independent counts and best-trial information for this study."""
        if self._summary is not None:
            return copy.deepcopy(self._summary)
        with _storage(self.database) as (_, storage):
            return _summary(optuna.load_study(study_name=None, storage=storage))

    def restore(self) -> optuna.Study:
        """Load an independent study for inspection with Optuna's default sampler and pruner."""
        with _storage(self.database) as (_, storage):
            return _detach(optuna.load_study(study_name=None, storage=storage), storage)


class OptimizationStateFormat(Format[OptimizationState]):
    """Store a standard Optuna SQLite database alongside the CLI summary."""

    def write(self, artifact: OptimizationState, directory: Path) -> None:
        (directory / "optuna.db").write_bytes(artifact.database)
        summary = json.dumps(artifact.summary, indent=2, ensure_ascii=False)
        (directory / "summary.json").write_text(summary + "\n", encoding="utf-8")

    def read(self, directory: Path) -> OptimizationState:
        return OptimizationState((directory / "optuna.db").read_bytes())


@dataclasses.dataclass(frozen=True)
class OptimizationInfo:
    """The search definition and cache key. Trial budgets are per invocation."""

    workflow: str | Path
    search_space: Mapping[str, Mapping[str, Any]]
    objective: Objective
    sampler: Mapping[str, Any] = dataclasses.field(default_factory=lambda: {"type": "tpe"})
    pruning: Pruning | None = None
    version: str = "1"
    fingerprint: str = dataclasses.field(init=False)
    _settings_json: str = dataclasses.field(init=False, repr=False)

    def __post_init__(self) -> None:
        settings = self._settings(Path(self.workflow).read_text(encoding="utf-8"))
        object.__setattr__(self, "_settings_json", json.dumps(settings, allow_nan=False))
        object.__setattr__(self, "fingerprint", self._fingerprint(settings))

    @classmethod
    def from_jsonnet(cls, path: str | Path) -> Self:
        """Resolve the workflow path relative to the search definition."""
        config = load_jsonnet(path)
        config["workflow"] = Path(path).parent / config["workflow"]
        return COLT_BUILDER(config, cls)

    def json(self) -> dict[str, JsonValue]:
        """Return a detached copy of the search definition used to compute this key."""
        return json.loads(self._settings_json)

    def _validated_source(self) -> str:
        source = Path(self.workflow).read_text(encoding="utf-8")
        if self.fingerprint != self._fingerprint(self._settings(source)):
            raise ValueError("The search definition has changed. Rebuild OptimizationInfo before starting a study.")
        return source

    def _settings(self, source: str) -> dict[str, JsonValue]:
        return {
            "workflow": str(self.workflow),
            "workflow_fingerprint": object_fingerprint(source),
            "search_space": {k: dict(v) for k, v in self.search_space.items()},
            "objective": dataclasses.asdict(self.objective),
            "sampler": dict(self.sampler),
            "pruning": dataclasses.asdict(self.pruning) if self.pruning else None,
            "version": self.version,
        }

    def _fingerprint(self, settings: dict[str, JsonValue]) -> str:
        return object_fingerprint(("formed.optuna", settings, self.format.identifier))

    @property
    def format(self) -> Format[OptimizationState]:
        return OptimizationStateFormat()


def _suggest(trial: Trial, search_space: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    methods = {"float": trial.suggest_float, "int": trial.suggest_int, "categorical": trial.suggest_categorical}
    params = {}
    for name in sorted(search_space):
        options = dict(search_space[name])
        kind = options.pop("type", None)
        if kind not in methods:
            raise ValueError(f"Unknown distribution {kind!r} for {name!r}")
        params[name] = methods[kind](name, **options)
    return params


class _Pruned(WorkflowExecutionAborted):
    pass


class _TrialCallback(WorkflowCallback):
    """Collect one trial's objective and optionally prune on intermediate metrics."""

    def __init__(self, trial: Trial, objective: Objective, pruning: Pruning | None = None) -> None:
        self.trial = trial
        self.objective = objective
        self.pruning = pruning
        self.value: float | None = None

    def on_step_end(self, step_context: WorkflowStepContext, execution_context: WorkflowExecutionContext) -> None:
        if step_context.info.name != self.objective.step:
            return
        if step_context.state.status == WorkflowStepStatus.COMPLETED and isinstance(step_context.result, Metrics):
            self.value = step_context.result.get(self.objective.metric)

    def on_report(self, report: WorkflowReport[object]) -> None:
        if self.pruning is None or report.step is None or report.step.info.name != self.pruning.step:
            return
        metrics = report.value
        if not isinstance(metrics, Metrics) or metrics.step is None or self.pruning.metric not in metrics:
            return
        self.trial.report(metrics[self.pruning.metric], step=metrics.step)
        if self.trial.should_prune():
            raise _Pruned(f"Pruned at {report.step.info.name} iteration {metrics.step}")


def _validate_options(
    *,
    session_id: WorkflowSessionID | None,
    resume: bool,
    n_trials: int | None,
    timeout: float | None,
    checkpoint_interval: int | None,
) -> None:
    if resume and not session_id:
        raise ValueError("--resume requires --session-id")
    if n_trials is None and timeout is None:
        raise ValueError("specify --n-trials or --timeout")
    if n_trials is not None and n_trials <= 0:
        raise ValueError("--n-trials must be positive")
    if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("--timeout must be positive and finite")
    if checkpoint_interval is not None and checkpoint_interval < 1:
        raise ValueError("--checkpoint-interval must be positive")


def optimize_workflow(
    organizer: WorkflowOrganizer,
    executor: WorkflowExecutor,
    config: OptimizationInfo,
    *,
    metadata: WorkflowExecutionMetadata | None = None,
    session_id: WorkflowSessionID | None = None,
    resume: bool = False,
    n_trials: int | None = None,
    timeout: float | None = None,
    checkpoint_interval: int | None = None,
) -> optuna.Study:
    """Run additional trials in one session and return the live in-memory study.

    Each trial inherits execution metadata and adds its own optuna tag and annotation.
    Save on normal completion or a failed trial. Set checkpoint_interval to
    also save every N trials. Interruptions leave the last published state intact.
    A missing checkpoint starts a fresh study. Resume restores trial history
    and rebuilds the sampler and pruner from the search definition.
    Optuna checks the SQLite schema and raises on incompatibility.
    Each trial receives the sampled parameters through the Jsonnet external
    variable `params`, encoded as JSON. A callback scoped to that execution
    collects the objective and handles optional pruning alongside the
    organizer's configured callbacks.
    """
    _validate_options(
        session_id=session_id,
        resume=resume,
        n_trials=n_trials,
        timeout=timeout,
        checkpoint_interval=checkpoint_interval,
    )

    target = config.objective
    path_to_workflow = Path(config.workflow).absolute()
    source = config._validated_source()
    # Resume must use the same cache key even when Python considers different
    # JSON values equal (e.g. categorical choices True and 1).
    session_metadata = WorkflowSessionMetadata(
        tags=["optuna"], annotations={"optuna": {**config.json(), "fingerprint": config.fingerprint}}
    )
    base = metadata if metadata is not None else WorkflowExecutionMetadata()
    tags = tuple(dict.fromkeys((*base.tags, "optuna")))
    sampler = _build(config.sampler, optuna.samplers.BaseSampler, _SAMPLERS, "tpe")
    pruner = (
        _build(config.pruning.pruner, optuna.pruners.BasePruner, _PRUNERS, "median")
        if config.pruning
        else optuna.pruners.NopPruner()
    )
    search_space = copy.deepcopy({name: dict(options) for name, options in config.search_space.items()})
    with organizer.session(session_id, resume=resume, metadata=session_metadata) as session, ExitStack() as stack:
        previous = session.cache[config] if resume and config in session.cache else None
        path, storage = stack.enter_context(_storage(previous.database if previous else None))
        if previous is not None:
            study = optuna.load_study(study_name=str(session.info.id), storage=storage, sampler=sampler, pruner=pruner)
        else:
            if resume:
                logger.warning("No optimization checkpoint for session %s. Starting a new study.", session.info.id)
            study = optuna.create_study(
                study_name=str(session.info.id),
                direction=target.direction,
                storage=storage,
                sampler=sampler,
                pruner=pruner,
            )
            study.set_user_attr("formed.session_id", str(session.info.id))

        def objective(trial: Trial) -> float:
            params = _suggest(trial, search_space)
            graph = WorkflowGraph.from_json(
                load_jsonnet(path_to_workflow, ext_vars={"params": json.dumps(params)}, source=source)
            )
            execution_id = WorkflowExecutionID(uuid.uuid4().hex)
            trial.set_user_attr("formed.execution_id", str(execution_id))
            execution = WorkflowExecutionInfo(
                graph,
                id=execution_id,
                metadata=dataclasses.replace(
                    base,
                    tags=tags,
                    annotations={
                        **base.annotations,
                        "optuna": {
                            "trial": {"number": trial.number},
                            "resume_count": session.state.resume_count,
                            "params": dict(trial.params),
                        },
                    },
                ),
            )
            callback = _TrialCallback(trial, target, config.pruning)
            try:
                organizer.run(executor, execution, callback=callback)
            except _Pruned as exc:
                raise optuna.TrialPruned(str(exc)) from exc
            value = callback.value
            if value is None:
                raise ValueError(f"Missing objective {target.step}.{target.metric} in execution {execution_id}")
            if not math.isfinite(value):
                raise ValueError(f"Non-finite objective {value} in execution {execution_id}")
            return value

        counts = Counter(t.state for t in study.get_trials(deepcopy=False))
        report = use_reporter()
        pending = 0

        def save() -> None:
            nonlocal pending
            if not isinstance(session.cache, EmptyWorkflowCache):
                session.cache[config] = OptimizationState(path.read_bytes(), _summary(study, counts))
            pending = 0

        def on_trial_end(study: optuna.Study, trial: FrozenTrial) -> None:
            nonlocal pending
            counts[trial.state] += 1
            pending += 1
            if trial.state == TrialState.FAIL or (checkpoint_interval is not None and pending >= checkpoint_interval):
                save()
            metrics: dict[str, float] = {
                "trial_number": trial.number,
                "completed_trials": counts[TrialState.COMPLETE],
                "pruned_trials": counts[TrialState.PRUNED],
                "failed_trials": counts[TrialState.FAIL],
            }
            if trial.state == TrialState.COMPLETE and trial.value is not None:
                metrics["objective"] = trial.value
            if counts[TrialState.COMPLETE]:
                best = study.best_trial
                assert best.value is not None
                metrics["best_value"] = best.value
                metrics["best_trial"] = best.number
            elif session.resumed:
                # A discarded trial may have set a best value in a progress sink.
                metrics["best_value"] = metrics["best_trial"] = math.nan
            try:
                report(Metrics(metrics, step=trial.number))
            except Exception:
                # The trial is final. A reporting error must not discard it or
                # retry a checkpoint that has already been published.
                with cleanup_stack() as cleanup:
                    if pending:
                        cleanup.callback(save)
                    raise

        try:
            study.optimize(objective, n_trials=n_trials, timeout=timeout, callbacks=[on_trial_end])
        except Exception:
            # Optuna propagates an uncaught objective error before invoking
            # callbacks. Preserve its trial and execution ID, then stop.
            def record_failure() -> None:
                trials = study.get_trials(deepcopy=False)
                if trials and trials[-1].state == TrialState.FAIL and len(trials) > counts.total():
                    on_trial_end(study, trials[-1])

            with cleanup_stack() as cleanup:
                cleanup.callback(record_failure)
                raise
        if pending:
            save()
        return _detach(study, storage)
