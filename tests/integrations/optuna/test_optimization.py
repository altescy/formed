import asyncio
import dataclasses
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from formed import workflow as w

optuna = pytest.importorskip("optuna")
from formed.integrations.optuna import Objective, OptimizationInfo, Pruning, optimize_workflow  # noqa: E402


@w.step("optuna_test::score", cacheable=False)
def score(x: float) -> w.Metrics:
    report = w.use_reporter()
    report(w.Metrics({"accuracy": x}, step=0))
    return w.Metrics({"score": 10 - (x - 3) ** 2})


@w.step("optuna_test::wait", cacheable=False)
async def wait() -> None:
    await asyncio.sleep(30)


@w.step("optuna_test::cached", format="json")
def cached(x: float) -> w.Metrics:
    return w.Metrics({"score": x})


class Recorder(w.WorkflowCallback):
    def __init__(self):
        self.reports: list[w.Metrics] = []
        self.cached: list[bool] = []
        self.ended: list[w.WorkflowStepStatus] = []

    def on_report(self, report: w.WorkflowReport[object]):
        if report.execution is None and isinstance(report.value, w.Metrics):
            self.reports.append(report.value)

    def on_step_end(self, step_context, execution_context):
        self.ended.append(step_context.state.status)
        self.cached.append(step_context.state.cached)


@pytest.fixture
def config(tmp_path: Path) -> OptimizationInfo:
    (tmp_path / "workflow.jsonnet").write_text(
        'local p = std.parseJson(std.extVar("params"));{steps: {eval: {type: "optuna_test::score", x: p.x}}}'
    )
    config_file = tmp_path / "search.jsonnet"
    config_file.write_text(
        json.dumps(
            {
                "workflow": "workflow.jsonnet",
                "objective": {"step": "eval", "metric": "score", "direction": "maximize"},
                "sampler": {"type": "random", "seed": 42},
                "search_space": {
                    "x": {"type": "float", "low": 0, "high": 6},
                    "label": {"type": "categorical", "choices": ["a", "b"]},
                    "count": {"type": "int", "low": 1, "high": 3},
                },
            }
        )
    )
    return OptimizationInfo.from_jsonnet(config_file)


@pytest.mark.parametrize("sampler", ["random", "tpe"])
def test_resume(tmp_path: Path, config: OptimizationInfo, sampler: str) -> None:
    session_id = w.WorkflowSessionID("search")
    config = dataclasses.replace(
        config, sampler={"type": sampler, "seed": 42, **({"n_startup_trials": 2} if sampler == "tpe" else {})}
    )
    executor = w.DefaultWorkflowExecutor()
    recorder = Recorder()

    def organizer():
        return w.FilesystemWorkflowOrganizer(tmp_path / "formed", callbacks=recorder)

    start = optimize_workflow(organizer(), executor, config, n_trials=2, session_id=session_id)
    start.set_user_attr("changed_after_return", True)
    study = optimize_workflow(
        organizer(),
        w.AsyncWorkflowExecutor(),
        config,
        n_trials=3,
        session_id=session_id,
        resume=True,
    )
    assert "changed_after_return" not in study.user_attrs
    assert study.study_name == study.user_attrs["formed.session_id"] == "search"
    assert study.trials[:2] == start.trials
    assert [t.number for t in study.trials] == list(range(5))
    assert type(study.sampler) is type(start.sampler)
    assert isinstance(study.pruner, optuna.pruners.NopPruner)
    ids = {w.WorkflowExecutionID(t.user_attrs["formed.execution_id"]) for t in study.trials}
    assert len(ids) == len(study.trials)
    store = organizer()
    for execution_id in ids:
        record = store.get_execution_json(execution_id)
        assert record and record["session_id"] == "search"
    best = organizer().get(w.WorkflowExecutionID(study.best_trial.user_attrs["formed.execution_id"]))
    assert best and best.state.status == w.WorkflowExecutionStatus.COMPLETED
    assert best.info.metadata.tags == ("optuna",)
    assert best.info.metadata.annotations == {
        "optuna": {
            "trial": {"number": study.best_trial.number},
            "resume_count": int(study.best_trial.number >= len(start.trials)),
            "params": study.best_params,
        }
    }
    assert study.best_value == 10 - (study.best_params["x"] - 3) ** 2
    assert [r.step for r in recorder.reports] == list(range(5))
    assert recorder.reports[-1]["best_value"] == study.best_value
    assert recorder.reports[-1]["completed_trials"] == 5
    session = organizer().get(session_id)
    assert session and session.cache[config].restore().best_params == study.best_params
    assert session.info.metadata.annotations["optuna"] == {**config.json(), "fingerprint": config.fingerprint}
    different = dataclasses.replace(config, objective=Objective("eval", "score", "minimize"))
    assert different not in session.cache
    with pytest.raises(ValueError, match="metadata"):
        optimize_workflow(organizer(), executor, different, n_trials=1, session_id=session_id, resume=True)


def test_resume_with_different_optuna_version(config: OptimizationInfo, monkeypatch: pytest.MonkeyPatch) -> None:
    org = w.MemoryWorkflowOrganizer()
    executor = w.DefaultWorkflowExecutor()
    first = optimize_workflow(org, executor, config, session_id=w.WorkflowSessionID("search"), n_trials=1)

    monkeypatch.setattr(optuna, "__version__", "99.0.0")
    reloaded = dataclasses.replace(config)
    assert reloaded.fingerprint == config.fingerprint
    assert "optuna_version" not in reloaded.json()
    assert dataclasses.replace(config, version="2").fingerprint != config.fingerprint
    resumed = optimize_workflow(
        org, executor, reloaded, session_id=w.WorkflowSessionID("search"), resume=True, n_trials=1
    )
    assert len(resumed.trials) == 2
    assert resumed.trials[0] == first.trials[0]


@pytest.mark.parametrize("sidecar", [None, "invalid", '{"n_trials": 999}'])
def test_resume_uses_only_database(tmp_path, config, sidecar):
    session_id = w.WorkflowSessionID("db")
    org = w.FilesystemWorkflowOrganizer(tmp_path)
    executor = w.DefaultWorkflowExecutor()
    initial = optimize_workflow(org, executor, config, session_id=session_id, n_trials=1)
    (summary,) = org.sessions_directory.rglob("summary.json")
    if sidecar is None:
        summary.unlink()
    else:
        summary.write_text(sidecar)
    session = org.get(session_id)
    assert session is not None
    state = session.cache[config]
    assert state.summary["n_trials"] == 1
    resumed = optimize_workflow(org, executor, config, session_id=session_id, resume=True, n_trials=1)
    assert resumed.trials[:1] == initial.trials
    (summary,) = org.sessions_directory.rglob("summary.json")
    assert json.loads(summary.read_text())["n_trials"] == 2


def test_incompatible_schema_preserves_checkpoint(tmp_path: Path, config: OptimizationInfo) -> None:
    session_id = w.WorkflowSessionID("search")
    org = w.FilesystemWorkflowOrganizer(tmp_path / "formed")
    executor = w.DefaultWorkflowExecutor()
    optimize_workflow(org, executor, config, session_id=session_id, n_trials=1)
    session = org.get(session_id)
    assert session
    (database,) = org.sessions_directory.rglob("optuna.db")
    # Simulate a database written by an unknown Optuna schema revision.
    with closing(sqlite3.connect(database)) as connection:
        connection.execute("UPDATE alembic_version SET version_num = 'unknown'")
        connection.commit()
    before = session.cache[config]
    with pytest.raises(RuntimeError, match="schema"):
        optimize_workflow(org, executor, config, session_id=session_id, resume=True, n_trials=1)
    assert session.cache[config] == before
    assert len(list(org.executions_directory.iterdir())) == 1


@pytest.mark.parametrize("executor", [w.DefaultWorkflowExecutor(), w.AsyncWorkflowExecutor()])
def test_prune(config: OptimizationInfo, executor: w.WorkflowExecutor, tmp_path: Path) -> None:
    session_id = w.WorkflowSessionID("pruned")
    rec = Recorder()
    org = w.FilesystemWorkflowOrganizer(tmp_path, callbacks=rec)
    config = dataclasses.replace(config, pruning=Pruning("eval", "accuracy", {"type": "threshold", "upper": -1}))
    study = optimize_workflow(org, executor, config, session_id=session_id, n_trials=2)
    assert len(study.trials) == 2
    for t in study.trials:
        assert t.state == optuna.trial.TrialState.PRUNED
        assert t.intermediate_values == {0: t.params["x"]}
        ctx = org.get(w.WorkflowExecutionID(t.user_attrs["formed.execution_id"]))
        assert ctx and ctx.state.status == w.WorkflowExecutionStatus.CANCELED
        assert ctx.info.metadata.annotations["optuna"] == {
            "trial": {"number": t.number},
            "resume_count": 0,
            "params": t.params,
        }
    assert rec.ended == [w.WorkflowStepStatus.CANCELED] * 2
    assert rec.reports[-1]["pruned_trials"] == 2
    assert "best_value" not in rec.reports[-1]
    s = org.get(session_id)
    assert s and s.state.status == w.WorkflowSessionStatus.COMPLETED
    snapshot = s.cache[config]
    assert snapshot.summary["best_trial"] is None
    assert snapshot.summary["pruned_trials"] == 2
    snapshot.summary.clear()
    assert s.cache[config].summary["pruned_trials"] == 2
    resumed = optimize_workflow(org, executor, config, session_id=session_id, resume=True, n_trials=1)
    assert resumed.trials[:2] == snapshot.restore().trials
    assert resumed.trials[2].state == optuna.trial.TrialState.PRUNED
    assert s.cache[config].summary["pruned_trials"] == 3
    assert math.isnan(rec.reports[-1]["best_value"]) and math.isnan(rec.reports[-1]["best_trial"])
    # A regular run on the same organizer must not retain the pruning hook.
    graph = w.WorkflowGraph.from_json({"steps": {"eval": {"type": "optuna_test::score", "x": 3.0}}})
    assert org.run(executor, graph).state.status == w.WorkflowExecutionStatus.COMPLETED


def test_async_prune_cancels_other_branches(config: OptimizationInfo) -> None:
    Path(config.workflow).write_text("""{steps:{
        background:{type:"optuna_test::wait"},
        eval:{type:"optuna_test::score",x:2.0},
    }}""")
    rec = Recorder()
    config = dataclasses.replace(config, pruning=Pruning("eval", "accuracy", {"type": "threshold", "upper": 0}))
    study = optimize_workflow(w.MemoryWorkflowOrganizer(callbacks=rec), w.AsyncWorkflowExecutor(), config, n_trials=1)
    assert study.trials[0].state == optuna.trial.TrialState.PRUNED
    assert rec.ended == [w.WorkflowStepStatus.CANCELED] * 2


def test_cache_miss_and_step_reuse(config: OptimizationInfo, caplog: pytest.LogCaptureFixture) -> None:
    session_id = w.WorkflowSessionID("one")
    Path(config.workflow).write_text('{steps:{eval:{type:"optuna_test::cached",x:2.0}}}')
    config = dataclasses.replace(config)
    rec = Recorder()
    org = w.MemoryWorkflowOrganizer(callbacks=rec)
    executor = w.DefaultWorkflowExecutor()
    first = optimize_workflow(org, executor, config, session_id=session_id, n_trials=1)
    sess = org.get(session_id)
    assert sess
    del sess.cache[config]
    again = optimize_workflow(org, executor, config, session_id=session_id, resume=True, n_trials=1)
    other = optimize_workflow(org, executor, config, session_id=w.WorkflowSessionID("two"), n_trials=1)
    assert "No optimization checkpoint" in caplog.text
    assert len(other.trials) == len(again.trials) == 1
    assert first.best_value == again.best_value == other.best_value == 2.0
    assert first.trials[0].user_attrs["formed.execution_id"] != again.trials[0].user_attrs["formed.execution_id"]
    assert rec.ended == [w.WorkflowStepStatus.COMPLETED] * 3
    assert rec.cached == [False, True, True]


@w.step("optuna_test::plain", cacheable=False)
def plain() -> dict[str, float]:
    report = w.use_reporter()
    report(w.Metrics({"score": 1.0}, step=0))
    return {"score": 2.0}


def test_objective_requires_metrics_result(config: OptimizationInfo) -> None:
    Path(config.workflow).write_text('{steps:{eval:{type:"optuna_test::plain"}}}')
    with pytest.raises(ValueError, match="Missing objective eval.score"):
        optimize_workflow(
            w.MemoryWorkflowOrganizer(), w.DefaultWorkflowExecutor(), dataclasses.replace(config), n_trials=1
        )


def test_objective_does_not_carry_over_between_trials(config: OptimizationInfo) -> None:
    results = iter([w.Metrics({"score": 1.0}), None])

    @w.step("optuna_test::optional_score", cacheable=False, exist_ok=True)
    def optional_score() -> w.Metrics | None:
        return next(results)

    Path(config.workflow).write_text('{steps:{eval:{type:"optuna_test::optional_score"}}}')
    config = dataclasses.replace(config)
    org = w.MemoryWorkflowOrganizer()
    with pytest.raises(ValueError, match="Missing objective eval.score"):
        optimize_workflow(
            org, w.DefaultWorkflowExecutor(), config, session_id=w.WorkflowSessionID("search"), n_trials=2
        )

    session = org.get(w.WorkflowSessionID("search"))
    assert session
    first, second = session.cache[config].restore().trials
    assert first.state == optuna.trial.TrialState.COMPLETE and first.value == 1.0
    assert second.state == optuna.trial.TrialState.FAIL and second.value is None


def test_missing_objective(config: OptimizationInfo, tmp_path: Path) -> None:
    org = w.FilesystemWorkflowOrganizer(tmp_path)
    config = dataclasses.replace(config, objective=Objective("eval", "unknown", "minimize"))
    with pytest.raises(ValueError, match="Missing objective"):
        optimize_workflow(
            org, w.DefaultWorkflowExecutor(), config, session_id=w.WorkflowSessionID("failed"), n_trials=2
        )
    s = org.get(w.WorkflowSessionID("failed"))
    assert s and s.state.status == w.WorkflowSessionStatus.FAILURE
    assert s.cache[config].summary["failed_trials"] == 1
    assert s.cache[config].summary["best_trial"] is None
    (trial,) = s.cache[config].restore().trials
    assert trial.state == optuna.trial.TrialState.FAIL
    assert org.exists(w.WorkflowExecutionID(trial.user_attrs["formed.execution_id"]))


def test_mlflow_search_and_resume(tmp_path: Path, config: OptimizationInfo) -> None:
    mlflow = pytest.importorskip("mlflow")
    from formed.integrations.mlflow import MlflowWorkflowOrganizer

    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())
    try:
        for resume in (False, True):
            org = MlflowWorkflowOrganizer("optimize", log_execution_metrics=True)
            study = optimize_workflow(
                org,
                w.DefaultWorkflowExecutor(),
                config,
                n_trials=1,
                session_id=w.WorkflowSessionID("search"),
                resume=resume,
            )
            assert len(study.trials) == 1 + int(resume)
            client = mlflow.MlflowClient()
            experiment = client.get_experiment_by_name("optimize")
            assert experiment
            runs = client.search_runs([experiment.experiment_id])
            (parent,) = [r for r in runs if r.info.run_name == "search"]
            slot = parent.data.tags[f"formed.workflow.cache.{config.fingerprint}"]
            root = f"cache/{config.fingerprint}"
            path = f"{root}/{slot}"
            assert [item.path for item in client.list_artifacts(parent.info.run_id, root)] == [path]
            assert {item.path for item in client.list_artifacts(parent.info.run_id, path)} == {
                f"{path}/optuna.db",
                f"{path}/summary.json",
            }
            summary = mlflow.artifacts.load_dict(f"runs:/{parent.info.run_id}/{path}/summary.json")
            assert summary["n_trials"] == len(study.trials)
            assert summary["best_trial"]["execution_id"] == study.best_trial.user_attrs["formed.execution_id"]
            assert parent.data.metrics["best_value"] == study.best_value
            assert parent.data.params["annotations.optuna.objective.direction"] == "maximize"
            assert parent.data.params["annotations.optuna.search_space.label.choices.0"] == "a"
            assert "optuna.objective.direction" not in parent.data.params
            children = [r for r in runs if r.data.tags.get("mlflow.parentRunId") == parent.info.run_id]
            assert {r.info.run_name for r in children} == {t.user_attrs["formed.execution_id"] for t in study.trials}
            by_id = {run.info.run_name: run.data for run in children}
            for trial in study.trials:
                data = by_id[trial.user_attrs["formed.execution_id"]]
                assert "optuna" in data.tags
                assert f"optuna.trial.{trial.number}" not in data.tags
                assert data.params["annotations.optuna.trial.number"] == str(trial.number)
                for key, value in trial.params.items():
                    assert data.params[f"annotations.optuna.params.{key}"] == str(value)
                assert "annotations.optuna.objective.direction" not in data.params
                assert float(data.params["steps.eval.x"]) == pytest.approx(trial.params["x"])
            assert max(r.data.metrics["eval/score"] for r in children) == study.best_value
    finally:
        mlflow.set_tracking_uri(previous)


def test_mlflow_resume_after_unsaved_trials(tmp_path, config, request):
    mlflow = pytest.importorskip("mlflow")
    from formed.integrations.mlflow import MlflowWorkflowOrganizer

    class Interrupt(w.WorkflowCallback):
        def on_report(self, report):
            if report.execution is None and isinstance(report.value, w.Metrics) and report.value.step == 4:
                raise KeyboardInterrupt()

    previous = mlflow.get_tracking_uri()
    request.addfinalizer(lambda: mlflow.set_tracking_uri(previous))
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())
    session_id = w.WorkflowSessionID("interrupted")
    executor = w.DefaultWorkflowExecutor()
    # With this seeded search, the interrupted trials include a better score
    # than either trial in the restored study.
    config = dataclasses.replace(config, search_space={"x": config.search_space["x"]})
    org = MlflowWorkflowOrganizer("resume", callbacks=Interrupt())
    optimize_workflow(org, executor, config, session_id=session_id, n_trials=1)
    with pytest.raises(KeyboardInterrupt):
        optimize_workflow(org, executor, config, session_id=session_id, resume=True, n_trials=5)
    org = MlflowWorkflowOrganizer("resume")
    study = optimize_workflow(org, executor, config, session_id=session_id, resume=True, n_trials=1)
    assert len(study.trials) == 2
    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name("resume")
    runs = client.search_runs([experiment.experiment_id])
    (parent,) = [r for r in runs if r.info.run_name == session_id]
    assert parent.data.metrics["completed_trials"] == 2
    assert max(m.value for m in client.get_metric_history(parent.info.run_id, "best_value")) > study.best_value
    assert parent.data.metrics["best_value"] == study.best_value
    assert parent.data.metrics["best_trial"] == study.best_trial.number
    assert parent.data.metrics["trial_number"] == 1
    repeated = [run for run in runs if run.data.params.get("annotations.optuna.trial.number") == "1"]
    assert {run.data.params["annotations.optuna.resume_count"] for run in repeated} == {"1", "2"}
    (current,) = [run for run in repeated if run.data.params["annotations.optuna.resume_count"] == "2"]
    assert current.info.run_name == study.trials[1].user_attrs["formed.execution_id"]
    trial_numbers = client.get_metric_history(parent.info.run_id, "trial_number")
    assert sorted((m.step, m.value) for m in trial_numbers) == list(enumerate([0, 1, 2, 3, 4, 1]))
    # The offset must survive another ordinary resume.
    optimize_workflow(org, executor, config, session_id=session_id, resume=True, n_trials=1)
    assert client.get_run(parent.info.run_id).data.metrics["completed_trials"] == 3


@pytest.mark.parametrize("during_trial", [False, True])
def test_interrupt_keeps_previous_checkpoint(tmp_path: Path, config: OptimizationInfo, during_trial: bool) -> None:
    session_id = w.WorkflowSessionID("s")

    class Interrupt(w.WorkflowCallback):
        calls = 0

        def on_report(self, report: w.WorkflowReport[object]) -> None:
            if isinstance(report.value, w.Metrics) and (report.execution is not None) == during_trial:
                self.calls += 1
                # Interrupt either right after trial #1 or inside trial #2.
                if self.calls == (3 if during_trial else 2):
                    raise KeyboardInterrupt()

    org = w.FilesystemWorkflowOrganizer(tmp_path / "formed", callbacks=Interrupt())
    executor = w.DefaultWorkflowExecutor()
    with pytest.raises(KeyboardInterrupt):
        optimize_workflow(org, executor, config, n_trials=4, session_id=session_id, checkpoint_interval=2)
    interrupted = org.get(session_id)
    assert interrupted and interrupted.state.status == w.WorkflowSessionStatus.CANCELED
    snapshot = interrupted.cache[config]
    assert snapshot.summary["n_trials"] == snapshot.summary["completed_trials"] == 2
    before = snapshot.restore()
    assert len(before.trials) == 2
    after = optimize_workflow(org, executor, config, n_trials=1, session_id=session_id, resume=True)
    assert len(after.trials) == 3
    assert after.trials[:2] == before.trials


def test_interrupted_resume_keeps_last_published_study(config):
    class Interrupt(w.WorkflowCallback):
        def on_report(self, report):
            if report.execution is None and isinstance(report.value, w.Metrics) and report.value.step == 2:
                raise KeyboardInterrupt()

    org = w.MemoryWorkflowOrganizer(callbacks=Interrupt())
    executor = w.DefaultWorkflowExecutor()
    session_id = w.WorkflowSessionID("interrupted")
    initial = optimize_workflow(org, executor, config, session_id=session_id, n_trials=1)
    with pytest.raises(KeyboardInterrupt):
        optimize_workflow(org, executor, config, session_id=session_id, resume=True, n_trials=3)
    session = org.get(session_id)
    assert session and session.cache[config].restore().trials == initial.trials


def test_stable_key_and_workflow_changes(config: OptimizationInfo) -> None:
    same = dataclasses.replace(config)
    assert same.fingerprint == config.fingerprint
    initial = config.json()
    Path(config.workflow).write_text("{steps:{}}")
    assert config.json() == initial
    assert dataclasses.replace(config).fingerprint != config.fingerprint
    with pytest.raises(ValueError, match="definition has changed"):
        optimize_workflow(w.MemoryWorkflowOrganizer(), w.DefaultWorkflowExecutor(), config, n_trials=1)


def test_without_caches(config: OptimizationInfo) -> None:
    from formed.workflow.cache import EmptyWorkflowCache

    class Uncached(w.MemoryWorkflowOrganizer):
        def _session_cache(self, info):
            return EmptyWorkflowCache()

    org = Uncached()
    org.cache = EmptyWorkflowCache()
    study = optimize_workflow(org, w.DefaultWorkflowExecutor(), config, n_trials=2)
    assert len(study.trials) == 2
    assert all(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)


def test_trials_share_workflow_snapshot(config, tmp_path):
    path = Path(config.workflow)
    (tmp_path / "constant.libsonnet").write_text("1.0")
    path.write_text('{steps:{eval:{type:"optuna_test::cached",x:import "constant.libsonnet"}}}')
    config = dataclasses.replace(config)

    class Edit(w.WorkflowCallback):
        def on_execution_end(self, execution_context):
            path.write_text('{steps:{eval:{type:"optuna_test::cached",x:99.0}}}')

    org = w.MemoryWorkflowOrganizer(callbacks=Edit())
    study = optimize_workflow(org, w.DefaultWorkflowExecutor(), config, n_trials=2)
    assert [trial.value for trial in study.trials] == [1.0, 1.0]
    with pytest.raises(ValueError, match="definition has changed"):
        optimize_workflow(org, w.DefaultWorkflowExecutor(), config, n_trials=1)


def test_colt_sampler_and_pruner(config):
    config = dataclasses.replace(
        config,
        sampler={"type": "optuna.samplers:GridSampler", "search_space": {"x": [3.0]}},
        search_space={"x": {"type": "float", "low": 0, "high": 6}},
        pruning=Pruning("eval", "accuracy", {"type": "optuna.pruners:NopPruner"}),
    )
    study = optimize_workflow(w.MemoryWorkflowOrganizer(), w.DefaultWorkflowExecutor(), config, n_trials=1)
    assert isinstance(study.sampler, optuna.samplers.GridSampler)
    assert isinstance(study.pruner, optuna.pruners.NopPruner)
    assert study.best_value == 10


@pytest.mark.parametrize(
    ("options", "expected"),
    [({}, [None, None, None]), ({"checkpoint_interval": 1}, [1, 2, 3]), ({"checkpoint_interval": 2}, [None, 2, 2])],
)
def test_checkpoint_interval_preserves_final_state_and_reports(config, options, expected):
    session_id = w.WorkflowSessionID("batch")
    snapshots = []

    class Inspect(w.WorkflowCallback):
        def on_report(self, report):
            if report.execution is None:
                assert report.session is not None
                cache = report.session.cache
                snapshots.append(cache[config].summary["n_trials"] if config in cache else None)

    org = w.MemoryWorkflowOrganizer(callbacks=Inspect())
    executor = w.DefaultWorkflowExecutor()
    optimize_workflow(org, executor, config, session_id=session_id, n_trials=3, **options)
    assert snapshots == expected
    session = org.get(session_id)
    assert session and session.cache[config].summary["n_trials"] == 3
    study = optimize_workflow(org, executor, config, session_id=session_id, resume=True, n_trials=1)
    assert len(study.trials) == 4


@pytest.mark.parametrize(("options", "writes"), [({}, [4]), ({"checkpoint_interval": 2}, [2, 4])])
def test_checkpoint_write_count(tmp_path, config, monkeypatch, options, writes):
    published = []
    cache = w.FilesystemWorkflowCache
    write = cache.__setitem__

    def record(self, key, value):
        if key == config:
            published.append(value.summary["n_trials"])
        write(self, key, value)

    monkeypatch.setattr(cache, "__setitem__", record)
    optimize_workflow(
        w.FilesystemWorkflowOrganizer(tmp_path), w.DefaultWorkflowExecutor(), config, n_trials=4, **options
    )
    assert published == writes


def test_checkpoint_interval_on_failure(config):
    config = dataclasses.replace(config, objective=Objective("eval", "missing", "maximize"))
    org = w.MemoryWorkflowOrganizer()
    with pytest.raises(ValueError, match="Missing objective"):
        optimize_workflow(
            org,
            w.DefaultWorkflowExecutor(),
            config,
            session_id=w.WorkflowSessionID("fail"),
            n_trials=2,
            checkpoint_interval=10,
        )
    session = org.get(w.WorkflowSessionID("fail"))
    assert session and session.cache[config].summary["failed_trials"] == 1


def test_definition_snapshot_is_detached(config):
    sampler = {"type": "random", "seed": 10}
    config = dataclasses.replace(config, sampler=sampler)
    snapshot = config.json()
    snapshot["sampler"]["seed"] = 42
    sampler["seed"] = 11
    assert config.json()["sampler"] == {"type": "random", "seed": 10}
    with pytest.raises(ValueError, match="definition has changed"):
        optimize_workflow(w.MemoryWorkflowOrganizer(), w.DefaultWorkflowExecutor(), config, n_trials=1)
    Path(config.workflow).unlink()
    assert config.json()["sampler"] == {"type": "random", "seed": 10}


@pytest.mark.parametrize("interval", [None, 2, 3])
def test_report_failure_preserves_completed_trials(config, interval, monkeypatch):
    class RejectLast(w.WorkflowCallback):
        def on_report(self, report):
            if report.execution is None and isinstance(report.value, w.Metrics) and report.value.step == 2:
                raise OSError("report failed")

    session_id = w.WorkflowSessionID("report")
    org = w.MemoryWorkflowOrganizer(callbacks=RejectLast())
    writes = []
    write = w.MemoryWorkflowCache.__setitem__

    def record(self, key, value):
        if key == config:
            writes.append(value.summary["n_trials"])
        write(self, key, value)

    monkeypatch.setattr(w.MemoryWorkflowCache, "__setitem__", record)
    with pytest.raises(OSError, match="report failed"):
        optimize_workflow(
            org, w.DefaultWorkflowExecutor(), config, session_id=session_id, n_trials=3, checkpoint_interval=interval
        )
    assert writes == ([2, 3] if interval == 2 else [3])
    session = org.get(session_id)
    assert session is not None and session.state.status == w.WorkflowSessionStatus.FAILURE
    saved = session.cache[config].restore()
    assert len(saved.trials) == 3
    assert all(t.state == optuna.trial.TrialState.COMPLETE for t in saved.trials)


def test_report_and_checkpoint_failure_preserves_primary_error(config, monkeypatch):
    class RejectReport(w.WorkflowCallback):
        def on_report(self, report):
            if report.execution is None:
                raise OSError("report failed")

    attempts = []

    def reject_checkpoint(self, key, value):
        attempts.append(key)
        raise RuntimeError("save failed")

    monkeypatch.setattr(w.MemoryWorkflowCache, "__setitem__", reject_checkpoint)
    org = w.MemoryWorkflowOrganizer(callbacks=RejectReport())
    with pytest.raises(OSError, match="report failed") as error:
        optimize_workflow(org, w.DefaultWorkflowExecutor(), config, n_trials=1)
    assert attempts == [config]
    assert any("save failed" in note for note in error.value.__notes__)


def test_failed_trial_report_preserves_objective_error(config):
    class RejectSummary(w.WorkflowCallback):
        def on_report(self, report):
            if report.execution is None:
                raise OSError("summary failed")

    org = w.MemoryWorkflowOrganizer(callbacks=RejectSummary())
    config = dataclasses.replace(config, objective=Objective("eval", "missing", "maximize"))
    with pytest.raises(ValueError, match="Missing objective") as error:
        optimize_workflow(org, w.DefaultWorkflowExecutor(), config, session_id=w.WorkflowSessionID("fail"), n_trials=1)
    assert any("summary failed" in note for note in error.value.__notes__)
    session = org.get(w.WorkflowSessionID("fail"))
    assert session and session.cache[config].summary["failed_trials"] == 1


def test_resume_distinguishes_categorical_booleans_from_numbers(config: OptimizationInfo) -> None:
    session_id = w.WorkflowSessionID("typed")
    org = w.MemoryWorkflowOrganizer()
    executor = w.DefaultWorkflowExecutor()
    original = dataclasses.replace(
        config, search_space={**config.search_space, "label": {"type": "categorical", "choices": [True, False]}}
    )
    changed = dataclasses.replace(
        config, search_space={**config.search_space, "label": {"type": "categorical", "choices": [1, 0]}}
    )
    assert original.json() == changed.json() and original.fingerprint != changed.fingerprint
    study = optimize_workflow(org, executor, original, session_id=session_id, n_trials=1)
    with pytest.raises(ValueError, match="metadata"):
        optimize_workflow(org, executor, changed, session_id=session_id, resume=True, n_trials=1)
    session = org.get(session_id)
    assert session and changed not in session.cache and session.state.resume_count == 0
    resumed = optimize_workflow(org, executor, original, session_id=session_id, resume=True, n_trials=1)
    assert resumed.trials[:1] == study.trials
    assert len(resumed.trials) == 2
