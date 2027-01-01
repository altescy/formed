import json
import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

from formed.workflow import FilesystemWorkflowOrganizer, WorkflowExecutionID, WorkflowExecutionStatus

optuna = pytest.importorskip("optuna")


def run_cli(directory: Path, *args: str) -> subprocess.CompletedProcess[str]:
    # A separate process verifies both command discovery and checkpoint restoration.
    src = Path(__file__).resolve().parents[3] / "src"
    paths = [str(src), str(directory)]
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    return subprocess.run(
        [sys.executable, "-m", "formed", *args],
        cwd=directory,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(paths)},
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.fixture
def project(tmp_path: Path) -> Path:
    (tmp_path / "custom.yml").write_text(
        dedent(
            """
            required_modules: [formed.integrations.optuna, example_steps]
            workflow:
              organizer: {type: filesystem, directory: results}
              executor: {type: async}
              tags: [experiment]
            """
        )
    )
    (tmp_path / "example_steps.py").write_text(
        dedent(
            """
            from formed import workflow

            @workflow.step("evaluate", cacheable=False)
            def evaluate(x: float) -> workflow.Metrics:
                report = workflow.use_reporter()
                report(workflow.Metrics({"estimate": x}, step=0))
                return workflow.Metrics({"score": x})
            """
        )
    )
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "workflow.jsonnet").write_text(
        "local p = std.parseJson(std.extVar('params')); {steps: {eval: {type: 'evaluate', x: p.x}}}"
    )
    (configs / "invalid.jsonnet").write_text(
        """{workflow: 'workflow.jsonnet', search_space: {}, objective: {step: 'eval'}}"""
    )
    (configs / "search.jsonnet").write_text(
        """{
          workflow: 'workflow.jsonnet',
          search_space: {x: {type: 'float', low: 0, high: 1}},
          objective: {step: 'eval', metric: 'score', direction: 'minimize'},
          sampler: {type: 'random', seed: 42},
        }"""
    )
    return tmp_path


def test_command_requires_integration(project: Path) -> None:
    result = run_cli(project, "--help")
    assert result.returncode == 0, result.stderr
    assert "optuna" not in result.stdout

    result = run_cli(project, "--settings", "custom.yml", "optuna", "optimize", "--help")
    assert result.returncode == 0, result.stderr
    assert "--n-trials" in result.stdout
    assert "--timeout" in result.stdout


def test_optimize_and_resume(project: Path) -> None:
    command = ("optuna", "optimize", "configs/search.jsonnet", "--settings", "custom.yml")
    result = run_cli(project, *command, "--n-trials", "1")
    assert result.returncode == 0, result.stderr
    first = json.loads(result.stdout)
    assert first["n_trials"] == 1
    session_id = first["session_id"]
    assert session_id
    (database,) = (project / "results").rglob("optuna.db")
    # Resolve the published revision again after the next checkpoint.
    session_root = database.parent.parent
    summary_path = database.with_name("summary.json")
    assert json.loads(summary_path.read_text()) == first

    result = run_cli(
        project,
        *command,
        "--session-id",
        session_id,
        "--resume",
        "--n-trials",
        "2",
        "--timeout",
        "60",
        "--checkpoint-interval",
        "3",
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["session_id"] == session_id
    assert summary["n_trials"] == summary["completed_trials"] == 3
    assert summary["pruned_trials"] == summary["failed_trials"] == 0
    (database,) = session_root.rglob("optuna.db")
    assert json.loads(database.with_name("summary.json").read_text()) == summary
    # The database is portable and can be inspected without formed.
    study = optuna.load_study(study_name=session_id, storage=f"sqlite:///{database.as_posix()}")
    assert len(study.trials) == 3
    assert study.trials[0].user_attrs["formed.execution_id"] == first["best_trial"]["execution_id"]
    best = summary["best_trial"]
    assert best["number"] == study.best_trial.number
    assert best["execution_id"] == study.best_trial.user_attrs["formed.execution_id"]
    assert best["value"] == best["params"]["x"]
    organizer = FilesystemWorkflowOrganizer(project / "results")
    executions = {WorkflowExecutionID(t.user_attrs["formed.execution_id"]) for t in study.trials}
    assert len(executions) == 3
    assert all(organizer.exists(key) for key in executions)
    assert best["execution_id"] in executions
    execution = organizer.get(WorkflowExecutionID(best["execution_id"]))
    assert execution and execution.state.status == WorkflowExecutionStatus.COMPLETED
    assert execution.info.metadata.tags == ("experiment", "optuna")


def test_optimize_all_pruned(project: Path) -> None:
    (project / "custom.yml").rename(project / "formed.yml")
    (project / "configs/prune.jsonnet").write_text(
        """(import 'search.jsonnet') + {
          pruning: {step: 'eval', metric: 'estimate', pruner: {type: 'threshold', upper: -1}},
        }"""
    )
    result = run_cli(project, "optuna", "optimize", "configs/prune.jsonnet", "--session-id", "test", "--n-trials", "1")
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout)
    assert summary["session_id"] == "test"
    assert summary["pruned_trials"] == 1
    assert summary["completed_trials"] == 0
    assert summary["best_trial"] is None


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ([], "--n-trials or --timeout"),
        (["--n-trials", "0"], "--n-trials must be positive"),
        (["--checkpoint-interval", "0", "--n-trials", "1"], "--checkpoint-interval must be positive"),
        (["--timeout", "nan"], "--timeout must be positive and finite"),
        (["--resume", "--n-trials", "1"], "--resume requires --session-id"),
        (["--timeout", "1"], "Cannot load missing.jsonnet"),
    ],
)
def test_invalid_arguments(project: Path, args: list[str], message: str) -> None:
    result = run_cli(project, "--settings=custom.yml", "optuna", "optimize", "missing.jsonnet", *args)
    assert result.returncode == 2, result.stderr
    assert message in result.stderr
    assert not (project / "results/sessions").exists()


def test_invalid_nested_definition(project: Path) -> None:
    result = run_cli(
        project, "--settings=custom.yml", "optuna", "optimize", "configs/invalid.jsonnet", "--n-trials", "1"
    )
    assert result.returncode == 2
    assert "Cannot load configs/invalid.jsonnet" in result.stderr
    assert "Traceback" not in result.stderr
