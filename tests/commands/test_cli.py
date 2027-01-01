import json
import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from unittest.mock import Mock

import pytest

from formed import __version__
from formed.commands import main
from formed.settings import FormedSettings
from formed.workflow import WorkflowSettings


def run_cli(directory: Path, *args: str) -> subprocess.CompletedProcess[str]:
    # Each invocation needs a fresh command registry and settings cache.
    src = Path(__file__).resolve().parents[2] / "src"
    return subprocess.run(
        [sys.executable, "-m", "formed", *args],
        cwd=directory,
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(src), str(directory)])},
        capture_output=True,
        text=True,
    )


@pytest.fixture
def project(tmp_path: Path) -> Path:
    package = tmp_path / "sample_integration"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "commands.py").write_text(
        dedent(
            """
            import json
            import os

            from formed.commands import get_settings
            from formed.commands.subcommand import Subcommand

            @Subcommand.register("sample")
            class SampleCommand(Subcommand):
                pass

            @SampleCommand.register("inspect")
            class InspectCommand(SampleCommand):
                def setup(self):
                    self.parser.add_argument("values", nargs="*")
                    self.label = os.environ["SAMPLE_LABEL"]

                def run(self, args):
                    settings = get_settings(args)
                    print(json.dumps([self.label, settings.workflow.tags, args.values]))
            """
        )
    )
    (tmp_path / "custom.yml").write_text(
        "required_modules: [sample_integration]\nenvironment: {SAMPLE_LABEL: custom}\nworkflow: {tags: [demo]}\n"
    )
    # An explicit path must bypass the default file entirely.
    (tmp_path / "formed.yml").write_text("required_modules: [nonexistent_default_module]\n")
    return tmp_path


@pytest.mark.parametrize(
    "args",
    [
        ["--settings", "custom.yml", "sample", "inspect"],
        ["sample", "--settings", "custom.yml", "inspect"],
        ["sample", "inspect", "--settings=custom.yml"],
    ],
)
def test_settings_register_commands_before_parsing(project: Path, args: list[str]) -> None:
    result = run_cli(project, *args, "--", "--settings", "literal")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == ["custom", ["demo"], ["--settings", "literal"]]


def test_help_includes_commands_from_selected_settings(project: Path) -> None:
    result = run_cli(project, "--help", "--settings", "custom.yml")
    assert result.returncode == 0, result.stderr
    assert "sample" in result.stdout
    assert "--settings PATH" in result.stdout


def test_default_settings_register_commands(project: Path) -> None:
    (project / "custom.yml").replace(project / "formed.yml")
    result = run_cli(project, "sample", "inspect", "--help")
    assert result.returncode == 0, result.stderr
    assert "values" in result.stdout


def test_version_skips_settings(project: Path) -> None:
    result = run_cli(project, "--version")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"formed {__version__}"


def test_duplicate_settings_rejected_before_loading(project: Path) -> None:
    result = run_cli(project, "--settings", "missing.yml", "workflow", "run", "--settings=custom.yml")
    assert result.returncode == 2
    assert "--settings may only be specified once" in result.stderr


def test_workflow_uses_settings_loaded_once(monkeypatch: pytest.MonkeyPatch) -> None:
    organizer = Mock()
    settings = FormedSettings(workflow=WorkflowSettings(organizer=organizer))
    load = Mock(return_value=settings)
    monkeypatch.setattr("formed.commands.cli.load_formed_settings", load)
    monkeypatch.setattr(sys, "argv", ["formed", "workflow", "--settings", "custom.yml", "remove", "example"])

    main()

    load.assert_called_once_with("custom.yml")
    organizer.remove.assert_called_once_with("example")


@pytest.mark.parametrize("duplicate", [False, True])
def test_workflow_run_checks_execution_id_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, duplicate: bool
) -> None:
    from formed.workflow import FilesystemWorkflowOrganizer

    organizer = FilesystemWorkflowOrganizer(tmp_path / "records")
    settings = FormedSettings(workflow=WorkflowSettings(organizer=organizer))
    config = tmp_path / "graph.jsonnet"
    config.write_text("{steps: {}}")
    monkeypatch.setattr("formed.commands.cli.load_formed_settings", lambda path: settings)
    monkeypatch.setattr(sys, "argv", ["formed", "workflow", "run", str(config), "--execution-id", "run"])
    exists = Mock(return_value=duplicate)
    monkeypatch.setattr(organizer, "exists", exists)
    if duplicate:
        with pytest.raises(SystemExit) as error:
            main()
        assert error.value.code == 1
    else:
        main()
    exists.assert_called_once_with("run")
