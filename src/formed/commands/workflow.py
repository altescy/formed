import argparse
import pathlib
import sys
from logging import getLogger

from formed.workflow import (
    WorkflowExecutionID,
    WorkflowExecutionInfo,
    WorkflowExecutionMetadata,
    WorkflowGraph,
)
from formed.workflow.organizer import ExecutionAlreadyExistsError

from .cli import get_settings
from .subcommand import Subcommand

logger = getLogger(__name__)


@Subcommand.register("workflow")
class WorkflowCommand(Subcommand):
    """Manage workflows."""


@WorkflowCommand.register("run")
class WorkflowRunCommand(Subcommand):
    def setup(self) -> None:
        self.parser.add_argument(
            "config",
            type=str,
            help="config file path",
        )
        self.parser.add_argument(
            "--execution-id",
            type=WorkflowExecutionID,
            default=None,
            help="execution id",
        )
        self.parser.add_argument(
            "--step",
            type=str,
            default=None,
            help="step name to execute",
        )
        self.parser.add_argument(
            "--overrides",
            type=str,
            default=None,
            help="overrides jsonnet file path",
        )
        self.parser.add_argument(
            "--tags",
            type=str,
            nargs="+",
            default=None,
            help="execution tags",
        )

    def run(self, args: argparse.Namespace) -> None:
        settings = get_settings(args).workflow
        config_path = pathlib.Path(args.config)

        logger.info(f"Load workflow from {config_path}")
        graph = WorkflowGraph.from_jsonnet(config_path, overrides=args.overrides)
        if args.step is not None:
            graph = graph.get_subgraph(args.step)

        tags = tuple(dict.fromkeys((*settings.tags, *(args.tags or ()))))
        execution = WorkflowExecutionInfo(
            graph,
            id=args.execution_id,
            metadata=WorkflowExecutionMetadata(tags=tags),
        )

        try:
            settings.organizer.run(settings.executor, execution)
        except ExecutionAlreadyExistsError as exc:
            logger.error("%s", exc)
            sys.exit(1)


@WorkflowCommand.register("remove")
class WorkflowRemoveCommand(Subcommand):
    def setup(self) -> None:
        self.parser.add_argument(
            "execution_id",
            type=WorkflowExecutionID,
            help="execution id",
        )

    def run(self, args: argparse.Namespace) -> None:
        organizer = get_settings(args).workflow.organizer

        if not organizer.exists(args.execution_id):
            logger.error(f"Execution {args.execution_id} does not exist")
            sys.exit(1)

        organizer.remove(args.execution_id)


@WorkflowCommand.register("visualize")
class WorkflowVisualizeCommand(Subcommand):
    def setup(self) -> None:
        self.parser.add_argument(
            "config",
            type=str,
            help="config file path",
        )
        self.parser.add_argument(
            "--output",
            type=argparse.FileType("w"),
            default=sys.stdout,
            help="output file path",
        )

    def run(self, args: argparse.Namespace) -> None:
        from io import StringIO

        from rich.console import Console
        from rich.panel import Panel

        organizer = get_settings(args).workflow.organizer

        config_path = pathlib.Path(args.config)

        logger.info(f"Load workflow from {config_path}")
        graph = WorkflowGraph.from_jsonnet(config_path)

        additional_info: dict[str, str] = {}
        for step in graph:
            if step in organizer.cache:
                additional_info[step.name] = "[bold green]✔[/bold green]"

        buffer = StringIO()
        graph.visualize(output=buffer, additional_info=additional_info)

        console = Console(file=args.output)
        console.print(Panel(buffer.getvalue().strip(), title=f"Workflow @ {config_path}"))


@WorkflowCommand.register("schema")
class WorkflowSchemaCommand(Subcommand):
    def setup(self) -> None:
        self.parser.add_argument(
            "--output",
            type=argparse.FileType("w"),
            default=sys.stdout,
            help="output file path",
        )

    def run(self, args: argparse.Namespace) -> None:
        import json

        from formed.workflow.jsonschema import generate_workflow_schema

        get_settings(args)

        schema = generate_workflow_schema()
        json.dump(schema, args.output, indent=2)
        args.output.write("\n")
