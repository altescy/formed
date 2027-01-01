"""Command-line interface for optimizing workflows with Optuna."""

import argparse
import json

from colt import ConfigurationError

from formed.commands import Subcommand, get_settings
from formed.workflow import WorkflowExecutionMetadata, WorkflowSessionID

from .optimization import OptimizationInfo, _summary, _validate_options, optimize_workflow


@Subcommand.register("optuna")
class OptunaCommand(Subcommand):
    """Optimize workflows with Optuna."""


@OptunaCommand.register("optimize")
class OptunaOptimizeCommand(OptunaCommand):
    """Run a workflow search with --n-trials, --timeout, or both."""

    def setup(self) -> None:
        self.parser.add_argument("config", help="Jsonnet search definition")
        self.parser.add_argument(
            "--session-id", type=WorkflowSessionID, help="workflow session ID (generated for new searches if omitted)"
        )
        self.parser.add_argument(
            "--resume", action="store_true", help="continue a trusted session given by --session-id"
        )
        self.parser.add_argument("--n-trials", type=int, help="maximum number of additional trials")
        self.parser.add_argument(
            "--checkpoint-interval", type=int, help="also save every N trials (default: save at the end)"
        )
        self.parser.add_argument("--timeout", type=float, help="time budget for this invocation in seconds")

    def run(self, args: argparse.Namespace) -> None:
        try:
            _validate_options(
                session_id=args.session_id,
                resume=args.resume,
                n_trials=args.n_trials,
                timeout=args.timeout,
                checkpoint_interval=args.checkpoint_interval,
            )
        except ValueError as exc:
            self.parser.error(str(exc))

        settings = get_settings(args).workflow
        try:
            config = OptimizationInfo.from_jsonnet(args.config)
        except (ConfigurationError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            self.parser.error(f"Cannot load {args.config}: {exc}")

        study = optimize_workflow(
            settings.organizer,
            settings.executor,
            config,
            metadata=WorkflowExecutionMetadata(tags=settings.tags),
            session_id=args.session_id,
            resume=args.resume,
            n_trials=args.n_trials,
            timeout=args.timeout,
            checkpoint_interval=args.checkpoint_interval,
        )

        print(json.dumps(_summary(study), indent=2, ensure_ascii=False))
