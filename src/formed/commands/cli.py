import argparse
from typing import Any

from formed import __version__
from formed.commands.subcommand import Subcommand
from formed.settings import FormedSettings, load_formed_settings


class _FormedParser(argparse.ArgumentParser):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(allow_abbrev=False, **kwargs)
        # argparse uses the same parser class for nested commands. A missing
        # option on a child must leave the parent's value intact.
        self.add_argument(
            "--settings",
            metavar="PATH",
            default=argparse.SUPPRESS,
            help="formed settings file (default: formed.yml)",
        )


def _add_version(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)


def create_subcommand(prog: str | None = None) -> Subcommand:
    """Build the command tree from the currently registered commands."""
    parser = _FormedParser(prog=prog)
    parser.set_defaults(settings=None)
    _add_version(parser)
    return Subcommand(parser)


def get_settings(args: argparse.Namespace) -> FormedSettings:
    """Return the CLI settings, also supporting directly constructed commands."""
    if not hasattr(args, "formed_settings"):
        args.formed_settings = load_formed_settings(args.settings)
    return args.formed_settings


def main(prog: str | None = None) -> None:
    # Resolve required_modules before taking the snapshot of registered commands.
    bootstrap = argparse.ArgumentParser(prog=prog, add_help=False, allow_abbrev=False)
    bootstrap.add_argument("--settings", action="append", metavar="PATH", default=[])
    _add_version(bootstrap)
    options, remaining = bootstrap.parse_known_args()
    if len(options.settings) > 1:
        bootstrap.error("--settings may only be specified once")
    path = options.settings[0] if options.settings else None
    settings = load_formed_settings(path)

    app = create_subcommand(prog)
    app.parser.set_defaults(settings=path, formed_settings=settings)
    app(app.parser.parse_args(remaining))
