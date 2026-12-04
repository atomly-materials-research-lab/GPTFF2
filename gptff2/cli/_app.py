from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence

from gptff2 import __version__

CommandHandler = Callable[[argparse.Namespace], None]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gptff2",
        description="GPTFF2 command-line interface.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    from gptff2.cli.relaxation import register_relaxation_command
    from gptff2.cli.train import register_train_command

    register_train_command(commands)
    register_relaxation_command(commands)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    handler: CommandHandler = args.handler
    handler(args)
