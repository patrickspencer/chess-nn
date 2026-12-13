# SPDX-License-Identifier: GPL-3.0-or-later
"""The ``chessnn`` command line.

Subcommands (data, train, eval, bench, weights, uci, convert) are added
milestone by milestone. Built on argparse so the shared core needs no extra
dependency.
"""

import argparse
import sys

from chessnn import __version__
from chessnn.core import paths


def _cmd_paths(_args: argparse.Namespace) -> int:
    print(f"data: {paths.data_dir()}")
    print(f"runs: {paths.runs_dir()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="chessnn", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=f"chessnn {__version__}")
    sub = parser.add_subparsers(dest="command")
    p = sub.add_parser("paths", help="show where data and runs are stored")
    p.set_defaults(func=_cmd_paths)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
