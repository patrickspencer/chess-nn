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


def _cmd_data_du(_args: argparse.Namespace) -> int:
    from chessnn.data import storage

    rows, total = storage.usage_report()
    for name, size in rows:
        print(f"{size / 1e9:8.2f} GB  {name}")
    cap = storage.cap_gb()
    print(f"{total / 1e9:8.2f} GB  total in {paths.data_dir()} (cap {cap:.0f} GB)")
    if total / 1e9 > cap:
        print("over the cap", file=sys.stderr)
        return 1
    return 0


def _cmd_data_verify(args: argparse.Namespace) -> int:
    from chessnn.data import manifest

    folder = paths.data_dir() / args.name
    problems = manifest.verify_files(folder)
    for p in problems:
        print(p, file=sys.stderr)
    m = manifest.read_manifest(folder)
    print(f"{args.name}: {len(m['files'])} files, {'OK' if not problems else 'FAILED'}")
    for split, s in m.get("splits", {}).items():
        print(f"  {split}: {s['games']} games, {s['positions']} positions")
    return 1 if problems else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="chessnn", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=f"chessnn {__version__}")
    sub = parser.add_subparsers(dest="command")
    p = sub.add_parser("paths", help="show where data and runs are stored")
    p.set_defaults(func=_cmd_paths)
    data = sub.add_parser("data", help="inspect prepared data").add_subparsers(dest="data_cmd")
    p = data.add_parser("du", help="disk use per dataset, against the cap")
    p.set_defaults(func=_cmd_data_du)
    p = data.add_parser("verify", help="check a dataset's files against its manifest")
    p.add_argument("name", help="for example datasets/small-v1 or testsets/human-v1")
    p.set_defaults(func=_cmd_data_verify)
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
