# SPDX-License-Identifier: GPL-3.0-or-later
"""``python -m dataprep``: build datasets and test sets from recipes."""

import argparse
import os
from pathlib import Path

from dataprep import build, progress


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dataprep", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build a recipe (dataprep/recipes/<name>.toml)")
    b.add_argument("recipe")
    b.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    b.add_argument("--fresh", action="store_true", help="delete the output first")
    b.add_argument("--keep-work", action="store_true", help="keep the per-month work files")
    b.add_argument(
        "--no-progress",
        action="store_true",
        help="no live status panel (also off when output is not a terminal, or CHESSNN_PROGRESS=0)",
    )
    b.add_argument(
        "--cache",
        type=Path,
        help="keep downloaded compressed slices here (development only; off by default)",
    )
    sub.add_parser("recipes", help="list the recipes")
    r = sub.add_parser("report", help="print the AsciiDoc summary of a built dataset")
    r.add_argument("dataset")
    r.add_argument("testset", nargs="?")
    args = ap.parse_args(argv)
    if args.cmd == "recipes":
        for p in sorted(build.RECIPES.glob("*.toml")):
            print(p.stem)
        return 0
    if args.cmd == "report":
        from dataprep.report import report

        print(report(args.dataset, args.testset), end="")
        return 0
    rc = build.load_recipe(args.recipe)
    progress.current = progress.Progress(enabled=False if args.no_progress else None)
    with progress.current:
        build.build(rc, args.workers, fresh=args.fresh, cache=args.cache, keep_work=args.keep_work)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
