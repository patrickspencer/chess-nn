# SPDX-License-Identifier: GPL-3.0-or-later
"""``python -m bench run|compare``."""

import argparse
import sys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="score one model or baseline on a suite")
    p.add_argument("--suite", default="human-v0")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--baseline", help="random, freq-small-v1 or material")
    g.add_argument("--run", help="run id of a finished training run")
    p.add_argument("--id", help="weights id the result is filed under, e.g. mlp-human-s-pt-v1")
    p.add_argument("--device", default="cpu", help="device for predictions (cpu, mps)")
    p.add_argument("--limit", type=int, help="first N positions only (a trial; not recorded)")
    p.add_argument("--force", action="store_true", help="overwrite an existing result")
    p = sub.add_parser("compare", help="write docs/generated tables and check acceptance")
    p.add_argument("--suite", default="human-v0")
    args = ap.parse_args(argv)

    if args.cmd == "run":
        from bench import run

        run.run(
            args.suite,
            baseline=args.baseline,
            run_id=args.run,
            entry_id=args.id,
            device=args.device,
            force=args.force,
            limit=args.limit,
        )
        return 0
    from bench import compare

    out, verdict = compare.compare(args.suite)
    print(f"wrote {out}")
    ok = True
    for v in verdict:
        status = "pass" if v["pass"] else "FAIL"
        ok &= v["pass"]
        if "why" in v:
            print(f"{status}: {v['model']} vs {v['baseline']}: {v['why']}")
        else:
            print(
                f"{status}: {v['model']} {v['metric']} on {v['slice']}: "
                f"{100 * v['model_value']:.2f}% vs {v['baseline']} {100 * v['baseline_value']:.2f}%"
            )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
