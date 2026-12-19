"""plots: every chart of both trips (results/<trip>/plots/) and the comparison table."""

import argparse


def add_parser(sub) -> None:
    p = sub.add_parser("plots", help="draw every chart → results/<trip>/plots/", description=__doc__)
    p.add_argument("--log", default=None, help="forward training log (default: newest logs/train_run_*.log)")
    p.add_argument(
        "--return-log", default=None, help="return training log (default: newest logs/train_return_*.log)"
    )
    p.set_defaults(run=run)


def run(args: argparse.Namespace) -> int:
    from erl.plotting.report import plot_all

    plot_all(args.log, args.return_log)
    return 0
