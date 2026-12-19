"""One entry point with a subcommand per task. Each command lives in its own module
under erl.cli.commands and registers its arguments with add_parser()."""

import argparse
import sys
from collections.abc import Sequence

from erl.cli.commands import (
    baselines,
    check_env,
    compare_driver,
    evaluate,
    plots,
    reward_theory,
    speed_plan,
    train,
)

# The order `--help` lists them in: the usual workflow first.
COMMANDS = (check_env, baselines, train, evaluate, plots, speed_plan, compare_driver, reward_theory)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description="Train and study the energy-saving RL driver on NeTrainSim.",
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>", required=True)
    for command in COMMANDS:
        command.add_parser(sub)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = args.run(args)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    return int(result or 0)
