"""check-env: validate the Gymnasium environment against the simulator and route."""

import argparse


def add_parser(sub) -> None:
    p = sub.add_parser(
        "check-env",
        help="validate the environment with Gymnasium's env checker (needs the simulator)",
        description="Run gymnasium.utils.env_checker.check_env on NeTrainSimEnv.",
    )
    p.add_argument("--return-trip", action="store_true", help="check the B→A trip's env")
    p.set_defaults(run=run)


def run(args: argparse.Namespace) -> int:
    from gymnasium.utils.env_checker import check_env

    from erl.env.netrainsim_env import NeTrainSimEnv
    from erl.route.trips import trains_file_for

    env = NeTrainSimEnv(trains_file=trains_file_for("return" if args.return_trip else "forward"))
    try:
        check_env(env)
    finally:
        env.close()
    print("OK")
    return 0
