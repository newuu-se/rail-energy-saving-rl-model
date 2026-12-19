"""train: PPO training of one trip's policy.

Tee the log: the plots read it for the training charts.
    python main.py train 2>&1 | tee logs/train_run_$(date +%Y%m%d_%H%M%S).log
    python main.py train --return-trip 2>&1 | tee logs/train_return_$(date +%Y%m%d_%H%M%S).log
"""

import argparse
import functools

from erl.cli.commands._common import add_return_trip, trip_of_args


def add_parser(sub) -> None:
    p = sub.add_parser(
        "train",
        help="train the PPO policy (checkpoints/, or checkpoints/return/)",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_return_trip(p, "train the B→A return trip (TRAIN_RETURN_FILE → checkpoints/return/)")
    p.add_argument("--seed", type=int, default=None, help="seed every RNG (reproducible run)")
    p.add_argument(
        "--checkpoint-dir",
        default=None,
        help="where checkpoints go (default: checkpoints/, or checkpoints/return/)",
    )
    p.add_argument(
        "--save-every", type=int, default=10, help="per-epoch checkpoint cadence; 0 = best and final only"
    )
    p.set_defaults(run=run)


def run(args: argparse.Namespace) -> int:
    from erl.agent.training import run_training
    from erl.config.paths import checkpoint_dir
    from erl.env.netrainsim_env import NeTrainSimEnv
    from erl.route.trips import trains_file_for

    trip = trip_of_args(args)
    run_training(
        make_env_fn=functools.partial(NeTrainSimEnv, trains_file=trains_file_for(trip)),
        checkpoint_dir=args.checkpoint_dir or checkpoint_dir(trip),
        seed=args.seed,
        save_every=args.save_every,
    )
    return 0
