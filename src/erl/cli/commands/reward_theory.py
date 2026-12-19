"""reward-theory: is the reward's best policy the cheapest on-time policy?

Drives constant targets, the reference profiles and optionally a checkpoint, mean
action and sampled, and runs tests T1-T7 (erl.analysis.reward_theory). Not part of the
default flow.

    python -W ignore main.py reward-theory                 # both trips → results/<trip>/reward_theory.json
    python -W ignore main.py reward-theory --quick         # smoke test: 3 seeds, 5 % grids
    python -W ignore main.py reward-theory --trip return --checkpoint checkpoints/return/policy_best.pth
"""

import argparse


def add_parser(sub) -> None:
    from erl.config.paths import RESULTS_DIR
    from erl.config.training import SIGMA_INIT_A

    p = sub.add_parser(
        "reward-theory",
        help="reward agreement tests T1-T7 (many simulator trips)",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--trip", choices=["forward", "return", "both"], default="both")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seeds", type=int, default=None, help="paired seeds (default 10, --quick 3)")
    p.add_argument("--sigma", type=float, default=SIGMA_INIT_A, help="sampling std in a")
    p.add_argument(
        "--grid",
        type=float,
        nargs=2,
        default=[0.30, 1.00],
        metavar=("LO", "HI"),
        help="mean-action constants from LO to HI",
    )
    p.add_argument("--step", type=float, default=None, help="grid step (default 0.01, --quick 0.05)")
    p.add_argument("--checkpoint", default=None, help="also score this checkpoint (one trip only)")
    p.add_argument("--out", default=str(RESULTS_DIR), help="writes <out>/<trip>/reward_theory.json")
    p.add_argument("--quick", action="store_true", help="smoke test: 3 seeds, 5 %% grids")
    p.set_defaults(run=run, parser=p)


def run(args: argparse.Namespace) -> int:
    from erl.analysis.reward_theory.study import StudySettings, run_study

    settings = StudySettings(
        trips=["forward", "return"] if args.trip == "both" else [args.trip],
        workers=args.workers,
        seeds=args.seeds if args.seeds is not None else (3 if args.quick else 10),
        sigma=args.sigma,
        grid=(args.grid[0], args.grid[1]),
        step=args.step if args.step is not None else (0.05 if args.quick else 0.01),
        checkpoint=args.checkpoint,
        out=args.out,
        quick=args.quick,
    )
    try:
        settings.validate()
    except ValueError as exc:
        args.parser.error(str(exc))
    run_study(settings)
    return 0
