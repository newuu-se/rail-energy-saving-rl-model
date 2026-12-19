"""speed-plan: the evaluated trip as a speed plan per 50 m, for a driver to follow.

python main.py speed-plan                  # forward trip, mean actions
python main.py speed-plan --return-trip    # B→A trip
python main.py speed-plan --stochastic     # the sampled-actions trip instead
python main.py speed-plan --bin 100        # 100 m stretches
python main.py speed-plan --xlsx           # both trips → results/speed_plan_50m.xlsx
"""

import argparse


def add_parser(sub) -> None:
    p = sub.add_parser(
        "speed-plan",
        help="speed plan per 50 m of an evaluated trip → results/<trip>/speed_plan_50m.csv",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--return-trip", action="store_true", help="the B→A trip (results/return/)")
    p.add_argument("--stochastic", action="store_true", help="the sampled-actions trip")
    p.add_argument("--bin", type=float, default=50.0, help="stretch length in metres (default 50)")
    p.add_argument("--xlsx", action="store_true", help="both trips into one Excel workbook in results/")
    p.set_defaults(run=run)


def run(args: argparse.Namespace) -> int:
    from erl.analysis.speed_plan.plan import write_csv

    try:
        if args.xlsx:
            from erl.analysis.speed_plan.xlsx_export import write_xlsx

            write_xlsx(args.stochastic, args.bin)
        else:
            write_csv("return" if args.return_trip else "forward", args.stochastic, args.bin)
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from None
    return 0
