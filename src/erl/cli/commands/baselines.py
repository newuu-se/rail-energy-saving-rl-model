"""baselines: measure the constant-target energy/time frontier → results/<trip>/baselines.json.

Targets are given in % of the limit, 10 to 100 (decimals allowed, e.g. 72.5; below 10 %
the env coasts). The default measures every 10 % up to 100 %; targets below about 45 %
do not reach the terminus within MAX_STEPS. Re-run after any physics or data change.

    python main.py baselines                       # A→B trip, 10, 20, ..., 100
    python main.py baselines --return-trip         # B→A trip
    python main.py baselines 85 86 87 88 89        # a few targets near the deadline
"""

import argparse
import os


def add_parser(sub) -> None:
    from erl.evaluation.baselines import DEFAULT_TARGETS

    p = sub.add_parser(
        "baselines",
        help="measure the constant-target frontier → results/<trip>/baselines.json",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--return-trip", action="store_true", help="measure the B→A return trip")
    p.add_argument(
        "targets",
        nargs="*",
        type=float,
        default=DEFAULT_TARGETS,
        help="target speeds in %% of the limit (e.g. 72.5); above 0 means 10 to 100",
    )
    p.set_defaults(run=run, parser=p)


def run(args: argparse.Namespace) -> int:
    from erl.config.control import TARGET_SEMANTICS
    from erl.config.paths import WORK_DIR
    from erl.env.actions import action_for_percent, action_label
    from erl.evaluation.baselines import baseline_record, run_constant_action, write_baselines
    from erl.route.trips import trains_file_for

    if any(p == 0 for p in args.targets):
        args.parser.error("0 % is coast, which never leaves the start: give targets above 0")
    try:
        actions = [action_for_percent(p) for p in args.targets]
    except ValueError as e:
        args.parser.error(str(e))

    trip = "return" if args.return_trip else "forward"
    trains_file = trains_file_for(trip)
    print(
        f"trip: {'B→A return' if args.return_trip else 'A→B forward'}  "
        f"({os.path.basename(trains_file)}), target semantics: {TARGET_SEMANTICS}"
    )
    # consumed is what the RL uses; regenerated and net (*) are reported only
    print(
        f"{'target':>6}  {'steps(s)':>9}  {'consumed(kWh)':>13}  {'regen*':>7}  "
        f"{'net*':>7}  {'maxE/step':>9}  {'arrived':>7}"
    )
    records = []
    for a in sorted(actions):
        t = run_constant_action(a, trains_file)
        records.append(baseline_record(a, t))
        print(
            f"{action_label(a):>6}  {t.steps:>9,}  {t.energy_kwh:>13.2f}  {t.regenerated_kwh:>7.2f}  "
            f"{t.net_kwh:>7.2f}  {t.max_step_energy_kwh:>9.3f}  {t.arrived!s:>7}"
        )
    out = write_baselines(trip, trains_file, records)
    print(f"\nwrote {os.path.relpath(out, WORK_DIR)}  — the plots read this directly (no manual copy step)")
    return 0
