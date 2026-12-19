"""evaluate: drive one full trip with a trained policy and save it second by second.

Writes results/forward/ (the return trip: results/return/):
  action_profile[_stochastic].csv   one row per simulated second (erl.evaluation.episode)
  eval_summary[_stochastic].json    trip totals (time, energy, arrival, deadline, reward,
                                    coasting, seconds per 10-point target band)
"""

import argparse
import csv
import json
import os

from erl.cli.commands._common import add_return_trip, trip_of_args


def add_parser(sub) -> None:
    p = sub.add_parser(
        "evaluate",
        help="drive one trip with a trained policy → results/<trip>/",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--checkpoint",
        default=None,
        help="path to a .pth checkpoint (default: best/final/latest in checkpoints/, or "
        "checkpoints/return/ with --return-trip)",
    )
    p.add_argument(
        "--stochastic", action="store_true", help="sample actions from the policy instead of its mean"
    )
    p.add_argument("--seed", type=int, default=None, help="seed for --stochastic sampling")
    add_return_trip(p, "evaluate the B→A return trip (checkpoints/return/, results/return/)")
    p.set_defaults(run=run)


def print_summary(summary: dict, rows: int, csv_path: str, json_path: str) -> None:
    status = "ARRIVED" if summary["arrived"] else "TIMEOUT"
    on_time = "on time" if summary["on_time"] else f"{summary['late_s']:,} s late"
    t = summary["target_pct_not_coasting"]
    target = (
        f"  target otherwise   : mean {t['mean']:.1f} %, min {t['min']:.1f} %, "
        f"max {t['max']:.1f} % of the limit\n"
        if t
        else ""
    )
    print(
        f"\n[{status}] {summary['trip_time_s']:,} s ({on_time}, deadline {summary['deadline_s']:,} s), "
        f"{summary['decisions']} decisions\n"
        f"  energy consumed    : {summary['energy_consumed_kwh']:>9.2f} kWh   (used by the RL)\n"
        f"  energy regenerated : {summary['energy_regenerated_kwh']:>9.2f} kWh   (reported only)\n"
        f"  net energy         : {summary['energy_net_kwh']:>9.2f} kWh   (reported only)\n"
        f"  coasting           : {summary['seconds_coasting']:>9,} s"
        f"  ({summary['seconds_coasting_floor_rule']:,} s of them by the floor rule)\n"
        f"{target}"
        f"\nPer-second profile → {os.path.relpath(csv_path)}  ({rows:,} rows)\n"
        f"Trip summary       → {os.path.relpath(json_path)}"
    )


def run(args: argparse.Namespace) -> int:
    import torch

    from erl.agent.checkpoints import checkpoint_semantics, find_latest_checkpoint, load_policy
    from erl.config.paths import checkpoint_dir, results_dir
    from erl.evaluation.episode import CSV_FIELDS, run_episode
    from erl.route.trips import trains_file_for

    if args.seed is not None:
        torch.manual_seed(args.seed)
    trip = trip_of_args(args)
    checkpoint = args.checkpoint or find_latest_checkpoint(checkpoint_dir(trip))
    print(
        f"Trip: {'B→A return' if args.return_trip else 'A→B forward'}  "
        f"({'sampled' if args.stochastic else 'mean'} actions)"
    )
    policy = load_policy(checkpoint)
    rows, summary = run_episode(policy, trains_file_for(trip), args.stochastic)
    summary["checkpoint"] = os.path.relpath(checkpoint)
    # target_semantics is what this trip ran under; this is what the policy learned under
    summary["trained_target_semantics"] = checkpoint_semantics(checkpoint)

    # the plots look for exactly these names
    suffix = "_stochastic" if args.stochastic else ""
    output_dir = results_dir(trip)
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, f"action_profile{suffix}.csv")
    json_path = os.path.join(output_dir, f"eval_summary{suffix}.json")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print_summary(summary, len(rows), csv_path, json_path)
    return 0
