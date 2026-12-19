"""compare-driver: NeTrainSim's own driver against the trained RL policies.

Runs NeTrainSim's normal mode once and puts its trip next to the RL policy of this
repo and of every other ERL copy next to it (results/<trip>/ of each, from evaluate).
Writes $NETRAINSIM_OUTPUT_DIR/driver_<trip>_trajectory.csv, results/<trip>/
compare_driver.json and the charts results/<trip>/plots/compare_speed.png and
compare_energy.png.
"""

import argparse
import os
import sys


def add_parser(sub) -> None:
    p = sub.add_parser(
        "compare-driver",
        help="NeTrainSim's own driver vs the RL policies (charts + JSON)",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--return-trip", action="store_true")
    p.add_argument(
        "--mean",
        "--argmax",  # the discrete copies' name for the deterministic run
        dest="mean",
        action="store_true",
        help="use the RL runs with the policy's mean action instead of sampled",
    )
    p.set_defaults(run=run)


def run(args: argparse.Namespace) -> int:
    from erl.analysis import driver_comparison as dc
    from erl.config.external import DRIVER_FILES, SIMULATOR_BIN, SIMULATOR_OUTPUT_DIR
    from erl.config.paths import WORK_DIR, results_dir
    from erl.config.schedule import DEADLINE_STEPS
    from erl.plotting.driver_figures import fig_compare_energy, fig_compare_speed
    from erl.plotting.style import TRIP_NAMES, assign_colors
    from erl.simulator.driver import load_trajectory, run_driver

    trip = "return" if args.return_trip else "forward"
    deadline = DEADLINE_STEPS[trip]
    runs = dc.load_runs(trip, args.mean)
    if not runs:
        flags = ("" if args.mean else " --stochastic") + (" --return-trip" if args.return_trip else "")
        sys.exit(f"No RL profile for this trip; run: python main.py evaluate{flags}")
    assign_colors(runs)
    files = DRIVER_FILES[trip]
    outdir = SIMULATOR_OUTPUT_DIR or os.path.join(results_dir(trip), "netrainsim")
    driver = load_trajectory(
        run_driver(SIMULATOR_BIN, files["nodes"], files["links"], files["trains"], outdir, f"driver_{trip}")
    )

    table = {dc.DRIVER_NAME: dc.totals(driver, deadline)}
    for r in runs:
        table[r["label"]] = dc.totals(r, deadline)
    os.makedirs(results_dir(trip), exist_ok=True)
    dc.write_comparison(os.path.join(results_dir(trip), "compare_driver.json"), trip, deadline, table)

    print(f"{TRIP_NAMES[trip]}, deadline {deadline:,} s")
    print(f"NeTrainSim driver route: {files['links']}")
    print(f"{'':<34}{'trip time':>12}{'consumed':>14}{'regen*':>9}{'net*':>9}")
    for name, t in table.items():
        print(
            f"{name:<34}{t['trip_time_s']:>10,} s{t['energy_consumed_kwh']:>10,.1f} kWh"
            f"{t['energy_regenerated_kwh']:>9.1f}{t['energy_net_kwh']:>9.1f}"
        )
    print("* reported only, not used by the RL")

    label = dc.driver_label(trip)
    speed_png = fig_compare_speed(trip, driver, label, runs, dc.real_life_speed(trip))
    energy_png = fig_compare_energy(trip, driver, label, runs, table, deadline)
    print(
        f"\ncharts: {os.path.relpath(speed_png, WORK_DIR)}, {os.path.relpath(energy_png, WORK_DIR)} (+ .pdf)"
    )
    return 0
