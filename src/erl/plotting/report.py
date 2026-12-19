"""Every chart of both trips, and the comparison table of every ERL copy.

Training (the training log: logs/train_run_*.log, logs/train_return_*.log):
  training_reward             test reward per epoch
  training_energy             energy consumed per trip (test trips), per epoch
  training_time               trip time per epoch, against the deadline
  training_arrivals           share of test trips that reached the end

The policy against constant targets (results/<trip>/baselines.json + eval summary):
  energy_vs_time              every constant target as a point, the RL policy on top

One evaluated trip (results/<trip>/action_profile[_stochastic].csv):
  speed                       train speed and speed limit along the route
  actions                     the target the agent chose along the route (or coast)
  action_share                how much of the trip time coast and each 10-point band
                              of targets (10-20 %, ..., 90-100 % of the limit) were used
  notch                       the notch the simulator chose along the route
  elevation                   route height profile, from the grade
  energy_cumulative           energy consumed along the route
  energy_per_km               energy consumed in each kilometre

Every ERL copy together (results/<trip>/ of this repo and of each ../ERL-* copy):
  ../comparison/comparison_table  trip time and energy of the NeTrainSim driver, each
                              copy's RL policy and the best on-time constant target,
                              forward trip only, deterministic and sampled actions

Energy is always energy CONSUMED (what the RL optimises). A chart whose input is
missing is skipped with the command that makes it.
"""

import os
from collections.abc import Callable

from erl.analysis.result_files import load_baselines, load_profile, semantics_of
from erl.analysis.training_log import load_training
from erl.config.control import TARGET_SEMANTICS
from erl.config.paths import WORK_DIR
from erl.config.schedule import TRIPS
from erl.plotting import training_figures as tf
from erl.plotting import trip_figures as pf
from erl.plotting.comparison_table import write_comparison_table
from erl.plotting.style import TRIP_NAMES


def commands_for(trip: str) -> tuple[str, str, str]:
    """The commands that make a trip's inputs: (train, evaluate, baselines)."""
    flag = " --return-trip" if trip == "return" else ""
    log = "train_return" if trip == "return" else "train_run"
    return (
        f"python main.py train{flag} 2>&1 | tee logs/{log}_<time>.log",
        f"python main.py evaluate --stochastic{flag}",
        f"python main.py baselines{flag}",
    )


def plot_trip(trip: str, log: str | None) -> tuple[int, int]:
    """Every chart of one trip; returns (charts written, charts tried)."""
    train_cmd, eval_cmd, baselines_cmd = commands_for(trip)
    train = load_training(trip, log)
    baselines = load_baselines(trip)
    profile = load_profile(trip)
    if profile and profile[1] and semantics_of(profile[1]) != TARGET_SEMANTICS:
        print(
            f"    the evaluated trip ran under '{semantics_of(profile[1])}' target "
            f"semantics, this copy runs '{TARGET_SEMANTICS}': no constant-target "
            f"frontier drawn; re-run {eval_cmd}"
        )
        baselines = None  # never one semantics' RL point on the other's frontier
    # (chart name, function, its inputs, the command that makes the inputs)
    charts: list[tuple[str, Callable[..., str | None], tuple, str]] = [
        ("training_reward", tf.fig_training_reward, (train,), train_cmd),
        ("training_energy", tf.fig_training_energy, (train, baselines), train_cmd),
        ("training_time", tf.fig_training_time, (train,), train_cmd),
        ("training_arrivals", tf.fig_training_arrivals, (train,), train_cmd),
        ("energy_vs_time", pf.fig_energy_vs_time, (baselines, profile), baselines_cmd),
        ("speed", pf.fig_speed, (profile,), eval_cmd),
        ("actions", pf.fig_actions, (profile,), eval_cmd),
        ("action_share", pf.fig_action_share, (profile,), eval_cmd),
        ("notch", pf.fig_notch, (profile,), eval_cmd),
        ("elevation", pf.fig_elevation, (profile,), eval_cmd),
        ("energy_cumulative", pf.fig_energy_cumulative, (profile,), eval_cmd),
        ("energy_per_km", pf.fig_energy_per_km, (profile,), eval_cmd),
    ]
    print(f"{TRIP_NAMES[trip]}" + (f"  (log: {train['log']})" if train else ""))
    made = 0
    for name, make, inputs, howto in charts:
        out = make(trip, *inputs)
        if out:
            made += 1
            print(f"  ✓ {trip}/plots/{name}.png (+ .pdf)")
        else:
            print(f"  – {trip}/plots/{name}: no data, run: {howto}")
    print()
    return made, len(charts)


def plot_all(log: str | None = None, return_log: str | None = None) -> None:
    print("writing charts to results/<trip>/plots/\n")
    made = total = 0
    for trip in TRIPS:
        m, t = plot_trip(trip, return_log if trip == "return" else log)
        made, total = made + m, total + t
    print(f"{made}/{total} charts written.")

    table = write_comparison_table()
    if table:
        print(f"comparison table of every ERL copy: {os.path.relpath(table, WORK_DIR)} (+ .pdf, .csv)")
    else:
        print(
            "comparison table: no ERL copy has an evaluated run yet, run: "
            "python main.py evaluate --stochastic"
        )
