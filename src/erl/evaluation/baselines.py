"""The constant-target energy/time frontier on the current physics and data.

A constant-target policy holds one action for the whole trip, e.g. 70 % of the speed
limit everywhere (a = 0.7). Coasting alone (a = 0) never leaves the start, so it is
not measured. The frontier is the reference every result is compared against, so it
must be re-measured whenever the simulator or the route data changes. It is written to
results/<trip>/baselines.json, which the plots read directly: nothing is copy-pasted,
so they can never silently disagree with the measurement.
"""

import json
import os
from dataclasses import dataclass

from erl.config.control import TARGET_SEMANTICS
from erl.config.external import LINKS_FILE, TRAINS_FILE
from erl.config.paths import results_dir
from erl.env.netrainsim_env import NeTrainSimEnv

DEFAULT_TARGETS = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]  # % of the limit

PHYSICS_NOTE = (
    "newuu-se/NeTrainSim main + speed control: Grebenyuk (1987) rolling/air "
    "resistance + grade + curve resistance 700/R N/kN (curvature in % = 100/R); "
    "regenerative braking simulated but not credited: energy_kwh is energy "
    "consumed, regenerated/net are reported only"
)


@dataclass(frozen=True)
class ConstantTrip:
    """One trip at a constant target. energy is energy consumed (what the RL
    optimises); regenerated and net energy are reported only."""

    steps: int
    energy_kwh: float
    regenerated_kwh: float
    net_kwh: float
    max_step_energy_kwh: float
    arrived: bool


def run_constant_action(action: float, trains_file: str = TRAINS_FILE) -> ConstantTrip:
    env = NeTrainSimEnv(trains_file=trains_file)
    env.reset()
    terminated = truncated = False
    max_step_energy = 0.0
    while not (terminated or truncated):
        _, _, terminated, truncated, _ = env.step(action)
        max_step_energy = max(max_step_energy, env.last_step_energy_kwh)
    trip = ConstantTrip(
        steps=env.step_count,
        energy_kwh=env.energy_consumed_kwh,
        regenerated_kwh=float(env.last_state["energy_regenerated_kwh_cum"]),
        net_kwh=float(env.last_state["energy_net_kwh_cum"]),
        max_step_energy_kwh=max_step_energy,
        arrived=env.arrived,  # terminated is also True at the timeout
    )
    env.close()
    return trip


def baseline_record(action: float, trip: ConstantTrip) -> dict:
    """One record of baselines.json."""
    return {
        "action": action,  # the constant action: target as a fraction of the limit
        "target_frac": action,
        "steps": trip.steps,
        "energy_kwh": round(trip.energy_kwh, 2),  # consumed
        # reported only, not used by the RL or the plots
        "energy_regenerated_kwh": round(trip.regenerated_kwh, 2),
        "energy_net_kwh": round(trip.net_kwh, 2),
        "max_step_energy_kwh": round(trip.max_step_energy_kwh, 3),
        "arrived": bool(trip.arrived),
    }


def baselines_path(trip: str) -> str:
    """Canonical location of the measured frontier for a trip."""
    return os.path.join(results_dir(trip), "baselines.json")


def write_baselines(trip: str, trains_file: str, records: list[dict]) -> str:
    """Write results/<trip>/baselines.json; return its path."""
    os.makedirs(results_dir(trip), exist_ok=True)
    payload = {
        "trip": trip,
        "trains_file": os.path.basename(trains_file),
        "links_file": os.path.basename(LINKS_FILE),
        # compare a trained policy only with baselines measured under the same semantics
        "target_semantics": TARGET_SEMANTICS,
        "physics": PHYSICS_NOTE,
        "records": records,
    }
    out = baselines_path(trip)
    with open(out, "w") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    return out
