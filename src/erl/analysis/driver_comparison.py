"""NeTrainSim's own driver against the trained RL policies on one trip.

The driver runs NeTrainSim's normal mode once (erl.simulator.driver); each RL run is
read from an ERL copy's results/<trip>/ (this repo's and every ../ERL-* copy's).

Driver route: on the FORWARD trip the driver runs on its own route files
(DRIVER_NODE_FILE, DRIVER_LINK_FILE, DRIVER_TRAIN_FILE; the oct-2026 recording) when
set; the return trip always uses the RL route. So on the forward trip the driver's
grades, speed limits and route length can differ from the RL runs'.

Real-life speed: the recorded speed of the real train on the forward trip, read from
REAL_SPEED_LINK_FILE (its speed column), at that file's own distances. Reference only.

Energy: the comparison uses energy CONSUMED, like the RL.
"""

import csv
import json
import os

import numpy as np

from erl.analysis.comparison import sort_runs
from erl.analysis.result_files import erl_copies, semantics_label
from erl.config.external import DRIVER_FILES, LINKS_FILE, REAL_SPEED_LINK_FILE
from erl.route.links import read_links_file

DRIVER_NAME = "NeTrainSim driver"


def driver_route(trip: str) -> str | None:
    """The folder name of the driver's links file on this trip, or None when the driver
    runs on the RL route."""
    links = DRIVER_FILES[trip]["links"]
    if os.path.realpath(links) == os.path.realpath(LINKS_FILE):
        return None
    return os.path.basename(os.path.dirname(links))


def driver_label(trip: str) -> str:
    route = driver_route(trip)
    return DRIVER_NAME + (f" ({route})" if route else "")


def load_run(repo: str, trip: str, mean: bool) -> dict | None:
    """One ERL copy's evaluated trip, or None if it has none for this trip."""
    suffix = "" if mean else "_stochastic"
    d = os.path.join(repo, "results", trip)
    profile = os.path.join(d, f"action_profile{suffix}.csv")
    summary = os.path.join(d, f"eval_summary{suffix}.json")
    if not (os.path.isfile(profile) and os.path.isfile(summary)):
        return None
    with open(summary) as f:
        s = json.load(f)
    with open(profile) as f:
        rows = list(csv.DictReader(f))
    return {
        "n_actions": s.get("n_actions"),  # None: continuous
        "action_space": s.get("action_space"),
        "label": f"RL policy ({s.get('policy', os.path.basename(repo))}"
        # the target semantics when not the simulator's own
        + semantics_label(s)
        + (f", {s.get('actions', 'mean')})" if mean else ")"),
        "time_s": np.array([float(r["time_s"]) for r in rows]),
        "km": np.array([float(r["position_m"]) for r in rows]) / 1000.0,
        "speed": np.array([float(r["speed_mps"]) for r in rows]),
        "consumed": np.array([float(r["energy_consumed_kwh_cum"]) for r in rows]),
        "regenerated": float(rows[-1]["energy_regenerated_kwh_cum"]),
        "arrived": bool(s.get("arrived", True)),
    }


def load_runs(trip: str, mean: bool) -> list[dict]:
    """This repo's run plus every other ERL copy next to it, fewest actions first,
    continuous last."""
    return sort_runs([r for r in (load_run(p, trip, mean) for p in erl_copies()) if r])


def real_life_speed(trip: str, path: str = REAL_SPEED_LINK_FILE):
    """Recorded speed (km/h) per link as a step profile (km, km/h), forward trip only,
    at the file's own distances (no alignment to the simulated route)."""
    if trip != "forward" or not os.path.isfile(path):
        return None
    links = read_links_file(path)
    km = np.concatenate([[0.0], np.cumsum([lk["length_m"] for lk in links])]) / 1000.0
    kmh = np.array([lk["speed_limit_mps"] * 3.6 for lk in links])
    return km, np.append(kmh, kmh[-1])


def totals(d: dict, deadline: int) -> dict:
    """Trip time and energy of a run (driver or RL)."""
    trip_time = int(d["time_s"][-1])
    consumed = float(d["consumed"][-1])
    return {
        "trip_time_s": trip_time,
        "on_time": bool(d.get("arrived", True)) and trip_time <= deadline,
        "energy_consumed_kwh": round(consumed, 2),
        "energy_regenerated_kwh": round(float(d["regenerated"]), 2),  # reported only
        "energy_net_kwh": round(consumed - float(d["regenerated"]), 2),  # reported only
    }


def write_comparison(path: str, trip: str, deadline: int, table: dict) -> None:
    """results/<trip>/compare_driver.json: trip totals of every run."""
    with open(path, "w") as f:
        json.dump(
            {
                "trip": trip,
                "deadline_s": deadline,
                # the driver's route when it is not the RL's (None: the same route)
                "driver_route": driver_route(trip),
                "driver_links_file": DRIVER_FILES[trip]["links"],
                "runs": table,
            },
            f,
            indent=2,
        )
        f.write("\n")
