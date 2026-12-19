"""The pace schedule: where the train should be after each second of the trip.

A straight line from 0 m at departure to the end of the route at the deadline assumes
the same average speed everywhere. On a trip that starts slow (the return: 20 km of
40 km/h limits and 6 stations) every on-time plan falls kilometres behind that line,
so the pace penalty pushed the policy to drive faster than it needs to (2026-11-19:
the reward preferred 95 % on the return instead of the cheapest on-time 74 %). The
schedule therefore has the route's own shape: the full-speed trip (100 % of every
speed limit, stopping at every station), slowed down evenly so it arrives exactly at
the deadline. It is measured once per trip in each process, from the route files in
use, so it always matches them.
"""

import numpy as np

from erl.simulator.process import SimulatorProcess


def measure_pace_schedule(
    sim: SimulatorProcess, deadline_s: int, max_steps: int, route_length_m: float, trip: str
) -> np.ndarray:
    """Schedule position (m) after each second 0..deadline_s.

    One full-speed trip, driven like an episode: the same coast bootstrap as reset(),
    then 100 % of the speed limit every second, always as {"target_frac": 1.0}
    ("target" semantics, whatever TARGET_SEMANTICS is). Under "floor" an a = 1 episode
    coasts whenever it is above the limit + FLOOR_BAND_MPS and took 6,095 s forward
    against this 6,073 s (2026-11-28). With RL_W_PACE=0 the schedule only feeds
    behind_frac in the observation. sim is started here and closed at the end."""
    sim.start()
    try:
        state = sim.send({"coast": True})
        positions = [0.0, float(state["position_m"])]
        while not (bool(state["terminated"]) or positions[-1] >= route_length_m):
            if len(positions) > max_steps:
                raise RuntimeError(
                    f"Pace schedule: the full-speed {trip} trip did not arrive within {max_steps:,} s."
                )
            state = sim.send({"target_frac": 1.0})
            positions.append(float(state["position_m"]))
    finally:
        sim.close()
    full_s = len(positions) - 1  # seconds the full-speed trip takes
    stretched = np.arange(deadline_s + 1) * full_s / deadline_s
    schedule = np.interp(stretched, np.arange(full_s + 1), positions)
    print(
        f"pace schedule ({trip}): the {full_s:,} s full-speed trip "
        f"stretched to the {deadline_s:,} s deadline",
        flush=True,
    )
    return schedule


def behind_fraction(schedule: np.ndarray, step: int, position_m: float, route_length_m: float) -> float:
    """How far the train is behind the pace schedule at `step`, as a fraction of the
    route (0 when on or ahead of it). Past the deadline the schedule is at the end of
    the route."""
    target_m = float(schedule[step]) if step < len(schedule) else route_length_m
    return max(0.0, target_m - position_m) / route_length_m
