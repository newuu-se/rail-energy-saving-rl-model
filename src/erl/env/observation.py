"""The observation: 19 floats, each normalized to roughly [-1, 1] or [0, 1].

    [speed, position, grade, curvature, energy, speed_limit,
     time_frac, behind_frac, acceleration,
     notch (the notch the simulator chose last step, / notch_max),
     grade_ahead x3 (mean over the next 0.5/1/2 km),
     speed_limit_min_ahead x3 (lowest limit over the next 0.5/1/2 km),
     next_stop (distance to the next station or the end of the trip, / 10 km, at most 1),
     previous target (fraction of the limit, 0 for coast), previous action was coast]

time_frac and behind_frac make the schedule visible: the pace and lateness terms of
the reward depend on the step counter, so without a time feature the reward would be
a function of state the agent cannot observe (non-Markov). The previous action is
observed for the same reason: the smoothness penalty depends on it. energy is the
energy consumed in the last step (never negative).
"""

import numpy as np
from gymnasium.spaces import Box

from erl.route.links import Route

N_FEATURES = 19

OBSERVATION_SPACE = Box(
    low=np.array(
        [0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0] + [-1.0] * 3 + [0.0] * 3 + [0.0] + [0.0] * 2,
        dtype=np.float32,
    ),
    high=np.array(
        [2.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 1.0] + [1.0] * 3 + [2.0] * 3 + [1.0] + [1.0] * 2,
        dtype=np.float32,
    ),
)

# Normalisation denominators. Recheck them whenever the physics or the data change.
# Speed: the route's highest limit / 0.95 (the obs tops out at 0.95; kept for continuity).
SPEED_HEADROOM = 0.95
# Per-step energy cap in kWh. Measured max on clean data = 1.393 kWh/s (constant notch
# 8, acceleration transient; steady full power ≈ 1.1). Was 0.25 (stale), which clipped
# any heavy power draw to the same obs value.
ENERGY_MAX_KWH = 1.5
MAXSPEED_MAX_MPS = 22.22  # route speed-limit max in m/s (80 km/h)
TIME_MAX = 2.0  # time_frac cap: MAX_STEPS = 2 x DEADLINE_STEPS for each trip
ACC_MAX_MPS2 = 2.0  # NeTrainSim's jerk limit keeps |acceleration| <= 2 per step
# Farther than this, the next station only needs to read as "far": coasting before a
# stop pays off over the last few km (the gaps between stations are 1.5-6.2 km)
NEXT_STOP_MAX_M = 10_000.0


def build_observation(
    state: dict,
    step_energy_kwh: float,
    time_frac: float,
    behind_frac: float,
    prev_action: float | None,
    route: Route,
) -> np.ndarray:
    """The observation for a simulator state.

    time_frac: elapsed time as a fraction of the trip's deadline (> 1 = late).
    behind_frac: how far (fraction of the route) the train lags the pace schedule.
    prev_action: the previous effective target, None before the first decision.
    The grade is normalised by the route's steepest link (real_data: 8.49 %, link 853;
    at the old 4.5 the four steepest links all clipped to 1.0)."""
    speed_max = route.max_speed_limit_mps / SPEED_HEADROOM
    grade_max = route.max_abs_grade_pct
    # Look-ahead along the path (the simulator reports 0.5/1/2 km windows): what is
    # coming decides whether coasting or holding speed pays off.
    grade_ahead = [float(g) / grade_max for g in state["grade_ahead_perc"]]
    limit_ahead = [float(v) / MAXSPEED_MAX_MPS for v in state["speed_limit_min_ahead_mps"]]
    # Distance to the next station (or the end of the trip). The simulator stops the
    # train there whatever the action, so seeing it coming lets the policy coast into a
    # stop instead of braking from full speed.
    next_stop = [min(float(state["next_stop_m"]), NEXT_STOP_MAX_M) / NEXT_STOP_MAX_M]
    # The previous action as two numbers: its target a (0 for coast and before the
    # first decision) and a coast flag (so "coast" and "no decision yet" differ).
    prev = [0.0, 0.0]
    if prev_action is not None:
        prev = [prev_action, float(prev_action == 0.0)]
    obs = np.concatenate(
        [
            [
                float(state["speed_mps"]) / speed_max,
                float(state["position_m"]) / route.length_m,
                float(state["grade_perc"]) / grade_max,
                float(state["curvature_perc"]),
                step_energy_kwh / ENERGY_MAX_KWH,
                float(state["speed_limit_mps"]) / MAXSPEED_MAX_MPS,
                min(time_frac, TIME_MAX),
                behind_frac,
                float(state["acceleration_mps2"]) / ACC_MAX_MPS2,
                # the notch the simulator picked for this speed (not chosen by the
                # agent): shows how hard the train is pulling
                float(state["notch"]) / max(1.0, float(state["notch_max"])),
            ],
            grade_ahead,
            limit_ahead,
            next_stop,
            prev,
        ]
    ).astype(np.float32)
    return np.clip(obs, OBSERVATION_SPACE.low, OBSERVATION_SPACE.high)
