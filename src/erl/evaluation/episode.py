"""One evaluated trip of a policy, second by second, and its summary."""

import numpy as np
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy

from erl.agent.policy import choose_action
from erl.config.control import TARGET_SEMANTICS
from erl.config.external import TRAINS_FILE
from erl.config.schedule import DEADLINE_STEPS, SCHEDULE_S
from erl.env.actions import action_label
from erl.env.netrainsim_env import NeTrainSimEnv
from erl.route.geometry import load_route_xy

# The per-second profile's columns (results/<trip>/action_profile[_stochastic].csv)
CSV_FIELDS = [
    "time_s",
    "position_m",
    "x_m",
    "y_m",
    "speed_mps",
    "speed_limit_mps",  # the limit the whole train must obey
    "applied_cap_mps",  # the speed the driver followed (target, or the limit when coasting)
    "action",  # the target a as a fraction of the limit, 0 = coast
    "target",  # "coast" or e.g. "73.4%"
    # 1 if the simulator coasted this second: coast chosen (a < 0.1), or a target
    # turned into coast by the floor rule (RL_TARGET_SEMANTICS=floor)
    "coasting",
    "notch",  # chosen by the simulator, not by the agent
    "acceleration_mps2",
    "grade_perc",  # in the direction of travel
    "next_stop_m",  # distance to the next station (or the end), as the agent sees it
    "energy_consumed_kwh_cum",  # used by the RL
    "energy_regenerated_kwh_cum",  # reported only
    "energy_net_kwh_cum",  # reported only
]


def profile_rows(trace: list[dict], reverse: bool) -> list[dict]:
    """The env's per-second trace as profile rows (CSV_FIELDS), with map (x, y).

    The trip's own path length comes from the first second (the train may not use every
    link in the file). On the return trip, position counts from the far end, so it is
    turned into forward chainage before looking up (x, y)."""
    chainage, xs, ys = load_route_xy()
    path_len = float(trace[0]["position_m"]) + float(trace[0]["remaining_dist_m"])
    rows = []
    for s in trace:
        pos = float(s["position_m"])
        chain = path_len - pos if reverse else pos
        rows.append(
            {
                "time_s": s["time_s"],
                "position_m": round(pos, 2),
                "x_m": round(float(np.interp(chain, chainage, xs)), 2),
                "y_m": round(float(np.interp(chain, chainage, ys)), 2),
                "speed_mps": round(float(s["speed_mps"]), 4),
                "speed_limit_mps": round(float(s["speed_limit_mps"]), 4),
                "applied_cap_mps": round(float(s["applied_cap_mps"]), 4),
                "action": round(s["action"], 4),
                "target": action_label(s["action"]),
                "coasting": int(bool(s["coasting"]) or s["action"] == 0.0),
                "notch": int(s["notch"]),
                "acceleration_mps2": round(float(s["acceleration_mps2"]), 4),
                "grade_perc": float(s["grade_perc"]),
                "next_stop_m": round(float(s["next_stop_m"]), 1),
                "energy_consumed_kwh_cum": round(float(s["energy_consumed_kwh_cum"]), 5),
                "energy_regenerated_kwh_cum": round(float(s["energy_regenerated_kwh_cum"]), 5),
                "energy_net_kwh_cum": round(float(s["energy_net_kwh_cum"]), 5),
            }
        )
    return rows


def seconds_per_target_band(rows: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(coasting mask, the target in % over the seconds not coasting, seconds per
    10-point band [10, 20) %, ..., [80, 90) %, [90, 100] % of the limit)."""
    coast = np.array([r["coasting"] == 1 for r in rows])
    target_pct = np.array([100 * r["action"] for r in rows])[~coast]
    band = np.clip(np.round(target_pct, 2) // 10, 1, 9).astype(int) - 1
    return coast, target_pct, np.bincount(band, minlength=9)


def summarize_trip(
    rows: list[dict],
    last_state: dict,
    trip: str,
    arrived: bool,
    stochastic: bool,
    decisions: int,
    reward: float,
) -> dict:
    """The trip totals: time, energy, arrival, deadline, reward, seconds coasting (and
    how many of them the floor rule chose) and per 10-point band of the target over the
    other seconds, and the mean/min/max target while not coasting."""
    trip_time = int(rows[-1]["time_s"])
    deadline = DEADLINE_STEPS[trip]
    coast, target_pct, seconds_per_band = seconds_per_target_band(rows)
    coast_chosen = np.array([r["target"] == "coast" for r in rows])
    return {
        "trip": trip,
        "policy": "continuous",  # the run's name in charts
        "action_space": "continuous",  # a in [0, 1], 0 = coast
        # the mean of the policy's Gaussian, or samples from it
        "actions": "sampled" if stochastic else "mean",
        "target_semantics": TARGET_SEMANTICS,
        "arrived": bool(arrived),
        "trip_time_s": trip_time,
        "schedule_s": SCHEDULE_S[trip],
        "deadline_s": deadline,  # the schedule minus ARRIVAL_MARGIN_S
        "on_time": bool(arrived and trip_time <= deadline),
        "late_s": max(0, trip_time - deadline),
        "distance_m": round(float(last_state["position_m"]), 1),
        "decisions": decisions,
        "energy_consumed_kwh": round(float(last_state["energy_consumed_kwh_cum"]), 3),
        # reported only, never used by the RL
        "energy_regenerated_kwh": round(float(last_state["energy_regenerated_kwh_cum"]), 3),
        "energy_net_kwh": round(float(last_state["energy_net_kwh_cum"]), 3),
        "episode_reward": round(reward, 2),
        "seconds_coasting": int(coast.sum()),
        # of them, seconds the agent chose a target but the floor rule coasted
        "seconds_coasting_floor_rule": int((coast & ~coast_chosen).sum()),
        "seconds_per_target_band": {
            f"{10 * (b + 1)}-{10 * (b + 2)} %": int(n) for b, n in enumerate(seconds_per_band)
        },
        # the target over the seconds not coasting, % of the limit (None: only coasted)
        "target_pct_not_coasting": (
            {
                "mean": round(float(target_pct.mean()), 2),
                "min": round(float(target_pct.min()), 2),
                "max": round(float(target_pct.max()), 2),
            }
            if target_pct.size
            else None
        ),
    }


def run_episode(
    policy: ProbabilisticActorPolicy,
    trains_file: str = TRAINS_FILE,
    stochastic: bool = False,
    verbose: bool = True,
) -> tuple[list[dict], dict]:
    """Drive one full trip. Returns (per-second rows, trip summary). The trip, its
    deadline and the x/y direction follow the trains file (env.trip)."""
    env = NeTrainSimEnv(trains_file=trains_file)
    env.record_trace = True
    obs, _ = env.reset()

    decisions = 0
    terminated = truncated = False
    if verbose:
        print(
            f"{'Decision':>8}  {'Time(s)':>8}  {'Pos(m)':>9}  {'Speed(m/s)':>10}  "
            f"{'Action':>6}  {'Consumed(kWh)':>13}"
        )
    while not (terminated or truncated):
        action = choose_action(policy, obs, stochastic)
        obs, _, terminated, truncated, _ = env.step(action)
        decisions += 1
        if verbose and decisions % 100 == 0:
            s = env.last_state
            print(
                f"{decisions:>8}  {env.step_count:>8}  {float(s['position_m']):>9.0f}  "
                f"{float(s['speed_mps']):>10.2f}  {action_label(action):>6}  "
                f"{env.energy_consumed_kwh:>13.1f}"
            )

    trace, last, reward, arrived = env.trace, env.last_state, env.episode_reward, env.arrived
    env.close()
    rows = profile_rows(trace, reverse=env.trip == "return")
    summary = summarize_trip(rows, last, env.trip, arrived, stochastic, decisions, reward)
    return rows, summary


def eval_policy(
    policy: ProbabilisticActorPolicy, trains_file: str = TRAINS_FILE, stochastic: bool = False
) -> dict:
    """Score a policy programmatically: the trip summary only, no files."""
    _rows, summary = run_episode(policy, trains_file, stochastic, verbose=False)
    return summary
