"""The optional training trace (RL_TRACE_DIR): one CSV per training/test episode.

One row per 15-s decision, the RL step the advantages are computed on, with each
reward term in its own column, so the rows sum to the episode reward. Measured: about
72 kB per on-time forward episode (420 rows); a per-second layout was 2.5-3.7 MB.
Files: <RL_TRACE_DIR>/<trip>/<tag>_<stamp>_pid<pid>_ep<n>_<outcome>_<kWh>kWh.csv
"""

import csv
import os
import time

from erl.env.reward import SecondReward

# at import, so per process: each vector-env worker imports this module itself
TRACE_STAMP = time.strftime("%Y%m%d-%H%M%S")
TRACE_TERMS = ("energy_kwh", "r_energy", "r_pace", "r_overspeed", "r_late", "r_terminal")
TRACE_FIELDS = [
    "decision",
    "time_s",
    "position_m",
    "speed_mps",
    "speed_limit_mps",
    "a_policy",  # the action as the policy sent it
    "target",  # the effective target (effective_target), 0 = coast
    "coasting",  # the simulator's coasting flag in the decision's last second, 0/1
    "coast_s",  # seconds of the decision the simulator coasted (the floor rule mixes)
    "behind_frac",
    *TRACE_TERMS,
    "r_smooth",
    "reward",  # the decision's reward: r_energy + ... + r_terminal + r_smooth
]


class DecisionTrace:
    """The reward terms of the current decision and the episode's rows so far."""

    def __init__(self) -> None:
        self.rows: list[dict] = []
        self.terms: dict[str, float] = dict.fromkeys(TRACE_TERMS, 0.0)
        self.coast_s = 0  # seconds of the current decision sent as coast

    def start_decision(self) -> None:
        self.terms = dict.fromkeys(TRACE_TERMS, 0.0)
        self.coast_s = 0

    def add_second(self, energy_kwh: float, terms: SecondReward, coasted: bool) -> None:
        t = self.terms
        t["energy_kwh"] += energy_kwh
        t["r_energy"] += terms.r_energy
        t["r_pace"] += terms.r_pace
        t["r_overspeed"] += terms.r_overspeed
        t["r_late"] += terms.r_late
        t["r_terminal"] += terms.r_terminal
        self.coast_s += coasted

    def end_decision(self, state_columns: dict, r_smooth: float, reward: float) -> None:
        """Keep the decision's row: the state columns, the summed terms, the
        smoothness charge and the decision's whole reward."""
        self.rows.append(
            {
                "decision": len(self.rows) + 1,
                **state_columns,
                "coast_s": self.coast_s,
                **self.terms,
                "r_smooth": r_smooth,
                "reward": reward,
            }
        )


def outcome_of(arrived: bool, step_count: int, deadline_s: int) -> str:
    if not arrived:
        return "timeout"
    return "late" if step_count > deadline_s else "arrived"


def write_trace(
    root: str, trip: str, tag: str, episode: int, outcome: str, energy_kwh: float, rows: list
) -> None:
    """Write one episode's rows. A disk problem only prints a warning, so it can never
    stop training."""
    name = f"{tag}_{TRACE_STAMP}_pid{os.getpid()}_ep{episode:05d}_{outcome}_{energy_kwh:.0f}kWh.csv"
    folder = os.path.join(root, trip)
    try:
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, name), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=TRACE_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    except OSError as exc:
        print(f"warning: training trace not written ({exc})", flush=True)
