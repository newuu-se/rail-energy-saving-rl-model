"""Rescoring a stored trip at any reward weights, and the statistics the tests use."""

import numpy as np

from erl.analysis.reward_theory.recorder import BEHIND, CHANGE, ENERGY, LATE, OVERSPEED
from erl.config.reward import WEIGHTS, RewardWeights


def discounted_sums(rows: np.ndarray, g: float) -> dict:
    """The reward's ingredients summed with decision k weighted by g**k."""
    w = g ** np.arange(len(rows))
    late = np.flatnonzero(rows[:, LATE] > 0)
    return {
        "E": float(w @ rows[:, ENERGY]),
        "B": float(w @ rows[:, BEHIND]),
        "OS": float(w @ rows[:, OVERSPEED]),
        "L": float(w @ rows[:, LATE]),
        # LATE_PENALTY falls in the decision holding the first late second
        "late_once": float(w[late[0]]) if late.size else 0.0,
        "D": float(w @ rows[:, CHANGE]),
        "term_w": float(w[-1]),  # the arrival bonus / timeout penalty decision
    }


def score(rec: dict, w: RewardWeights = WEIGHTS, view: str = "gd") -> float:
    """A stored trip's episode reward at weights w; view "g1" undiscounted, "gd" at
    DISCOUNT per decision (the return PPO maximises)."""
    s = rec["sums"][view]
    terminal = {
        "on_time": w.arrival + w.on_time,
        "late": w.arrival,
        "timeout": -w.timeout,
    }[rec["end"]]
    return (
        -w.energy * s["E"]
        - w.pace * s["B"]
        - w.overspeed * s["OS"]
        - w.late * s["L"]
        - w.late_penalty * s["late_once"]
        - w.smooth * s["D"]
        + s["term_w"] * terminal
    )


def ranks(x: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged (means above 1.00 share one mean-action trip)."""
    r = np.empty(len(x))
    r[np.argsort(x, kind="mergesort")] = np.arange(len(x))
    for v in np.unique(x):
        r[x == v] = r[x == v].mean()
    return r


def paired(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Mean and standard error of the paired differences a - b (same seeds)."""
    d = a - b
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
