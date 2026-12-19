"""The action: one number a in [0, 1], the target speed as a fraction of the current
speed limit, re-read every simulator second so the target follows the limit.

a < COAST_BELOW coasts (zero traction), sent as {"coast": true}: the simulator
service-brakes toward any target below the current speed (cap = max(target, v -
decel·dt), simulator.cpp), so 0 < a < 0.1 would brake toward a crawl, which the
discrete copies (lowest target 10 %) never did. The action set is therefore coast plus
10-100 % of the limit. The policy's Gaussian output is clipped to [0, 1]; at its
starting noise (SIGMA_INIT_A) sampling almost never reaches coast from a mean above
it: the mean has to move there.
"""

import numpy as np
from gymnasium.spaces import Box

ACTION_LOW, ACTION_HIGH = 0.0, 1.0
COAST_BELOW = 0.1  # the discrete copies' lowest target; 0.10 itself is a target

# one number: the target as a fraction of the limit, 0 = coast
ACTION_SPACE = Box(low=ACTION_LOW, high=ACTION_HIGH, shape=(1,), dtype=np.float32)


def action_value(action) -> float:
    """The action as a plain float: accepts a float or the policy's 1-element array.
    Rejects anything outside [0, 1] instead of silently clipping it, so a scaling
    mistake upstream shows up at once."""
    arr = np.asarray(action, dtype=np.float64)
    if arr.size != 1:
        raise ValueError(f"Expected one action value, got shape {arr.shape}")
    a = float(arr.reshape(-1)[0])
    if not np.isfinite(a) or a < ACTION_LOW or a > ACTION_HIGH:
        raise ValueError(f"Action must be in [{ACTION_LOW}, {ACTION_HIGH}], got {a}")
    return a


def effective_target(action) -> float:
    """The target the train actually gets: 0.0 (coast) for a < COAST_BELOW, else a.
    Idempotent, so applying it twice is harmless."""
    a = action_value(action)
    return 0.0 if a < COAST_BELOW else a


def action_command(action) -> dict:
    """The simulator command for an action: coast below 0.1, otherwise hold a × limit."""
    a = effective_target(action)
    return {"coast": True} if a == 0.0 else {"target_frac": a}


def action_label(action) -> str:
    """Short label for logs and plots: 'coast' or e.g. '73.4%'."""
    a = effective_target(action)
    return "coast" if a == 0.0 else f"{100 * a:.1f}%"


def action_for_percent(percent: float) -> float:
    """The action for a target given in % of the limit, e.g. 70 → 0.7 (0 → coast).
    Accepts 0 or 10-100: anything in between would coast (COAST_BELOW)."""
    if not (percent == 0 or 100 * COAST_BELOW <= percent <= 100):
        raise ValueError(f"Target must be 0 (coast) or 10-100 % of the limit, got {percent}")
    return percent / 100


def target_change(a, b) -> float:
    """How far apart two actions are, in 10-point steps of the limit, after the coast
    dead zone (effective_target). Coast is a = 0, so coast → 75 % counts as 7.5 steps."""
    return abs(effective_target(a) - effective_target(b)) / 0.1
