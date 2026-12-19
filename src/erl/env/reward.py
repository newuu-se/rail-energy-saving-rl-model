"""The reward of one simulated second, and the smoothness charge of one decision.

The terms and their weights are described in erl.config.reward. Energy is energy
CONSUMED: regenerated energy is never credited."""

from dataclasses import dataclass

from erl.config.reward import RewardWeights
from erl.env.actions import target_change


@dataclass(frozen=True)
class SecondReward:
    """One second's reward and its terms (each signed as it enters the reward)."""

    r_energy: float
    r_pace: float
    r_overspeed: float
    r_late: float
    r_terminal: float
    reward: float


def second_reward(
    weights: RewardWeights,
    energy_kwh: float,
    behind_frac: float,
    speed_mps: float,
    speed_limit_mps: float,
    late_s: int,
    arrived: bool,
    timeout: bool,
) -> SecondReward:
    """The reward of one simulated second.

    late_s: seconds past the deadline at the end of this second (<= 0 when on time).
    Lateness costs LATE_PENALTY the second the train becomes late, then W_LATE for
    every second until it arrives (this second included)."""
    # Per-step pace penalty: zero when on/ahead of the pace schedule, so the agent
    # coasts freely where it has slack; lagging is penalized immediately.
    pace_penalty = weights.pace * behind_frac
    # Over-speed penalty: safety net only (the sim hard-caps speed at the limit).
    overspeed_penalty = weights.overspeed * max(0.0, speed_mps - speed_limit_mps)
    late_penalty = 0.0
    if late_s > 0:
        late_penalty = weights.late + (weights.late_penalty if late_s == 1 else 0.0)

    reward = -weights.energy * energy_kwh - pace_penalty - overspeed_penalty - late_penalty
    terminal = 0.0
    if arrived:
        terminal = weights.arrival + (weights.on_time if late_s <= 0 else 0.0)
        reward += terminal
    elif timeout:
        terminal = -weights.timeout
        reward -= weights.timeout
    return SecondReward(
        r_energy=-weights.energy * energy_kwh,
        r_pace=-pace_penalty,
        r_overspeed=-overspeed_penalty,
        r_late=-late_penalty,
        r_terminal=terminal,
        reward=reward,
    )


def smoothness_penalty(weights: RewardWeights, action: float, prev_action: float | None) -> float:
    """The once-per-decision charge for changing the target: W_SMOOTH per 10 points of
    the limit. 0 on the first decision of an episode (nothing to compare against)."""
    if prev_action is None:
        return 0.0
    return weights.smooth * target_change(action, prev_action)
