"""Reward weights (RL_* in .env). The reward itself is computed in erl.env.reward.

Goal: minimize trip energy SUBJECT TO arriving by the deadline.

    r_t = -W_ENERGY*energy_t                 (the objective: kWh consumed this second)
          -W_PACE*max(0, behind_fraction)    (lagging the pace schedule)
          -W_OVERSPEED*overspeed_t           (speed cap; rarely active, the sim caps speed)
          -W_LATE                            (every second past the deadline)
          -LATE_PENALTY                      (once, the second the train becomes late)
    terminal(arrived):  +ARRIVAL_BONUS, plus ON_TIME_BONUS if by the deadline
    terminal(timeout at MAX_STEPS): -TIMEOUT_PENALTY
    plus, once per 15-s decision: -W_SMOOTH * |Δtarget| / 10 % of the limit

Why the pace term exists: with a strong per-step energy reward, a distant terminal
late penalty can't override the immediate gain of the lowest notch over a ~6k-step
episode, so the deterministic policy crawled (greedy mode = notch 1, 820 kWh but
10,700 steps). Since the reward rethink of 2026-11-28 .env sets RL_W_PACE=0: under the
continuous target the pace term never fired (every trip was ahead of the pace schedule)
but it charged the cheapest on-time profiles (slow middle, fast 40 km/h end), so the
deadline is now kept by the late terms alone (LATE_PENALTY + W_LATE, about 7,000
between 1 s early and 1 s late, ON_TIME_BONUS included).

No progress-shaping term: with the near-undiscounted DISCOUNT (0.9999) the arrival
bonus / timeout penalty propagate back across the whole episode. Earlier designs added
a progress reward; under heavier discounting it biased the policy toward finishing
fast (high notch, high energy), and a potential-based variant corrupted the logged
reward through its (1-γ)·Φ accumulation over the long episode.
"""

from dataclasses import dataclass

from erl.config.env_vars import env_float

# per kWh — amplified so the fast→eco energy gap is a strong, learnable gradient (at
# W_ENERGY=1 the eco gain was ~5% of the reward)
W_ENERGY = env_float("RL_W_ENERGY", 3.0)
# per second per fraction of the route BEHIND the pace schedule; zero when on/ahead
W_PACE = env_float("RL_W_PACE", 2.0)
# per (m/s) over the link limit (the sim hard-caps speed)
W_OVERSPEED = env_float("RL_W_OVERSPEED", 1.0)
# per 10 points of target change between consecutive 15-s decisions (target_change):
# 80→90 % costs W_SMOOTH, 80→81 % a tenth of it, coast (a = 0) → 50 % five times it.
# Tuned on notch control: 0.5 (+low entropy) collapsed to a constant notch; 0.15 was
# the middle ground.
W_SMOOTH = env_float("RL_W_SMOOTH", 0.15)
ARRIVAL_BONUS = env_float("RL_W_ARRIVAL_BONUS", 200.0)  # one-shot reward at the terminus
# large enough that giving up is never the best option
TIMEOUT_PENALTY = env_float("RL_W_TIMEOUT_PENALTY", 1500.0)
# Arriving by the deadline earns ON_TIME_BONUS; arriving after it costs LATE_PENALTY
# once, the second the train becomes late, then W_LATE for every further second. So
# 1 s early vs 1 s late differs by ON_TIME_BONUS + LATE_PENALTY = 7,000, about 9x
# W_ENERGY times the whole energy spread between constant targets: no energy saving
# can pay for arriving late. The bonus is the same however early the train arrives: a
# bonus that grew with earliness would pay the agent to burn energy arriving sooner.
ON_TIME_BONUS = env_float("RL_ON_TIME_BONUS", 2000.0)
LATE_PENALTY = env_float("RL_LATE_PENALTY", 5000.0)
W_LATE = env_float("RL_W_LATE", 5.0)  # per second late: one minute late adds 300


@dataclass(frozen=True)
class RewardWeights:
    """Every weight of the reward, so it can be computed (or rescored) at any weights."""

    energy: float = W_ENERGY
    pace: float = W_PACE
    overspeed: float = W_OVERSPEED
    late: float = W_LATE
    late_penalty: float = LATE_PENALTY
    smooth: float = W_SMOOTH
    arrival: float = ARRIVAL_BONUS
    on_time: float = ON_TIME_BONUS
    timeout: float = TIMEOUT_PENALTY


# The weights of this run (from the environment).
WEIGHTS = RewardWeights()
