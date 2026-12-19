"""PPO hyperparameters and the training schedule. Shared by training and evaluation,
so the evaluated policy can never drift from the trained one."""

import os

import numpy as np

from erl.config.env_vars import env_choice, env_float, env_int

# CPU is faster: the network is tiny and inference runs one step at a time, so GPU
# kernel-launch overhead exceeds any compute gain.
DEVICE = "cpu"

NUM_TRAIN_ENVS = 8
NUM_TEST_ENVS = 1

HIDDEN_SIZES = [256, 128, 64]
LR = 3e-4
# Episodes are ~6k steps (1 step = 1 s); this is a near-undiscounted
# min-energy-to-goal problem. At 0.99 terminal signals vanished; at 0.999 the
# discounting still distorted the long energy SUM and biased toward finishing sooner
# (= high notch, high energy — a run plateaued at ~965 kWh). 0.9999 (effective
# horizon ~10k > episode) keeps the energy objective ~undistorted and the
# arrival/timeout terminal signals visible.
DISCOUNT = 0.9999

# INITIAL entropy coefficient (= 0.0112), linearly annealed to 0 by ENT_ANNEAL_END.
# Not derived: the value is kept only so the schedule matches the discrete copies
# (there 0.004 with 7 actions, scaled so a uniform policy's bonus stays 0.004 · ln 7 =
# 0.0078; here ln 2 is a uniform policy's entropy on the raw [-1, 1]). For this
# Gaussian (Independent(Normal)) the entropy is 0.5·ln(2πe) + ln sigma_raw = 1.419 +
# sigma_param (measured: ent_loss 1.418 at sigma_raw 0.9987, -1.800 at 0.04). It does
# not depend on the mean, so the bonus acts only on sigma_param, with a constant
# gradient of ent_coef that never saturates. sigma_param is one parameter that Adam
# moves by at most about LR per step, so at SIGMA_INIT_A the bonus is a weak effect
# (sigma drifted -1 % and +0.5 % over 20-30 epochs in two probe runs). A constant
# coefficient pinned the discrete policy at uniform (run 2026-06-11_1140), so
# exploration must taper for the policy to commit.
ENT_COEF = 0.004 * float(np.log(7)) / float(np.log(2))
# Epoch at which the entropy bonus reaches 0; the epochs after it converge the
# committed policy on the pure objective. A fixed epoch, not a share of MAX_EPOCH,
# since early stopping decides how many epochs a run gets.
ENT_ANNEAL_END = env_int("RL_ENT_ANNEAL_END", 140)

# Starting point of the Gaussian policy, both in a (fraction of the limit); set in
# build_algorithm, then learned. With this small noise the policy is a local search,
# so where it starts decides where it can get.
# SIGMA_INIT_A: starting std in a (raw std = 2·sigma_a, since a = (raw + 1) / 2).
# Measured: the largest sigma_a on {0.01, 0.02, 0.025, 0.03, 0.04, 0.05} at which all
# 8 sampled forward trips at the cheapest on-time constant target (73 %, "target"
# semantics; 72 % under "floor") arrived by the deadline (0.025: 1/8 late, 0.03: 4/8,
# 0.05: 7/8). It is the boundary value, so training prints sigma_a every epoch.
# Tianshou's default (raw 1, sigma_a 0.5) made every sampled trip late whatever the
# mean (mean 100 %: 8,114 s, 8/8 late).
SIGMA_INIT_A = env_float("RL_SIGMA_INIT_A", 0.02)
# MU_INIT_A: starting mean, the same in every state, one per trip. Start on the
# on-time side of the cheapest on-time constant, so the energy gradient pulls the mean
# down towards the late cliff. The first run started both trips at 0.95 under
# "target" semantics. From the default init (a ≈ 0.52, ~2,400 s late) a probe moved
# only 0.7 points in 25 epochs.
if os.environ.get("RL_MU_INIT_A"):
    raise ValueError(
        "RL_MU_INIT_A is no longer read: set RL_MU_INIT_A_FORWARD and "
        "RL_MU_INIT_A_RETURN (environment or .env) instead"
    )
MU_INIT_A = {
    "forward": env_float("RL_MU_INIT_A_FORWARD", 0.95),
    "return": env_float("RL_MU_INIT_A_RETURN", 0.95),
}

# Training length (Tianshou's max_epochs and stop_fn): up to MAX_EPOCH epochs,
# stopped early once the test reward has not improved for PATIENCE epochs. Never
# before MIN_EPOCH, when the entropy bonus has reached 0. The sampling noise does not
# anneal with it (see ENT_COEF), and the test trip always takes the mean.
MAX_EPOCH = env_int("RL_MAX_EPOCH", 500)
MIN_EPOCH = env_int("RL_MIN_EPOCH", ENT_ANNEAL_END)
PATIENCE = env_int("RL_PATIENCE", 50)
MIN_DELTA = env_float("RL_MIN_DELTA", 0.0)  # 0: any rise in the test reward counts

EPISODES_PER_COLLECT = NUM_TRAIN_ENVS  # 8 parallel episodes before each update
EPISODES_PER_TEST = 1  # a mean-action trip (deterministic_eval): one trip is exact
REPEAT_PER_COLLECT = 4  # PPO reuses each collected batch 4×
BATCH_SIZE = 2048
# env-steps per epoch. With CONTROL_INTERVAL=15 an episode is ~470 env-steps, so 3k ≈
# one 8-episode collect per epoch
STEP_PER_EPOCH = 3_000
BUFFER_SIZE_PER_ENV = 8_000

EPS_CLIP = 0.2  # clip ratio — prevents large destructive updates
VF_COEF = 0.5  # value-loss weight
# GAE smoothing: the critic's targets always; the policy's advantage only under
# RL_ADVANTAGE=gae (see ADVANTAGE)
GAE_LAMBDA = 0.95
MAX_GRAD_NORM = 0.5
ADV_NORM = True  # advantage normalization
# ON — at γ=0.9999 returns are large (~-1000) sums; normalizing the returns
# stabilizes the value fn (the prior run diverged with it off)
REWARD_NORM = True

# The advantage the policy learns from (RL_ADVANTAGE, .env):
#   "gae"   — Tianshou's PPO: GAE(GAE_LAMBDA) from the critic (every run up to 2026-11-29).
#   "batch" — each decision's return-to-go (DISCOUNT, no bootstrap) minus the mean
#             return-to-go of the update's OTHER trips at the same decision number
#             (erl.agent.advantage). The critic's targets and loss are unchanged, but
#             its values no longer enter the advantage. It still shares one Adam and
#             the joint gradient clip (MAX_GRAD_NORM) with the actor.
# Measured 2026-11-29 (64 sampled trips per checkpoint, against deterministic trips
# with every target ±0.02): "gae" pointed the wrong way at return epoch 30, forward
# epoch 60 and forward epoch 260, with one update's signal-to-noise about 0.06 at the
# first two; "batch" pointed the right way at all four checkpoints, 0.6-1.0 while on
# time. Why "gae" failed: the critic gave a "raise the target" advantage even at
# decisions with no effect (47-75 % of return decisions, mostly through the
# previous-action input), and as a baseline its route-dependent error swamped the
# real signal.
ADVANTAGE = env_choice("RL_ADVANTAGE", "gae", ("gae", "batch"))
