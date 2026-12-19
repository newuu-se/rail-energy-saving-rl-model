"""The PPO algorithm: a Gaussian actor over the target a, and a V(s) critic.

build_algorithm is the single source of truth for the networks and hyperparameters,
used by training and evaluation alike so the two can never diverge."""

import warnings
from typing import cast

import numpy as np
import torch
from tianshou.algorithm import PPO
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy
from tianshou.algorithm.optim import AdamOptimizerFactory
from tianshou.utils.net.common import Net
from tianshou.utils.net.continuous import ContinuousActorProbabilistic, ContinuousCritic
from torch.distributions import Independent, Normal

from erl.agent.advantage import BatchBaselinePPO
from erl.config import training as hp
from erl.env.actions import ACTION_SPACE
from erl.env.observation import OBSERVATION_SPACE

OBS_SHAPE = OBSERVATION_SPACE.shape  # (19,)
ACTION_SHAPE = ACTION_SPACE.shape  # (1,): the target a, 0 = coast


def gaussian(loc_scale: tuple) -> Independent:
    """The action distribution: a Gaussian per action dimension (here one)."""
    loc, scale = loc_scale
    return Independent(Normal(loc, scale), 1)


def build_algorithm(
    device: str = hp.DEVICE,
    mu_init_a: float = hp.MU_INIT_A["forward"],
    advantage: str = hp.ADVANTAGE,
) -> PPO:
    """The PPO algorithm (the policy with its actor, the critic and the optimizer).

    Tianshou 2.x splits 0.5.1's PPOPolicy in two: the policy (actor + action
    distribution) and the PPO algorithm (critic, optimizer, losses).
    mu_init_a: the starting mean (MU_INIT_A of the trip); a checkpoint load overwrites
    it, so evaluation can leave the default."""
    net_actor = Net(state_shape=OBS_SHAPE, hidden_sizes=hp.HIDDEN_SIZES)
    net_critic = Net(state_shape=OBS_SHAPE, hidden_sizes=hp.HIDDEN_SIZES)
    # The actor outputs a Gaussian's mean and standard deviation (one learned
    # parameter, not state-dependent; it starts at SIGMA_INIT_A, set below).
    # unbounded=True: the mean is NOT squashed by tanh; the clip below bounds the
    # action. (Chosen when coast needed raw <= -1, which tanh never reaches; with the
    # a < 0.1 dead zone coast is raw < -0.8.)
    actor = ContinuousActorProbabilistic(
        preprocess_net=net_actor, action_shape=ACTION_SHAPE, unbounded=True
    ).to(device)
    # Starting point, in raw units: raw = 2a - 1, so std_raw = 2·sigma_a. Both stay
    # learnable; a checkpoint load overwrites them.
    with torch.no_grad():
        actor.sigma_param.fill_(float(np.log(2 * hp.SIGMA_INIT_A)))  # 0.02: ln 0.04
        # The mean head, Linear(64 -> 1): weights scaled by 0.01 (Andrychowicz et al.
        # 2021, arXiv 2006.05990; Tianshou's examples/mujoco/mujoco_ppo.py does the
        # same), so the start is MU_INIT_A in every state, not a seed-dependent offset
        # (up to ±0.09 raw before, ≤ 0.001 after, over 4 seeds).
        head = cast(torch.nn.Linear, actor.mu.model[0])
        head.weight.mul_(0.01)
        head.bias.fill_(2 * mu_init_a - 1)  # 0.85: raw 0.7
    critic = ContinuousCritic(preprocess_net=net_critic).to(device)  # V(s), obs only
    # Tianshou 2.0.1 warns "found actor model bound action space with max_action=1.0"
    # whenever max_action == 1, without checking unbounded; unbounded=True forces
    # max_action to 1, so the warning always fires here and is wrong. Silenced.
    warnings.filterwarnings("ignore", message="action_scaling and action_bound_method")
    policy = ProbabilisticActorPolicy(
        actor=actor,
        dist_fn=gaussian,
        # test trips take the mean action, so the test reward (best checkpoint, early
        # stopping) has no sampling noise; training trips still sample
        deterministic_eval=True,
        action_space=ACTION_SPACE,
        observation_space=OBSERVATION_SPACE,
        # The raw action is clipped to [-1, 1], then mapped linearly to a = 0..1; the
        # env coasts for a < 0.1 (COAST_BELOW), i.e. raw < -0.8. Clipping (not tanh)
        # lets the mean reach that range.
        action_scaling=True,
        action_bound_method="clip",
    )
    algorithm_class = BatchBaselinePPO if advantage == "batch" else PPO
    return algorithm_class(
        policy=policy,
        critic=critic,
        optim=AdamOptimizerFactory(lr=hp.LR),  # one Adam over actor + critic
        gamma=hp.DISCOUNT,
        eps_clip=hp.EPS_CLIP,
        advantage_normalization=hp.ADV_NORM,
        vf_coef=hp.VF_COEF,
        ent_coef=hp.ENT_COEF,
        gae_lambda=hp.GAE_LAMBDA,
        return_scaling=hp.REWARD_NORM,
        max_grad_norm=hp.MAX_GRAD_NORM,
    )


def sigma_a(algorithm: PPO) -> float:
    """The policy's current sampling noise, as a std of a (fraction of the limit)."""
    actor = cast(ContinuousActorProbabilistic, algorithm.policy.actor)
    return float(actor.sigma_param.detach().exp().mean()) / 2


def choose_action(policy: ProbabilisticActorPolicy, obs: np.ndarray, stochastic: bool) -> float:
    """The target a in [0, 1] (below 0.1 coasts): the mean of the policy's Gaussian (its
    mode, as on the test trips in training), or a sample from it (stochastic).

    The raw action goes through policy.map_action, as in training: clipped to [-1, 1],
    then mapped to a = (raw + 1) / 2."""
    obs_t = torch.tensor(obs, dtype=torch.float32, device=hp.DEVICE).unsqueeze(0)
    with torch.no_grad():
        loc_scale, _ = policy.actor(obs_t)  # the Gaussian's mean and std
        dist = policy.dist_fn(loc_scale)
        raw = dist.sample() if stochastic else dist.mode
    return float(policy.map_action(raw.cpu().numpy()).reshape(-1)[0])
