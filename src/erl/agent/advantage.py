"""The batch-baseline advantage (RL_ADVANTAGE=batch, see erl.config.training.ADVANTAGE)."""

import numpy as np
from tianshou.algorithm import PPO
from tianshou.data import to_torch_as

from erl.config.training import DISCOUNT

# obs[1] is position / route length (erl.env.observation); the first decision is at
# most this far along, after the reset's one second from standstill.
ROUTE_START_TOLERANCE = 1e-3


def batch_baseline_advantage(rew, end, gamma: float = DISCOUNT) -> np.ndarray:
    """Each decision's discounted return-to-go minus the mean return-to-go of the OTHER
    episodes at the same decision number. Leaving the episode out keeps the baseline
    independent of its own actions.

    rew, end: one update's decisions in buffer order, each episode contiguous and closed
    by an end flag. Decisions past the shortest episode's length get 0. There some of
    the other trips have ended, and comparing with their 0 return-to-go (arriving on
    time alone is worth +2,200) was measured to drown the signal: signal-to-noise
    0.07-0.12 instead of 0.6-1.0."""
    rew = np.asarray(rew, dtype=np.float64).reshape(-1)
    end = np.asarray(end, dtype=bool).reshape(-1)
    if len(rew) == 0 or len(end) != len(rew) or not end[-1]:
        raise ValueError(
            "batch baseline: the update's decisions must be whole episodes, the last "
            "one closed by an end flag"
        )
    stops = np.flatnonzero(end) + 1
    starts = np.concatenate([[0], stops[:-1]])
    if len(starts) < 2:
        raise ValueError("batch baseline: needs at least 2 episodes per update")
    returns = []
    for s, e in zip(starts, stops, strict=True):
        g, acc = np.empty(e - s), 0.0
        for k in range(e - s - 1, -1, -1):
            acc = rew[s + k] + gamma * acc
            g[k] = acc
        returns.append(g)
    t_min = min(len(g) for g in returns)
    total = np.sum([g[:t_min] for g in returns], axis=0)
    adv = np.zeros_like(rew)
    for s, g in zip(starts, returns, strict=True):
        adv[s : s + t_min] = g[:t_min] - (total - g[:t_min]) / (len(returns) - 1)
    return adv


def episode_starts(end: np.ndarray) -> np.ndarray:
    """The buffer index of each episode's first decision, from the end flags."""
    return np.concatenate([[0], np.flatnonzero(end)[:-1] + 1]).astype(int)


class BatchBaselinePPO(PPO):
    """Tianshou's PPO with the policy's advantage replaced by batch_baseline_advantage.
    The critic's values and targets, its loss, the ratio clipping and the
    per-minibatch advantage normalization are unchanged."""

    def _add_returns_and_advantages(self, batch, buffer, indices):
        batch = super()._add_returns_and_advantages(batch, buffer, indices)
        # A truncated or unfinished episode would need a bootstrap from the critic.
        # This env never truncates and the trainer collects whole episodes, so either
        # means the setup changed.
        if np.any(batch.truncated) or np.isin(indices, buffer.unfinished_index()).any():
            raise ValueError(
                "batch baseline: the update holds a truncated or unfinished episode; "
                "it needs whole episodes (collection_step_num_episodes)"
            )
        end = np.asarray(batch.terminated, dtype=bool)
        # Every episode must start at the route start, or its decision numbers would
        # not line up with the others'. A trip carried over from an earlier collect
        # fails here.
        starts = episode_starts(end)
        if np.max(np.asarray(batch.obs)[starts, 1]) > ROUTE_START_TOLERANCE:
            raise ValueError("batch baseline: an episode in the update does not start at the route start")
        batch.adv = to_torch_as(batch_baseline_advantage(batch.rew, end, self.gamma), batch.v_s)
        return batch
