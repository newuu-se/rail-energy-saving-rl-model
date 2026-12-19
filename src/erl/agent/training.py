"""PPO training on NeTrainSimEnv (Tianshou 2.x).

Over REINFORCE: PPO clips policy updates (stable learning, no entropy collapse); the
critic reduces gradient variance (under RL_ADVANTAGE=batch the policy's baseline is
instead the other trips of the same update, erl.agent.advantage; the critic still
trains); the entropy bonus keeps exploration alive early and is annealed to 0; each
batch of whole episodes is reused REPEAT_PER_COLLECT times.

The reward (erl.env.reward) is minimum trip energy subject to the schedule deadline.
DISCOUNT = 0.9999 (near-undiscounted) so the long energy sum is not distorted and the
arrival/timeout signals reach the early decisions.
"""

import functools
import os
import random
import time
from collections.abc import Callable

import numpy as np
import torch
from tianshou.data import Collector, CollectStats, VectorReplayBuffer
from tianshou.env import SubprocVectorEnv
from tianshou.trainer import OnPolicyTrainerParams

from erl.agent import checkpoints
from erl.agent.early_stopping import EarlyStopping, annealed_ent_coef
from erl.agent.policy import build_algorithm, sigma_a
from erl.config import reward
from erl.config import training as hp
from erl.config.control import ABLATE_TIME_FEATURES, FLOOR_BAND_MPS, TARGET_SEMANTICS
from erl.config.paths import CHECKPOINT_DIR
from erl.config.schedule import ARRIVAL_MARGIN_S, DEADLINE_STEPS
from erl.env.netrainsim_env import NeTrainSimEnv
from erl.route.trips import TRIP_LABELS

_train_start = time.time()

RULE = "━" * 65


def make_env() -> NeTrainSimEnv:
    """The forward trip's env (the default trains file)."""
    return NeTrainSimEnv()


def _tagged_env(make_env_fn: Callable[[], NeTrainSimEnv], tag: str) -> NeTrainSimEnv:
    """An env from make_env_fn whose optional training trace (RL_TRACE_DIR) names its
    files 'train' or 'test'. Module level so the vector envs can pickle it."""
    env = make_env_fn()
    env.trace_tag = tag
    return env


def set_global_seed(seed: int) -> None:
    """Seed every RNG that affects a run: Python, NumPy (tianshou minibatch shuffling),
    and Torch (policy weight init + action sampling). The vector envs are seeded
    separately in run_training. Same seed → identical run; different seeds → the
    independent replicates a variance study needs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def print_run_header(
    trip_label: str,
    trip: str,
    seed: int | None,
    max_epoch: int,
    save_every: int,
    checkpoint_dir: str | os.PathLike,
    constant_entropy: bool,
    ent_anneal_end: int,
    mu_init_a: float,
) -> None:
    """The run's settings at the top of the log. The plots read the "Target :" line
    (erl.plotting.training_log)."""
    print(RULE)
    print("  PPO Training — NeTrainSim Energy Optimization")
    print(f"  Trip         : {trip_label}")
    print(RULE)
    print(f"  Device       : {hp.DEVICE}")
    print(f"  Seed         : {seed}")
    print(f"  Train envs   : {hp.NUM_TRAIN_ENVS} parallel C++ simulators")
    print(f"  Epochs       : up to {max_epoch}  (per-epoch checkpoint every {save_every or '—'})")
    print(
        f"  Early stop   : from epoch {hp.MIN_EPOCH}, after {hp.PATIENCE} epochs without a "
        f"higher test reward (by more than {hp.MIN_DELTA:g})"
    )
    print(f"  Checkpoints  : {os.path.relpath(checkpoint_dir)}")
    ent_desc = (
        f"ent_coef={hp.ENT_COEF} (CONSTANT — ablation)"
        if constant_entropy
        else f"ent_coef={hp.ENT_COEF}→0 by ep{ent_anneal_end}"
    )
    print(
        f"  Algorithm    : PPO  (eps_clip=0.2, {ent_desc}, discount={hp.DISCOUNT}, "
        f"repeat={hp.REPEAT_PER_COLLECT}×)"
    )
    adv_desc = (
        f"batch (return-to-go minus the other {hp.EPISODES_PER_COLLECT - 1} trips' mean at "
        f"the same decision; the critic trains but is not in the advantage)"
        if hp.ADVANTAGE == "batch"
        else f"GAE (lambda={hp.GAE_LAMBDA}) from the critic"
    )
    print(f"  Advantage    : {adv_desc}")
    print(
        f"  Policy start : mean a={mu_init_a:g} ({trip}), sigma_a={hp.SIGMA_INIT_A:g} "
        "(fraction of the limit; then learned)"
    )
    sem_desc = (
        f"floor (coast whenever faster than a·limit + {FLOOR_BAND_MPS:g} m/s, "
        "and for 1 s after a brake under a target; no braking down to the target)"
        if TARGET_SEMANTICS == "floor"
        else "target (brake down to a·limit when faster)"
    )
    print(f"  Target       : {sem_desc}")
    print(
        f"  Reward       : -{reward.W_ENERGY:g}·energy  -{reward.W_PACE:g}·pace  "
        f"-{reward.W_OVERSPEED:g}·overspeed  -{reward.W_SMOOTH:g}·|Δtarget|/10%  "
        f"+{reward.ARRIVAL_BONUS:.0f} arrival"
    )
    print(
        f"  On time/late : +{reward.ON_TIME_BONUS:.0f} on time; late: "
        f"-{reward.LATE_PENALTY:.0f} once, then -{reward.W_LATE:g} per second; "
        f"timeout (2× deadline): -{reward.TIMEOUT_PENALTY:.0f}"
    )
    if ABLATE_TIME_FEATURES:
        print("  ABLATION     : RL_ABLATE_TIME=1, time_frac and behind_frac are zeroed")
    print(
        f"  Deadline     : forward {DEADLINE_STEPS['forward']:,} s, return "
        f"{DEADLINE_STEPS['return']:,} s ({ARRIVAL_MARGIN_S // 60} min before the timetable)"
    )
    print(RULE + "\n")


def run_training(
    make_env_fn: Callable[[], NeTrainSimEnv] = make_env,
    checkpoint_dir: str | os.PathLike = CHECKPOINT_DIR,
    trip_label: str | None = None,
    seed: int | None = None,
    max_epoch: int = hp.MAX_EPOCH,
    ent_anneal_end: int | None = None,
    constant_entropy: bool = False,
    save_every: int = 10,
):
    """The full PPO training loop. Only the env factory, checkpoint directory, seed,
    budget and entropy schedule differ between runs.

    seed              : reproducibility; also seeds the vector envs (seed+10000 for test).
    max_epoch         : the most epochs a run may take; early stopping usually ends it
                        sooner (MIN_EPOCH, PATIENCE, MIN_DELTA).
    ent_anneal_end    : epoch where the entropy bonus reaches 0 (default ENT_ANNEAL_END).
    constant_entropy  : hold ent_coef fixed (the constant-entropy ABLATION).
    save_every        : per-epoch checkpoint cadence; 0 = only best+final.
    """
    if ent_anneal_end is None:
        ent_anneal_end = hp.ENT_ANNEAL_END
    if seed is not None:
        set_global_seed(seed)
    # the trip decides the starting mean; an env object starts no simulator until reset()
    trip = make_env_fn().trip
    mu_init_a = hp.MU_INIT_A[trip]

    checkpoints.ensure_fresh_checkpoint_dir(checkpoint_dir)
    checkpoints.write_run_config(checkpoint_dir, checkpoints.run_config(trip, mu_init_a, seed))
    print_run_header(
        trip_label or TRIP_LABELS[trip],
        trip,
        seed,
        max_epoch,
        save_every,
        checkpoint_dir,
        constant_entropy,
        ent_anneal_end,
        mu_init_a,
    )

    # Tagged for the optional training trace (RL_TRACE_DIR); no effect without it.
    train_envs = SubprocVectorEnv([functools.partial(_tagged_env, make_env_fn, "train")] * hp.NUM_TRAIN_ENVS)
    test_envs = SubprocVectorEnv([functools.partial(_tagged_env, make_env_fn, "test")] * hp.NUM_TEST_ENVS)
    if seed is not None:
        train_envs.seed(seed)
        test_envs.seed(seed + 10_000)

    algorithm = build_algorithm(hp.DEVICE, mu_init_a)
    stopping = EarlyStopping(hp.MIN_EPOCH, hp.PATIENCE, hp.MIN_DELTA)

    def train_fn(epoch: int, env_step: int) -> None:
        # Entropy annealing. Tianshou 2.x PPO reads algorithm.ent_coef at every update,
        # so setting it here (epoch start) applies to all of this epoch's updates.
        if not constant_entropy:
            algorithm.ent_coef = annealed_ent_coef(hp.ENT_COEF, epoch, ent_anneal_end)
        elapsed = (time.time() - _train_start) / 60
        print(
            f"\n{RULE}\n"
            f"  Epoch {epoch:3d}/{max_epoch}  │  {env_step:>10,} steps  │  {elapsed:.1f} min elapsed"
            f"  │  ent_coef={algorithm.ent_coef:.5f}  │  sigma_a={sigma_a(algorithm):.4f}\n"
            f"{RULE}",
            flush=True,
        )

    def test_fn(epoch: int, env_step: int | None) -> None:
        # test_fn fires AFTER the epoch's training updates, so checkpoints saved here
        # genuinely contain `epoch` epochs of training. (train_fn fires at epoch START —
        # saving there labeled checkpoints one epoch ahead.)
        stopping.epoch = epoch
        print("  [test]", flush=True)
        if save_every and epoch % save_every == 0:
            os.makedirs(checkpoint_dir, exist_ok=True)
            path = os.path.join(checkpoint_dir, checkpoints.epoch_checkpoint_name(epoch))
            torch.save(algorithm.state_dict(), path)
            print(f"  → checkpoint: {path}", flush=True)

    def save_best_fn(algo) -> None:
        os.makedirs(checkpoint_dir, exist_ok=True)
        best_path = os.path.join(checkpoint_dir, checkpoints.BEST)
        torch.save(algo.state_dict(), best_path)
        print(f"  → new best saved: {best_path}", flush=True)

    buffer = VectorReplayBuffer(
        total_size=hp.BUFFER_SIZE_PER_ENV * hp.NUM_TRAIN_ENVS, buffer_num=hp.NUM_TRAIN_ENVS
    )
    train_collector: Collector[CollectStats] = Collector(algorithm.policy, train_envs, buffer)
    test_collector: Collector[CollectStats] = Collector(algorithm.policy, test_envs)

    result = algorithm.run_training(
        OnPolicyTrainerParams(
            training_collector=train_collector,
            test_collector=test_collector,
            max_epochs=max_epoch,
            epoch_num_steps=hp.STEP_PER_EPOCH,
            update_step_num_repetitions=hp.REPEAT_PER_COLLECT,
            test_step_num_episodes=hp.EPISODES_PER_TEST,
            batch_size=hp.BATCH_SIZE,
            collection_step_num_episodes=hp.EPISODES_PER_COLLECT,
            collection_step_num_env_steps=None,  # collect whole episodes instead
            training_fn=train_fn,
            test_fn=test_fn,
            stop_fn=stopping,
            save_best_fn=save_best_fn,
            verbose=True,
            show_progress=True,
        )
    )

    os.makedirs(checkpoint_dir, exist_ok=True)
    final_path = os.path.join(checkpoint_dir, checkpoints.FINAL)
    torch.save(algorithm.state_dict(), final_path)

    total_min = (time.time() - _train_start) / 60
    print(f"\n{RULE}")
    print(f"  Training complete in {total_min:.1f} min")
    print(f"  Epochs run  : {stopping.epoch} of {max_epoch}  ({stopping.reason or 'no early stop'})")
    print(f"  Best reward : {result.best_reward:.3f}")
    print(f"  Final model : {final_path}")
    print(RULE)
    return result
