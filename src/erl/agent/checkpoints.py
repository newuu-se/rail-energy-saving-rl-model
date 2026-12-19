"""Checkpoint files and the run_config.json written beside them.

Each training run writes run_config.json (trip, target semantics, advantage, weights,
deadline, ...) next to its checkpoints, and refuses to start in a folder that still
holds .pth files, so the file describes every checkpoint beside it. A folder without
it holds checkpoints trained before 2026-11-28's floor rule, i.e. under "target".
The inference server and scripts/check_policies.py read trip, target_semantics and
deadline_s from it."""

import json
import os
import time

import torch
from tianshou.algorithm.modelfree.reinforce import ProbabilisticActorPolicy

from erl.agent.policy import build_algorithm
from erl.config import reward, training
from erl.config.control import ABLATE_TIME_FEATURES, FLOOR_BAND_MPS, TARGET_SEMANTICS
from erl.config.schedule import DEADLINE_STEPS

RUN_CONFIG = "run_config.json"
BEST, FINAL = "policy_best.pth", "policy_final.pth"


def epoch_checkpoint_name(epoch: int) -> str:
    return f"policy_epoch{epoch:03d}.pth"


def find_latest_checkpoint(checkpoint_dir: str | os.PathLike) -> str:
    """policy_best.pth, else policy_final.pth, else the highest epoch."""
    if not os.path.isdir(checkpoint_dir):
        raise FileNotFoundError(f"No checkpoints directory found at {checkpoint_dir}")
    files = sorted(f for f in os.listdir(checkpoint_dir) if f.endswith(".pth"))
    if not files:
        raise FileNotFoundError(f"No .pth checkpoint files found in {checkpoint_dir}")
    for name in (BEST, FINAL):
        if name in files:
            return os.path.join(checkpoint_dir, name)
    return os.path.join(checkpoint_dir, files[-1])


def checkpoint_run_config(checkpoint_path: str) -> dict | None:
    """run_config.json next to a checkpoint, or None."""
    path = os.path.join(os.path.dirname(os.path.abspath(checkpoint_path)), RUN_CONFIG)
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def checkpoint_semantics(checkpoint_path: str) -> str:
    """The target semantics the checkpoint was trained under (its run_config.json).
    No file → "target", the only semantics before 2026-11-28."""
    config = checkpoint_run_config(checkpoint_path)
    return (config or {}).get("target_semantics", "target")


def ensure_fresh_checkpoint_dir(checkpoint_dir: str | os.PathLike) -> None:
    """Create the folder; refuse one that still holds an earlier run's checkpoints (an
    early-stopped run would otherwise leave the old run's later epochs, and its
    policy_final.pth, beside the new ones, labelled as this run)."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    old = sorted(f for f in os.listdir(checkpoint_dir) if f.endswith(".pth"))
    if old:
        raise RuntimeError(
            f"{os.path.relpath(checkpoint_dir)} still holds {len(old)} checkpoints "
            f"of an earlier run ({old[0]} ... {old[-1]}). Move the folder aside "
            "first, e.g. mv checkpoints checkpoints-<date>-before-<change> (that "
            "moves checkpoints/return/ too)."
        )


def run_config(trip: str, mu_init_a: float, seed: int | None) -> dict:
    """What a run trains under."""
    return {
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "trip": trip,
        "target_semantics": TARGET_SEMANTICS,
        "floor_band_mps": FLOOR_BAND_MPS,
        "mu_init_a": mu_init_a,
        "sigma_init_a": training.SIGMA_INIT_A,
        "advantage": training.ADVANTAGE,
        "gae_lambda": training.GAE_LAMBDA,
        "weights": {
            "energy": reward.W_ENERGY,
            "pace": reward.W_PACE,
            "overspeed": reward.W_OVERSPEED,
            "smooth": reward.W_SMOOTH,
            "arrival": reward.ARRIVAL_BONUS,
            "on_time": reward.ON_TIME_BONUS,
            "late_penalty": reward.LATE_PENALTY,
            "late_per_s": reward.W_LATE,
            "timeout": reward.TIMEOUT_PENALTY,
        },
        "deadline_s": DEADLINE_STEPS[trip],
        "ablate_time": ABLATE_TIME_FEATURES,
        "seed": seed,
    }


def write_run_config(checkpoint_dir: str | os.PathLike, config: dict) -> None:
    with open(os.path.join(checkpoint_dir, RUN_CONFIG), "w") as f:
        json.dump(config, f, indent=1)
        f.write("\n")


def load_policy(checkpoint_path: str) -> ProbabilisticActorPolicy:
    """The trained policy from a checkpoint. Tianshou 2.x saves the whole PPO algorithm
    (policy.actor.*, critic.*, optimizer state). Tianshou 0.5.1 checkpoints (actor.*,
    critic.*) and the discrete copies' 2.x checkpoints do not fit this actor (no sigma
    parameter), so they are refused."""
    algorithm = build_algorithm(training.DEVICE)
    state = torch.load(checkpoint_path, map_location=training.DEVICE)
    if "policy.actor.sigma_param" not in state:
        raise ValueError(
            f"{checkpoint_path} is not a checkpoint of this continuous policy "
            "(discrete or Tianshou 0.5.1); this copy needs one trained by its own "
            "training command"
        )
    algorithm.load_state_dict(state)
    algorithm.eval()
    print(f"Loaded checkpoint: {checkpoint_path}")
    trained = checkpoint_semantics(checkpoint_path)
    if trained != TARGET_SEMANTICS:
        # e.g. a first-run checkpoint (target) driven under today's floor rule: the
        # trip is valid but measures another policy than the one trained
        print(
            f"WARNING: this checkpoint was trained under '{trained}' target semantics, "
            f"but RL_TARGET_SEMANTICS is '{TARGET_SEMANTICS}' now; the trip runs "
            f"under '{TARGET_SEMANTICS}'.",
            flush=True,
        )
    return algorithm.policy
