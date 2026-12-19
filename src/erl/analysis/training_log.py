"""Per-epoch numbers from a training log (logs/train_run_*.log, train_return_*.log).

The trainer prints "Epoch N/M" while it trains and "[test]" before the test trips; the
env prints one "[✓ ARRIVED] ... energy=... kWh" line per trip (erl.env.netrainsim_env).
Keep these formats in step with the patterns here."""

import glob
import os
import re

import numpy as np

from erl.config.paths import WORK_DIR

EPOCH_RE = re.compile(r"Epoch #(\d+):.*?test_reward:\s*(-?[\d.]+).*?best_reward:\s*(-?[\d.]+)")
EPISODE_RE = re.compile(r"\[(✓ ARRIVED|✗ TIMEOUT)\]\s+ep=\s*\d+\s+([\d,]+) steps.*?energy=\s*([\d.]+) kWh")
HEADER_RE = re.compile(r"^\s*Epoch\s+(\d+)/\d+")  # at each training collect
# the run header since 2026-11-28; older logs have none: "target" semantics
SEMANTICS_RE = re.compile(r"^\s*Target\s*:\s*(floor|target)\b")
TEST_MARK = "[test]"  # right before the test trips of an epoch


def log_pattern(trip: str) -> str:
    """The file names of a trip's training logs."""
    return "train_return_*.log" if trip == "return" else "train_run_*.log"


def find_log(trip: str, given: str | None, repo: str | os.PathLike = WORK_DIR) -> str | None:
    """The given log, else the newest log of the trip in <repo>/logs/."""
    if given:
        return given if os.path.isfile(given) else None
    logs = sorted(glob.glob(os.path.join(repo, "logs", log_pattern(trip))), key=os.path.getmtime)
    return logs[-1] if logs else None


def parse_training_log(path: str) -> dict | None:
    """Per-epoch numbers of one log. Trips printed after "[test]" are the test trips of
    that epoch (epoch 0 = the test before any training). Test trips use the current
    policy, so their per-epoch average is a clean learning curve."""
    rewards = {}  # epoch -> (test reward, best reward)
    tests: dict[int, list] = {}  # epoch -> list of (arrived, steps, energy)
    epoch, testing, semantics = 0, False, "target"
    with open(path, errors="replace") as f:
        for line in f:
            if m := SEMANTICS_RE.search(line):
                semantics = m.group(1)
            elif m := HEADER_RE.search(line):
                epoch, testing = int(m.group(1)), False
            elif TEST_MARK in line:
                testing = True
            elif m := EPOCH_RE.search(line):
                rewards[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
            elif testing and (m := EPISODE_RE.search(line)):
                arrived = m.group(1).endswith("ARRIVED")
                tests.setdefault(epoch, []).append(
                    (arrived, float(m.group(2).replace(",", "")), float(m.group(3)))
                )
    if not rewards and not tests:
        return None

    epochs = sorted(tests)
    energy = []
    for e in epochs:  # energy of arrived trips only: a timed-out trip is partial
        arrived_energy = [en for ok, _s, en in tests[e] if ok]
        energy.append(np.mean(arrived_energy) if arrived_energy else np.nan)
    return {
        "log": os.path.relpath(path, WORK_DIR),
        "target_semantics": semantics,
        "reward_epoch": np.array(sorted(rewards)),
        "test_reward": np.array([rewards[e][0] for e in sorted(rewards)]),
        "best_reward": np.array([rewards[e][1] for e in sorted(rewards)]),
        "epoch": np.array(epochs),
        "energy": np.array(energy),
        "time": np.array([np.mean([s for _ok, s, _en in tests[e]]) for e in epochs]),
        "arrived_pct": np.array([100.0 * np.mean([ok for ok, _s, _en in tests[e]]) for e in epochs]),
    }


def load_training(trip: str, log_path: str | None) -> dict | None:
    """Per-epoch numbers from the given log, or the trip's newest one."""
    path = find_log(trip, log_path)
    return parse_training_log(path) if path else None


def training_time(repo: str, trip: str) -> tuple[float, int | None] | None:
    """(minutes, epochs) of a copy's newest finished training of this trip, as the
    trainer prints them at the end of its log; None if there is none."""
    path = find_log(trip, None, repo)
    if path is None:
        return None
    with open(path, errors="replace") as f:
        txt = f.read().replace("\r", "\n")
    done = re.search(r"Training complete in ([\d.]+) min", txt)
    if not done:
        return None  # still running, or stopped before the end
    # "Epochs run" since early stopping; older logs: the last epoch header
    epochs = re.findall(r"Epochs run\s*:\s*(\d+)", txt) or re.findall(
        r"^\s*Epoch\s+(\d+)/\d+", txt, re.MULTILINE
    )
    return float(done.group(1)), int(epochs[-1]) if epochs else None
