"""Reading the files the commands write into results/<trip>/ (of this repo and of the
other ERL copies beside it)."""

import csv
import glob
import json
import os

import numpy as np

from erl.config.control import TARGET_SEMANTICS
from erl.config.external import ERL_COPIES_DIRS
from erl.config.paths import COPIES_DIR, WORK_DIR, results_dir
from erl.config.schedule import DEADLINE_STEPS


def erl_copies() -> list[str]:
    """This repo and every other ERL copy next to it (../ERL-*), plus the ERL-* copies
    in each folder listed in ERL_COPIES_DIRS (os.pathsep-separated, e.g. the
    discrete-actions/ folder). Read only: nothing is written into those."""
    folders = [str(COPIES_DIR)]
    folders += [d for d in ERL_COPIES_DIRS.split(os.pathsep) if d]
    repos = {os.path.realpath(WORK_DIR)}
    for folder in folders:
        repos |= {os.path.realpath(p) for p in glob.glob(os.path.join(folder, "ERL-*"))}
    return sorted(repos)


def semantics_of(payload: dict) -> str:
    """The target semantics a results file was measured under. Files written before
    2026-11-28 have none: "target"."""
    return payload.get("target_semantics", "target")


def semantics_label(summary: dict) -> str:
    """', floor' (and ', trained target' when the policy learned under other semantics
    than the trip ran under), '' for plain target."""
    sem = semantics_of(summary)
    trained = summary.get("trained_target_semantics", sem)
    return (f", {sem}" if sem != "target" else "") + (f", trained {trained}" if trained != sem else "")


def baseline_frac(r: dict) -> float:
    """The constant target of a baselines.json record, as a fraction of the limit:
    target_frac (also in the discrete copies' records), else percent / 100, else the
    action a itself if it is a fraction (a float in [0, 1]). An integer action is a
    discrete index, not a fraction, so it raises."""
    if r.get("target_frac") is not None:
        return float(r["target_frac"])
    if r.get("percent") is not None:
        return float(r["percent"]) / 100
    a = r.get("action")
    if isinstance(a, float) and 0.0 <= a <= 1.0:
        return a
    raise ValueError(f"baseline record has no target fraction: {r}")


def load_baselines(trip: str) -> list[dict] | None:
    """Constant-target trips measured by the baselines command (arrived ones only),
    sorted by target. None if missing, or if measured under another target semantics
    than this copy runs now: a floor-trained policy against the target frontier would
    look 36 kWh (forward) and 183 kWh (return) better than it is."""
    path = os.path.join(results_dir(trip), "baselines.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        payload = json.load(f)
    if semantics_of(payload) != TARGET_SEMANTICS:
        print(
            f"    {os.path.relpath(path, WORK_DIR)} was measured under "
            f"'{semantics_of(payload)}' target semantics, this copy runs "
            f"'{TARGET_SEMANTICS}': not used"
        )
        return None
    records = [r for r in payload["records"] if r.get("arrived", True)]
    return sorted(records, key=baseline_frac) or None


def best_on_time_baseline(trip: str, baselines: list[dict] | None) -> dict | None:
    """The lowest-energy constant target that arrives before the trip's deadline."""
    on_time = [r for r in baselines or [] if r["steps"] <= DEADLINE_STEPS[trip]]
    return min(on_time, key=lambda r: r["energy_kwh"]) if on_time else None


def load_profile(trip: str):
    """The per-second profile of an evaluated trip: the sampled run if present, else
    the mean.

    Returns (columns, summary, actions_label) or None. columns["action"] is the target
    a (fraction of the limit), columns["coast"] True where it coasted."""
    for suffix, label in (("_stochastic", "continuous"), ("", "continuous, mean")):
        path = os.path.join(results_dir(trip), f"action_profile{suffix}.csv")
        if not os.path.isfile(path):
            continue
        with open(path) as f:
            rows = list(csv.DictReader(f))
        if not rows or "speed_limit_mps" not in rows[0]:
            print(f"    {os.path.relpath(path, WORK_DIR)} is from an older evaluation; re-run it")
            return None
        cols = {key: np.array([float(r[key]) for r in rows]) for key in rows[0] if key != "target"}
        # coasted: coast chosen, or (newer files) the floor rule turned a target into
        # coast (the "coasting" column)
        cols["coast"] = np.array([r["target"] == "coast" or r.get("coasting") == "1" for r in rows])
        cols["km"] = cols["position_m"] / 1000.0
        summary_path = os.path.join(results_dir(trip), f"eval_summary{suffix}.json")
        summary = None
        if os.path.isfile(summary_path):
            with open(summary_path) as f:
                summary = json.load(f)
        return cols, summary, label
    return None


def target_seconds(action: np.ndarray, coast: np.ndarray) -> np.ndarray:
    """Seconds coasting, then per 10-point band of the target a: [10, 20) %, ...,
    [80, 90) %, [90, 100] % of the limit (10 numbers, as the evaluation counts; targets
    below 10 % coast)."""
    band = np.clip(np.round(100 * action[~coast], 2) // 10, 1, 9).astype(int) - 1
    return np.concatenate([[coast.sum()], np.bincount(band, minlength=9)])
