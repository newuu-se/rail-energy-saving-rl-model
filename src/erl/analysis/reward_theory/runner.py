"""Driving the candidate trips, in parallel worker processes."""

import contextlib
import io
import sys
import time
import traceback
from typing import Any

import numpy as np
import torch

from erl.agent.checkpoints import load_policy
from erl.agent.policy import choose_action
from erl.analysis.reward_theory.candidates import spec_action
from erl.analysis.reward_theory.recorder import RecordingEnv
from erl.analysis.reward_theory.scoring import discounted_sums, score
from erl.config.reward import WEIGHTS
from erl.config.training import DISCOUNT
from erl.route.trips import trains_file_for

SELF_CHECK_TOLERANCE = 1e-6


def trip_end(arrived: bool, step_count: int, deadline_s: int) -> str:
    if not arrived:
        return "timeout"
    return "late" if step_count > deadline_s else "on_time"


def run_trip(trip: str, spec: dict) -> dict:
    """Drive one trip with the policy in spec; return its summary and sums."""
    env = RecordingEnv(trains_file=trains_file_for(trip))
    try:
        obs, _ = env.reset()
        seed = spec["seed"]
        rng = np.random.default_rng(seed) if seed is not None else None
        policy = None
        if spec["kind"] == "checkpoint":
            torch.set_num_threads(1)  # one simulator per worker; no thread contention
            policy = load_policy(spec["path"])
            if seed is not None:
                torch.manual_seed(seed)
        done, k, ret_gd = False, 0, 0.0  # ret_gd: the discounted return of step()'s rewards
        while not done:
            if policy is not None:
                a = choose_action(policy, obs, stochastic=seed is not None)
            else:
                x = float(env.last_state["position_m"]) / env.route.length_m
                a = spec_action(spec, x, rng)
            obs, r, terminated, truncated, _ = env.step(a)
            ret_gd += DISCOUNT**k * r
            done, k = terminated or truncated, k + 1
        rows = np.array(env.decisions)
        rec: dict[str, Any] = {
            "trip": trip,
            **{f: spec.get(f) for f in ("kind", "key", "mu", "seed")},
            "energy_kwh": env.energy_consumed_kwh,  # consumed, incl. the bootstrap second
            "time_s": env.step_count,
            "end": trip_end(env.arrived, env.step_count, env.deadline_s),
            "decisions": len(rows),
            "sums": {"g1": discounted_sums(rows, 1.0), "gd": discounted_sums(rows, DISCOUNT)},
            "env_reward": env.episode_reward,
        }
        # gamma 1 against the env's own total; at DISCOUNT against step()'s rewards,
        # which also checks the per-decision grouping
        rec["self_check_err"] = max(
            abs(score(rec, WEIGHTS, "g1") - env.episode_reward),
            abs(score(rec, WEIGHTS, "gd") - ret_gd),
        )
        if not rec["self_check_err"] <= SELF_CHECK_TOLERANCE:
            raise RuntimeError(
                f"self-check failed: {trip} {spec['key']} seed {seed}: rescored "
                f"{score(rec, WEIGHTS, 'g1'):.9f} vs env {env.episode_reward:.9f}, "
                f"discounted {score(rec, WEIGHTS, 'gd'):.9f} vs {ret_gd:.9f}"
            )
        return rec
    finally:
        env.close()


def _job(job: tuple[str, dict]) -> dict:
    trip, spec = job
    try:
        with contextlib.redirect_stdout(io.StringIO()):  # the env prints a line per trip
            return run_trip(trip, spec)
    except Exception:
        return {"trip": trip, "key": spec["key"], "seed": spec["seed"], "error": traceback.format_exc()}


def run_jobs(pool, jobs: list, label: str) -> tuple[list, float]:
    """Run the jobs (one trip each); stop with every failure printed."""
    t0, out, n = time.time(), [], len(jobs)
    for i, rec in enumerate(pool.imap_unordered(_job, jobs, chunksize=1), 1):
        out.append(rec)
        if i % max(1, n // 5) == 0 or i == n:
            print(f"  {label}: {i}/{n} trips, {time.time() - t0:.0f} s", flush=True)
    errors = [r for r in out if "error" in r]
    for r in errors:
        print(f"\nJOB FAILED: {r['trip']} {r['key']} seed {r['seed']}\n{r['error']}", file=sys.stderr)
    if errors:
        sys.exit(f"{len(errors)} of {n} trips failed (tracebacks above)")
    return out, time.time() - t0
