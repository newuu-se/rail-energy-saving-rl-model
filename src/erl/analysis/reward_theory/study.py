"""The whole reward-theory study: candidates → trips (parallel) → tests → JSON."""

import dataclasses
import json
import multiprocessing as mp
import os
import sys
import time
from dataclasses import dataclass

from erl.agent.checkpoints import checkpoint_run_config
from erl.analysis.reward_theory.candidates import (
    EXTRA_MEANS,
    checkpoint_spec,
    const_spec,
    fmt,
    grid,
    load_profiles,
    profile_specs,
)
from erl.analysis.reward_theory.checks import analyze
from erl.analysis.reward_theory.report import print_report, result_json
from erl.analysis.reward_theory.runner import run_jobs
from erl.config.control import FLOOR_BAND_MPS, TARGET_SEMANTICS
from erl.config.paths import RESULTS_DIR
from erl.config.reward import WEIGHTS
from erl.config.schedule import DEADLINE_STEPS
from erl.config.training import DISCOUNT, MU_INIT_A, SIGMA_INIT_A


@dataclass
class StudySettings:
    trips: list[str]
    workers: int = 6
    seeds: int = 10
    sigma: float = SIGMA_INIT_A
    grid: tuple[float, float] = (0.30, 1.00)
    step: float = 0.01
    checkpoint: str | None = None
    out: str = str(RESULTS_DIR)
    quick: bool = False

    def validate(self) -> None:
        """Raise ValueError for settings the study cannot run with."""
        if self.step <= 0:
            raise ValueError("--step must be above 0")
        if self.seeds < 2:
            raise ValueError("--seeds must be at least 2 (paired standard errors)")
        if self.checkpoint:
            if not os.path.isfile(self.checkpoint):
                raise ValueError(f"no checkpoint at {self.checkpoint}")
            if len(self.trips) > 1:
                raise ValueError(
                    "checkpoints are per trip: give --trip forward or --trip return with --checkpoint"
                )
            run = checkpoint_run_config(self.checkpoint) or {}
            if run.get("trip") and run["trip"] != self.trips[0]:
                raise ValueError(
                    f"{self.checkpoint} was trained on the {run['trip']} trip, not {self.trips[0]}"
                )


def checkpoint_semantics_warning(checkpoint: str) -> str:
    """The checkpoint's training semantics, warning when they differ from this run's
    (load_policy's own warning is printed inside a worker whose output is dropped)."""
    semantics = (checkpoint_run_config(checkpoint) or {}).get("target_semantics", "target")
    if semantics != TARGET_SEMANTICS:
        print(
            f"WARNING: {checkpoint} was trained under '{semantics}' target semantics; "
            f"it is scored under '{TARGET_SEMANTICS}' (RL_TARGET_SEMANTICS)",
            file=sys.stderr,
        )
    return semantics


def run_study(s: StudySettings) -> None:
    s.validate()
    ckpt_semantics = checkpoint_semantics_warning(s.checkpoint) if s.checkpoint else None
    profiles = load_profiles()
    cfg = {"seeds": s.seeds, "sigma": s.sigma, "step": s.step}

    def ckpt_jobs(trip, seed):
        return [(trip, checkpoint_spec(s.checkpoint, seed))] if s.checkpoint else []

    t_start = time.time()
    print(
        f"reward theory: {', '.join(s.trips)}; {TARGET_SEMANTICS} semantics; sigma_a {s.sigma:g}; "
        f"{s.seeds} seeds; grid {fmt(s.grid[0])}-{fmt(s.grid[1])} step {s.step:g}; {s.workers} workers"
    )
    with mp.get_context("spawn").Pool(s.workers) as pool:
        # Phase 1: mean-action trips (constants slowest first, profiles, checkpoint)
        jobs = []
        for trip in s.trips:
            jobs += [(trip, const_spec(mu)) for mu in grid(*s.grid, s.step)]
            jobs += [(trip, spec) for spec in profile_specs(profiles, trip, None, 0.0)]
            jobs += ckpt_jobs(trip, None)
        recs, t1 = run_jobs(pool, jobs, "mean-action")
        # Phase 2: sampled trips, from 0.03 below the cheapest on-time constant
        jobs = []
        for trip in s.trips:
            ok = [r for r in recs if r["trip"] == trip and r["kind"] == "const" and r["end"] == "on_time"]
            if not ok:
                sys.exit(
                    f"{trip}: no constant target on {fmt(s.grid[0])}-{fmt(s.grid[1])} "
                    f"arrives by the {DEADLINE_STEPS[trip]:,} s deadline"
                )
            c_star = min(ok, key=lambda r: r["energy_kwh"])["mu"]
            mu0 = MU_INIT_A[trip]
            means = set(grid(round(c_star - 0.03, 4), 1.0, s.step)) | set(EXTRA_MEANS)
            means |= {round(mu0 - 0.02, 4), round(mu0 + 0.02, 4)}
            have = {r["key"] for r in recs if r["trip"] == trip}
            # the mean-action trip of every sampled mean (above 1.00: a = 1)
            jobs += [
                (trip, const_spec(m))
                for m in sorted({min(m, 1.0) for m in means})
                if const_spec(m)["key"] not in have
            ]
            for seed in range(s.seeds):
                jobs += [(trip, const_spec(m, seed, s.sigma)) for m in sorted(means)]
                jobs += [(trip, spec) for spec in profile_specs(profiles, trip, seed, s.sigma)]
                jobs += ckpt_jobs(trip, seed)
        recs2, t2 = run_jobs(pool, jobs, "sampled")
    recs += recs2

    for trip in s.trips:
        mine = sorted(
            (r for r in recs if r["trip"] == trip),
            key=lambda r: (r["kind"], r["mu"] or 0.0, r["key"], -1 if r["seed"] is None else r["seed"]),
        )
        analysis = analyze(trip, mine)
        print_report(analysis, mine, cfg, profiles)
        result = result_json(analysis, mine)
        result["settings"] = {
            "target_semantics": TARGET_SEMANTICS,
            "floor_band_mps": FLOOR_BAND_MPS,
            "weights": dataclasses.asdict(WEIGHTS),
            "discount": DISCOUNT,
            "sigma_a": s.sigma,
            "seeds": list(range(s.seeds)),
            "grid": [*s.grid, s.step],
            "extra_means": EXTRA_MEANS,
            "quick": s.quick,
            "checkpoint": s.checkpoint,
            "checkpoint_target_semantics": ckpt_semantics,
            "profile_definition": profiles["definition"],
            "runtime_s": {"mean_action": round(t1, 1), "sampled": round(t2, 1), "workers": s.workers},
        }
        path = os.path.join(s.out, trip, "reward_theory.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(result, f, indent=1)
            f.write("\n")
        print(f"wrote {path}")
    print(
        f"\n{len(recs)} trips in {time.time() - t_start:.0f} s "
        f"(mean-action {t1:.0f} s, sampled {t2:.0f} s, {s.workers} workers)"
    )
