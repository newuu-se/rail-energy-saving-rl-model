"""The candidate policies a study drives: constants, reference profiles, a checkpoint."""

import json
from pathlib import Path

import numpy as np

PROFILES_FILE = Path(__file__).with_name("reference_profiles.json")
# Means past 1.00: the mean head is unbounded and a sample is clipped at a = 1, so
# above 1 the noise fades out. Under "target" semantics that made a plateau that beat
# the means just below 1 (2026-11-28: forward sampled reward -697.7 at 1.00, -637.0 at
# 1.05); T5 looks for it.
EXTRA_MEANS = [1.02, 1.05, 1.10]
W_PACE_TABLE = [0, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20]


def fmt(mu: float) -> str:
    """A mean for keys and reports: '0.85', or more digits when it has them."""
    return f"{mu:.2f}" if abs(mu - round(mu, 2)) < 1e-9 else f"{mu:g}"


def const_spec(mu: float, seed=None, sigma: float = 0.0) -> dict:
    return {"kind": "const", "key": f"const {fmt(mu)}", "mu": mu, "seed": seed, "sigma": sigma}


def profile_specs(profiles: dict, trip: str, seed, sigma: float) -> list[dict]:
    return [
        {
            "kind": "profile",
            "key": f"profile {p['name']}",
            "mu": None,
            "seed": seed,
            "sigma": sigma,
            "breaks_frac": p["breaks_frac"],
            "targets": p["targets"],
        }
        for p in profiles.get(trip, [])
    ]


def checkpoint_spec(path: str, seed) -> dict:
    return {"kind": "checkpoint", "key": "checkpoint", "mu": None, "seed": seed, "path": path}


def grid(lo: float, hi: float, step: float) -> list[float]:
    """lo, lo + step, ... never past hi: 0.72 to 1.00 in 0.05 steps ends at 0.97."""
    return [round(lo + i * step, 4) for i in range(int(np.floor((hi - lo) / step + 1e-9)) + 1)]


def load_profiles(path: str | Path = PROFILES_FILE) -> dict:
    with open(path) as f:
        return json.load(f)


def spec_action(spec: dict, position_frac: float, rng: np.random.Generator | None) -> float:
    """The action of a constant or profile candidate at a position (fraction of the
    route): its mean action (the policy's mode, clipped), or a PPO-exact sample."""
    if spec["kind"] == "const":
        mu = spec["mu"]
    else:  # profile: the section holding the train's position now
        mu = spec["targets"][int(np.searchsorted(spec["breaks_frac"], position_frac, side="right"))]
    if rng is None:
        return min(max(mu, 0.0), 1.0)
    raw = 2 * mu - 1 + 2 * spec.get("sigma", 0.0) * rng.standard_normal()
    return (min(max(raw, -1.0), 1.0) + 1) / 2
