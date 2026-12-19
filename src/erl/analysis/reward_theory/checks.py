"""The ground truth and the tests T1-T7 for one trip (see the package docstring)."""

import dataclasses
import sys
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from erl.analysis.reward_theory.candidates import W_PACE_TABLE, const_spec
from erl.analysis.reward_theory.scoring import paired, ranks, score
from erl.config.reward import W_ENERGY, W_PACE, WEIGHTS, RewardWeights
from erl.config.schedule import DEADLINE_STEPS
from erl.config.training import MU_INIT_A


@dataclass
class TripAnalysis:
    """Everything the report prints and the JSON stores for one trip."""

    trip: str
    det: dict  # key -> mean-action trip
    rows: list  # one per sampled candidate
    const_rows: list
    mus: np.ndarray
    star: str
    e_star: float
    eco: str
    best_d: str
    best_s: str
    robust_key: str | None
    tests: dict
    t3_table: list
    slope: float
    slope_calm: float | None
    n_calm: int
    t5_start: int
    t5_worst: dict | None
    t5_tolerance: float
    rho: float
    t7: tuple[float, float, float, float]  # mu0, diff, se, eco mu
    det_of: Callable[[str], dict] = field(repr=False)


def analyze(trip: str, recs: list) -> TripAnalysis:
    """Ground truth and the tests for one trip's records."""
    det = {r["key"]: r for r in recs if r["seed"] is None}
    samp: dict[str, list] = {}
    for r in sorted((r for r in recs if r["seed"] is not None), key=lambda r: r["seed"]):
        samp.setdefault(r["key"], []).append(r)

    def det_of(key: str) -> dict:  # the mean-action trip of a sampled candidate
        r0 = samp[key][0]
        return det[const_spec(min(r0["mu"], 1.0))["key"]] if r0["kind"] == "const" else det[key]

    def picks(w: RewardWeights) -> tuple[str, str, dict]:
        jd = {k: score(r, w) for k, r in det.items()}
        js = {k: np.array([score(r, w) for r in rs]) for k, rs in samp.items()}
        return max(jd, key=jd.__getitem__), max(js, key=lambda k: js[k].mean()), js

    def p_late(key: str) -> float:  # share of a sampled candidate's trips not on time
        return float(np.mean([r["end"] != "on_time" for r in samp[key]]))

    on_time = {k: r for k, r in det.items() if r["end"] == "on_time"}
    if not on_time:
        sys.exit(f"{trip}: no mean-action candidate arrives by the {DEADLINE_STEPS[trip]:,} s deadline")
    star = min(on_time, key=lambda k: on_time[k]["energy_kwh"])
    e_star = on_time[star]["energy_kwh"]
    consts_ok = [k for k, r in on_time.items() if r["kind"] == "const"]
    # eco: the CHEAPEST on-time constant
    eco = min(consts_ok, key=lambda k: on_time[k]["energy_kwh"])
    best_d, best_s, js = picks(WEIGHTS)
    robust = [
        k
        for k, rs in samp.items()
        if det_of(k)["end"] == "on_time" and all(r["end"] == "on_time" for r in rs)
    ]
    robust_key = min(robust, key=lambda k: det_of(k)["energy_kwh"]) if robust else None

    rows = []
    for k, rs in samp.items():
        E = np.array([r["energy_kwh"] for r in rs])
        T = np.array([r["time_s"] for r in rs])
        d = det_of(k)
        rows.append(
            {
                "key": k,
                "kind": rs[0]["kind"],
                "mu": rs[0]["mu"],
                "J_s": float(js[k].mean()),
                "J_s_se": float(js[k].std(ddof=1) / np.sqrt(len(rs))),
                "J_d": score(d),
                "energy_s_kwh": float(E.mean()),
                "energy_d_kwh": d["energy_kwh"],
                "noise_cost_kwh": float(E.mean() - d["energy_kwh"]),
                "p_late": float(np.mean([r["end"] != "on_time" for r in rs])),
                "time_mean_s": float(T.mean()),
                "time_sd_s": float(T.std(ddof=1)),
                "time_max_s": int(T.max()),
            }
        )
    rows.sort(key=lambda r: (r["kind"] != "const", r["mu"] or 0.0, r["key"]))
    const_rows = [r for r in rows if r["kind"] == "const"]
    mus = np.array([r["mu"] for r in const_rows])
    by_mu = {r["mu"]: r["key"] for r in const_rows}
    tests: dict = {}

    # T1, T2. A late pick can use LESS energy than E* (negative gap), so on time is required.
    gap1 = det[best_d]["energy_kwh"] - e_star
    end1 = det[best_d]["end"]
    tests["T1"] = {
        "pass": end1 == "on_time" and gap1 <= 1.0,
        "argmax_J_d": best_d,
        "end": end1,
        "energy_kwh": det[best_d]["energy_kwh"],
        "gap_kwh": gap1,
    }
    gap2 = det_of(best_s)["energy_kwh"] - e_star
    end2 = det_of(best_s)["end"]
    tests["T2"] = {
        "pass": end2 == "on_time" and gap2 <= 2.0,
        "argmax_J_s": best_s,
        "mean_action_end": end2,
        "p_late": p_late(best_s),
        "mean_action_energy_kwh": det_of(best_s)["energy_kwh"],
        "gap_kwh": gap2,
    }
    # T3
    table = []
    for wp in sorted(set(W_PACE_TABLE) | {W_PACE}):
        pd, ps, _ = picks(dataclasses.replace(WEIGHTS, pace=wp))
        table.append(
            {
                "w_pace": wp,
                "det_pick": pd,
                "det_gap_kwh": det[pd]["energy_kwh"] - e_star,
                "det_end": det[pd]["end"],
                "samp_pick": ps,
                "samp_gap_kwh": det_of(ps)["energy_kwh"] - e_star,
                "samp_p_late": p_late(ps),
            }
        )
    tests["T3"] = {"table": table}
    # T4. The noise cost alone: the means below 1.00 whose trips are all on time. Late
    # means move J_s - J_d through the late seconds (one late sampled trip moves its
    # mean's J_s by about 7,000 / seeds), and from 1.00 up the clip switches the noise
    # (and the smoothness charge it causes) off. In the first full forward run the
    # slope was +0.13 over these, -0.46 over all 35 means and -1.30 over 0.69-1.00.
    y = np.array([r["J_s"] - r["J_d"] for r in const_rows])
    slope = float(np.polyfit(mus, y, 1)[0]) * 0.01
    calm = np.array(
        [r["mu"] < 1.0 and r["p_late"] == 0 and det_of(r["key"])["end"] == "on_time" for r in const_rows]
    )
    slope_calm = float(np.polyfit(mus[calm], y[calm], 1)[0]) * 0.01 if calm.sum() > 1 else None
    # The verdict uses the calm means: at least 3, else it cannot be judged (FAIL).
    tests["T4"] = {
        "pass": slope_calm is not None and calm.sum() >= 3 and abs(slope_calm) <= 1.0,
        "slope_per_0.01_on_time_below_1": slope_calm,
        "n_means_on_time_below_1": int(calm.sum()),
        "slope_per_0.01_all_means": slope,
        "means": [float(mus.min()), float(mus.max())],
    }
    # T5. Each mean above the argmax against the LOWEST J_s at a smaller mean from the
    # argmax up (paired), so a rise spread over many small grid steps still counts. A
    # rise must exceed both 2 paired SE and the reward of 1 kWh (T1's tolerance): past
    # 1.00 the clip leaves J_s nearly flat (forward 1.05 -> 1.10: +0.5, SE 0.5). The
    # running minimum is taken over means with no late sampled trip (plus the argmax):
    # one late trip (about -7,000 / seeds) would otherwise become the minimum and hide a
    # later trap inside its own standard error.
    start = int(np.argmax([r["J_s"] for r in const_rows]))
    tol = W_ENERGY * 1.0
    steps = []
    for i in range(start + 1, len(mus)):
        pool = [j for j in range(start, i) if j == start or const_rows[j]["p_late"] == 0]
        low = min(pool, key=lambda j: const_rows[j]["J_s"])
        m, se = paired(js[by_mu[mus[i]]], js[by_mu[mus[low]]])
        steps.append(
            {
                "from": float(mus[low]),
                "to": float(mus[i]),
                "rise": m,
                "se": se,
                "trap": bool(m > 2 * se and m > tol),
            }
        )
    traps = [st for st in steps if st["trap"]]
    # reported: the failing step with the largest rise / SE, else the largest rise
    worst = (
        max(traps, key=lambda st: st["rise"] / max(st["se"], 1e-12))
        if traps
        else max((st for st in steps if st["rise"] > 0), key=lambda st: st["rise"], default=None)
    )
    tests["T5"] = {
        "pass": not any(s["trap"] for s in steps),
        "largest_rise": worst,
        "tolerance_reward": tol,
        "steps": steps,
    }
    # T6
    rho = float(
        np.corrcoef(
            ranks(np.array([r["J_d"] for r in const_rows])),
            ranks(np.array([r["J_s"] for r in const_rows])),
        )[0, 1]
    )
    tests["T6"] = {"pass": rho >= 0.95, "spearman": rho, "n_means": len(const_rows)}
    # T7
    mu0 = MU_INIT_A[trip]
    lo_k = const_spec(round(mu0 - 0.02, 4))["key"]
    hi_k = const_spec(round(mu0 + 0.02, 4))["key"]
    m7, se7 = paired(js[hi_k], js[lo_k])
    eco_mu = det[eco]["mu"]
    toward = m7 < 0 if eco_mu < mu0 else (m7 > 0 if eco_mu > mu0 else abs(m7) <= 2 * se7)
    tests["T7"] = {"pass": bool(toward), "mu0": mu0, "diff": m7, "se": se7, "eco_mu": eco_mu}
    for t in tests.values():
        if "pass" in t:
            t["pass"] = bool(t["pass"])

    return TripAnalysis(
        trip=trip,
        det=det,
        rows=rows,
        const_rows=const_rows,
        mus=mus,
        star=star,
        e_star=e_star,
        eco=eco,
        best_d=best_d,
        best_s=best_s,
        robust_key=robust_key,
        tests=tests,
        t3_table=table,
        slope=slope,
        slope_calm=slope_calm,
        n_calm=int(calm.sum()),
        t5_start=start,
        t5_worst=worst,
        t5_tolerance=tol,
        rho=rho,
        t7=(mu0, m7, se7, eco_mu),
        det_of=det_of,
    )
