"""The console report and the JSON result of one trip's analysis."""

from erl.analysis.reward_theory.candidates import fmt
from erl.analysis.reward_theory.checks import TripAnalysis
from erl.config.control import TARGET_SEMANTICS
from erl.config.reward import W_PACE
from erl.config.schedule import DEADLINE_STEPS
from erl.config.training import DISCOUNT

VERDICT = {True: "PASS", False: "FAIL"}


def print_report(a: TripAnalysis, recs: list, cfg: dict, profiles: dict) -> None:
    trip, det, det_of, t = a.trip, a.det, a.det_of, a.tests
    n = cfg["seeds"]
    print(
        f"\n=== {trip.upper()} trip: deadline {DEADLINE_STEPS[trip]:,} s, {TARGET_SEMANTICS} semantics, "
        f"sigma_a {cfg['sigma']:g}, {n} seeds, W_PACE {W_PACE:g}, J at gamma {DISCOUNT} ==="
    )
    er = det[a.eco]
    print(f"eco (cheapest on-time constant): {a.eco} = {er['energy_kwh']:.2f} kWh, {er['time_s']:,} s")
    stored = {p["name"]: p for p in profiles.get(trip, [])}
    same = (
        profiles["measured_with"]["target_semantics"] == TARGET_SEMANTICS
        and profiles["measured_with"]["deadline_s"][trip] == DEADLINE_STEPS[trip]
    )
    for k, r in det.items():
        if r["kind"] == "const":
            continue
        line = f"  {k:<34} {r['energy_kwh']:8.2f} kWh {r['time_s']:6,} s  {r['end']}"
        p = stored.get(k.removeprefix("profile ")) if r["kind"] == "profile" else None
        if p is not None:
            ok = abs(r["energy_kwh"] - p["energy_kwh"]) <= 0.01 and r["time_s"] == p["time_s"]
            line += f"  stored {p['energy_kwh']:.2f} / {p['time_s']:,}: " + (
                ("reproduced" if ok else "DIFFERS") if same else "stored under other settings"
            )
        print(line)
    print(f"E* = {a.e_star:.2f} kWh ({a.star}, {det[a.star]['time_s']:,} s)")
    if a.robust_key:
        print(
            f"E*_robust = {det_of(a.robust_key)['energy_kwh']:.2f} kWh ({a.robust_key}, "
            f"0/{n} sampled trips late)"
        )
    else:
        print("E*_robust: none (every sampled candidate had a late trip)")
    print("\nsampled candidates (J +/- SE; noise = sampled - mean-action kWh; time mean/SD/max s):")
    for r in a.rows:
        print(
            f"  {r['key']:<34} J_s {r['J_s']:9.1f} +/- {r['J_s_se']:5.1f}  J_d {r['J_d']:9.1f}  "
            f"{r['energy_s_kwh']:7.1f} kWh  noise {r['noise_cost_kwh']:+6.1f}  late {r['p_late']:4.0%}  "
            f"{r['time_mean_s']:6.0f} / {r['time_sd_s']:3.0f} / {r['time_max_s']:,}"
        )
    t1, t2 = t["T1"], t["T2"]
    print(
        f"\nT1 {VERDICT[t1['pass']]}  argmax J_d = {a.best_d}, {t1['energy_kwh']:.2f} kWh, {t1['end']}: "
        f"{t1['gap_kwh']:+.2f} kWh over E* (limit: on time, 1)"
    )
    print(
        f"T2 {VERDICT[t2['pass']]}  argmax J_s = {a.best_s}, mean-action {t2['mean_action_energy_kwh']:.2f} kWh, "
        f"{t2['mean_action_end']}, sampled late {t2['p_late']:.0%}: {t2['gap_kwh']:+.2f} kWh over E* "
        "(limit: on time, 2)"
    )
    print("T3 the reward's picks by W_PACE (energy gap to E*, kWh):")
    for row in a.t3_table:
        mark = "  <- current" if row["w_pace"] == W_PACE else ""
        late_d = "" if row["det_end"] == "on_time" else f" {row['det_end'].upper()}"
        late_s = f" late {row['samp_p_late']:.0%}" if row["samp_p_late"] else ""
        print(
            f"     W_PACE {row['w_pace']:>5g}: mean action {row['det_pick']:<34} {row['det_gap_kwh']:+7.2f}{late_d}   "
            f"sampled {row['samp_pick']:<34} {row['samp_gap_kwh']:+7.2f}{late_s}{mark}"
        )
    calm_txt = (
        f"{a.slope_calm:+.2f} reward per 0.01 over {a.n_calm} on-time means below 1.00"
        if a.n_calm >= 3 and a.slope_calm is not None
        else f"needs at least 3 on-time means below 1.00, has {a.n_calm}"
    )
    print(
        f"T4 {VERDICT[t['T4']['pass']]}  slope of J_s - J_d: {calm_txt} (limit +/-1); "
        f"over all means {fmt(a.mus.min())}-{fmt(a.mus.max())}: {a.slope:+.2f} (information)"
    )
    w5 = a.t5_worst
    rise = (
        f"{'trap' if w5['trap'] else 'largest rise'} {fmt(w5['from'])} -> {fmt(w5['to'])}: "
        f"{w5['rise']:+.1f} (paired SE {w5['se']:.1f})"
        if w5
        else "J_s never rises"
    )
    fall = a.const_rows[a.t5_start]["J_s"] - a.const_rows[-1]["J_s"]
    print(
        f"T5 {VERDICT[t['T5']['pass']]}  from argmax J_s {fmt(a.mus[a.t5_start])} up to {fmt(a.mus.max())}: "
        f"{rise} (limit: 2 SE and {a.t5_tolerance:g}); J_s falls {fall:.1f} in all"
    )
    print(
        f"T6 {VERDICT[t['T6']['pass']]}  Spearman(J_d, J_s) over {len(a.const_rows)} constant means = "
        f"{a.rho:.3f} (limit 0.95)"
    )
    mu0, m7, se7, eco_mu = a.t7
    print(
        f"T7 {VERDICT[t['T7']['pass']]}  J_s({fmt(mu0 + 0.02)}) - J_s({fmt(mu0 - 0.02)}) = {m7:+.1f} +/- {se7:.1f} "
        f"(paired SE); eco {fmt(eco_mu)} is {'below' if eco_mu < mu0 else 'above'} the start {fmt(mu0)}"
    )
    print("policy-gradient SNR: not computed (needs a fitted critic)")
    err = max(r["self_check_err"] for r in recs)
    print(
        f"self-check: {len(recs)} trips, max |rescored - env reward| = {err:.2e} "
        f"(current weights, gamma 1 and {DISCOUNT})"
    )


def result_json(a: TripAnalysis, recs: list) -> dict:
    """What results/<trip>/reward_theory.json stores (settings are added by the study)."""
    det, det_of = a.det, a.det_of
    er = det[a.eco]
    return {
        "trip": a.trip,
        "deadline_s": DEADLINE_STEPS[a.trip],
        "mu_init_a": a.t7[0],
        "eco": {"key": a.eco, "energy_kwh": er["energy_kwh"], "time_s": er["time_s"]},
        "E_star": {"key": a.star, "energy_kwh": a.e_star, "time_s": det[a.star]["time_s"]},
        "E_star_robust": (
            {"key": a.robust_key, "energy_kwh": det_of(a.robust_key)["energy_kwh"]} if a.robust_key else None
        ),
        "tests": a.tests,
        "policy_gradient_snr": "not computed: needs a fitted critic",
        "sampled": a.rows,
        "self_check_max_err": max(r["self_check_err"] for r in recs),
        "trips": recs,
    }
