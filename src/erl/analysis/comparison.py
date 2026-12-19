"""The rows of the cross-copy comparison table (forward trip only, on purpose): the
NeTrainSim driver, each ERL copy's RL policy and the best on-time constant target."""

import json
import os

from erl.analysis.result_files import (
    baseline_frac,
    best_on_time_baseline,
    erl_copies,
    semantics_label,
    semantics_of,
)
from erl.analysis.training_log import training_time
from erl.config.schedule import DEADLINE_STEPS

TABLE_TRIP = "forward"
# Column groups: each RL policy driven with its mean action and with sampled actions
# (evaluate without and with --stochastic): (key, eval file suffix, title). The driver
# and the constant target have no such choice, so both groups show the same numbers.
TABLE_MODES = (
    ("mean", "", "Deterministic (mean / argmax)"),
    ("sampled", "_stochastic", "Sampled actions"),
)


def table_cell(trip: str, time_s, kwh, arrived=True, note=None) -> dict:
    late_s = int(time_s) - DEADLINE_STEPS[trip]
    return {
        "time_s": int(time_s),
        "kwh": float(kwh),
        "arrived": arrived,
        "on_time": arrived and late_s <= 0,
        "late_s": max(late_s, 0),
        "note": note,
    }


def sort_runs(runs: list[dict]) -> list[dict]:
    """Fewest actions first, the continuous copy (n_actions None) last."""
    return sorted(runs, key=lambda r: (r["n_actions"] is None, r["n_actions"] or 0))


def comparison_rows() -> list[dict]:
    """One row per run, with a cell per action mode (TABLE_MODES; missing if that mode
    was not evaluated). Rows: [driver, *RL runs, best on-time constant]; each has a
    "kind" (driver / rl / constant). Colours are assigned by the plotting layer."""
    trip = TABLE_TRIP
    driver: dict = {"run": "NeTrainSim driver", "kind": "driver"}
    constant: dict = {"run": "Best on-time constant", "kind": "constant"}
    rl: dict[str, dict] = {}
    records: list[dict] = []
    newest, driver_cell = 0.0, None
    for repo in erl_copies():
        d = os.path.join(repo, "results", trip)
        run = None
        for mode, suffix, _title in TABLE_MODES:
            path = os.path.join(d, f"eval_summary{suffix}.json")
            if os.path.isfile(path):
                with open(path) as f:
                    s = json.load(f)
                run = f"RL policy ({s['policy']}{semantics_label(s)})"
                row = rl.setdefault(
                    run,
                    {
                        "run": run,
                        "kind": "rl",
                        "n_actions": s.get("n_actions"),  # None: continuous
                        "action_space": s.get("action_space"),
                    },
                )
                row[mode] = table_cell(
                    trip, s["trip_time_s"], s["energy_consumed_kwh"], s.get("arrived", True)
                )
                # what the copy calls it: "mean" (continuous), "argmax" (discrete)
                row[mode]["actions"] = s.get("actions", mode)
        if run:
            rl[run]["training"] = training_time(repo, trip)
        # the driver is the same in every copy: the newest compare-driver run
        path = os.path.join(d, "compare_driver.json")
        if os.path.isfile(path) and os.path.getmtime(path) > newest:
            with open(path) as f:
                c = json.load(f)
            t = c["runs"].get("NeTrainSim driver")
            if t:
                newest = os.path.getmtime(path)
                driver_cell = table_cell(trip, t["trip_time_s"], t["energy_consumed_kwh"])
                # the driver may run on its own route files (e.g. oct-2026)
                route = c.get("driver_route")
                driver["run"] = "NeTrainSim driver" + (f" ({route})" if route else "")
        path = os.path.join(d, "baselines.json")
        if os.path.isfile(path):
            with open(path) as f:
                payload = json.load(f)
            # copies can differ in target semantics: the note names it
            records += [
                dict(r, target_semantics=semantics_of(payload))
                for r in payload["records"]
                if r.get("arrived", True)
            ]
    best = best_on_time_baseline(trip, records)
    for mode, _suffix, _title in TABLE_MODES:
        if driver_cell:
            driver[mode] = driver_cell
        if best:
            constant[mode] = table_cell(
                trip,
                best["steps"],
                best["energy_kwh"],
                note=f"target {round(100 * baseline_frac(best), 1):g} %"
                + (f", {best['target_semantics']}" if best["target_semantics"] != "target" else ""),
            )
    return [driver, *sort_runs(list(rl.values())), constant]
