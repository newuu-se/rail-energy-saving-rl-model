"""Building the plan rows of one evaluated trip (see the package docstring)."""

import bisect
import csv
import itertools
import os

from erl.config.external import LINKS_FILE
from erl.config.paths import results_dir
from erl.route.track import averaged, trip_track
from erl.route.trips import trains_file_for

FIELDS = [
    "from_m",
    "to_m",
    "clock_in",
    "time_in_s",
    "limit_kmh",
    "target_pct",
    "target_kmh",
    "mode",
    "speed_in_kmh",
    "speed_out_kmh",
    "stop",
    "energy_kwh",
    "grade_perc",
    "curvature_perc",
]


def clock(s: float) -> str:
    """Seconds as h:mm:ss."""
    s = round(s)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


def profile_path(trip: str, stochastic: bool) -> str:
    suffix = "_stochastic" if stochastic else ""
    return os.path.join(results_dir(trip), f"action_profile{suffix}.csv")


def build_plan(
    trip: str,
    stochastic: bool = False,
    bin_m: float = 50.0,
    links_file: str = LINKS_FILE,
    trains_file: str | None = None,
) -> tuple[list, dict]:
    """The plan rows of one evaluated trip, and the trip's totals from its profile."""
    src = profile_path(trip, stochastic)
    with open(src) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{src} is empty")

    # the departure (second 0: standing at 0 m) and then one row per simulated second
    t = [0.0] + [float(r["time_s"]) for r in rows]
    x = [0.0] + [float(r["position_m"]) for r in rows]
    v = [0.0] + [float(r["speed_mps"]) for r in rows]
    e = [0.0] + [float(r["energy_consumed_kwh_cum"]) for r in rows]
    if any(b < a for a, b in itertools.pairwise(x)):
        raise ValueError(f"{src}: position goes backwards")

    def at(pos: float, series: list) -> float:
        """The series' value when the train reached pos (linear between seconds)."""
        i = bisect.bisect_left(x, pos)
        if i == 0:
            return series[0]
        if i >= len(x):
            return series[-1]
        f = (pos - x[i - 1]) / (x[i] - x[i - 1])
        return series[i - 1] + f * (series[i] - series[i - 1])

    def row_at(pos: float) -> dict:
        """The simulated second that carried the train across pos (its target was in effect)."""
        i = min(max(bisect.bisect_left(x, pos), 1), len(x) - 1)
        return rows[i - 1]

    end = x[-1]
    if not links_file:
        raise ValueError("LINK_FILE is not set (environment or .env)")
    trains = trains_file or trains_file_for(trip)
    if not trains:
        raise ValueError(f"the {trip} trip's trains file is not set (environment or .env)")
    segs, length = trip_track(links_file, trains)
    if abs(length - end) > 1.0:  # the route files must be the ones the trip was driven on
        raise ValueError(f"{trip}: the links file's route is {length:.1f} m, the evaluated trip {end:.1f} m")
    out, start = [], 0.0
    while start < end - 1e-6:
        stop_at = min(start + bin_m, end)
        first = row_at(start)
        lo = bisect.bisect_left(x, start)
        hi = bisect.bisect_left(x, stop_at)
        inside = rows[max(lo - 1, 0) : max(hi - 1, lo)] or [first]  # the seconds on the stretch
        a = float(first["action"])
        limit = float(first["speed_limit_mps"])
        coast_share = sum(int(r["coasting"]) for r in inside) / len(inside)
        out.append(
            {
                "from_m": round(start),
                "to_m": round(stop_at),
                "clock_in": clock(at(start, t)),
                "time_in_s": round(at(start, t)),
                "limit_kmh": round(min(float(r["speed_limit_mps"]) for r in [*inside, first]) * 3.6, 1),
                "target_pct": "coast" if a == 0.0 else round(100 * a, 1),
                "target_kmh": 0.0 if a == 0.0 else round(a * limit * 3.6, 1),
                "mode": "coast" if coast_share > 0.5 else "drive",
                "speed_in_kmh": round(at(start, v) * 3.6, 1),
                "speed_out_kmh": round(at(stop_at, v) * 3.6, 1),
                "stop": int(any(float(r["speed_mps"]) < 0.01 for r in inside)),
                "energy_kwh": round(at(stop_at, e) - at(start, e), 3),
                "grade_perc": round(averaged(segs, start, stop_at, 2), 3),
                "curvature_perc": round(averaged(segs, start, stop_at, 3), 3),
            }
        )
        start = stop_at
    return out, {"src": src, "arrival_s": t[-1], "energy_kwh": e[-1], "distance_m": end}


def write_csv(trip: str, stochastic: bool, bin_m: float) -> str:
    """Write results/<trip>/speed_plan_<bin>m[_stochastic].csv; return its path."""
    out, info = build_plan(trip, stochastic, bin_m)
    suffix = "_stochastic" if stochastic else ""
    dst = os.path.join(results_dir(trip), f"speed_plan_{bin_m:g}m{suffix}.csv")
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out)
    drive = sum(r["mode"] == "drive" for r in out)
    print(
        f"{trip} trip ({'sampled' if stochastic else 'mean'} actions): {len(out)} stretches of {bin_m:g} m, "
        f"{drive} drive / {len(out) - drive} coast, {sum(r['stop'] for r in out)} with a stop, "
        f"arrival {clock(info['arrival_s'])}, {sum(r['energy_kwh'] for r in out):.1f} kWh "
        f"(profile: {info['energy_kwh']:.1f} kWh)"
    )
    print(f"→ {os.path.relpath(dst)}")
    return dst
