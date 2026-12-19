#!/usr/bin/env python3
"""A stand-in for the NeTrainSim binary, for tests only.

It speaks the same protocol as the real simulator's interactive mode (-I): one JSON
command per line on stdin ({"coast": true} or {"target_frac": f}), one state line
"NTS_JSON {...}" per simulated second on stdout, with every field the RL layer reads.
Without -I it drives the trip itself (full speed) and writes a trajectory CSV with
the columns compare-driver reads.

The physics is deliberately simple and deterministic (no randomness), so two runs of
the same commands give byte-identical states. It is not the real simulator: numbers
from it say nothing about the real train.

Only the Python standard library is used, so it runs under any python3.
"""

import argparse
import csv
import json
import os
import sys

MASS_KG = 295_000.0
ACCEL_MAX = 0.6  # m/s², traction
BRAKE_MAX = 0.8  # m/s², service brake
NOTCH_MAX = 8


def read_links(path):
    with open(path) as f:
        rows = [line.split() for line in f.readlines()[2:] if line.strip()]
    return [
        {
            "from": int(r[1]),
            "to": int(r[2]),
            "length": float(r[3]),
            "limit": float(r[4]),
            "grade": float(r[6]),
            "curvature": float(r[7]),
        }
        for r in rows
    ]


def read_path(trains_file):
    with open(trains_file) as f:
        f.readline()
        f.readline()
        path = f.readline().split()[1].split(",")
    return int(path[0]), int(path[-1])


class Track:
    """The links in the direction of travel, as (start m, end m, limit, grade, curvature)."""

    def __init__(self, links_file, trains_file):
        links = read_links(links_file)
        first, last = read_path(trains_file)
        reverse = first > last
        if reverse:
            links = [dict(lk, grade=-lk["grade"]) for lk in reversed(links)]
        self.segments, start = [], 0.0
        for lk in links:
            self.segments.append((start, start + lk["length"], lk["limit"], lk["grade"], lk["curvature"]))
            start += lk["length"]
        self.length = start

    def at(self, x):
        for seg in self.segments:
            if x < seg[1]:
                return seg
        return self.segments[-1]

    def ahead(self, x, window, k):
        """Mean grade (k=3) or lowest limit (k=2) over [x, x + window]."""
        segs = [s for s in self.segments if s[1] > x and s[0] < x + window] or [self.segments[-1]]
        values = [s[k] for s in segs]
        return min(values) if k == 2 else sum(values) / len(values)


class Train:
    def __init__(self, track):
        self.track = track
        self.x = self.v = self.a = 0.0
        self.consumed = self.regenerated = 0.0
        self.t = 0
        self.notch = 0
        self.coasting = True
        self.cap = 0.0

    def step(self, command):
        _start, _end, limit, grade, curvature = self.track.at(self.x)
        resistance = 0.02 + 0.0981 * grade + 0.001 * curvature  # m/s² equivalent
        self.coasting = bool(command.get("coast"))
        if self.coasting:
            target = limit
            a = -resistance
            if self.v + a > limit:  # the simulator still brakes for the limit
                a = limit - self.v
        else:
            target = min(limit, float(command["target_frac"]) * limit)
            if self.v < target:
                a = min(ACCEL_MAX, target - self.v)
            else:
                a = max(-BRAKE_MAX, target - self.v)
        if self.v + a < 0.0:
            a = -self.v
        self.cap = target
        power_a = a + resistance
        energy = MASS_KG * power_a * max(self.v + a / 2, 0.0) / 3.6e6
        if a > 0 and not self.coasting:
            self.consumed += max(energy, 0.0)
            self.notch = min(NOTCH_MAX, max(1, round(NOTCH_MAX * a / ACCEL_MAX)))
        else:
            if a < -resistance:
                self.regenerated += 0.5 * MASS_KG * (-a) * self.v / 3.6e6
            self.notch = 0
        self.a = a
        self.v += a
        self.x = min(self.x + self.v, self.track.length)
        self.t += 1

    def state(self):
        _s, _e, limit, grade, curvature = self.track.at(self.x)
        remaining = self.track.length - self.x
        return {
            "timestep": self.t,
            "speed_mps": round(self.v, 6),
            "position_m": round(self.x, 6),
            "grade_perc": grade,
            "curvature_perc": curvature,
            "remaining_dist_m": round(remaining, 6),
            "energy_kwh": round(self.consumed - self.regenerated, 9),
            "energy_consumed_kwh_cum": round(self.consumed, 9),
            "energy_regenerated_kwh_cum": round(self.regenerated, 9),
            "energy_net_kwh_cum": round(self.consumed - self.regenerated, 9),
            "speed_limit_mps": limit,
            "link_max_speed_mps": limit,
            "applied_cap_mps": round(self.cap, 6),
            "acceleration_mps2": round(self.a, 6),
            "notch": self.notch,
            "notch_max": NOTCH_MAX,
            "coasting": self.coasting,
            "grade_ahead_perc": [round(self.track.ahead(self.x, w, 3), 6) for w in (500, 1000, 2000)],
            "speed_limit_min_ahead_mps": [self.track.ahead(self.x, w, 2) for w in (500, 1000, 2000)],
            "next_stop_m": round(remaining, 6),
            "terminated": remaining <= 1e-9,
        }


def interactive(train):
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        train.step(json.loads(line))
        print("debug line the RL layer must skip", flush=True)
        print("NTS_JSON " + json.dumps(train.state()), flush=True)
        if train.state()["terminated"]:
            break


def drive(train, outdir, trajectory):
    with open(os.path.join(outdir, trajectory), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["TrainNo", "TStep_s", "TravelledDistance_m", "Speed_mps", "EnergyConsumption_KWH"])
        net = 0.0
        while not train.state()["terminated"] and train.t < 100_000:
            train.step({"target_frac": 1.0})
            s = train.state()
            step_net = s["energy_net_kwh_cum"] - net
            net = s["energy_net_kwh_cum"]
            w.writerow([0, train.t - 1, s["position_m"], s["speed_mps"], step_net])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-n", required=True)
    p.add_argument("-l", required=True)
    p.add_argument("-t", required=True)
    p.add_argument("-p", default="1.0")
    p.add_argument("-o", default=".")
    p.add_argument("-s", default="summary.txt")
    p.add_argument("-e", default="false")
    p.add_argument("-i", default="trajectory.csv")
    p.add_argument("-I", action="store_true")
    args = p.parse_args()
    for path in (args.n, args.l, args.t):
        if not os.path.isfile(path):
            sys.exit(f"fake simulator: {path} not found")
    train = Train(Track(args.l, args.t))
    if args.I:
        interactive(train)
    else:
        drive(train, args.o, args.i)


if __name__ == "__main__":
    main()
