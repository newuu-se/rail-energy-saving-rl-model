"""NeTrainSim's normal mode (no -I): its own driver runs the whole trip.

The driver drives full power up to the speed limit, holds it, and brakes for the next
lower limit or the stop. The trip is written as a trajectory CSV (-e true -i <file>).
"""

import csv
import os
import subprocess

import numpy as np


def run_driver(
    binary: str, nodes_file: str, links_file: str, trains_file: str, outdir: str, name: str
) -> str:
    """Run the driver once; return the path of its trajectory CSV
    (<outdir>/<name>_trajectory.csv, summary <name>_summary.txt)."""
    os.makedirs(outdir, exist_ok=True)
    trajectory = f"{name}_trajectory.csv"
    subprocess.run(
        [
            binary,
            "-n",
            nodes_file,
            "-l",
            links_file,
            "-t",
            trains_file,
            "-o",
            outdir,
            "-s",
            f"{name}_summary.txt",
            "-e",
            "true",
            "-i",
            trajectory,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    return os.path.join(outdir, trajectory)


def load_trajectory(path: str) -> dict:
    """A driver trajectory: time, km, speed, cumulative energy consumed, regenerated.

    The trajectory gives the NET energy of each second. Seconds with positive energy are
    consumption and negative ones regeneration, the same split NeTrainSim's summary
    file reports."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    energy = np.array([float(r["EnergyConsumption_KWH"]) for r in rows])
    return {
        "time_s": np.array([float(r["TStep_s"]) + 1 for r in rows]),
        "km": np.array([float(r["TravelledDistance_m"]) for r in rows]) / 1000.0,
        "speed": np.array([float(r["Speed_mps"]) for r in rows]),
        "consumed": np.cumsum(np.clip(energy, 0, None)),
        "regenerated": -np.clip(energy, None, 0).sum(),
    }
