"""Where this project writes its own files.

Everything goes under the work directory: ERL_WORK_DIR (environment or .env), else the
repository root. Tests point it at a temporary folder."""

from pathlib import Path

from erl.config.env_vars import env_str
from erl.config.root import PROJECT_ROOT

WORK_DIR = Path(env_str("ERL_WORK_DIR") or PROJECT_ROOT).resolve()

RESULTS_DIR = WORK_DIR / "results"  # results/<trip>/: baselines, profiles, plots
CHECKPOINT_DIR = WORK_DIR / "checkpoints"  # forward trip; the return trip: return/
LOGS_DIR = WORK_DIR / "logs"  # training logs and the simulator's stderr
# holds this copy and the other ERL-* copies (read only, for the comparison table)
COPIES_DIR = WORK_DIR.parent
COMPARISON_DIR = COPIES_DIR / "comparison"

__all__ = ["PROJECT_ROOT", "WORK_DIR"]


def results_dir(trip: str) -> Path:
    """Everything of one trip: data files here, charts in plots/."""
    return RESULTS_DIR / trip


def plots_dir(trip: str) -> Path:
    return results_dir(trip) / "plots"


def checkpoint_dir(trip: str) -> Path:
    """checkpoints/ for the forward trip, checkpoints/return/ for the return trip."""
    return CHECKPOINT_DIR / "return" if trip == "return" else CHECKPOINT_DIR
