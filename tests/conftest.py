"""Test setup: a fake simulator, a tiny synthetic route, and a temporary work dir.

erl reads its settings from the environment when a module is first imported, so they
are set here, before any test imports erl. Explicit values (empty ones included) also
keep a developer's .env out of the tests: python-dotenv never overrides a variable that
is already set.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
REPO = TESTS.parent
FAKE_SIM = TESTS / "fakes" / "fake_netrainsim.py"
ROUTE = TESTS / "fixtures" / "route"
WORK_DIR = Path(tempfile.mkdtemp(prefix="erl-tests-")) / "ERL-test-copy"

TEST_ENV = {
    "NETRAINSIM_BIN": str(FAKE_SIM),
    "NETRAINSIM_OUTPUT_DIR": "",
    "NODE_FILE": str(ROUTE / "nodesFile_test.dat"),
    "LINK_FILE": str(ROUTE / "linksFile_test.dat"),
    "TRAIN_FILE": str(ROUTE / "trainsFile_test.dat"),
    "TRAIN_RETURN_FILE": str(ROUTE / "train_return_test.dat"),
    "REAL_SPEED_LINK_FILE": str(ROUTE / "linksFile_test.dat"),
    "DRIVER_NODE_FILE": "",
    "DRIVER_LINK_FILE": "",
    "DRIVER_TRAIN_FILE": "",
    "ERL_COPIES_DIRS": "",
    "ERL_WORK_DIR": str(WORK_DIR),
    # The full-speed trip takes 145 s on the test route; 50 % of the limit takes 275 s.
    "RL_SCHEDULE_FORWARD_S": "260",
    "RL_SCHEDULE_RETURN_S": "260",
    "RL_ARRIVAL_MARGIN_S": "60",
    "RL_TARGET_SEMANTICS": "floor",
    "RL_ADVANTAGE": "batch",
    "RL_W_PACE": "0",
    "RL_W_ENERGY": "",
    "RL_W_SMOOTH": "",
    "RL_W_OVERSPEED": "",
    "RL_W_ARRIVAL_BONUS": "",
    "RL_W_TIMEOUT_PENALTY": "",
    "RL_ON_TIME_BONUS": "",
    "RL_LATE_PENALTY": "",
    "RL_W_LATE": "",
    "RL_ABLATE_TIME": "0",
    "RL_TRACE_DIR": "",
    "RL_MAX_EPOCH": "1",
    "RL_MIN_EPOCH": "1",
    "RL_PATIENCE": "1",
    "RL_ENT_ANNEAL_END": "",
    "RL_MIN_DELTA": "",
    "RL_SIGMA_INIT_A": "",
    "RL_MU_INIT_A_FORWARD": "0.85",
    "RL_MU_INIT_A_RETURN": "0.75",
    "RL_MU_INIT_A": "",
}
os.environ.update(TEST_ENV)
WORK_DIR.mkdir(parents=True, exist_ok=True)


@pytest.fixture
def results_root(tmp_path, monkeypatch):
    """A fresh results/ folder for one test (erl.config.paths.results_dir follows it)."""
    from erl.config import paths

    root = tmp_path / "results"
    monkeypatch.setattr(paths, "RESULTS_DIR", root)
    return root


def run_cli(*args: str, work_dir: Path, env: dict | None = None, timeout: int = 300):
    """Run `python main.py <args>` in a subprocess with the test settings and its own
    work dir; return the CompletedProcess (stdout and stderr captured as text)."""
    full_env = {**os.environ, **TEST_ENV, "ERL_WORK_DIR": str(work_dir), **(env or {})}
    return subprocess.run(
        [sys.executable, "-W", "ignore", str(REPO / "main.py"), *args],
        cwd=work_dir,
        env=full_env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


@pytest.fixture
def cli_work_dir(tmp_path):
    """A work dir named like an ERL copy, for CLI runs."""
    d = tmp_path / "ERL-cli"
    d.mkdir()
    return d
