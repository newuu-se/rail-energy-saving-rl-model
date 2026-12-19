"""NeTrainSimEnv against the fake simulator."""

import csv

import numpy as np
import pytest

from erl.config import external
from erl.config.schedule import DEADLINE_STEPS, MAX_STEPS
from erl.env import netrainsim_env
from erl.env.netrainsim_env import NeTrainSimEnv
from erl.simulator.process import SimulatorProcess


def drive(env, action):
    env.reset()
    rewards, done = [], False
    while not done:
        _obs, r, terminated, truncated, _ = env.step(np.array([action], dtype=np.float32))
        assert truncated is False  # the timeout is a termination
        rewards.append(r)
        done = terminated
    return rewards


@pytest.fixture
def env():
    e = NeTrainSimEnv()
    yield e
    e.close()


def test_passes_the_gymnasium_checker(env):
    from gymnasium.utils.env_checker import check_env

    check_env(env, skip_render_check=True)


def test_reset_observation(env):
    obs, info = env.reset(seed=0)
    assert info == {}
    assert obs.shape == (19,)
    assert env.observation_space.contains(obs)
    assert env.step_count == 1
    assert env.prev_action is None


def test_full_speed_trip_arrives_on_time(env, capsys):
    rewards = drive(env, 1.0)
    assert env.arrived
    assert env.step_count <= DEADLINE_STEPS["forward"]
    assert env.energy_consumed_kwh > 0
    assert sum(rewards) == pytest.approx(env.episode_reward)
    assert "[✓ ARRIVED]" in capsys.readouterr().out


def test_slow_trip_is_late_and_charged_for_it():
    env = NeTrainSimEnv()
    on_time = sum(drive(env, 1.0))
    late = sum(drive(env, 0.5))  # 275 s against a 200 s deadline
    env.close()
    assert env.arrived
    assert env.step_count > DEADLINE_STEPS["forward"]
    assert late < on_time - env.weights.late_penalty / 2


def test_coasting_from_standstill_times_out(env, capsys):
    drive(env, 0.0)
    assert not env.arrived
    assert env.step_count == MAX_STEPS["forward"]
    assert "[✗ TIMEOUT]" in capsys.readouterr().out


def test_return_trip():
    env = NeTrainSimEnv(trains_file=external.TRAINS_FILE_RETURN)
    assert env.trip == "return"
    drive(env, 1.0)
    env.close()
    assert env.arrived


def test_actions_out_of_range_are_refused(env):
    env.reset()
    with pytest.raises(ValueError):
        env.step(np.array([1.5], dtype=np.float32))


def test_floor_semantics_coast_when_faster_than_the_target(env):
    env.record_trace = True
    env.reset()
    for _ in range(6):
        env.step(np.array([1.0], dtype=np.float32))
    env.step(np.array([0.3], dtype=np.float32))  # far below the current speed
    last = env.trace[-15:]
    assert all(row["coasting"] for row in last[:5])


def test_target_semantics_brake_instead():
    env = NeTrainSimEnv(target_semantics="target")
    env.record_trace = True
    env.reset()
    for _ in range(6):
        env.step(np.array([1.0], dtype=np.float32))
    env.step(np.array([0.3], dtype=np.float32))
    env.close()
    assert not any(row["coasting"] for row in env.trace[-15:])


def test_training_trace_rows_sum_to_the_episode_reward(tmp_path, monkeypatch, env):
    monkeypatch.setattr(netrainsim_env, "TRACE_ROOT", str(tmp_path))
    env.trace_tag = "test"
    drive(env, 0.9)
    files = list((tmp_path / "forward").glob("test_*_arrived_*kWh.csv"))
    assert len(files) == 1
    with open(files[0]) as f:
        rows = list(csv.DictReader(f))
    assert sum(float(r["reward"]) for r in rows) == pytest.approx(env.episode_reward, abs=1e-3)


def test_no_trace_without_a_tag(tmp_path, monkeypatch, env):
    monkeypatch.setattr(netrainsim_env, "TRACE_ROOT", str(tmp_path))
    drive(env, 1.0)
    assert not list(tmp_path.rglob("*.csv"))


def test_missing_simulator_is_explained(monkeypatch):
    monkeypatch.setattr(external, "SIMULATOR_BIN", "/nonexistent/NeTrainSim")
    with pytest.raises(FileNotFoundError, match="Simulator binary not found"):
        NeTrainSimEnv()


def test_simulator_that_exits_is_reported(tmp_path):
    sim = SimulatorProcess(
        external.SIMULATOR_BIN, external.NODES_FILE, external.LINKS_FILE, "/nonexistent.dat", tmp_path
    )
    sim.start()
    with pytest.raises(RuntimeError, match="terminated before returning state"):
        sim.send({"coast": True})
    sim.close()
    assert "not found" in next(tmp_path.glob("netrainsim_stderr_*.log")).read_text()


def test_send_before_start_is_refused(tmp_path):
    sim = SimulatorProcess(external.SIMULATOR_BIN, "n", "l", "t", tmp_path)
    with pytest.raises(RuntimeError, match="not running"):
        sim.send({"coast": True})
