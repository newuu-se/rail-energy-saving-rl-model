import numpy as np
import pytest

from erl.analysis.training_log import find_log, parse_training_log, training_time

LOG = """\
  Target       : floor (coast whenever faster than a·limit + 0.01 m/s)
  [test]
[✓ ARRIVED]  ep=   1    190 steps    2,000m (100.0%)  energy=   20.0 kWh  reward= +2100.0  0.4s
Epoch #0: test_reward: 2100.000000 ± 0.000000, best_reward: 2100.000000 ± 0.000000 in #0

  Epoch   1/5  │       3,000 steps
[✓ ARRIVED]  ep=   2    170 steps    2,000m (100.0%)  energy=   99.0 kWh  reward= +2000.0  0.4s
  [test]
[✗ TIMEOUT]  ep=   3  1,040 steps    1,500m ( 75.0%)  energy=   10.0 kWh  reward= -1600.0  0.4s
[✓ ARRIVED]  ep=   4    180 steps    2,000m (100.0%)  energy=   22.0 kWh  reward= +2110.0  0.4s
Epoch #1: test_reward: -1.5 ± 0.0, best_reward: 2100.0 ± 0.0 in #0
  Training complete in 1.5 min
  Epochs run  : 1 of 5  (no early stop)
"""


@pytest.fixture
def log(tmp_path):
    (tmp_path / "logs").mkdir()
    path = tmp_path / "logs" / "train_run_1.log"
    path.write_text(LOG)
    return path


def test_parse_training_log_reads_test_trips_only(log):
    t = parse_training_log(str(log))
    assert t["target_semantics"] == "floor"
    assert list(t["reward_epoch"]) == [0, 1]
    assert list(t["test_reward"]) == [2100.0, -1.5]
    assert list(t["epoch"]) == [0, 1]
    # epoch 1: the training trip (99 kWh) is left out, the timeout's energy too
    assert list(t["energy"]) == [20.0, 22.0]
    assert list(t["time"]) == [190.0, (1040 + 180) / 2]
    assert list(t["arrived_pct"]) == [100.0, 50.0]


def test_parse_training_log_of_an_empty_log(tmp_path):
    p = tmp_path / "x.log"
    p.write_text("nothing here\n")
    assert parse_training_log(str(p)) is None


def test_find_log_and_training_time(log, tmp_path):
    assert find_log("forward", None, tmp_path) == str(log)
    assert find_log("return", None, tmp_path) is None
    assert find_log("forward", str(tmp_path / "missing.log")) is None
    assert training_time(str(tmp_path), "forward") == (1.5, 1)


def test_energy_is_nan_when_no_test_trip_arrived(tmp_path):
    p = tmp_path / "t.log"
    p.write_text("  [test]\n" + next(line for line in LOG.splitlines() if "TIMEOUT" in line) + "\n")
    t = parse_training_log(str(p))
    assert np.isnan(t["energy"][0])
