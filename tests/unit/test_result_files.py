import json

import numpy as np
import pytest

from erl.analysis.result_files import (
    baseline_frac,
    best_on_time_baseline,
    load_baselines,
    load_profile,
    semantics_label,
    target_seconds,
)
from erl.config.schedule import DEADLINE_STEPS


def test_baseline_frac_reads_every_record_format():
    assert baseline_frac({"target_frac": 0.7}) == 0.7
    assert baseline_frac({"percent": 70}) == pytest.approx(0.7)
    assert baseline_frac({"action": 0.7}) == 0.7
    with pytest.raises(ValueError):
        baseline_frac({"action": 3})  # a discrete index, not a fraction


def test_semantics_label():
    assert semantics_label({}) == ""
    assert semantics_label({"target_semantics": "floor"}) == ", floor"
    assert (
        semantics_label({"target_semantics": "floor", "trained_target_semantics": "target"})
        == ", floor, trained target"
    )


def test_best_on_time_baseline():
    deadline = DEADLINE_STEPS["forward"]
    records = [
        {"steps": deadline + 1, "energy_kwh": 5.0},
        {"steps": deadline, "energy_kwh": 7.0},
        {"steps": deadline - 50, "energy_kwh": 9.0},
    ]
    assert best_on_time_baseline("forward", records)["energy_kwh"] == 7.0
    assert best_on_time_baseline("forward", []) is None
    assert best_on_time_baseline("forward", None) is None


def write_baselines(results_root, semantics):
    d = results_root / "forward"
    d.mkdir(parents=True)
    records = [
        {"target_frac": 0.9, "steps": 150, "energy_kwh": 40.0, "arrived": True},
        {"target_frac": 0.5, "steps": 300, "energy_kwh": 10.0, "arrived": True},
        {"target_frac": 0.2, "steps": 400, "energy_kwh": 5.0, "arrived": False},
    ]
    (d / "baselines.json").write_text(json.dumps({"target_semantics": semantics, "records": records}))


def test_load_baselines_keeps_arrived_trips_sorted(results_root):
    write_baselines(results_root, "floor")
    assert [r["target_frac"] for r in load_baselines("forward")] == [0.5, 0.9]
    assert load_baselines("return") is None


def test_load_baselines_refuses_other_semantics(results_root, capsys):
    write_baselines(results_root, "target")
    assert load_baselines("forward") is None
    assert "not used" in capsys.readouterr().out


def test_load_profile_prefers_the_sampled_run(results_root):
    d = results_root / "forward"
    d.mkdir(parents=True)
    header = "time_s,position_m,speed_mps,speed_limit_mps,action,target,coasting\n"
    (d / "action_profile.csv").write_text(header + "1,10,1,10,0.5,50.0%,0\n")
    (d / "action_profile_stochastic.csv").write_text(
        header + "1,10,1,10,0.0,coast,1\n2,30,2,10,0.6,60.0%,1\n"
    )
    (d / "eval_summary_stochastic.json").write_text('{"trip_time_s": 2}')
    cols, summary, label = load_profile("forward")
    assert label == "continuous"
    assert summary == {"trip_time_s": 2}
    assert list(cols["coast"]) == [True, True]
    assert list(cols["km"]) == pytest.approx([0.01, 0.03])


def test_target_seconds_bands():
    action = np.array([0.0, 0.15, 0.95, 1.0, 0.5])
    coast = np.array([True, False, False, False, False])
    seconds = target_seconds(action, coast)
    assert seconds[0] == 1  # coasting
    assert seconds[1] == 1  # 10-20 %
    assert seconds[5] == 1  # 50-60 %
    assert seconds[9] == 2  # 90-100 % (100 % included)
    assert seconds.sum() == len(action)
