"""Constant-target baselines and policy episodes against the fake simulator."""

import json
from pathlib import Path

import pytest

from erl.agent.policy import build_algorithm
from erl.config import external
from erl.evaluation.baselines import baseline_record, run_constant_action, write_baselines
from erl.evaluation.episode import CSV_FIELDS, eval_policy, run_episode


def test_constant_trips_trade_energy_for_time():
    fast, slow = run_constant_action(1.0), run_constant_action(0.6)
    assert fast.arrived and slow.arrived
    assert fast.steps < slow.steps
    assert fast.energy_kwh > slow.energy_kwh
    assert fast.max_step_energy_kwh > 0


def test_baselines_file(results_root):
    records = [baseline_record(a, run_constant_action(a)) for a in (1.0, 0.8)]
    path = write_baselines("forward", external.TRAINS_FILE, records)
    data = json.loads(Path(path).read_text())
    assert data["target_semantics"] == "floor"
    assert [r["action"] for r in data["records"]] == [1.0, 0.8]
    assert all(r["arrived"] for r in data["records"])


@pytest.mark.parametrize("trains_file", [external.TRAINS_FILE, external.TRAINS_FILE_RETURN])
def test_policy_episode(trains_file):
    policy = build_algorithm(mu_init_a=0.85).policy
    rows, summary = run_episode(policy, trains_file, verbose=False)
    assert summary["arrived"]
    assert set(rows[0]) == set(CSV_FIELDS)
    # position counts from the trip's own start; the map x runs backwards on the return
    positions = [r["position_m"] for r in rows]
    assert positions == sorted(positions)
    xs = [r["x_m"] for r in rows]
    assert xs == (sorted(xs) if trains_file == external.TRAINS_FILE else sorted(xs, reverse=True))
    assert summary["energy_consumed_kwh"] == pytest.approx(rows[-1]["energy_consumed_kwh_cum"], abs=0.01)


def test_eval_policy_is_deterministic_without_sampling():
    policy = build_algorithm(mu_init_a=0.85).policy
    assert eval_policy(policy) == eval_policy(policy)
