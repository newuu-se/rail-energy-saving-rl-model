import dataclasses

import pytest

from erl.config.reward import RewardWeights
from erl.env.reward import second_reward, smoothness_penalty

W = RewardWeights(
    energy=3.0,
    pace=2.0,
    overspeed=1.0,
    late=5.0,
    late_penalty=5000.0,
    smooth=0.15,
    arrival=200.0,
    on_time=2000.0,
    timeout=1500.0,
)


def reward(**kw):
    args = {
        "energy_kwh": 0.0,
        "behind_frac": 0.0,
        "speed_mps": 10.0,
        "speed_limit_mps": 20.0,
        "late_s": -100,
        "arrived": False,
        "timeout": False,
    }
    args.update(kw)
    return second_reward(W, **args)


def test_energy_is_the_only_cost_on_an_ordinary_second():
    r = reward(energy_kwh=0.5)
    assert r.reward == pytest.approx(-1.5)
    assert r.r_energy == pytest.approx(-1.5)
    assert r.r_pace == r.r_overspeed == r.r_late == r.r_terminal == 0.0


def test_terms_sum_to_the_reward():
    r = reward(energy_kwh=0.3, behind_frac=0.1, speed_mps=21.0, late_s=3, arrived=True)
    assert r.r_energy + r.r_pace + r.r_overspeed + r.r_late + r.r_terminal == pytest.approx(r.reward)


def test_pace_and_overspeed():
    assert reward(behind_frac=0.25).r_pace == pytest.approx(-0.5)
    assert reward(speed_mps=21.5).r_overspeed == pytest.approx(-1.5)
    assert reward(speed_mps=19.0).r_overspeed == 0.0


def test_late_penalty_once_then_per_second():
    assert reward(late_s=0).r_late == 0.0
    assert reward(late_s=1).r_late == pytest.approx(-(5000.0 + 5.0))
    assert reward(late_s=2).r_late == pytest.approx(-5.0)


def test_terminal_bonus_on_time_late_and_timeout():
    assert reward(arrived=True, late_s=0).r_terminal == pytest.approx(2200.0)
    assert reward(arrived=True, late_s=5).r_terminal == pytest.approx(200.0)
    assert reward(timeout=True, late_s=5).r_terminal == pytest.approx(-1500.0)


def test_one_second_early_vs_late_differs_by_on_time_bonus_plus_late_penalty():
    early = reward(arrived=True, late_s=0).reward
    late = reward(arrived=True, late_s=1).reward
    assert early - late == pytest.approx(2000.0 + 5000.0 + 5.0)


def test_smoothness_penalty():
    assert smoothness_penalty(W, 0.8, None) == 0.0
    assert smoothness_penalty(W, 0.8, 0.9) == pytest.approx(0.15)
    assert smoothness_penalty(dataclasses.replace(W, smooth=0.0), 0.0, 1.0) == 0.0
