import numpy as np
import pytest

from erl.env.actions import (
    COAST_BELOW,
    action_command,
    action_for_percent,
    action_label,
    action_value,
    effective_target,
    target_change,
)


@pytest.mark.parametrize("given", [0.5, np.array([0.5]), np.array([[0.5]], dtype=np.float32)])
def test_action_value_accepts_a_float_or_a_one_element_array(given):
    assert action_value(given) == pytest.approx(0.5)


@pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan"), float("inf")])
def test_action_value_rejects_out_of_range_instead_of_clipping(bad):
    with pytest.raises(ValueError, match="Action must be in"):
        action_value(bad)


def test_action_value_rejects_more_than_one_number():
    with pytest.raises(ValueError, match="one action value"):
        action_value(np.array([0.2, 0.3]))


def test_below_coast_threshold_is_coast_and_threshold_itself_is_a_target():
    assert effective_target(COAST_BELOW - 1e-9) == 0.0
    assert effective_target(0.0) == 0.0
    assert effective_target(COAST_BELOW) == COAST_BELOW
    assert effective_target(0.734) == pytest.approx(0.734)


@pytest.mark.parametrize("a", [0.0, 0.05, 0.1, 0.5, 1.0])
def test_effective_target_is_idempotent(a):
    assert effective_target(effective_target(a)) == effective_target(a)


def test_action_command_and_label():
    assert action_command(0.05) == {"coast": True}
    assert action_command(0.7) == {"target_frac": 0.7}
    assert action_label(0.05) == "coast"
    assert action_label(0.734) == "73.4%"


def test_action_for_percent():
    assert action_for_percent(0) == 0.0
    assert action_for_percent(72.5) == pytest.approx(0.725)
    for bad in (5, 101, -1):
        with pytest.raises(ValueError):
            action_for_percent(bad)


def test_target_change_counts_ten_point_steps_after_the_dead_zone():
    assert target_change(0.8, 0.9) == pytest.approx(1.0)
    assert target_change(0.8, 0.81) == pytest.approx(0.1)
    assert target_change(0.0, 0.75) == pytest.approx(7.5)
    # 0.05 coasts, so it is 0 for the change too
    assert target_change(0.05, 0.5) == pytest.approx(5.0)
