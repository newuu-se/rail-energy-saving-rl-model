import numpy as np
import pytest

from erl.env.observation import N_FEATURES, OBSERVATION_SPACE, build_observation
from erl.route.links import Route

ROUTE = Route(length_m=2000.0, max_speed_limit_mps=19.0, max_abs_grade_pct=1.5)


def state(**kw):
    s = {
        "speed_mps": 9.5,
        "position_m": 500.0,
        "grade_perc": 0.75,
        "curvature_perc": 0.1,
        "speed_limit_mps": 15.0,
        "acceleration_mps2": 0.5,
        "notch": 4,
        "notch_max": 8,
        "grade_ahead_perc": [0.3, -0.3, 0.0],
        "speed_limit_min_ahead_mps": [12.0, 12.0, 11.0],
        "next_stop_m": 1500.0,
    }
    s.update(kw)
    return s


def test_shape_dtype_and_space():
    obs = build_observation(state(), 0.3, 0.5, 0.0, 0.7, ROUTE)
    assert obs.shape == (N_FEATURES,) == OBSERVATION_SPACE.shape
    assert obs.dtype == np.float32
    assert OBSERVATION_SPACE.contains(obs)


def test_features_are_normalised_as_documented():
    obs = build_observation(state(), 0.3, 0.5, 0.1, 0.7, ROUTE)
    assert obs[0] == pytest.approx(9.5 / (19.0 / 0.95))  # speed
    assert obs[1] == pytest.approx(0.25)  # position / route length
    assert obs[2] == pytest.approx(0.5)  # grade / steepest grade
    assert obs[4] == pytest.approx(0.2)  # energy / 1.5 kWh
    assert obs[6] == pytest.approx(0.5)  # time_frac
    assert obs[7] == pytest.approx(0.1)  # behind_frac
    assert obs[9] == pytest.approx(0.5)  # notch / notch_max
    assert obs[16] == pytest.approx(0.15)  # next stop / 10 km
    assert list(obs[17:]) == pytest.approx([0.7, 0.0])


def test_previous_action_distinguishes_coast_from_no_decision_yet():
    none_yet = build_observation(state(), 0.0, 0.0, 0.0, None, ROUTE)
    coast = build_observation(state(), 0.0, 0.0, 0.0, 0.0, ROUTE)
    assert list(none_yet[17:]) == [0.0, 0.0]
    assert list(coast[17:]) == [0.0, 1.0]


def test_values_outside_the_space_are_clipped():
    obs = build_observation(state(speed_mps=1000.0, next_stop_m=1e9), 99.0, 99.0, 5.0, 1.0, ROUTE)
    assert OBSERVATION_SPACE.contains(obs)
    assert obs[6] == pytest.approx(2.0)  # time_frac capped at TIME_MAX
