"""The floor rule: when a target turns into coast."""

from erl.env.commands import simulator_command

LIMIT = 20.0


def state(speed):
    return {"speed_mps": speed, "speed_limit_mps": LIMIT}


def command(action, semantics="floor", speed=10.0, last_coast=False, regen=0.0, energy=0.1):
    return simulator_command(action, semantics, state(speed), last_coast, regen, energy)


def test_target_semantics_always_sends_the_target():
    assert command(0.5, "target", speed=19.0) == {"target_frac": 0.5}


def test_coast_action_is_coast_under_both_semantics():
    assert command(0.0, "target") == {"coast": True}
    assert command(0.05, "floor") == {"coast": True}


def test_floor_drives_up_to_the_target():
    assert command(0.5, speed=9.0) == {"target_frac": 0.5}


def test_floor_coasts_when_faster_than_target_plus_band():
    # 0.5 × 20 = 10 m/s; the band is 0.01 m/s
    assert command(0.5, speed=10.005) == {"target_frac": 0.5}
    assert command(0.5, speed=10.02) == {"coast": True}


def test_floor_coasts_one_second_after_braking_under_a_target():
    assert command(0.5, speed=9.0, last_coast=False, regen=0.2, energy=0.0) == {"coast": True}
    # after coasting, regeneration alone does not count as a brake under a target
    assert command(0.5, speed=9.0, last_coast=True, regen=0.2, energy=0.0) == {"target_frac": 0.5}
    # energy consumed in the same second: not a pure brake
    assert command(0.5, speed=9.0, last_coast=False, regen=0.2, energy=0.1) == {"target_frac": 0.5}
