import dataclasses

import numpy as np
import pytest

from erl.analysis.reward_theory.candidates import const_spec, fmt, grid, load_profiles, spec_action
from erl.analysis.reward_theory.scoring import discounted_sums, paired, ranks, score
from erl.analysis.reward_theory.study import StudySettings
from erl.config.reward import RewardWeights

W = RewardWeights(
    energy=3.0, pace=2.0, overspeed=1.0, late=5.0, late_penalty=5000.0,
    smooth=0.15, arrival=200.0, on_time=2000.0, timeout=1500.0,
)  # fmt: skip


def rec(rows, end, g=1.0):
    return {
        "end": end,
        "sums": {"g1": discounted_sums(np.array(rows), 1.0), "gd": discounted_sums(np.array(rows), g)},
    }


def test_score_matches_the_reward_formula():
    # two decisions: energy, behind, overspeed, late seconds, target change
    rows = [[1.0, 0.0, 0.0, 0.0, 0.0], [2.0, 0.5, 0.2, 2.0, 1.0]]
    r = rec(rows, "late")
    expected = -3.0 * 3.0 - 2.0 * 0.5 - 1.0 * 0.2 - 5.0 * 2.0 - 5000.0 - 0.15 * 1.0 + 200.0
    assert score(r, W, "g1") == pytest.approx(expected)


def test_score_discounts_by_decision():
    rows = [[1.0, 0, 0, 0, 0], [1.0, 0, 0, 0, 0]]
    r = rec(rows, "on_time", g=0.5)
    assert score(r, W, "gd") == pytest.approx(-3.0 * 1.5 + 0.5 * 2200.0)


def test_score_at_other_weights():
    rows = [[0.0, 1.0, 0, 0, 0]]
    r = rec(rows, "timeout")
    assert score(r, dataclasses.replace(W, pace=0.0), "g1") == pytest.approx(-1500.0)
    assert score(r, W, "g1") == pytest.approx(-2.0 - 1500.0)


def test_ranks_average_ties():
    assert list(ranks(np.array([3.0, 1.0, 3.0]))) == [1.5, 0.0, 1.5]


def test_paired():
    m, se = paired(np.array([2.0, 4.0]), np.array([1.0, 1.0]))
    assert m == 2.0
    assert se == pytest.approx(1.0)


def test_grid_never_passes_its_end():
    assert grid(0.72, 1.0, 0.05) == [0.72, 0.77, 0.82, 0.87, 0.92, 0.97]
    assert grid(0.3, 0.4, 0.05) == [0.3, 0.35, 0.4]


def test_const_spec_keys():
    assert fmt(0.85) == "0.85"
    assert fmt(0.855) == "0.855"
    assert const_spec(0.85)["key"] == "const 0.85"


def test_spec_action_mean_and_samples():
    spec = const_spec(1.05, seed=0, sigma=0.02)
    assert spec_action(spec, 0.5, None) == 1.0  # the mean action is clipped
    a = spec_action(spec, 0.5, np.random.default_rng(0))
    assert 0.0 <= a <= 1.0
    profile = {"kind": "profile", "breaks_frac": [0.5], "targets": [0.6, 0.8], "sigma": 0.0}
    assert spec_action(profile, 0.2, None) == 0.6
    assert spec_action(profile, 0.7, None) == 0.8


def test_reference_profiles_are_well_formed():
    profiles = load_profiles()
    for trip in ("forward", "return"):
        for p in profiles[trip]:
            assert len(p["targets"]) == len(p["breaks_frac"]) + 1
            assert p["breaks_frac"] == sorted(p["breaks_frac"])


def test_study_settings_validate(tmp_path):
    StudySettings(trips=["forward"]).validate()
    with pytest.raises(ValueError, match="at least 2"):
        StudySettings(trips=["forward"], seeds=1).validate()
    with pytest.raises(ValueError, match="above 0"):
        StudySettings(trips=["forward"], step=0).validate()
    with pytest.raises(ValueError, match="no checkpoint"):
        StudySettings(trips=["forward"], checkpoint=str(tmp_path / "missing.pth")).validate()


def test_study_settings_check_the_checkpoint_trip(tmp_path):
    """Regression: with --checkpoint the old script read `trips` before setting it and
    crashed with UnboundLocalError."""
    ckpt = tmp_path / "policy_best.pth"
    ckpt.write_bytes(b"")
    (tmp_path / "run_config.json").write_text('{"trip": "return"}')
    with pytest.raises(ValueError, match="trained on the return trip"):
        StudySettings(trips=["forward"], checkpoint=str(ckpt)).validate()
    StudySettings(trips=["return"], checkpoint=str(ckpt)).validate()
    with pytest.raises(ValueError, match="checkpoints are per trip"):
        StudySettings(trips=["forward", "return"], checkpoint=str(ckpt)).validate()
