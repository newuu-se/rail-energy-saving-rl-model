import pytest

from erl.agent.early_stopping import EarlyStopping, annealed_ent_coef


def feed(stop, rewards):
    """Feed best-so-far rewards epoch by epoch; return the epoch it stopped at."""
    best = float("-inf")
    for epoch, r in enumerate(rewards):
        best = max(best, r)
        stop.epoch = epoch
        if stop(best):
            return epoch
    return None


def test_never_stops_before_min_epoch():
    assert feed(EarlyStopping(min_epoch=10, patience=1), [0.0] * 8) is None


def test_stops_after_patience_epochs_without_a_new_best():
    stop = EarlyStopping(min_epoch=0, patience=3)
    assert feed(stop, [1.0, 2.0, 2.0, 2.0, 2.0, 2.0]) == 4
    assert stop.best == 2.0
    assert stop.best_epoch == 1
    assert "has not risen above 2.0" in stop.reason


def test_min_delta_ignores_tiny_rises():
    stop = EarlyStopping(min_epoch=0, patience=2, min_delta=0.5)
    assert feed(stop, [1.0, 1.2, 1.4, 1.6]) == 2


def test_annealed_ent_coef():
    assert annealed_ent_coef(0.01, 0, 100) == pytest.approx(0.01)
    assert annealed_ent_coef(0.01, 50, 100) == pytest.approx(0.005)
    assert annealed_ent_coef(0.01, 150, 100) == 0.0
