import numpy as np
import pytest

from erl.agent.advantage import batch_baseline_advantage, episode_starts


def returns_to_go(rew, gamma):
    out, acc = [], 0.0
    for r in reversed(rew):
        acc = r + gamma * acc
        out.append(acc)
    return out[::-1]


def test_two_equal_length_episodes_get_mirror_advantages():
    rew = [1.0, 2.0, 3.0, 0.0, 0.0, 6.0]
    end = [False, False, True, False, False, True]
    adv = batch_baseline_advantage(rew, end, gamma=1.0)
    g1, g2 = returns_to_go(rew[:3], 1.0), returns_to_go(rew[3:], 1.0)
    assert adv[:3] == pytest.approx(np.subtract(g1, g2))
    assert adv[3:] == pytest.approx(np.subtract(g2, g1))


def test_baseline_leaves_the_episode_itself_out():
    # three episodes of length 2; the baseline of episode 0 is the mean of 1 and 2
    rew = [1.0, 1.0, 2.0, 2.0, 4.0, 4.0]
    end = [False, True] * 3
    adv = batch_baseline_advantage(rew, end, gamma=1.0)
    g = [[2.0, 1.0], [4.0, 2.0], [8.0, 4.0]]
    assert adv[0] == pytest.approx(g[0][0] - (g[1][0] + g[2][0]) / 2)
    assert adv[5] == pytest.approx(g[2][1] - (g[0][1] + g[1][1]) / 2)


def test_decisions_past_the_shortest_episode_get_zero():
    rew = [1.0, 1.0, 1.0, 5.0]
    end = [False, False, True, True]
    adv = batch_baseline_advantage(rew, end, gamma=1.0)
    assert adv[1] == adv[2] == 0.0
    assert adv[0] == pytest.approx(3.0 - 5.0)
    assert adv[3] == pytest.approx(5.0 - 3.0)


def test_discount_is_applied():
    adv = batch_baseline_advantage([1.0, 1.0, 0.0, 0.0], [False, True, False, True], gamma=0.5)
    assert adv[0] == pytest.approx(1.5)


@pytest.mark.parametrize(
    ("rew", "end", "message"),
    [
        ([], [], "whole episodes"),
        ([1.0, 2.0], [True, False], "whole episodes"),
        ([1.0], [True, True], "whole episodes"),
        ([1.0, 2.0], [False, True], "at least 2 episodes"),
    ],
)
def test_invalid_batches_are_refused(rew, end, message):
    with pytest.raises(ValueError, match=message):
        batch_baseline_advantage(rew, end)


def test_episode_starts():
    assert list(episode_starts(np.array([False, True, False, False, True]))) == [0, 2]
