import numpy as np

from scripts.evaluate_adaptive_entries import HOUR, Rule, schedule


def test_entry_scheduler_uses_previous_hour_ranks_and_carries_weekly_budget():
    times = np.arange(60) * HOUR
    scores = np.zeros((60, 3))
    scores[1] = [.5, -.8, .6]
    scores[2] = [.9, .8, .7]
    scores[14] = [.7, .8, .9]
    weeks = {}
    targets, entries = schedule(scores, times, 2, 10, Rule(.4, 2), 1, 2, weeks)
    assert entries == [(2, 1, -.8), (3, 0, .9)]
    assert targets[1:3, 1].tolist() == [-1, -1]
    assert schedule(scores, times, 15, 20, Rule(.4, 2), 1, 2, weeks)[1] == []
    assert schedule(scores, times, 15, 20, Rule(.4, 2), 1, None, {})[1] == [(15, 2, .9)]


def test_weakness_exit_uses_previous_hour_and_does_not_close_before_minimum_age():
    times = np.arange(90) * HOUR
    scores = np.zeros((90, 1))
    scores[0, 0] = .8
    scores[24, 0] = .3
    targets, entries = schedule(scores, times, 1, 80, Rule(.4, 48), 1, None, {}, exit_on_weakness=True)
    assert entries == [(1, 0, .8)]
    assert targets[:25, 0].tolist() == [1] * 25
    assert not targets[25:, 0].any()
