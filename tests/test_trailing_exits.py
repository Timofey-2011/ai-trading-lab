import numpy as np

from scripts.evaluate_trailing_exits import trail


def test_trailing_exit_uses_previous_close_and_waits_for_new_signal():
    planned = np.array([[1], [1], [1], [1], [0], [1], [1], [0]])
    closes = np.array([[100], [120], [100], [130], [100], [100], [100], [100]])
    opens = np.full_like(closes, 100)
    got = trail(planned, closes, opens, 1, 8, .09)
    assert got[:7, 0].tolist() == [1, 1, 0, 0, 0, 1, 1]
    np.testing.assert_array_equal(planned[:4, 0], np.ones(4))


def test_trailing_exit_for_short_uses_lowest_close():
    planned = -np.ones((6, 1))
    closes = np.array([[100], [80], [90], [70], [60], [50]])
    got = trail(planned, closes, np.full_like(closes, 100), 1, 6, .09)
    assert got[:5, 0].tolist() == [-1, -1, 0, 0, 0]


def test_short_only_exit_leaves_the_long_untouched():
    planned = np.tile([1, -1], (6, 1))
    closes = np.array([[100, 100], [120, 80], [100, 90], [95, 70], [96, 60], [97, 50]])
    got = trail(planned, closes, np.full_like(closes, 100), 1, 6, .09, side=-1)
    assert got[:5, 0].tolist() == [1] * 5
    assert got[:5, 1].tolist() == [-1, -1, 0, 0, 0]
