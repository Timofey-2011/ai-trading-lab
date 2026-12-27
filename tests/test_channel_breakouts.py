import numpy as np

from scripts.evaluate_channel_breakouts import Breakout, channels, targets


def test_breakout_excludes_signal_close_from_channel_and_waits_until_exit():
    closes = np.array([[10], [10], [10], [12], [13], [11], [14]], dtype=float)
    bands = channels(closes, {2, 3})
    rule = Breakout(3, 2, False, None)
    original = targets(closes, bands, np.ones(len(closes)), 4, 7, rule, review=1)
    assert original[:, 0].tolist() == [0, 0, 0, 1, 1, 0, 0]
    changed = closes.copy()
    changed[5, 0] = 100
    updated = targets(changed, channels(changed, {2, 3}), np.ones(len(changed)), 4, 7, rule, review=1)
    np.testing.assert_array_equal(original[:5], updated[:5])


def test_market_filter_can_veto_entry():
    closes = np.array([[10], [10], [10], [12], [13], [11], [14]], dtype=float)
    result = targets(closes, channels(closes, {2, 3}), -np.ones(len(closes)), 4, 7,
                     Breakout(3, 2, True, None), review=1)
    assert not result.any()


def test_short_only_filter_rejects_an_upside_breakout():
    closes = np.array([[10], [10], [10], [12], [13], [11], [14]], dtype=float)
    bands = channels(closes, {2, 3})
    rule = Breakout(3, 2, False, None)
    args = (closes, bands, np.ones(len(closes)), 4, 7, rule)
    assert targets(*args, review=1, side=1)[3, 0] == 1
    assert not targets(*args, review=1, side=-1).any()


def test_reentry_pause_starts_after_exit_and_allows_later_breakout():
    closes = np.array([[10], [10], [10], [12], [13], [11], [14], [15], [16]], dtype=float)
    args = (closes, channels(closes, {2, 3}), np.ones(len(closes)), 4, 9, Breakout(3, 2, False, None))
    assert targets(*args, review=1)[:, 0].tolist() == [0, 0, 0, 1, 1, 0, 1, 1, 0]
    assert targets(*args, review=1, reentry_wait_hours=2)[:, 0].tolist() == [0, 0, 0, 1, 1, 0, 0, 1, 0]


def test_failed_break_needs_two_closes_beyond_the_frozen_new_level():
    closes = np.array([[11], [9], [12], [12.5], [12.2], [12]], dtype=float)
    high = np.array([[10], [10], [11], [13], [14], [14]], dtype=float)
    bands = {3: (high, np.zeros_like(high)), 2: (np.full_like(high, 20), np.full_like(high, 10))}
    args = (closes, bands, np.ones(len(closes)), 1, len(closes), Breakout(3, 2, False, None))
    result = targets(*args, review=1, reentry_confirm_reviews=2)
    assert result[:, 0].tolist() == [1, 0, 0, 1, 1, 0]
    closes[3, 0] = 10.5
    result = targets(*args, review=1, reentry_confirm_reviews=2)
    assert result[:, 0].tolist() == [1, 0, 0, 0, 0, 0]


def test_failed_break_does_not_block_the_other_side_or_other_coin():
    closes = np.array([[11, 8], [9, 8], [7, 11], [7, 11]], dtype=float)
    bands = {3: (np.full_like(closes, 10), np.full_like(closes, 8)),
             2: (np.full_like(closes, 11), np.full_like(closes, 10))}
    result = targets(closes, bands, np.ones(len(closes)), 1, len(closes), Breakout(3, 2, False, None),
                     review=1, reentry_confirm_reviews=2)
    assert result.tolist() == [[1, 0], [0, 0], [-1, 1], [0, 0]]


def test_reentry_can_expire_or_accept_a_stronger_new_break():
    closes = np.array([[11], [9], [11], [11], [12]], dtype=float)
    bands = {3: (np.array([[10], [10], [10.5], [12], [12]]), np.zeros_like(closes)),
             2: (np.full_like(closes, 20), np.full_like(closes, 10))}
    args = (closes, bands, np.ones(len(closes)), 1, len(closes), Breakout(3, 2, False, None))
    confirmed = targets(*args, review=1, reentry_confirm_reviews=2)
    assert confirmed[:, 0].tolist() == [1, 0, 0, 1, 0]
    expired = targets(*args, review=1, reentry_confirm_reviews=2, reentry_confirm_expiry=1)
    strong = targets(*args, review=1, reentry_confirm_reviews=2, reentry_fast_break=.04)
    deep = targets(*args, review=1, reentry_confirm_reviews=2, reentry_failure_depth=.11)
    for candidate in (expired, strong, deep):
        assert candidate[:, 0].tolist() == [1, 0, 1, 1, 0]
