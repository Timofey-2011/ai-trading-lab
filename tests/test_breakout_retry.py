import numpy as np

from scripts.evaluate_coordinator_break_retry import retry_targets


def test_retry_preserves_original_fill_and_waits_for_closed_candles():
    targets = np.zeros((300, 1), dtype=np.int8)
    targets[199:205, 0] = 1
    targets[205:211, 0] = -1
    targets[211:230, 0] = 1
    closes = np.full((300, 1), 99.)
    closes[211, 0] = 101
    closes[216:218, 0] = 101
    failures = {(205, 0): (1, 100.)}
    settings = 48, 2, 0.

    guarded = retry_targets(targets, closes, 200, 250, failures, settings)
    np.testing.assert_array_equal(guarded[199:211], targets[199:211])
    assert not guarded[211:217].any()
    np.testing.assert_array_equal(guarded[217:230], targets[217:230])

    closes[217:, 0] = 99
    altered = retry_targets(targets, closes, 200, 250, failures, settings)
    np.testing.assert_array_equal(altered[:217], guarded[:217])
    assert not altered[211:230].any()


def test_failure_of_a_blocked_trade_does_not_extend_original_pause():
    targets = np.zeros((320, 1), dtype=np.int8)
    targets[199:205, 0] = -1
    targets[211:217, 0] = -1
    targets[253:265, 0] = -1
    closes = np.full((320, 1), 101.)
    failures = {(205, 0): (-1, 100.), (217, 0): (-1, 100.)}

    guarded = retry_targets(targets, closes, 200, 285, failures, (48, 2, 0.))
    assert not guarded[211:217].any()
    np.testing.assert_array_equal(guarded[253:265], targets[253:265])
