from collections import Counter

import numpy as np

from scripts.evaluate_matched_entries import build_groups, random_schedule


def test_random_entries_keep_pair_and_execution_hour_counts_without_duplicates():
    pairs = ("BTCUSDT", "ETHUSDT")
    candles = {pair: [{"time": 300 * index, "open": 100 + index} for index in range(32)] for pair in pairs}
    setup = {"count": 32, "warmup": 0, "start": 0, "fee_bps": 10}
    candidates = [(0, pairs[0], [], []), (1, pairs[0], [], []),
                  (11, pairs[0], [], []), (11, pairs[1], [], [])]
    groups, counts, signaled = build_groups((setup, candles, [], candidates))
    assert counts == {(pairs[0], 0): 2, (pairs[0], 1): 1, (pairs[1], 1): 1}
    assert len(signaled) == 4
    random = np.random.default_rng(42)
    sample = random_schedule(groups, counts, random)
    assert len(sample) == 4
    sampled_counts = Counter((pair, (cursor + 1) // 12) for cursor, pair in sample)
    assert sampled_counts == counts
    assert max(cursor for cursor, _ in sample) + 1 + 12 < setup["count"]
