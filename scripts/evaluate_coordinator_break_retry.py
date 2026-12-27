"""Screen same-direction retry confirmation after an executed breakout fails."""

from itertools import product
from pathlib import Path

import numpy as np

from scripts.evaluate_coordinator_failed_entries import run_experiment
from scripts.evaluate_coordinator_regime_defense import BASE
from scripts.filtered_coordinator_signals import settle


REPORT = Path(".local/coordinator-break-retry.json")
FRESH_SEEDS = tuple(range(892501, 892506))
REVIEW_HOURS = 6
SETTINGS = {
    f"retry_{lock}h_confirm{bars}h_margin{margin}bp": (lock, bars, margin/10_000)
    for lock, bars, margin in product((48, 96, 168), (2, 6, 12), (0, 15))
}


def retry_targets(breakout, closes, first, last, failures, settings):
    """Keep earlier fills and confirm later attempts against the failed boundary."""
    lock_hours, bars, margin = settings
    result = breakout.copy()
    start, stop = first-1, last-1
    for pair, direction_path in enumerate(breakout[start:stop].T):
        boundaries = np.r_[0, np.flatnonzero(direction_path[1:] != direction_path[:-1])+1, len(direction_path)]+start
        last_failure = {}
        for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
            direction = int(breakout[left, pair])
            if direction == 0:
                continue
            entry = left
            previous = last_failure.get(direction)
            if previous is not None:
                failed_at, boundary = previous
                expires = failed_at+lock_hours
                if left < expires:
                    entry = right
                    for at in range(left, min(right, expires), REVIEW_HOURS):
                        begin = at-bars+1
                        if begin <= failed_at:
                            continue
                        recent = closes[begin:at+1, pair]
                        if np.all(direction*(recent-boundary) > boundary*margin):
                            entry = at
                            break
                if entry < right:
                    del last_failure[direction]
            result[left:entry, pair] = 0
            failed = failures.get((right, pair))
            if entry < right and failed is not None and failed[0] == direction:
                last_failure[direction] = right, failed[1]
    return result


def replays(data, trend, breakout, first, last, *, failures, selected=None):
    market, closes = data[:2]
    trend_result = settle(market, trend, first, last)
    base_breakout = settle(market, breakout, first, last)
    candidates = {BASE: (trend_result, base_breakout)}
    executions = {breakout[first-1:last-1].tobytes(): base_breakout}
    for key in SETTINGS if selected is None else selected:
        targets = retry_targets(breakout, closes, first, last, failures, SETTINGS[key])
        signature = targets[first-1:last-1].tobytes()
        if signature not in executions:
            executions[signature] = settle(market, targets, first, last)
        candidates[key] = (trend_result, executions[signature])
    return candidates


if __name__ == "__main__":
    run_experiment(SETTINGS, replays, REPORT, capture_break_failures=True, fresh_seeds=FRESH_SEEDS)
