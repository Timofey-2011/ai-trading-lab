"""Inject known defects into artificial L2 streams to measure audit detectability.

Frozen setup: 200 independent streams per condition, 120 updates per stream,
one corruption in the middle, permanent noncrossing anchor levels. The raw
diagnostic uses the existing depth sequence checker. The normalized diagnostic
sees only ordered receipt times and aggregate level consistency. The reference
compares complete final states, which are known only in this artificial test.
"""

from collections import Counter
from pathlib import Path

import numpy as np

from lab.event_archive import DepthContinuity
from scripts.evaluate_walk_forward import save_report


CONDITIONS = ("clean", "drop", "duplicate", "reorder", "rounded_receipt", "alter_quantity", "crossed_level")
INITIAL_LEVELS = {("bid", 99): 1, ("ask", 101): 1}


def generate(seed):
    rng = np.random.default_rng(seed)
    updates = []
    for update_id in range(1, 121):
        side = "bid" if rng.integers(2) == 0 else "ask"
        price = int(rng.integers(95, 99) if side == "bid" else rng.integers(102, 106))
        updates.append((update_id, update_id * 103, side, price, int(rng.integers(0, 6))))
    return updates


def corrupt(updates, condition):
    changed = list(updates)
    at = 60
    event_id, receipt, side, price, quantity = changed[at]
    if condition == "drop":
        changed.pop(at)
    elif condition == "duplicate":
        changed.insert(at, changed[at])
    elif condition == "reorder":
        changed[at:at+2] = reversed(changed[at:at+2])
    elif condition == "rounded_receipt":
        changed = [(i, t // 1000 * 1000, s, p, q) for i, t, s, p, q in changed]
    elif condition == "alter_quantity":
        changed[at] = (event_id, receipt, side, price, quantity + 7)
    elif condition == "crossed_level":
        changed[at] = (event_id, receipt, "bid", 102, 1)
    return changed


def inspect(updates):
    raw = DepthContinuity()
    raw.observe(1, 1)
    raw.initialize(0)
    # The first update was buffered for snapshot initialization; apply its state below.
    sequence_warnings = 0
    structural_warnings = 0
    previous_receipt = None
    levels = dict(INITIAL_LEVELS)
    states = {}
    for index, (event_id, receipt, side, price, quantity) in enumerate(updates):
        if index:
            status = raw.observe(event_id, event_id)
            sequence_warnings += status in {"gap", "stale", "buffer_reset"}
        if previous_receipt is not None and receipt < previous_receipt:
            structural_warnings += 1
        previous_receipt = receipt
        if quantity:
            levels[(side, price)] = quantity
        else:
            levels.pop((side, price), None)
        bids = [p for (s, p) in levels if s == "bid"]
        asks = [p for (s, p) in levels if s == "ask"]
        if not bids or not asks or max(bids) >= min(asks):
            structural_warnings += 1
        states[event_id] = dict(levels)
    return sequence_warnings, structural_warnings, states, levels


def experiment():
    totals = {name: Counter() for name in CONDITIONS}
    for seed in range(4100, 4300):
        original = generate(seed)
        _, _, reference, final = inspect(original)
        reference_times = {event[0]: event[1] for event in original}
        for condition in CONDITIONS:
            altered = corrupt(original, condition)
            sequence, structure, observed, end = inspect(altered)
            mismatch = sum(state != reference[event_id] for event_id, state in observed.items())
            timestamp_mismatch = sum(receipt != reference_times[event_id] for event_id, receipt, *_ in altered)
            result = totals[condition]
            result["streams"] += 1
            result["sequence_flagged"] += sequence > 0
            result["structure_flagged"] += structure > 0
            result["either_flagged"] += sequence > 0 or structure > 0
            result["state_mismatch_streams"] += mismatch > 0
            result["mismatched_observed_states"] += mismatch
            result["observed_states"] += len(observed)
            result["final_state_mismatch"] += end != final
            result["changed_receipt_timestamps"] += timestamp_mismatch
            result["unflagged_state_mismatch"] += mismatch > 0 and not (sequence or structure)
    return {name: dict(result) for name, result in totals.items()}


def main():
    result = {"design": __doc__, "conditions": experiment(),
              "scope": "Artificial aggregate observations. No prediction models, true market data, or execution."}
    save_report(result, Path(".local/synthetic-depth-corruption-audit.json"))
    for name, counts in result["conditions"].items():
        print(name, counts)


if __name__ == "__main__":
    main()
