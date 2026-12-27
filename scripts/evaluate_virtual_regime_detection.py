"""Measure change detection on artificial binary forecast outcomes."""

from pathlib import Path

import numpy as np

from scripts.evaluate_walk_forward import save_report


WINDOWS = (20, 40, 80)
LENGTH = 365
CHANGE = 182
TRIALS = 1000


def statistics(outcomes, window):
    """At index t, compare two disjoint windows ending at t (exclusive)."""
    outcomes = np.asarray(outcomes, dtype=float)
    cumulative = np.concatenate((np.zeros((*outcomes.shape[:-1], 1)), np.cumsum(outcomes, axis=-1)), axis=-1)
    first = (cumulative[..., window:-window]-cumulative[..., :-2*window])/window
    second = (cumulative[..., 2*window:]-cumulative[..., window:-window])/window
    pooled = (first+second)/2
    variance = np.maximum(2*pooled*(1-pooled)/window, 1e-12)
    return (second-first)/np.sqrt(variance)


def block_statistics(outcomes, window):
    """Use separate within-window block variance estimates for dependent observations."""
    data = np.asarray(outcomes, dtype=float)
    blocks = np.lib.stride_tricks.sliding_window_view(data, 5, axis=-1).mean(axis=-1)
    # For every possible endpoint, use non-overlapping five-observation blocks.
    pairs = np.lib.stride_tricks.sliding_window_view(blocks, 2*window-4, axis=-1)[..., ::5]
    count = window//5
    left, right = pairs[..., :count], pairs[..., count:]
    left_mean, right_mean = left.mean(axis=-1), right.mean(axis=-1)
    pooled = (left_mean+right_mean)/2
    independent = 2*pooled*(1-pooled)/window
    measured = (left.var(axis=-1, ddof=1)+right.var(axis=-1, ddof=1))/count
    # Stabilize estimates from the smallest windows.
    variance = np.maximum(.25*independent+.75*measured, 1e-12)
    return (right_mean-left_mean)/np.sqrt(variance)


def paths(seed, before, after, *, transition=0, persistence=0.):
    rng = np.random.default_rng(seed)
    probability = np.full(LENGTH, float(before))
    probability[CHANGE:] = after
    if transition:
        probability[CHANGE:CHANGE+transition] = np.linspace(before, after, transition+1)[1:]
    output = rng.random((TRIALS, LENGTH)) < probability
    if persistence:
        copies = rng.random(output.shape) < persistence
        for at in range(1, LENGTH):
            output[:, at] = np.where(copies[:, at], output[:, at-1], output[:, at])
    return output


def threshold(*, persistence=0., statistic=statistics):
    limits = []
    for seed, rate in enumerate((.1, .2, .3, .4, .5, .6, .7, .8, .9), start=1191001):
        observations = paths(seed+int(10000*persistence), rate, rate, persistence=persistence)
        maxima = np.column_stack([np.max(np.abs(statistic(observations, window)), axis=1) for window in WINDOWS])
        limits.append(np.quantile(np.max(maxima, axis=1), .95, method="higher"))
    return float(max(limits))


def inspect(outcomes, cutoff, direction, *, statistic=statistics):
    alarms = np.zeros((len(outcomes), LENGTH+1), dtype=bool)
    correct = np.zeros_like(alarms)
    for window in WINDOWS:
        values = statistic(outcomes, window)
        alarms[:, 2*window:] |= np.abs(values) >= cutoff
        if direction:
            correct[:, 2*window:] |= values*direction >= cutoff
    before = alarms[:, :CHANGE+1].any(axis=1)
    after = correct[:, CHANGE+1:] if direction else alarms[:, CHANGE+1:]
    detected = after.any(axis=1)
    delay = np.argmax(after, axis=1)+1
    return {"series": len(outcomes), "false_alarm_before_change": float(before.mean()),
            "alarm_anywhere": float(alarms.any(axis=1).mean()), "detected_after": float(detected.mean()),
            "detected_within_30_observations": float((detected & (delay <= 30)).mean()),
            "median_delay_if_detected": float(np.median(delay[detected])) if detected.any() else None}


def main():
    cutoff = threshold()
    conservative = max(cutoff, threshold(persistence=.3))
    block_cutoff = max(threshold(statistic=block_statistics), threshold(persistence=.3, statistic=block_statistics))
    cases = {"null_low": (.1, .1, 0), "null_mid": (.4, .4, 0), "null_half": (.5, .5, 0), "null_high": (.8, .8, 0),
             "small_rise": (.2, .3, 0), "large_rise": (.2, .5, 0), "large_fall": (.5, .2, 0),
             "gradual_rise": (.2, .5, 60)}
    groups = {}
    robust_groups = {}
    block_groups = {}
    for group, start in (("first", 1193001), ("independent", 1195001)):
        groups[group] = {}
        robust_groups[group] = {}
        block_groups[group] = {}
        for index, (name, (before, after, transition)) in enumerate(cases.items()):
            observations = paths(start+index, before, after, transition=transition)
            direction = int(np.sign(after-before))
            groups[group][name] = inspect(observations, cutoff, direction)
            robust_groups[group][name] = inspect(observations, conservative, direction)
            block_groups[group][name] = inspect(observations, block_cutoff, direction, statistic=block_statistics)
        observations = paths(start+100, .4, .4, persistence=.3)
        groups[group]["null_persistent"] = inspect(observations, cutoff, 0)
        robust_groups[group]["null_persistent"] = inspect(observations, conservative, 0)
        block_groups[group]["null_persistent"] = inspect(observations, block_cutoff, 0, statistic=block_statistics)
        for index, persistence in enumerate((.15, .5)):
            name = f"null_persistent_{persistence}"
            extra = paths(start+200+index, .4, .4, persistence=persistence)
            groups[group][name] = inspect(extra, cutoff, 0)
            robust_groups[group][name] = inspect(extra, conservative, 0)
            block_groups[group][name] = inspect(extra, block_cutoff, 0, statistic=block_statistics)
    report = {"source": "artificial binary forecast outcomes, independent and persistent null controls", "threshold": cutoff,
              "conservative_threshold": conservative, "windows": WINDOWS, "change_observation": CHANGE,
              "results": groups, "conservative_results": robust_groups,
              "block_threshold": block_cutoff, "block_results": block_groups}
    save_report(report, Path(".local/virtual-regime-detection-block.json"))
    for name, result in groups.items():
        print(name, result, flush=True)
    for name, result in robust_groups.items():
        print("conservative", name, result, flush=True)


if __name__ == "__main__":
    main()
