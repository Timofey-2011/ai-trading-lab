"""Check whether prior price moves explain underperformance of virtual entries."""

from collections import Counter, defaultdict

import numpy as np
from fastapi.testclient import TestClient

from lab.main import create_app
from scripts.evaluate_day_research import snapshot
from scripts.evaluate_matched_entries import HORIZON, build_groups, portfolio, random_schedule


DAYS = ("08-03", "08-06", "08-10", "08-13", "08-17", "08-20", "08-24", "08-27")
LOOKBACK = 3
RISE = 0.003
BUCKETS = ("falling", "small_rise", "sharp_rise")
REPEATS = 300


def prior_move_bucket(bars, decision):
    ratio = bars[decision]["close"] / bars[decision - LOOKBACK]["close"] - 1
    return "falling" if ratio < 0 else "sharp_rise" if ratio >= RISE else "small_rise"


def group_results(day, rng, controls):
    setup, candles, _, _ = day
    groups, _, signals = build_groups(day)
    buckets = {point: prior_move_bucket(candles[point[1]], setup["warmup"] + point[0])
               for entries in groups.values() for point, _ in entries}
    within_bucket = defaultdict(list)
    counts = {name: Counter() for name in BUCKETS}
    stratified_counts = Counter()
    observed = {name: [] for name in BUCKETS}
    for group, entries in groups.items():
        for point, net_return in entries:
            bucket = buckets[point]
            strata = (*group, bucket)
            within_bucket[strata].append((point, net_return))
            if point in signals:
                counts[bucket][group] += 1
                stratified_counts[strata] += 1
                observed[bucket].append(net_return)

    for index in range(REPEATS):
        matched_move = random_schedule(within_bucket, stratified_counts, rng)
        move_totals = Counter()
        for point, value in matched_move.items():
            move_totals[buckets[point]] += value
        for bucket in BUCKETS:
            by_time = random_schedule(groups, counts[bucket], rng)
            controls[bucket][index] += (sum(by_time.values()), move_totals[bucket])

    filtered = {point for point in signals if buckets[point] != "sharp_rise"}
    return observed, portfolio(day, signals), portfolio(day, filtered)


def main():
    rng = np.random.default_rng(42)
    observed = {bucket: [] for bucket in BUCKETS}
    controls = {bucket: np.zeros((REPEATS, 2)) for bucket in BUCKETS}
    base_total = np.zeros(4, dtype=int)
    filtered_total = np.zeros(4, dtype=int)
    better_days = 0
    with TestClient(create_app()) as client:
        for date in DAYS:
            day = snapshot(client.app.state.market, date, horizons=(HORIZON,))
            daily, base, filtered = group_results(day, rng, controls)
            for bucket, values in daily.items():
                observed[bucket].extend(values)
            base_total += base
            filtered_total += filtered
            better_days += int(filtered[0] > base[0])
            print("day", date, "bucket_counts", [len(daily[key]) for key in BUCKETS],
                  "base", base.tolist(), "filtered", filtered.tolist(), flush=True)

    for bucket, values in observed.items():
        values = np.asarray(values)
        if not len(values):
            continue
        median = np.median(controls[bucket], axis=0)
        print("bucket", bucket, "count", len(values), "wins", int((values > 0).sum()),
              "mean_bps", 10_000 * values.mean(), "matched_bps", (10_000 * median / len(values)).tolist(),
              "controls_at_least_as_good", (controls[bucket] >= values.sum()).sum(axis=0).tolist(),
              "repeats", REPEATS)
    print("portfolio", "base", base_total.tolist(), "filtered", filtered_total.tolist(),
          "filtered_better_days", better_days)


if __name__ == "__main__":
    main()
