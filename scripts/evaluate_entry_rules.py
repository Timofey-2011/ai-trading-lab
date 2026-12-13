"""Compare fixed virtual entry rules on new historical days."""

from collections import Counter

import numpy as np
from fastapi.testclient import TestClient

from lab.day_entries import ENTRY_LABELS, entry_signal
from lab.main import create_app
from scripts.evaluate_day_research import snapshot
from scripts.evaluate_matched_entries import HORIZON, build_groups, portfolio, random_schedule


DAYS = ("06-03", "06-06", "06-09", "06-12", "06-15", "06-18", "06-22", "06-25")
RANDOM_REPEATS = 30


def main():
    policies = ("ensemble", *ENTRY_LABELS)
    stats = {policy: np.zeros(4) for policy in policies}
    portfolios = {policy: np.zeros(4, dtype=int) for policy in policies}
    random_controls = {policy: np.zeros((RANDOM_REPEATS, 4), dtype=int) for policy in policies}
    positive_days = Counter()
    rng = np.random.default_rng(42)
    with TestClient(create_app()) as client:
        for date in DAYS:
            day = snapshot(client.app.state.market, date, horizons=(HORIZON,))
            setup, candles, _, _ = day
            groups, _, ensemble = build_groups(day)
            for policy in policies:
                counts = Counter()
                schedule = set()
                realized = []
                expected = 0.0
                for group, points in groups.items():
                    selected = [(point, value) for point, value in points if (
                        point in ensemble if policy == "ensemble" else
                        entry_signal(candles[point[1]][:setup["warmup"] + point[0] + 1], policy)
                    )]
                    if not selected:
                        continue
                    counts[group] = len(selected)
                    expected += len(selected) * np.mean([value for _, value in points])
                    for point, value in selected:
                        schedule.add(point)
                        realized.append(value)
                stats[policy] += (len(realized), sum(value > 0 for value in realized), sum(realized), expected)
                result = portfolio(day, schedule)
                portfolios[policy] += result
                positive_days[policy] += int(result[0] > 0)
                print("day", date, policy, "candidates", len(realized), "portfolio", result.tolist(), flush=True)
                for index in range(RANDOM_REPEATS):
                    random_controls[policy][index] += portfolio(day, random_schedule(groups, counts, rng))

    for policy in policies:
        count, wins, actual, expected = stats[policy]
        scale = 10_000 / count if count else np.nan
        comparison = random_controls[policy]
        print("total", policy, "candidates", int(count), "wins", int(wins),
              "candidate_bps", scale * actual, "matched_bps", scale * expected,
              "portfolio", portfolios[policy].tolist(), "positive_days", positive_days[policy],
              "random_median", np.median(comparison, axis=0).tolist(),
              "random_at_least_as_good", int((comparison[:, 0] >= portfolios[policy][0]).sum()), flush=True)
    print("cash", [0, 0, 0, 0])


if __name__ == "__main__":
    main()
