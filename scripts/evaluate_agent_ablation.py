"""Measure the contribution of each ensemble vote to virtual entry timing."""

from collections import Counter

import numpy as np
from fastapi.testclient import TestClient

from lab.main import create_app
from scripts.evaluate_day_research import snapshot
from scripts.evaluate_matched_entries import HORIZON, build_groups, portfolio


DISCOVERY = ("07-03", "07-06", "07-09", "07-12", "07-15", "07-18")
TEST = ("07-20", "07-22", "07-24", "07-27", "07-29", "07-31")
ROLES = ("chart", "candles", "trend", "momentum", "volume")
MIN_COVERAGE = 0.30


def selects_entry(vote, excluded):
    specialists = vote["specialists"]
    remaining = [role for index, role in enumerate(specialists) if index != excluded]
    up = sum(role["vote"] == "up" for role in remaining)
    down = sum(role["vote"] == "down" for role in remaining)
    return up >= 2 and up - down >= 2


def tests_for_day(day, policies):
    _, _, votes, _ = day
    groups, _, _ = build_groups(day)
    means = {group: np.mean([value for _, value in entries]) for group, entries in groups.items()}
    for policy in policies:
        excluded = None if policy == "full" else ROLES.index(policy)
        accepted = set()
        returns = []
        strata_counts = Counter()
        for group, entries in groups.items():
            for point, outcome in entries:
                cursor, pair = point
                if selects_entry(votes[cursor][pair], excluded):
                    accepted.add(point)
                    returns.append(outcome)
                    strata_counts[group] += 1
        expected_random = sum(count * means[group] for group, count in strata_counts.items())
        yield policy, np.asarray([sum(returns), expected_random, sum(value > 0 for value in returns), len(returns)]), portfolio(day, accepted)


def evaluate(market, dates, policies):
    signals = {policy: np.zeros(4) for policy in policies}
    portfolios = {policy: np.zeros(4, dtype=int) for policy in policies}
    days_over_random = Counter()
    days_positive = Counter()
    for day in dates:
        data = snapshot(market, day, horizons=(HORIZON,))
        for policy, stats, outcome in tests_for_day(data, policies):
            signals[policy] += stats
            portfolios[policy] += outcome
            days_over_random[policy] += int(stats[0] > stats[1])
            days_positive[policy] += int(outcome[0] > 0)
    return signals, portfolios, days_over_random, days_positive


def gap(stats):
    actual, expected, _, count = stats
    return (actual - expected) / count if count else -np.inf


def report(phase, metrics):
    signals, portfolios, days_over_random, days_positive = metrics
    for policy, (actual, expected, wins, count) in signals.items():
        scale = 10_000 / count if count else np.nan
        print(phase, policy, "candidates", int(count), "wins", int(wins),
              "candidate_bps", round(scale * actual, 3), "matched_bps", round(scale * expected, 3),
              "gap_bps", round(scale * (actual - expected), 3),
              "portfolio", portfolios[policy].tolist(), "days_over_random", days_over_random[policy],
              "positive_portfolio_days", days_positive[policy], flush=True)


def main():
    with TestClient(create_app()) as client:
        market = client.app.state.market
        discovery = evaluate(market, DISCOVERY, ("full", *ROLES))
        report("discovery", discovery)
        candidates = discovery[0]
        minimum = MIN_COVERAGE * candidates["full"][3]
        eligible = [role for role in ROLES if candidates[role][3] >= minimum]
        if not eligible:
            print("no_ablation_meets_coverage")
            return
        selected = max(eligible, key=lambda role: gap(candidates[role]))
        print("selected", selected, flush=True)
        report("test", evaluate(market, TEST, ("full", selected)))


if __name__ == "__main__":
    main()
