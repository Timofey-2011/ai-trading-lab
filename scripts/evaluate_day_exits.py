"""Reproduce the exit-policy comparison with public historical candles."""

import argparse
from datetime import date
from uuid import uuid4

from fastapi.testclient import TestClient

from lab.main import create_app
from lab.market_day import DayStart, load_day, step_day


PAIRS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT"]
POLICIES = ("ensemble", "timer", "adaptive")
CONFIDENCE_POLICIES = ("frozen", "adaptive", "cautious")
PATTERN_POLICIES = ("cautious", "patterns_equal", "patterns_weighted")


def replay(setup, candles, policy):
    day = {"setup": {**setup, "exit_policy": policy}, "candles": candles, "cursor": 0,
           "state": {"cash": setup["budget"], "positions": {}, "orders": [], "fees": 0}}
    reviews = {}
    for cursor in range(setup["count"]):
        day["cursor"] = cursor
        day["state"], event = step_day(day)
        for item in event["exit_reviews"]:
            reviews[item["pair"], item["decision_at"]] = item
    return day["state"], reviews


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--confidence", action="store_true", help="Compare frozen and learning variants.")
    comparison.add_argument("--patterns", action="store_true", help="Compare equal and trained pattern votes.")
    parser.add_argument("days", nargs="+", type=date.fromisoformat)
    args = parser.parse_args()
    policies = PATTERN_POLICIES if args.patterns else CONFIDENCE_POLICIES if args.confidence else POLICIES
    fields = ("correct", "wrong", "ties", "updates", "overrides", "override_correct", "override_wrong")
    totals = {policy: [0] * (len(fields) + 1) for policy in policies}
    comparable = dict.fromkeys(policies, 0)
    repeat_errors = dict.fromkeys(policies, 0)
    common_count = 0
    pattern_counts = {}
    with TestClient(create_app()) as client:
        for day in sorted(set(args.days)):
            config = DayStart(day=day, budget=250_000, pairs=PAIRS, interval="5m", request_id=uuid4())
            setup, candles = load_day(client.app.state.market, config)
            if setup["pairs"] != PAIRS:
                raise RuntimeError(f"Incomplete snapshot for {day}: {setup['excluded']}")
            print(day, setup["count"], setup["source"], "cached:", setup["cached"], flush=True)
            by_policy = {}
            for policy in policies:
                state, reviews = replay(setup, candles, policy)
                stats = state["exit_learning"]["stats"]
                result = state["equity"] - config.budget
                values = [stats[key] for key in fields] + [result]
                totals[policy] = [total + value for total, value in zip(totals[policy], values)]
                by_policy[policy] = reviews
                print(policy, *values, flush=True)
                if policy == "patterns_weighted":
                    for kind, (correct, total) in state["pattern_learning"]["results"].items():
                        aggregate = pattern_counts.setdefault(kind, [0, 0])
                        aggregate[0] += correct
                        aggregate[1] += total

            # Compare on the intersection of pair/time decisions with the same
            # observed better outcome. Rounding can affect the outcome on small positions.
            days_reviews = list(by_policy.values())
            previous = {}
            for key in sorted(set.intersection(*(set(reviews) for reviews in days_reviews))):
                rows = [reviews[key] for reviews in days_reviews]
                if any(row["correct"] is None for row in rows):
                    continue
                if len({row["early"] > row["late"] for row in rows}) != 1:
                    continue
                common_count += 1
                for policy, row in zip(policies, rows):
                    comparable[policy] += int(row["correct"])
                    history_key = (policy, row["pair"])
                    wrong = not row["correct"]
                    repeat_errors[policy] += int(wrong and previous.get(history_key, False))
                    previous[history_key] = wrong

    print("policy", *fields, "result_cents accuracy common_correct common_count repeated_errors")
    for policy, values in totals.items():
        correct, wrong, *_ = values
        accuracy = f"{100 * correct / (correct + wrong):.2f}%" if correct + wrong else "n/a"
        print(policy, *values, accuracy, comparable[policy], common_count, repeat_errors[policy])
    for kind, (correct, total) in sorted(pattern_counts.items(), key=lambda item: (-item[1][1], item[0])):
        print("pattern", kind, correct, total)


if __name__ == "__main__":
    main()
