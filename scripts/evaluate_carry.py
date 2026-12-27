"""Freeze a paired spot/perpetual strategy on 2025 and test it in virtual portfolios."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from lab.carry_research import CarryRule, PERPETUAL, SPOT, STRESS_PERPETUAL, STRESS_SPOT, simulate
from lab.trend_research import HOUR
from scripts.carry_market_data import fetch
from scripts.evaluate_slow_trend import BUDGET, PAIRS, TEST, VALIDATION, market_data, timestamp
from scripts.evaluate_walk_forward import save_report


RULES = [None, *(CarryRule(lookback, hold) for lookback in (7, 14) for hold in (14, 28))]
EXTENDED_RULES = [None, *(CarryRule(lookback, hold) for lookback in (14, 28) for hold in (56, 112))]
MIN_FUNDING_EVENTS = 60
REPORT = Path(".local/carry-study.json")


def align(spot, futures, span):
    start, end = map(timestamp, span)
    spot_, futures_ = {}, {}
    for pair in PAIRS:
        rows = spot[pair]
        offset = (start - rows[0]["time"]) // HOUR
        spot_[pair] = rows[offset - 1:offset + (end - start) // HOUR]
        contract = futures[pair]
        offset = (start - contract["trades"][0]["time"]) // HOUR
        futures_[pair] = {key: contract[key][offset - 1:offset + (end - start) // HOUR]
                          for key in ("trades", "marks")}
        futures_[pair]["funding"] = [row for row in contract["funding"]
                                     if (start - 28 * 24 * HOUR) * 1000 <= row["time_ms"] < end * 1000]
        assert [row["time"] for row in spot_[pair]] == [row["time"] for row in futures_[pair]["trades"]]
        assert spot_[pair][1]["time"] == start and spot_[pair][-1]["time"] == end - HOUR
    return spot_, futures_


def qualified(row):
    return (row["net_cents"] > 0 and row["funding_events"] >= MIN_FUNDING_EVENTS and row["forced_closes"] == 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended", action="store_true", help="Test lower turnover with 56- and 112-day holds.")
    args = parser.parse_args()
    rules = EXTENDED_RULES if args.extended else RULES
    output = Path(".local/carry-extended.json") if args.extended else REPORT
    spot = market_data()["candles"]
    archive = fetch()
    futures = archive["pairs"]
    expected_order = [date for span in (*VALIDATION, *TEST) for date in span]
    assert expected_order == sorted(expected_order)
    report = {"source": archive["source"], "origin": archive["origin"], "pairs": PAIRS, "budget_cents": BUDGET,
              "normalized_to": "virtual-rubles",
              "snapshot_sha256": {label: sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
                                   for label, data in (("spot", spot), ("futures", futures))},
              "costs": {"spot": asdict(SPOT), "futures": asdict(PERPETUAL)}, "stress_funding_receipt_fraction": .75,
              "stress_costs": {"spot": asdict(STRESS_SPOT), "futures": asdict(STRESS_PERPETUAL)},
              "validation_periods_utc": VALIDATION, "validation": [], "holdout": [], "status": "running",
              "approved": False}
    validation = [align(spot, futures, span) for span in VALIDATION]
    for rule in rules:
        rows = [simulate(*window, rule, BUDGET, stress=True) for window in validation]
        report["validation"].append({"rule": asdict(rule) if rule else None, "stress": rows,
                                     "passed": all(map(qualified, rows))})
    eligible = [index for index, row in enumerate(report["validation"]) if row["passed"]]
    choice = max(eligible or range(len(RULES)),
                 key=lambda index: (min(row["net_cents"] for row in report["validation"][index]["stress"]),
                                    sum(row["net_cents"] for row in report["validation"][index]["stress"])))
    rule = rules[choice]
    report.update(candidate=asdict(rule) if rule else None, validation_passed=bool(eligible))
    save_report(report, output)
    print("frozen", report["candidate"], report["validation_passed"], report["validation"][choice]["stress"], flush=True)
    for span in TEST:
        window = align(spot, futures, span)
        normal = simulate(*window, rule, BUDGET)
        stress = simulate(*window, rule, BUDGET, stress=True)
        passed = qualified(normal) and qualified(stress) and stress["mean_week_ci95_cents"][0] > 0
        row = {"period_utc": span, "candidate": normal, "stress": stress,
               "passive_hedge": simulate(*window, None, BUDGET), "cash_cents": 0, "passed": passed}
        report["holdout"].append(row)
        save_report(report, output)
        print("holdout", span, row, flush=True)
    continuous = []
    for periods in (VALIDATION, TEST):
        span = (periods[0][0], periods[-1][-1])
        window = align(spot, futures, span)
        row = {"period_utc": span, "candidate": simulate(*window, None, BUDGET),
               "stress": simulate(*window, None, BUDGET, stress=True)}
        continuous.append(row)
        print("continuous passive hedge", span, row["candidate"]["net_cents"], row["stress"]["net_cents"], flush=True)
    report["continuous_benchmark"] = continuous
    report.update(status="completed", approved=bool(eligible) and all(row["passed"] for row in report["holdout"]))
    save_report(report, output)


if __name__ == "__main__":
    main()
