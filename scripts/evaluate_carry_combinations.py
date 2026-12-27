"""Compare capital-neutral hedge allocations with frozen, chronological selection."""

import json
from itertools import product
from pathlib import Path

from lab.carry_research import STRESS_PERPETUAL, STRESS_SPOT, simulate
from lab.trend_research import HOUR
from lab.walk_forward import bootstrap_days
from scripts.carry_market_data import fetch
from scripts.evaluate_carry import align
from scripts.evaluate_slow_trend import BUDGET, PAIRS, market_data, timestamp
from scripts.evaluate_walk_forward import save_report


VALIDATION = (("2025-01-01", "2025-07-01"), ("2025-07-01", "2026-01-01"))
TEST = (("2026-01-01", "2026-06-01"), ("2026-06-01", "2026-12-01"))
VALIDATION_QUARTERS = ("2025-01-01", "2025-04-01", "2025-07-01", "2025-10-01", "2026-01-01")
TEST_QUARTERS = ("2026-01-01", "2026-04-01", "2026-07-01", "2026-10-01", "2026-12-01")
BASE = dict.fromkeys(PAIRS, .15)
OUTPUT = Path(".local/carry-combinations.json")
SLEEVE_LIMIT = .45


def allocations(cap):
    for parts in product(range(cap + 1), repeat=len(PAIRS)):
        if sum(parts) == 9:
            yield dict(zip(PAIRS, (part / 20 for part in parts), strict=True))


def period(rows):
    return rows[0][0], rows[-1][-1]


def score(grid, stressed_full, stressed_halves):
    return (min(stressed_full, *(value for value in stressed_halves)), stressed_full, -max(grid.values()))


def estimate(grid, isolated):
    return sum(grid[pair] / BASE[pair] * sum(isolated[pair]["weekly_net_cents"]) for pair in PAIRS)


def choose_weights(validation, cap):
    isolated = [{pair: simulate({pair: spot[pair]}, {pair: futures[pair]}, None, BUDGET, stress=True)
                 for pair in PAIRS} for spot, futures in validation]
    candidates = [grid for grid in allocations(cap)
                  if all(not market[pair]["forced_closes"] for market in isolated for pair in PAIRS if grid[pair])]
    if not candidates:
        raise ValueError("No validation allocation avoids forced closes.")
    return max(candidates, key=lambda grid: score(grid, estimate(grid, isolated[0]),
                                                  [estimate(grid, row) for row in isolated[1:]]))


def trailing_weights(futures, span, top):
    cutoff = timestamp(span[0]) * 1000
    lower = cutoff - 28 * 24 * HOUR * 1000
    days = (timestamp(span[1]) - timestamp(span[0])) // (24 * HOUR)
    cost = 2 * float(STRESS_SPOT.fee_rate + STRESS_SPOT.edge + STRESS_PERPETUAL.fee_rate + STRESS_PERPETUAL.edge)
    scores = []
    for pair in PAIRS:
        rates = [row for row in futures[pair]["funding"] if lower <= row["time_ms"] < cutoff]
        if not rates or rates[0]["time_ms"] > lower + 8 * HOUR * 1000:
            continue
        forecast = sum(row["rate"] * (.75 if row["rate"] > 0 else 1) for row in rates) * days / 28
        if forecast > cost + .001:
            scores.append((forecast, pair))
    selected = {pair for _, pair in sorted(scores, reverse=True)[:top]}
    return {pair: min(.30, SLEEVE_LIMIT / top) if pair in selected else 0 for pair in PAIRS}


def quality(rows):
    return bootstrap_days([change for row in rows for change in row["weekly_net_cents"]])


def rotate(spot, futures, boundaries, top, stress):
    capital, rows = BUDGET, []
    for span in zip(boundaries, boundaries[1:]):
        weights = trailing_weights(futures, span, top)
        row = simulate(*align(spot, futures, span), None, capital, allocations=weights, stress=stress)
        capital += row["net_cents"]
        rows.append({"span": span, "weights": weights, **row})
    return {"period_utc": [boundaries[0], boundaries[-1]], "net_cents": capital - BUDGET,
            "forced_closes": sum(row["forced_closes"] for row in rows),
            "trades": sum(row["trades"] for row in rows), "mean_week_ci95_cents": quality(rows), "quarters": rows}


def main():
    spot, futures = market_data()["candles"], fetch()["pairs"]
    validate = [align(spot, futures, span) for span in (period(VALIDATION), *VALIDATION)]
    weights = {"equal": BASE, "max_concentration_30": choose_weights(validate, 6),
               "max_concentration_45": choose_weights(validate, 9)}
    validation_rotate = {top: rotate(spot, futures, VALIDATION_QUARTERS, top, True) for top in (1, 2, 3)}
    top = max(validation_rotate, key=lambda candidate: validation_rotate[candidate]["net_cents"])
    test = [align(spot, futures, span) for span in (period(TEST), *TEST)]
    report = {"budget_cents": BUDGET, "pairs": PAIRS, "weights": weights, "rotation_top": top,
              "grid_candidates": {"max_concentration_30": len(list(allocations(6))),
                                  "max_concentration_45": len(list(allocations(9)))},
              "periods_utc": {"validation": [period(VALIDATION), *VALIDATION], "test": [period(TEST), *TEST]},
              "status": "completed", "static": {}, "rotation_validation": validation_rotate,
              "rotation_test": {case: rotate(spot, futures, TEST_QUARTERS, top, stress)
                                for case, stress in (("normal", False), ("stress", True))}}
    for name, allocation in weights.items():
        report["static"][name] = {
            "validation": [simulate(*window, None, BUDGET, allocations=allocation, stress=True) for window in validate],
            "test": {case: [simulate(*window, None, BUDGET, allocations=allocation, stress=stress) for window in test]
                     for case, stress in (("normal", False), ("stress", True))},
        }
    report["individual_test"] = {
        pair: {case: simulate({pair: test[0][0][pair]}, {pair: test[0][1][pair]}, None, BUDGET, stress=stress)
               for case, stress in (("normal", False), ("stress", True))} for pair in PAIRS}
    save_report(report, OUTPUT)
    for name, row in report["static"].items():
        print(name, weights[name], {key: [item["net_cents"] for item in value] for key, value in row["test"].items()})
    print("rotation", top, {key: row["net_cents"] for key, row in report["rotation_test"].items()}, flush=True)


if __name__ == "__main__":
    main()
