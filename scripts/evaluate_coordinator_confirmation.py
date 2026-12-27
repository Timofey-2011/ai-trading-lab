"""Screen robust rolling scores while keeping the primary coordinator as control."""

import json
from itertools import product
from pathlib import Path

from scripts.evaluate_bounded_coordinator import BASE_REPORT, PRIMARY_LOOKBACK, PRIMARY_ORIENTATION, align, assess, simulate
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/coordinator-confirmation.json")


def main():
    base = json.loads(BASE_REPORT.read_text(encoding="utf-8"))
    stressed = align(base, "stress")
    candidates = []
    for method, threshold in product(("mean", "median", "unanimous"), (.5, 1, 2)):
        options = {"method": method, "threshold": threshold}
        rows = simulate(stressed, stressed, PRIMARY_LOOKBACK, PRIMARY_ORIENTATION, **options)
        validation = assess(rows)["selection"]
        candidates.append({"options": options, "selection": validation,
                           "score": (validation["annualized_pct"], -validation["month_end_drawdown_pct"])})
    winner = max(candidates, key=lambda x: x["score"])
    results = {}
    for case in ("normal", "stress"):
        prices = align(base, case)
        results[case] = {}
        for label, options in (("primary", {}), ("selected", winner["options"]),
                               ("median_control", {"method": "median"}), ("unanimous_control", {"method": "unanimous"})):
            rows = simulate(prices, stressed, PRIMARY_LOOKBACK, PRIMARY_ORIENTATION, **options)
            summary = assess(rows)
            results[case][label] = {"series": rows, "summary": summary}
            print(case, label, {k: (round(v["annualized_pct"], 2), round(v["month_end_drawdown_pct"], 2))
                                for k, v in summary.items()})
    print("Selected:", winner)
    save_report({"selection_utc": ["2023-01", "2024-12"], "test_utc": ["2025-01", "2026-11"],
                 "winner": winner, "candidates": candidates, "results": results}, REPORT)


if __name__ == "__main__":
    main()
