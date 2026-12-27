"""Replay the published coordinator across wider synchronized baskets."""

import json
from math import prod
from pathlib import Path

from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_failed_entries import score
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import BASE, evaluate
from scripts.evaluate_coordinator_relative_pairs import control_replays
from scripts.evaluate_hybrid_baskets import BASKETS, historical_baskets
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ACTIVE_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-wide-baskets.json")
WINDOWS = {"all": ("2023-01", "2026-11"), "early": ("2023-01", "2024-12"),
           "later": ("2025-01", "2026-11")}


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    data = json.loads(PRIMARY_REPORT.read_text(encoding="utf-8"))
    allocations = [row for row in data[ACTIVE_MODE]["monthly"] if row["month"] >= "2023-01"]
    segments = historical_baskets()
    all_rows = {}
    for label, pairs in BASKETS.items():
        windows = []
        for contracts, years in segments:
            market = study_data({pair: contracts[pair] for pair in pairs})
            for year, first, last in years:
                windows.extend((market, None, *month) for month in periods(market[0], year, first, last))
        all_rows[label] = evaluate(windows, allocations, frozen, historical=label == "3",
                                   exit_candidates=control_replays, breadth_pairs=3)[BASE]
    best_months = {row["month"] for row in sorted(all_rows["3"], key=lambda row: row["return_pct"], reverse=True)[:6]}
    results = {}
    for label, rows in all_rows.items():
        series = [1+row["return_pct"]/100 for row in rows]
        kept = [factor for row, factor in zip(rows, series, strict=True) if row["month"] not in best_months]
        results[label] = {"pairs": BASKETS[label], "periods": {key: score(rows, *bounds) for key, bounds in WINDOWS.items()},
                          "worst_three_month_pct": 100*(min(prod(series[i:i+3]) for i in range(len(series)-2))-1),
                          "without_top_six_annualized_pct": 100*(prod(kept)**(12/len(kept))-1),
                          "monthly": [{key: value for key, value in row.items() if key != "hourly_factors"} for row in rows]}
        print(label, [(name, round(result["annualized_pct"], 2), round(result["hourly_drawdown_pct"], 2))
                      for name, result in results[label]["periods"].items()], flush=True)
    save_report({"strategy": ACTIVE_MODE, "top_six_baseline": sorted(best_months), "baskets": results}, REPORT)


if __name__ == "__main__":
    main()
