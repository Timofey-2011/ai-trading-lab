"""Compare separate virtual sleeves with a fixed budget and matched months."""

import json
from itertools import product
from pathlib import Path

from scripts.evaluate_coordinator_confirmation import REPORT as COORDINATOR
from scripts.evaluate_negative_months import span, summary
from scripts.evaluate_risk_history import REPORT as HISTORY
from scripts.evaluate_strategies_2023 import REPORT as YEAR_2023
from scripts.evaluate_strategies_2023 import spot_families
from scripts.evaluate_daily_rotation import market_data, window
from scripts.evaluate_monthly_rotation import full_months
from scripts.evaluate_slow_trend import COSTS, PAIRS, STRESS
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/monthly-diversification.json")
EXPERTS = {"adaptive": "adaptive", "adaptive_cap": "adaptive_week_cap", "breakout": "channel"}


def blend(base, other, weight):
    history = {row["month"]: row for row in other}
    return [{**row, "return_pct": (1-weight)*row["return_pct"]+weight*history[row["month"]]["return_pct"]}
            for row in base if row["month"] in history]


def main():
    coordinator, historical, earlier = (json.loads(p.read_text(encoding="utf-8"))
                                        for p in (COORDINATOR, HISTORY, YEAR_2023))
    candles = market_data()["candles"]
    months = [period for year in (2023, 2024, 2025, 2026)
              for period in full_months(candles[PAIRS[0]], *window(year))]
    data = {}
    for case in ("normal", "stress"):
        base = coordinator["results"][case]["selected"]["series"]
        rows_2023 = earlier["cases"][case]["hourly"]["3"]
        extras = {name: rows_2023[old]["series"] + [
            row for year in ("2024", "2025", "2026") for row in historical["years"][year][case][name]["series"]]
                  for name, old in EXPERTS.items()}
        spot = spot_families(candles, months, STRESS if case == "stress" else COSTS)
        extras.update(reversal=spot["reversal"], passive_spot=spot["passive_spot"])
        data[case] = base, extras
    base, extras = data["stress"]
    reference = summary(span(base, "2023-01", "2024-12"))
    candidates = []
    for name, weight in product(extras, (.1, .2, .3)):
        stats = summary(span(blend(base, extras[name], weight), "2023-01", "2024-12"))
        eligible = stats["compounded_pct"] >= reference["compounded_pct"]
        candidates.append({"strategy": name, "weight": weight, "selection": stats,
                           "score": (eligible, -stats["negative"] if eligible else 0, stats["compounded_pct"])})
    winner = max(candidates, key=lambda x: x["score"])
    print("Selected:", winner)
    comparison = {}
    for case, (base, extras) in data.items():
        comparison[case] = {}
        variants = {"baseline": base, "selected": blend(base, extras[winner["strategy"]], winner["weight"]),
                    **{name+"_20pct": blend(base, rows, .2) for name, rows in extras.items()}}
        for label, rows in variants.items():
            record = {"series": rows, "test": summary(span(rows, "2025-01", "2026-11")),
                      "2026": summary(span(rows, "2026-01", "2026-11"))}
            comparison[case][label] = record
            print(case, label, [(key, round(s["compounded_pct"], 2), s["negative"],
                                 round(s["worst_month_pct"], 2))
                                for key, s in record.items() if key != "series"])
    save_report({"selection_utc": ["2023-01", "2024-12"], "test_utc": ["2025-01", "2026-11"],
                 "winner": winner, "candidates": candidates, "comparison": comparison}, REPORT)


if __name__ == "__main__":
    main()
