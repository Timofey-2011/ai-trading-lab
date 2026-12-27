"""Screen larger virtual weights on the current early-exit strategy."""

import json
from math import isclose
from pathlib import Path
from statistics import median

from scripts.evaluate_breakout_ml_exit import PRIMARY_EXIT, REPORT as SOURCE
from scripts.evaluate_coordinator_chop import diagnostics
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/primary-allocation.json")
PRIMARY_MODE = "75_25_with_reserve"
MODES = {
    "control": (.60, False, False),
    "70_30": (.70, False, False),
    "75_25": (.75, False, False),
    "85_15": (.85, False, False),
    "75_25_when_calm": (.75, True, False),
    "75_25_with_reserve": (.75, False, True),
    "75_25_calm_with_reserve": (.75, True, True),
}


def replay(rows, limit, calm_only, reserve):
    history, output = [], []
    for row in rows:
        original_weight = row["trend_weight"]
        trend = row["trend_contribution_pp"]/original_weight
        breakout = (row["return_pct"]-row["trend_contribution_pp"])/(1-original_weight)
        recent = history[-2:]
        calm = len(recent) == 2 and min(recent) > -2
        bound = limit if not calm_only or calm else .60
        weight = bound if original_weight > .50 else 1-bound if original_weight < .50 else .50
        invested = .5 if reserve and len(recent) == 2 and max(recent) < 0 else 1
        revised = invested*(weight*trend+(1-weight)*breakout)
        if limit == .60 and not isclose(revised, row["return_pct"], abs_tol=1e-10):
            raise ValueError(f"Unmatched control at {row['month']}")
        output.append({**row, "return_pct": revised, "trend_weight": weight, "invested_share": invested,
                       "filter_activated": weight != original_weight or invested < 1})
        history.append(row["return_pct"])
    return output


def main():
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    history = source["price_rules_history"][PRIMARY_EXIT]["monthly"]
    synthetic = source["synthetic_bear"][PRIMARY_EXIT]["runs"]
    report = {"primary_allocation": {
        "mode": PRIMARY_MODE, "comparison": "control", "selected_share": .75, "reserve_share": .50,
        "reserve_after_negative_months": 2, "pairs": ["BTCUSDT", "ETHUSDT", "SOLUSDT"],
    }}
    for name, options in MODES.items():
        rows = replay(history, *options)
        years = {str(year): diagnostics([row for row in rows if row["month"].startswith(str(year))])
                 for year in range(2020, 2027)}
        stress = [diagnostics(replay(run["monthly"], *options)) for run in synthetic]
        returns = [row["compounded_pct"] for row in stress]
        full = diagnostics(rows)
        report[name] = {
            "full": full, "years": years,
            "recent": diagnostics([r for r in rows if r["month"] >= "2025-01"]),
            "synthetic_bear": {"median_pct": median(returns), "worst_pct": min(returns),
                               "negative_years": sum(r < 0 for r in returns),
                               "median_month_end_drawdown_pct": median(r["month_end_drawdown_pct"] for r in stress)},
            "monthly": rows,
        }
        case = report[name]["synthetic_bear"]
        print(name, *(round(x, 2) for x in (full["compounded_pct"], full["annualized_pct"],
              full["month_end_drawdown_pct"], years["2022"]["compounded_pct"],
              report[name]["recent"]["compounded_pct"], case["median_pct"], case["worst_pct"])),
              case["negative_years"])
    save_report(report, REPORT)


if __name__ == "__main__":
    main()
