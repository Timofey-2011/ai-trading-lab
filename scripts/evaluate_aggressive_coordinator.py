"""Compare bounded allocation changes on completed-signal virtual portfolios."""

from pathlib import Path
from statistics import median

from scripts.evaluate_coordinator_chop import diagnostics
from scripts.evaluate_coordinator_risk_limits import BEAR_REPORT, HISTORICAL_REPORT, SYNTHETIC_REPORT, historical_rows, read
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/aggressive-coordinator.json")
LIMITS = (.60, .70, .75, .85)


def replay(rows, limit, reserve):
    results = []
    for index, row in enumerate(rows):
        weight = row["trend_weight"]
        trend = row["trend_contribution_pp"]/weight
        breakout = row["breakout_contribution_pp"]/(1-weight)
        tilt = limit if weight > .50 else 1-limit if weight < .50 else .50
        recent = rows[max(0, index-2):index]
        invested = .50 if reserve and len(recent) == 2 and all(r["return_pct"] < 0 for r in recent) else 1
        results.append({**row, "return_pct": invested*(tilt*trend+(1-tilt)*breakout),
                        "trend_weight": tilt, "invested_share": invested})
    return results


def main():
    history = historical_rows(read(HISTORICAL_REPORT))
    simple = read(SYNTHETIC_REPORT)["cases"]["stress"]["monthly"]
    bear = read(BEAR_REPORT)["runs"]
    report = {}
    for reserve in (False, True):
        for limit in LIMITS:
            mode = f"{limit:.0%}" + (" + reserve" if reserve else "")
            historical = replay(history, limit, reserve)
            stress = [diagnostics(replay(run["cases"]["stress"]["monthly"], limit, reserve)) for run in bear]
            outcomes = [r["compounded_pct"] for r in stress]
            report[mode] = {
                "historical_full": diagnostics(historical),
                "historical_2022": diagnostics([r for r in historical if r["month"].startswith("2022-")]),
                "historical_recent": diagnostics([r for r in historical if r["month"] >= "2025-01"]),
                "synthetic_initial": diagnostics(replay(simple, limit, reserve)),
                "synthetic_bear": {"median_pct": median(outcomes), "worst_pct": min(outcomes),
                                   "negative_years": sum(r < 0 for r in outcomes),
                                   "median_drawdown_pct": median(r["month_end_drawdown_pct"] for r in stress)},
            }
    save_report(report, REPORT)
    for mode, row in report.items():
        full = row["historical_full"]
        bear_stats = row["synthetic_bear"]
        print(mode, *(round(x, 2) for x in (full["annualized_pct"], full["month_end_drawdown_pct"],
              row["historical_2022"]["compounded_pct"], row["historical_recent"]["compounded_pct"],
              bear_stats["median_pct"], bear_stats["worst_pct"])), bear_stats["negative_years"])


if __name__ == "__main__":
    main()
