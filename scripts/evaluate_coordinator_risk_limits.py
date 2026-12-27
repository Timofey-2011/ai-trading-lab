"""Compare cash reserves driven by completed monthly sleeve results."""

import json
from pathlib import Path
from statistics import median

from scripts.evaluate_coordinator_chop import diagnostics
from scripts.evaluate_synthetic_bear_year import REPORT as BEAR_REPORT
from scripts.evaluate_synthetic_year import PRIMARY, REPORT as SYNTHETIC_REPORT
from scripts.evaluate_trend_exit_guard import REPORT as HISTORICAL_REPORT
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/coordinator-risk-limits.json")


def historical_rows(artifact):
    results = []
    for row in artifact["primary"]["monthly"]["stress"][PRIMARY]:
        weight = row["trend_weight"]
        results.append({
            "month": row["month"], "trades": row["trades"], "return_pct": row["return_pct"],
            "trend_contribution_pp": weight*row["trend_result"]["return_pct"],
            "breakout_contribution_pp": (1-weight)*row["breakout_result"]["return_pct"],
            "trend_weight": weight,
        })
    return results


def multipliers(history, mode):
    if mode == "fixed_75":
        return .75, .75
    if mode == "two_losses" and len(history) >= 2 and all(r["return_pct"] < 0 for r in history[-2:]):
        return .50, .50
    if mode == "loss_over_3pct" and history and history[-1]["return_pct"] <= -3:
        return .50, .50
    if mode == "individual_losses" and len(history) >= 2:
        return tuple(.50 if all(r[part] < 0 for r in history[-2:]) else 1.0
                     for part in ("trend_contribution_pp", "breakout_contribution_pp"))
    return 1.0, 1.0


MODES = ("control", "fixed_75", "two_losses", "loss_over_3pct", "individual_losses")


def replay(rows, mode):
    history = []
    output = []
    for row in rows:
        trend, breakout = multipliers(history, mode)
        weight = row["trend_weight"]
        invested = weight*trend+(1-weight)*breakout
        outcome = trend*row["trend_contribution_pp"]+breakout*row["breakout_contribution_pp"]
        output.append({**row, "return_pct": outcome, "invested_share": invested, "filter_activated": invested < 1})
        # The strategies continue to simulate full-size positions for the next decision.
        history.append(row)
    return output


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    history = historical_rows(read(HISTORICAL_REPORT))
    simple = read(SYNTHETIC_REPORT)["cases"]["stress"]["monthly"]
    bear = read(BEAR_REPORT)["runs"]
    report = {}
    for mode in MODES:
        history_rows = replay(history, mode)
        bear_stats = [diagnostics(replay(run["cases"]["stress"]["monthly"], mode)) for run in bear]
        returns = [row["compounded_pct"] for row in bear_stats]
        report[mode] = {
            "historical_full": diagnostics(history_rows),
            "historical_2022": diagnostics([r for r in history_rows if r["month"].startswith("2022-")]),
            "historical_recent": diagnostics([r for r in history_rows if r["month"] >= "2025-01"]),
            "synthetic_initial": diagnostics(replay(simple, mode)),
            "synthetic_bear": {
                "median_pct": median(returns), "worst_pct": min(returns),
                "negative_years": sum(value < 0 for value in returns),
                "median_month_end_drawdown_pct": median(r["month_end_drawdown_pct"] for r in bear_stats),
                "runs": [{"seed": run["seed"], **stats} for run, stats in zip(bear, bear_stats, strict=True)],
            },
        }
    save_report(report, REPORT)
    for mode, metrics in report.items():
        bear_metrics = metrics["synthetic_bear"]
        print(mode, *(round(metrics[key]["compounded_pct"], 2) for key in
                      ("historical_full", "historical_2022", "historical_recent", "synthetic_initial")),
              round(bear_metrics["median_pct"], 2), round(bear_metrics["worst_pct"], 2),
              bear_metrics["negative_years"], round(bear_metrics["median_month_end_drawdown_pct"], 2))


if __name__ == "__main__":
    main()
