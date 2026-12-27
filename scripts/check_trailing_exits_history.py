"""Recheck the frozen 9% breakout exit before promoting it."""

import json
from pathlib import Path

from scripts.evaluate_adaptive_entries import fetch, periods, timestamp
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_negative_months import span, summary
from scripts.evaluate_risk_history import HISTORY
from scripts.evaluate_spot_vs_futures import FUTURES, STRESS
from scripts.evaluate_trailing_exits import portfolio, simulate_sleeves
from scripts.evaluate_trend_agreement import REPORT as ORIGINAL, Rule
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/trailing-exits-history.json")


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    data = study_data(fetch(HISTORY, first=timestamp("2020-09-16"), end=timestamp("2023-01-01"),
                            allow_estimate=True)["pairs"])
    months = periods(data[0], 2020, first_month=10) + periods(data[0], 2021) + periods(data[0], 2022)
    stressed = simulate_sleeves(data, months, frozen, STRESS)
    report = {"period_utc": ["2020-10", "2022-12"], "breakout_trailing_fraction": .09, "comparison": {}}
    for label, prices in (("normal", simulate_sleeves(data, months, frozen, FUTURES)), ("stress", stressed)):
        variants = {}
        for name, limit in (("baseline", None), ("trail9", .09)):
            rows = portfolio(prices, stressed, None, limit)
            variants[name] = {"all": summary(rows), "series": rows,
                              "years": {str(y): summary(span(rows, f"{y}-01", f"{y}-12")) for y in range(2020, 2023)}}
            print(label, name, [(k, round(v["compounded_pct"], 2), v["negative"],
                                 round(v["month_end_drawdown_pct"], 2)) for k, v in
                                (("all", variants[name]["all"]), *variants[name]["years"].items())])
        report["comparison"][label] = variants
    stress = report["comparison"]["stress"]
    a, b = stress["baseline"]["all"], stress["trail9"]["all"]
    report["promotion_gate"] = (b["compounded_pct"] >= a["compounded_pct"] and b["negative"] <= a["negative"]
                                 and b["month_end_drawdown_pct"] <= a["month_end_drawdown_pct"])
    save_report(report, REPORT)
    print("Promote:", report["promotion_gate"])


if __name__ == "__main__":
    main()
