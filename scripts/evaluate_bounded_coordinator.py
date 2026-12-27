"""Replay bounded monthly reallocations between the two 100%-limit sleeves."""

import json
from itertools import product
from pathlib import Path
from statistics import mean, median

from scripts.evaluate_bear_defense import REPORT as BASE_REPORT, main as replay_sleeves
from scripts.evaluate_channel_expansion import performance
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/bounded-coordinator.json")
PRIMARY_LOOKBACK = 3
PRIMARY_ORIENTATION = -1


def align(report, case):
    rows = []
    for year in report["years"].values():
        legs = year[case]
        for trend, breakout in zip(legs["trend100"]["series"], legs["always_breakout100"]["series"], strict=True):
            if trend["month"] != breakout["month"]:
                raise ValueError("Portfolio sleeve months differ")
            rows.append((trend, breakout))
    return rows


def simulate(prices, forecast, lookback, orientation=1, fixed=None, *, threshold=1, method="mean"):
    history, result = [], []
    for (trend, breakout), (prior_trend, prior_breakout) in zip(prices, forecast, strict=True):
        if trend["month"] != prior_trend["month"]:
            raise ValueError("Cost scenarios use different dates")
        recent = history[-lookback:]
        score = 0
        if len(recent) == lookback:
            score = orientation * (median(recent) if method == "median" else mean(recent))
            if method == "unanimous" and not all(delta*score*orientation > 0 for delta in recent):
                score = 0
        weight = fixed if fixed is not None else (.60 if score > threshold else .40 if score < -threshold else .50)
        row = {"month": trend["month"], "trend_weight": weight, "score_pct": score,
               "trades": trend["trades"] + breakout["trades"]}
        row.update({key: weight*trend[key] + (1-weight)*breakout[key] for key in ("return_pct", "net_cents")})
        result.append(row)
        history.append(prior_trend["return_pct"] - prior_breakout["return_pct"])
    return result


def assess(rows):
    return {name: performance([r for r in rows if start <= r["month"] <= end])
            for name, start, end in (("all", "2020-10", "2026-11"), ("2022", "2022-01", "2022-12"),
                                     ("selection", "2023-01", "2024-12"), ("test", "2025-01", "2026-11"))}


def main():
    base = json.loads(BASE_REPORT.read_text(encoding="utf-8")) if BASE_REPORT.exists() else {}
    if "trend100" not in base.get("years", {}).get("2022", {}).get("normal", {}):
        replay_sleeves()
        base = json.loads(BASE_REPORT.read_text(encoding="utf-8"))
    stressed = align(base, "stress")
    candidates = []
    for window, orientation in product((3, 6, 12), (1, -1)):
        stats = assess(simulate(stressed, stressed, window, orientation))
        selection = stats["selection"]
        candidates.append({"lookback": window, "orientation": orientation, "selection": selection,
                           "score": (selection["annualized_pct"], -selection["month_end_drawdown_pct"])})
    winner = next(row for row in candidates
                  if (row["lookback"], row["orientation"]) == (PRIMARY_LOOKBACK, PRIMARY_ORIENTATION))
    results = {}
    for case in ("normal", "stress"):
        prices = align(base, case)
        series = {"selected": simulate(prices, stressed, winner["lookback"], winner["orientation"]),
                  "fixed_50": simulate(prices, stressed, 1, fixed=.50),
                  "fixed_55": simulate(prices, stressed, 1, fixed=.55)}
        results[case] = {name: {"summary": assess(rows), "series": rows} for name, rows in series.items()}
        for name, data in results[case].items():
            print(case, name, {k: (round(v["annualized_pct"], 2), round(v["month_end_drawdown_pct"], 2))
                               for k, v in data["summary"].items()})
    print("Selected:", winner)
    save_report({"primary_mode": "selected", "winner": winner, "candidates": candidates,
                 "results": results, "source_report": str(BASE_REPORT)}, REPORT)


if __name__ == "__main__":
    main()
