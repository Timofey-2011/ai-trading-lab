"""Attribute monthly losses and compare smooth, causal coordinator allocations."""

import json
from itertools import product
from pathlib import Path
from statistics import mean

from scripts.evaluate_bounded_coordinator import BASE_REPORT, align, simulate
from scripts.evaluate_channel_expansion import performance
from scripts.export_coordinator_operations import load_market, run_sleeves, ORIGINAL, Rule
from scripts.evaluate_spot_vs_futures import FUTURES
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/negative-months.json")


def summary(rows):
    return {**performance(rows), "negative": sum(r["return_pct"] < 0 for r in rows)}


def smooth(prices, forecast, scale, band):
    history, rows = [], []
    for (a, b), (sa, sb) in zip(prices, forecast, strict=True):
        score = -mean(history[-3:]) if len(history) >= 3 else 0
        adjustment = min(.10, max(0, abs(score)-band)*scale)
        weight = .50 + (adjustment if score > 0 else -adjustment)
        rows.append({"month": a["month"], "return_pct": weight*a["return_pct"]+(1-weight)*b["return_pct"],
                     "trades": a["trades"]+b["trades"], "trend_weight": weight})
        history.append(sa["return_pct"]-sb["return_pct"])
    return rows


def span(rows, first, last):
    return [r for r in rows if first <= r["month"] <= last]


def main():
    base = json.loads(BASE_REPORT.read_text(encoding="utf-8"))
    stressed = align(base, "stress")
    stress_control = simulate(stressed, stressed, 3, -1, threshold=.5)
    reference = summary(span(stress_control, "2023-01", "2024-12"))
    candidates = []
    for scale, band in product((.02, .04, .08), (0, .5, 1)):
        stats = summary(span(smooth(stressed, stressed, scale, band), "2023-01", "2024-12"))
        eligible = stats["compounded_pct"] >= reference["compounded_pct"]
        candidates.append({"scale": scale, "band": band, "summary": stats,
                           "score": (eligible, -stats["negative"] if eligible else 0, stats["compounded_pct"])})
    winner = max(candidates, key=lambda x: x["score"])
    out = {"selection": ["2023-01", "2024-12"], "test": ["2025-01", "2026-11"],
           "winner": winner, "candidates": candidates, "comparison": {}, "attribution_2026": []}
    for case in ("normal", "stress"):
        prices = align(base, case)
        runs = {"candidate_05": simulate(prices, stressed, 3, -1, threshold=.5),
                "smooth": smooth(prices, stressed, winner["scale"], winner["band"]),
                "fixed_equal": simulate(prices, stressed, 1, fixed=.5)}
        out["comparison"][case] = {}
        for label, rows in runs.items():
            out["comparison"][case][label] = {
                "test": summary(span(rows, "2025-01", "2026-11")), "2026": summary(span(rows, "2026-01", "2026-11")),
                "series": rows}
        print(case, [(k, [(j, d[j]["negative"], round(d[j]["compounded_pct"], 2)) for j in ("test", "2026")])
                     for k, d in out["comparison"][case].items()])
        if case == "normal":
            for row, (a, b) in zip(runs["candidate_05"], prices, strict=True):
                if not row["month"].startswith("2026") or row["return_pct"] >= 0:
                    continue
                w = row["trend_weight"]
                best_mix = max(weight*a["return_pct"]+(1-weight)*b["return_pct"] for weight in (.4, .6))
                out["attribution_2026"].append({"month": row["month"], "total": row["return_pct"],
                    "trend_contribution_pp": a["return_pct"]*w, "breakout_contribution_pp": b["return_pct"]*(1-w),
                    "both_negative": a["return_pct"] < 0 and b["return_pct"] < 0,
                    "best_mix_in_hindsight_pct": best_mix})
    # Expense attribution for the same monthly trades reconstructed from the execution journal.
    rule = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    monthly_legs = {a["month"]: (a, b) for a, b in run_sleeves(load_market(), rule, FUTURES)}
    weights = {r["month"]: r["trend_weight"] for r in out["comparison"]["normal"]["candidate_05"]["series"]}
    for row in out["attribution_2026"]:
        a, b = monthly_legs[row["month"]]
        w = weights[row["month"]]
        totals = {key: sum(weight*t[key] for leg, weight in ((a, w), (b, 1-w)) for t in leg["trade_log"])
                  for key in ("price_pnl_cents", "cost_cents", "funding_cents", "net_cents")}
        row.update(totals)
        print(row)
    save_report(out, REPORT)


if __name__ == "__main__":
    main()
