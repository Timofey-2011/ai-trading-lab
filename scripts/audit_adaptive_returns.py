"""Reconcile compounded returns and execution costs on three and nine coins."""

import json
from itertools import product
from math import prod
from pathlib import Path
from statistics import mean

from lab.intraday_evolution import HourlyMarket
from scripts.evaluate_adaptive_entries import CONFIRMATION, EXTRA_PAIRS, OTHER, PAIRS, PATH, REPORT, TRANSFER
from scripts.evaluate_adaptive_entries import Rule, digest, fetch, periods, play, timestamp
from scripts.evaluate_five_percent import metrics
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import FUTURES, STRESS
from scripts.evaluate_walk_forward import save_report


HISTORY = Path(".local/adaptive-expand-2025.json")
AUDIT = Path(".local/adaptive-forced-audit.json")


def audit(run):
    rows = []
    capital = 1.0
    for row in run["series"]:
        delta = capital * row["return_pct"]
        rows.append({**row, "contribution_pp": delta,
                     "price_pnl_cents": row["net_cents"] + row["fees_cents"] + row["friction_cents"] - row["funding_cents"]})
        capital *= 1 + row["return_pct"] / 100
    factor = compounded_factor(rows)
    keys = ("price_pnl_cents", "fees_cents", "friction_cents", "funding_cents", "net_cents", "trades")
    return {"series": rows, "compounded_pct": 100 * (factor - 1),
            "annualized_pct": 100 * (factor ** (12 / len(rows)) - 1),
            "summary": run["summary"],
            "uncompounded": {key: sum(row[key] for row in rows) for key in keys}}


def compounded_factor(rows):
    return prod(1 + row["return_pct"] / 100 for row in rows)


def equal_mix(baseline, selected):
    rows = []
    for a, b in zip(baseline["series"], selected["series"], strict=True):
        if a["month"] != b["month"]:
            raise ValueError("Portfolio comparison months differ")
        money = ("net_cents", "fees_cents", "friction_cents", "funding_cents", "return_pct")
        rows.append({"month": a["month"], **{key: (a[key]+b[key])/2 for key in money},
                     "trades": a["trades"]+b["trades"]})
    return audit({"series": rows, "summary": metrics(rows)})


def screen(market, pairs):
    candidates = []
    train = periods(market, 2025)
    for threshold, hours, size in product((.4, .6, .8), (24, 48, 72, 120, 168), (None, .025)):
        rule = Rule(threshold, hours)
        run = play(market, train, pairs, rule, 1, None, STRESS, forced_close=True, vol_target=size)
        ordered = sorted(row["return_pct"] for row in run["series"])
        summary = run["summary"]
        lowest_half = min(mean(r["return_pct"] for r in run["series"][:6]),
                          mean(r["return_pct"] for r in run["series"][6:]))
        score = (lowest_half > 0, summary["geometric_pct"] > 0, summary["at_target"],
                 mean(ordered[:3]), summary["geometric_pct"])
        candidates.append({"threshold": threshold, "hours": hours, "vol_target": size, "score": score,
                           "summary": summary, "worst_half_average_pct": lowest_half})
    return max(candidates, key=lambda row: row["score"]), candidates


def load_baskets():
    primary = fetch()["pairs"]
    first, join, end = map(timestamp, ("2024-12-15", "2025-12-15", "2026-12-01"))
    additional = (*TRANSFER, *EXTRA_PAIRS)
    history = fetch(HISTORY, first=first, end=join, pairs=additional, allow_estimate=True)["pairs"]
    newer = {**fetch(OTHER, first=join, end=end, pairs=TRANSFER)["pairs"],
             **fetch(CONFIRMATION, first=join, end=end, pairs=EXTRA_PAIRS)["pairs"]}
    joined = {**primary, **{pair: {key: rows + newer[pair][key] for key, rows in data.items()}
                            for pair, data in history.items()}}
    common_start = max(data["trades"][0]["time"] for data in joined.values())
    wide = {pair: {key: [row for row in rows if row.get("time", row.get("time_ms", 0) // 1000) >= common_start]
                   for key, rows in data.items()} for pair, data in joined.items()}
    return primary, wide, history


def main():
    frozen = json.loads(REPORT.read_text(encoding="utf-8"))
    rule = Rule(**frozen["adaptive_entry_rule"])
    primary, wide, history = load_baskets()
    comparisons = {}
    searches = {}
    for contracts in (primary, wide):
        market = HourlyMarket(contracts)
        pairs = tuple(contracts)
        key = str(len(pairs))
        winner, candidates = screen(market, pairs)
        searches[key] = {"winner": winner, "candidates": candidates}
        print("Frozen", key, winner, flush=True)
        comparisons[key] = {}
        for year, last_month in ((2025, 12), (2026, 11)):
            months = periods(market, year, last_month=last_month)
            runs = {}
            for name, config, size in (("baseline", rule, None),
                                       ("selected", Rule(winner["threshold"], winner["hours"]), winner["vol_target"])):
                runs[name] = {case: audit(play(market, months, pairs, config, 1, None, costs, details=True,
                                              forced_close=True, vol_target=size))
                              for case, costs in (("normal", FUTURES), ("stress", STRESS))}
            runs["equal_mix"] = {case: equal_mix(runs["baseline"][case], runs["selected"][case])
                                 for case in ("normal", "stress")}
            comparisons[key][str(year)] = runs
            print(len(pairs), year, {name: round(cases["normal"]["compounded_pct"], 2)
                                    for name, cases in runs.items()}, flush=True)
    save_report({"rule": frozen["adaptive_entry_rule"], "pairs": list(wide), "budget_cents": BUDGET,
                 "source": "binance-usdm-perpetual", "snapshots_sha256": {p.name: digest(p) for p in (PATH, HISTORY, OTHER, CONFIRMATION)},
                 "estimated_funding_marks": {p: sum("mark_source" in r for r in data["funding"]) for p, data in history.items()},
                 "comparison": comparisons, "search": searches, "selection_year": 2025, "test_year": 2026}, AUDIT)


if __name__ == "__main__":
    main()
