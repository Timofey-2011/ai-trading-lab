"""Screen daily spot rotation on 2021–22, then replay the frozen rule."""

import json
from dataclasses import asdict
from hashlib import sha256
from itertools import product
from math import prod
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from lab.daily_rotation import ACTIVE_SHARE, DAY, Rotation, replay, rotation_targets
from lab.main import create_app
from lab.market import BASE_URL, SOURCE
from lab.research_archive import ROOT
from lab.walk_forward import bootstrap_days
from scripts.evaluate_slow_trend import BUDGET, COSTS, PAIRS, STRESS, timestamp
from scripts.evaluate_walk_forward import save_report


FIRST = timestamp("2020-09-01")
END = timestamp("2026-12-01")
DATA = Path(".local/daily-rotation-spot.json")
REPORT = Path(".local/daily-rotation.json")
RULES = [Rotation(*values) for values in product((14, 42, 84), (50, 100), (7, 14, 28))]


def digest(candles):
    return sha256(json.dumps(candles, sort_keys=True, allow_nan=False).encode()).hexdigest()


def market_data(path=DATA, first=FIRST, end_exclusive=END, pairs=PAIRS):
    if path.exists():
        archive = json.loads(path.read_text(encoding="utf-8"))
    else:
        pages, candles = [], {pair: [] for pair in pairs}
        with TestClient(create_app(ROOT / "market-cache.sqlite3", serve_ui=False)) as client:
            for pair in pairs:
                for start in range(first, end_exclusive, 1000 * DAY):
                    end = min(start + 1000 * DAY, end_exclusive)
                    block = client.app.state.market.candles(pair, "1d", (end - start) // DAY, start, end)
                    if block["source"] != SOURCE:
                        raise ValueError("Unexpected candle source")
                    candles[pair].extend(block["candles"])
                    pages.append({"pair": pair, "start": start, "end": end, "fetched_at": block["fetched_at"]})
        archive = {"source": SOURCE, "endpoint": BASE_URL + "/api/v3/klines", "interval": "1d",
                   "candles": candles, "pages": pages, "sha256": digest(candles)}
    candles = archive["candles"]
    expected = list(range(first, end_exclusive, DAY))
    if (archive["source"] != SOURCE or archive["interval"] != "1d" or set(candles) != set(pairs)
            or archive["sha256"] != digest(candles) or any(
                [bar["time"] for bar in bars] != expected or
                any(not bar["closed"] or bar["close_time"] != bar["time"] + DAY for bar in bars)
                for bars in candles.values())):
        raise ValueError("Invalid daily spot snapshot")
    if not path.exists():
        save_report(archive, path)
    return archive


def window(year):
    start = timestamp(f"{year}-01-01")
    end = min(timestamp(f"{year + 1}-01-01"), END)
    return (start - FIRST) // DAY, (end - FIRST) // DAY


def compact(row):
    return {key: value for key, value in row.items() if key not in ("trade_log", "equity_cents")}


def validation(candles, rule):
    rows = []
    for year in (2021, 2022):
        start, stop = window(year)
        targets = rotation_targets(candles, start, stop, rule)
        rows.append(compact(replay(candles, start, targets, STRESS, BUDGET)))
    return {"rule": asdict(rule), "years": rows,
            "compound_factor": prod(1 + row["return_pct"] / 100 for row in rows)}


def evaluate(candles, rule, year):
    start, stop = window(year)
    targets = rotation_targets(candles, start, stop, rule)
    base = replay(candles, start, targets, COSTS, BUDGET)
    stress = replay(candles, start, targets, STRESS, BUDGET)
    # Average three equal portfolios, each with the same initial invested share and reserve.
    passive = [replay(candles, start, [pair] * (stop - start - 1) + [None], COSTS, BUDGET) for pair in PAIRS]
    benchmark = np.mean([row["equity_cents"] for row in passive], axis=0)
    # Non-overlapping complete 28-day blocks, including the first day's return from the budget.
    strategy_marks = np.r_[BUDGET, base["equity_cents"]][::28]
    passive_marks = np.r_[BUDGET, benchmark][::28]
    excess = 100 * (strategy_marks[1:] / strategy_marks[:-1] - passive_marks[1:] / passive_marks[:-1])
    return {"year": year, "start_utc": FIRST + start * DAY, "end_exclusive_utc": FIRST + stop * DAY,
            "days": stop - start, "candidate": compact(base), "stress": compact(stress),
            "trade_log": base["trade_log"], "cash_net_cents": 0, "passive_net_cents": benchmark[-1] - BUDGET,
            "passive_btc_net_cents": passive[0]["net_cents"], "complete_blocks": len(excess),
            "mean_28day_excess_vs_passive_ci95_pp": bootstrap_days(excess)}


def main():
    archive = market_data()
    candles = archive["candles"]
    candidates = [validation(candles, rule) for rule in RULES]
    best = max(candidates, key=lambda row: row["compound_factor"])
    rule = Rotation(**best["rule"])
    report = {"source": archive["source"], "candles_sha256": archive["sha256"], "pairs": PAIRS,
              "budget_cents": BUDGET, "initial_invested_share": ACTIVE_SHARE, "costs": asdict(COSTS),
              "stress_costs": asdict(STRESS), "selection": "maximum compounded stressed return, 2021 and 2022",
              "validation_years": [2021, 2022], "validation": candidates, "frozen_rule": asdict(rule),
              "status": "frozen"}
    save_report(report, REPORT)
    print("Frozen:", rule, flush=True)
    report["holdout"] = [evaluate(candles, rule, year) for year in (2023, 2024)]
    report["previously_studied_periods"] = [evaluate(candles, rule, year) for year in (2025, 2026)]
    report["status"] = "completed"
    save_report(report, REPORT)
    for row in report["holdout"] + report["previously_studied_periods"]:
        print(row["year"], "net / stress / passive (virtual RUB):",
              *(round(value / 100, 2) for value in (row["candidate"]["net_cents"], row["stress"]["net_cents"],
                                                     row["passive_net_cents"])), "trades:", row["candidate"]["trades"])


if __name__ == "__main__":
    main()
