"""Screen hourly trend strategies, then evaluate one frozen choice on two later periods."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from lab.execution import ExecutionCosts
from lab.main import create_app
from lab.research_archive import ROOT
from lab.trend_research import HOUR, WARMUP, TrendRule, continuous_portfolio, ensemble_signals, full_hold
from lab.trend_research import matched_schedule, signal_grid
from lab.walk_forward import bootstrap_days
from scripts.evaluate_walk_forward import save_report


PAIRS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
BUDGET = 250_000
COSTS = ExecutionCosts(10, 4, 3)
STRESS = ExecutionCosts(10, 8, 6)
MIN_TRADES = 12
RANDOM_RUNS = 30
VALIDATION = (("2025-01-01", "2025-07-01"), ("2025-07-01", "2026-01-01"))
TEST = (("2026-01-01", "2026-06-01"), ("2026-06-01", "2026-12-01"))
RULES = [TrendRule(signal, lookback, horizon) for signal in ("trend", "pullback")
         for lookback in (7 * 24, 28 * 24) for horizon in (24, 72, 168)]
DATA = Path(".local/slow-trend-hourly.json")
REPORT = Path(".local/slow-trend.json")


def timestamp(date):
    return int(datetime.fromisoformat(f"{date}T00:00:00+00:00").timestamp())


def market_data(path=DATA, *, first=timestamp(VALIDATION[0][0]) - WARMUP * HOUR,
                end=timestamp(TEST[-1][-1])):
    expected = list(range(first, end, HOUR))
    if path.exists():
        archived = json.loads(path.read_text(encoding="utf-8"))
    else:
        with TestClient(create_app(ROOT / "market-cache.sqlite3", serve_ui=False)) as client:
            market = client.app.state.market

            def download(pair):
                bars, pages = [], []
                for start in range(first, end, 1000 * HOUR):
                    stop = min(start + 1000 * HOUR, end)
                    block = market.candles(pair, "1h", (stop - start) // HOUR, start, stop)
                    bars.extend(block["candles"])
                    pages.append({"start": start, "end": stop, "fetched_at": block["fetched_at"], "stale": block["stale"]})
                print("downloaded", pair, len(bars), flush=True)
                return pair, bars, pages

            with ThreadPoolExecutor(max_workers=3) as threads:
                downloaded = list(threads.map(download, PAIRS))
        archived = {"source": "binance-spot", "candles": {pair: bars for pair, bars, _ in downloaded},
                    "pages": {pair: pages for pair, _, pages in downloaded}}
    if archived["source"] != "binance-spot" or tuple(archived["candles"]) != PAIRS:
        raise ValueError("Unexpected candle source or pair list.")
    if any([bar["time"] for bar in bars] != expected or any(
        not bar["closed"] or bar["close_time"] != bar["time"] + HOUR for bar in bars
    ) for bars in archived["candles"].values()):
        raise ValueError("Archive has missing, duplicated, or unclosed hourly candles.")
    if not path.exists():
        save_report(archived, path)
    return archived


def window(data, span):
    start, end = map(timestamp, span)
    first = next(iter(data.values()))[0]["time"]
    left = (start - first) // HOUR - WARMUP
    right = (end - first) // HOUR
    return {pair: rows[left:right] for pair, rows in data.items()}, (end - start) // HOUR


def gate(rows):
    return all(row["trades"] >= MIN_TRADES and row["net_cents"] > 0 for row in rows)


def evaluate(candles, points, horizon, costs=COSTS):
    result = continuous_portfolio(candles, points, horizon, costs, BUDGET)
    result["mean_week_ci95_cents"] = bootstrap_days(result["weekly_net_cents"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    archive = market_data()
    if args.collect_only:
        return
    data = archive["candles"]
    report = {"source": archive["source"], "candles_sha256": sha256(json.dumps(data, sort_keys=True).encode()).hexdigest(),
              "pairs": PAIRS, "budget_cents": BUDGET, "costs": asdict(COSTS), "stress_costs": asdict(STRESS),
              "validation_periods_utc": VALIDATION, "validation": [], "holdout": [], "approved": False,
              "status": "running", "minimum_trades_each_period": MIN_TRADES}
    curves = [[] for _ in RULES]
    for span in VALIDATION:
        candles, count = window(data, span)
        lookbacks = {rule.lookback for rule in RULES}
        signals = {lookback: signal_grid(candles, count, lookback) for lookback in lookbacks}
        print("validation", span, flush=True)
        for rule, rows in zip(RULES, curves, strict=True):
            points = full_hold(signals[rule.lookback][rule.signal], count, rule.horizon)
            rows.append(evaluate(candles, points, rule.horizon, STRESS))
    report["validation"] = [{**asdict(rule), "periods_stressed": rows, "passed": gate(rows)}
                            for rule, rows in zip(RULES, curves, strict=True)]
    qualified = [index for index, rows in enumerate(curves) if gate(rows)]
    candidates = qualified or [index for index, rows in enumerate(curves) if all(row["trades"] for row in rows)]
    if not candidates:
        raise RuntimeError("No candidate had activity in both validation periods.")
    choice = max(candidates, key=lambda index: (min(row["net_cents"] for row in curves[index]),
                                                sum(row["net_cents"] for row in curves[index])))
    candidate = RULES[choice]
    report.update(candidate=asdict(candidate), validation_passed=bool(qualified))
    save_report(report, REPORT)
    print("frozen", asdict(candidate), "validation_passed", bool(qualified),
          [row["net_cents"] for row in curves[choice]], flush=True)
    for span in TEST:
        candles, count = window(data, span)
        points = full_hold(signal_grid(candles, count, candidate.lookback)[candidate.signal], count, candidate.horizon)
        ensemble = full_hold(ensemble_signals(candles, count), count, candidate.horizon)
        passive = {(0, pair): 0.0 for pair in PAIRS}
        standard = evaluate(candles, points, candidate.horizon)
        stress = evaluate(candles, points, candidate.horizon, STRESS)
        rng = np.random.default_rng([42, timestamp(span[0])])
        control = [evaluate(candles, matched_schedule(points, count, candidate.horizon, rng),
                            candidate.horizon)["net_cents"] for _ in range(RANDOM_RUNS)]
        row = {"period_utc": span, "candidate": standard, "stress": stress,
               "ensemble": evaluate(candles, ensemble, candidate.horizon),
               "passive_60pct": evaluate(candles, passive, count),
               "random": {"runs": RANDOM_RUNS, "median_cents": float(np.median(control)),
                          "interval90_cents": np.quantile(control, [.05, .95]).tolist()},
               "cash_cents": 0}
        interval = standard["mean_week_ci95_cents"]
        row["passed"] = (gate([standard, stress]) and interval[0] > 0
                         and standard["net_cents"] > row["random"]["median_cents"])
        report["holdout"].append(row)
        save_report(report, REPORT)
        print("holdout", span, {key: row[key]["net_cents"] for key in ("candidate", "stress", "ensemble", "passive_60pct")},
              row["random"], standard["trades"], row["passed"], flush=True)
    report.update(status="completed", approved=bool(qualified) and all(row["passed"] for row in report["holdout"]))
    save_report(report, REPORT)


if __name__ == "__main__":
    main()
