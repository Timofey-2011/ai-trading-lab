"""Screen the two-agent spot rotation for repeatable positive calendar months."""

from calendar import monthrange
from dataclasses import asdict, dataclass, replace
from datetime import datetime, UTC
from itertools import groupby, product
from math import expm1, log1p
from pathlib import Path
from statistics import mean, median

import numpy as np

from lab.daily_rotation import ACTIVE_SHARE, DAY, Rotation, replay
from lab.rotation_agents import Agents, coordinate
from scripts.evaluate_daily_rotation import END, market_data, window
from scripts.evaluate_residual_reversal import EXTENSION
from scripts.evaluate_rotation_agents import LAST, TRANSFER, TRANSFER_START
from scripts.evaluate_slow_trend import BUDGET, COSTS, PAIRS, STRESS, timestamp
from scripts.evaluate_walk_forward import save_report


AGENTS = Agents(persistence=True, breadth=True)
REPORT = Path(".local/monthly-rotation.json")


@dataclass(frozen=True)
class Variant:
    momentum_days: int = 42
    review_days: int = 7
    monthly_goal_pct: int | None = None


def full_months(bars, start, stop):
    def month(i):
        return datetime.fromtimestamp(bars[i]["time"], UTC).strftime("%Y-%m")

    for label, indices in groupby(range(start, stop), month):
        days = list(indices)
        year, number = map(int, label.split("-"))
        if len(days) == monthrange(year, number)[1]:
            yield label, days[0], days[-1] + 1


def run(candles, start, stop, variant, costs):
    rule = Rotation(variant.momentum_days, 50, variant.review_days)
    targets, fractions, _ = coordinate(candles, start, stop, AGENTS, rule)
    return replay(candles, start, targets, costs, BUDGET, entry_fractions=fractions,
                  monthly_goal_pct=variant.monthly_goal_pct)


def measured(label, initial, final):
    # Treat differences below half a virtual kopeck as flat.
    net = round(final - initial)
    return {"month": label, "net_cents": net, "return_pct": float(100 * (final / initial - 1))}


def summarize(rows):
    rates = [row["return_pct"] for row in rows]
    return {"months": len(rows), "positive": sum(row["net_cents"] > 0 for row in rows),
            "flat": sum(row["net_cents"] == 0 for row in rows), "mean_pct": mean(rates),
            "at_least_two_pct": sum(value >= 2 for value in rates), "mean_net_cents": mean(r["net_cents"] for r in rows),
            "median_pct": median(rates), "worst_pct": min(rates), "best_pct": max(rates),
            "geometric_pct": 100 * expm1(mean(log1p(value / 100) for value in rates))}


def fresh(candles, periods, variant, costs):
    rows = []
    for label, start, stop in periods:
        result = run(candles, start, stop, variant, costs)
        rows.append({**measured(label, BUDGET, result["equity_cents"][-1]), "trades": result["trades"]})
    return rows


def select(candles):
    start, stop = window(2021)[0], window(2024)[1]
    train = {pair: rows[:stop] for pair, rows in candles.items()}
    periods = list(full_months(next(iter(train.values())), start, stop))
    candidates = []
    for days, review, goal in product((42, 21), (7, 3), (None, 2, 4, 8)):
        variant = Variant(days, review, goal)
        summary = summarize(fresh(train, periods, variant, STRESS))
        candidates.append({"variant": asdict(variant), **summary})
    best = max(candidates, key=lambda row: (row["geometric_pct"] > 0, row["positive"], row["geometric_pct"]))
    return Variant(**best["variant"]), candidates


def monthly_marks(equity, periods, start):
    return [measured(label, equity[left-start-1] if left > start else BUDGET, equity[right-start-1])
            for label, left, right in periods]


def passive_curve(candles, left, right):
    curves = [replay(candles, left, [p] * (right-left-1) + [None], COSTS, BUDGET)["equity_cents"]
              for p in candles]
    return np.mean(curves, axis=0)


def intervals(new, old):
    """Paired circular moving-block bootstrap preserving three consecutive months."""
    rng = np.random.default_rng(42)
    count = len(new)
    starts = rng.integers(count, size=(4000, (count + 2) // 3))
    indices = ((starts[:, :, None] + np.arange(3)) % count).reshape(4000, -1)[:, :count]
    rates = np.array([a["return_pct"]-b["return_pct"] for a, b in zip(new, old, strict=True)])
    wins = np.array([100 * (int(a["net_cents"] > 0)-int(b["net_cents"] > 0))
                     for a, b in zip(new, old, strict=True)])
    return {key: np.quantile(values[indices].mean(axis=1), [.025, .975]).tolist()
            for key, values in (("mean_difference_pp", rates), ("positive_share_difference_pp", wins))}


def compare(candles, start, variant):
    bars = next(iter(candles.values()))
    stop = len(bars)
    periods = list(full_months(bars, start, stop))
    results = {}
    for mode in ("monthly_start", "continuous"):
        series = {}
        for key, config, costs in (("strategy", variant, COSTS), ("baseline", Variant(), COSTS),
                                   ("signal_only", replace(variant, monthly_goal_pct=None), COSTS),
                                   ("goal_only", Variant(monthly_goal_pct=variant.monthly_goal_pct), COSTS),
                                   ("stress", variant, STRESS), ("baseline_stress", Variant(), STRESS)):
            if mode == "monthly_start":
                series[key] = fresh(candles, periods, config, costs)
            else:
                equity = run(candles, start, stop, config, costs)["equity_cents"]
                series[key] = monthly_marks(equity, periods, start)
        if mode == "monthly_start":
            series["passive"] = [measured(label, BUDGET, passive_curve(candles, left, right)[-1])
                                 for label, left, right in periods]
        else:
            series["passive"] = monthly_marks(passive_curve(candles, start, stop), periods, start)
        results[mode] = {"series": series, "summary": {key: summarize(rows) for key, rows in series.items()},
                         "paired_ci95": intervals(series["strategy"], series["baseline"])}
    return results


def main():
    history = market_data()
    variant, candidates = select(history["candles"])
    print("Selected on 48 months:", variant, flush=True)
    december = market_data(EXTENSION, END, LAST)
    primary = {p: history["candles"][p] + december["candles"][p] for p in PAIRS}
    transfer = market_data(Path(".local/rotation-agents-transfer-spot.json"), TRANSFER_START, LAST, TRANSFER)
    report = {"monthly_variant": asdict(variant), "previous_variant": asdict(Variant()), "agents": asdict(AGENTS),
              "source": history["source"], "snapshot_sha256": [a["sha256"] for a in (history, december, transfer)],
              "budget_cents": BUDGET, "initial_active_share": ACTIVE_SHARE, "pairs": PAIRS, "transfer_pairs": TRANSFER,
              "costs": asdict(COSTS), "stress_costs": asdict(STRESS), "selection": candidates,
              "selection_months_utc": ["2021-01", "2024-12"],
              "selection_rule": "positive geometric mean first, then positive month count, then geometric mean; stressed",
              "primary": compare(primary, window(2025)[0], variant),
              "transfer": compare(transfer["candles"], (timestamp("2025-01-01")-TRANSFER_START)//DAY, variant)}
    save_report(report, REPORT)
    for universe in ("primary", "transfer"):
        for mode, data in report[universe].items():
            print(universe, mode, [(key, s["positive"], s["months"], round(s["mean_pct"], 2))
                                   for key, s in data["summary"].items()])


if __name__ == "__main__":
    main()
