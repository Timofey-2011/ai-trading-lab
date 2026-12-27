"""Screen specialists for daily rotation, then freeze and transfer the coordinator."""

from dataclasses import asdict, fields, replace
from itertools import product
from pathlib import Path
from statistics import median

import numpy as np

from lab.daily_rotation import ACTIVE_SHARE, DAY, replay, rotation_targets
from lab.rotation_agents import BASE, Agents, coordinate
from lab.walk_forward import bootstrap_days
from scripts.evaluate_daily_rotation import END, FIRST, compact, market_data, window
from scripts.evaluate_residual_reversal import EXTENSION
from scripts.evaluate_slow_trend import BUDGET, COSTS, PAIRS, STRESS, timestamp
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/rotation-agents.json")
TRANSFER = ("BNBUSDT", "ADAUSDT", "XRPUSDT")
TRANSFER_START = timestamp("2024-09-01")
LAST = timestamp("2026-12-14")
NAMES = [field.name for field in fields(Agents)]
SELECTION_YEARS = (2021, 2022, 2023, 2024)


def assess(candles, start, stop, agents, costs):
    targets, fractions, _ = coordinate(candles, start, stop, agents)
    return replay(candles, start, targets, costs, BUDGET, entry_fractions=fractions)


def select(candles):
    train = {p: bars[:window(SELECTION_YEARS[-1])[1]] for p, bars in candles.items()}
    reference = []
    for year in SELECTION_YEARS:
        start, stop = window(year)
        reference.append(replay(train, start, rotation_targets(train, start, stop, BASE), STRESS, BUDGET))
    rows = []
    for flags in product((False, True), repeat=len(NAMES)):
        agents = Agents(*flags)
        results = [compact(assess(train, *window(year), agents, STRESS)) for year in SELECTION_YEARS]
        excess = [row["return_pct"] - base["return_pct"] for row, base in zip(results, reference, strict=True)]
        rows.append({"agents": asdict(agents), "stress_results": results, "annual_excess_pp": excess,
                     "median_excess_pp": median(excess), "worst_excess_pp": min(excess)})
    winner = max(rows, key=lambda row: (row["median_excess_pp"], row["worst_excess_pp"],
                                        -sum(row["agents"].values())))
    return Agents(**winner["agents"]), rows


def compare(candles, start, stop, agents):
    targets, fractions, decisions = coordinate(candles, start, stop, agents)
    strategy = replay(candles, start, targets, COSTS, BUDGET, entry_fractions=fractions)
    stress = replay(candles, start, targets, STRESS, BUDGET, entry_fractions=fractions)
    original = rotation_targets(candles, start, stop, BASE)
    baseline = replay(candles, start, original, COSTS, BUDGET)
    baseline_stress = replay(candles, start, original, STRESS, BUDGET)
    passive = [replay(candles, start, [pair] * (stop-start-1) + [None], COSTS, BUDGET) for pair in candles]
    new_marks = np.r_[BUDGET, strategy["equity_cents"]][::28]
    old_marks = np.r_[BUDGET, baseline["equity_cents"]][::28]
    excess = 100 * (new_marks[1:] / new_marks[:-1] - old_marks[1:] / old_marks[:-1])
    singles = {name: compact(assess(candles, start, stop, replace(Agents(), **{name: True}), COSTS))
               for name in NAMES}
    removed = {name: compact(assess(candles, start, stop, replace(agents, **{name: False}), COSTS))
               for name in NAMES if getattr(agents, name)}
    bars = next(iter(candles.values()))
    return {"start_utc": bars[start]["time"], "end_exclusive_utc": bars[stop-1]["time"] + DAY,
            "days": stop - start, "strategy": compact(strategy), "stress": compact(stress),
            "baseline": compact(baseline), "baseline_stress": compact(baseline_stress),
            "passive_net_cents": sum(row["net_cents"] for row in passive) / len(passive), "cash_net_cents": 0,
            "single_agents": singles, "without_agent": removed, "complete_blocks": len(excess),
            "mean_28day_excess_ci95_pp": bootstrap_days(excess), "decisions": decisions,
            "trades": strategy["trade_log"]}


def test_windows(candles, first, agents):
    cuts = [timestamp("2025-01-01"), timestamp("2026-01-01"), END, LAST]
    return [compare(candles, (start-first)//DAY, (stop-first)//DAY, agents)
            for start, stop in zip(cuts, cuts[1:])]


def main():
    history = market_data()
    agents, selection = select(history["candles"])
    print("Frozen:", agents, flush=True)
    december = market_data(EXTENSION, END, LAST)
    candles = {p: history["candles"][p] + december["candles"][p] for p in PAIRS}
    primary = test_windows(candles, FIRST, agents)
    transfer = market_data(Path(".local/rotation-agents-transfer-spot.json"), TRANSFER_START, LAST, TRANSFER)
    other = test_windows(transfer["candles"], TRANSFER_START, agents)
    report = {"source": history["source"], "pairs": PAIRS, "transfer_pairs": TRANSFER, "budget_cents": BUDGET,
              "initial_active_share": ACTIVE_SHARE, "previous_rotation": asdict(BASE), "agents": asdict(agents),
              "costs": asdict(COSTS), "stress_costs": asdict(STRESS), "selection_years": SELECTION_YEARS,
              "selection_rule": "maximum median annual stressed excess vs baseline, then worst excess, then fewest agents",
              "selection": selection, "primary": primary, "transfer": other,
              "primary_continuous": compare(candles, window(2025)[0], len(candles[PAIRS[0]]), agents),
              "transfer_continuous": compare(transfer["candles"], (timestamp("2025-01-01")-TRANSFER_START)//DAY,
                                             len(transfer["candles"][TRANSFER[0]]), agents),
              "snapshot_sha256": [item["sha256"] for item in (history, december, transfer)]}
    save_report(report, REPORT)
    for universe, rows in (("primary", primary), ("transfer", other)):
        for row in rows:
            print(universe, row["days"], "days; new / previous / stress (virtual RUB)",
                  *(round(row[key]["net_cents"] / 100, 2) for key in ("strategy", "baseline", "stress")))


if __name__ == "__main__":
    main()
