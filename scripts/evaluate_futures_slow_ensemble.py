"""Screen low-turnover futures ensembles on 2025 and freeze the choice for 2026."""

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from lab import carry_research
from scripts.carry_market_data import PATH, fetch
from scripts.evaluate_carry import align
from scripts.evaluate_carry_combinations import choose_weights
from scripts.evaluate_futures_direction import BUDGET, PAIRS, replay
from scripts.evaluate_slow_trend import DATA, TEST, VALIDATION, market_data, timestamp
from scripts.evaluate_spot_vs_futures import FUTURES, STRESS, result_cents
from scripts.evaluate_walk_forward import save_report


ROOT = Path(".local")
HOUR = 3600
WARMUP = 336
STEP = 12
MIN_TRADES = 12
CONTROLS = 24
MOMENTUM = ((12, 48, 168), (24, 72, 336))
SKIP = {"vote": "skip", "up": 0, "down": 0, "strength": 0}
SIGNALS = {"up": {"vote": "up", "up": 3, "down": 0, "strength": 0},
           "down": {"vote": "down", "up": 0, "down": 3, "strength": 0}}
DIRECTIONS = {"both": ("up", "down"), "long": ("up",), "short": ("down",)}


@dataclass(frozen=True)
class Rule:
    lookbacks: tuple
    premise: str
    side: str
    quorum: int
    hold: int


def hourly_window(archive, span):
    start, end = map(timestamp, span)
    series = {}
    for pair, row in archive["pairs"].items():
        first = (start - row["trades"][0]["time"]) // HOUR - WARMUP
        last = first + WARMUP + (end - start) // HOUR
        bars = row["trades"][first:last]
        if first < 0 or len(bars) != WARMUP + (end - start) // HOUR:
            raise ValueError(f"{pair} {span}: incomplete hourly archive.")
        series[pair] = {"bars": bars, "funding": [rate for rate in row["funding"]
                                                if start * 1000 <= rate["time_ms"] < end * 1000]}
    return series


def ballots(contracts, lookbacks):
    """Vote on log returns divided by typical hourly movement over closed candles."""
    for pair, data in contracts.items():
        closes = np.log([row["close"] for row in data["bars"]])
        absolute_changes = np.r_[0, np.cumsum(np.abs(np.diff(closes)))]
        for index in range(WARMUP, len(closes), STEP):
            votes = []
            for hours in lookbacks:
                move = closes[index] - closes[index - hours]
                noise = (absolute_changes[index] - absolute_changes[index - hours]) / np.sqrt(hours)
                votes.append(1 if move > noise else -1 if move < -noise else 0)
            yield (index - WARMUP, pair), tuple(votes)


def proposals(votes, rule, count):
    accepted = []
    for (index, pair), experts in votes:
        if index + 1 + rule.hold >= count:
            continue
        score = sum(experts) * (1 if rule.premise == "trend" else -1)
        side = "up" if score > 0 else "down"
        if abs(score) >= rule.quorum and side in DIRECTIONS[rule.side]:
            accepted.append((index, pair, side, abs(score)))
    return accepted


def play(contracts, schedule, horizon, costs):
    count = len(contracts[PAIRS[0]]["bars"]) - WARMUP
    skipped = dict.fromkeys(PAIRS, SKIP)
    votes = [skipped] * count
    for index, pair, side, strength in schedule:
        if votes[index] is skipped:
            votes[index] = skipped.copy()
        votes[index][pair] = {**SIGNALS[side], "strength": strength}
    day = datetime.fromtimestamp(contracts[PAIRS[0]]["bars"][WARMUP]["time"], UTC).date()
    out = replay(day, contracts, votes, DIRECTIONS["both"], costs, horizon=horizon,
                 entry_cutoff=count - 1 - horizon, warmup=WARMUP)
    result = result_cents(out)
    result["price_pnl_cents"] = result["net_cents"] + result["fees_cents"] + result["friction_cents"] - result["funding_cents"]
    return result


def randomized(schedule, count, horizon, rng):
    sides = {}
    for index, pair, side, strength in schedule:
        sides.setdefault((index // 168, pair), []).append((side, strength))
    for (week, pair), proposed in sorted(sides.items()):
        slots = range(week * 168, min((week + 1) * 168, count - 1 - horizon), STEP)
        for index, (side, strength) in zip(rng.choice(slots, len(proposed), replace=False), proposed, strict=True):
            yield int(index), pair, side, strength


def previous_attribution():
    path = ROOT / "futures-ensemble-rl.json"
    if not path.exists():
        return None
    summary = json.loads(path.read_text(encoding="utf-8"))["combined"]["standard"]
    return {mode: {**summary[mode], "price_pnl_cents": (summary[mode]["net_cents"] + summary[mode]["fees_cents"]
                                                       + summary[mode]["friction_cents"] - summary[mode]["funding_cents"])}
            for mode in ("ensemble", "fitted")}


def compare_hedges(futures):
    spot = market_data()["candles"]
    continuous_train = VALIDATION[0][0], VALIDATION[-1][-1]
    continuous_test = TEST[0][0], TEST[-1][-1]
    windows = [align(spot, futures, span) for span in (continuous_train, *VALIDATION)]
    weights = choose_weights(windows, cap=6)
    alternatives = {"fitted": weights, "equal": dict.fromkeys(PAIRS, .15)}
    validation = [carry_research.simulate(*window, None, BUDGET * 100, allocations=weights, stress=True)
                  for window in windows]
    results = []
    for span in (continuous_test, *TEST):
        window = align(spot, futures, span)
        row = {"period_utc": span, "cash_cents": 0}
        for mode, allocation in alternatives.items():
            row[mode] = {case: carry_research.simulate(*window, None, BUDGET * 100, allocations=allocation, stress=stress)
                         for case, stress in (("standard", False), ("stress", True))}
        results.append(row)
    return {"allocation_per_leg": alternatives, "validation_periods_utc": (continuous_train, *VALIDATION),
            "validation_fitted_stress": validation, "test": results,
            "spot_sha256": sha256(DATA.read_bytes()).hexdigest(),
            "stress_funding_receipt_fraction": .75, "costs": {
                "spot": asdict(carry_research.SPOT), "futures": asdict(carry_research.PERPETUAL),
                "stress_spot": asdict(carry_research.STRESS_SPOT), "stress_futures": asdict(carry_research.STRESS_PERPETUAL),
            }}


def main():
    archive = fetch()
    rules = [Rule(*parts) for parts in product(MOMENTUM, ("trend", "reversion"), DIRECTIONS, (2, 3), (48, 168, 336))]
    validation = {}
    for span in VALIDATION:
        contracts = hourly_window(archive, span)
        count = len(contracts[PAIRS[0]]["bars"]) - WARMUP
        signals = {lookbacks: list(ballots(contracts, lookbacks)) for lookbacks in MOMENTUM}
        validation[span] = {rule: play(contracts, proposals(signals[rule.lookbacks], rule, count), rule.hold, STRESS)
                            for rule in rules}
        print("Validation", span, flush=True)

    def selection_key(rule):
        windows = [validation[span][rule] for span in VALIDATION]
        net = [window["net_cents"] for window in windows]
        return all(window["trades"] >= MIN_TRADES for window in windows), min(net), sum(net)

    selection = max(rules, key=selection_key)
    qualified = selection_key(selection)[0] and selection_key(selection)[1] > 0
    report = {"source": archive["source"], "origin": archive["origin"], "pairs": PAIRS,
              "candles_sha256": sha256(PATH.read_bytes()).hexdigest(), "budget_cents": BUDGET * 100,
              "entry_allocation_pct": 20, "decision_interval_hours": STEP, "costs": asdict(FUTURES),
              "stress_costs": asdict(STRESS), "minimum_trades": MIN_TRADES, "rules_tested": len(rules),
              "validation_periods_utc": VALIDATION, "selection": asdict(selection), "validation_passed": qualified,
              "validation": [{"rule": asdict(rule), "results": [validation[span][rule] for span in VALIDATION]}
                             for rule in rules], "test": [], "intraday_attribution": previous_attribution()}
    print("Frozen", selection, selection_key(selection), flush=True)
    for span in TEST:
        contracts = hourly_window(archive, span)
        count = len(contracts[PAIRS[0]]["bars"]) - WARMUP
        schedule = proposals(ballots(contracts, selection.lookbacks), selection, count)
        rng = np.random.default_rng([42, timestamp(span[0])])
        controls = [play(contracts, randomized(schedule, count, selection.hold, rng), selection.hold, STRESS)["net_cents"]
                    for _ in range(CONTROLS)]
        standard = play(contracts, schedule, selection.hold, FUTURES)
        stress = play(contracts, schedule, selection.hold, STRESS)
        row = {"period_utc": span, "hours_per_pair": count, "proposed_entries": len(schedule),
               "standard": standard, "stress": stress, "cash_cents": 0,
               "random_stress": {"runs": CONTROLS, "median_cents": float(np.median(controls)),
                                 "interval90_cents": np.quantile(controls, [.05, .95]).tolist()}}
        row["passed"] = (standard["trades"] >= MIN_TRADES and standard["net_cents"] > 0
                         and stress["net_cents"] > max(0, row["random_stress"]["median_cents"]))
        report["test"].append(row)
        print("Test", row, flush=True)
    report["passed"] = qualified and all(row["passed"] for row in report["test"])
    report["hedged_portfolio"] = compare_hedges(archive["pairs"])
    print("Hedge", [(row["period_utc"], row["fitted"]["standard"]["net_cents"], row["fitted"]["stress"]["net_cents"])
                    for row in report["hedged_portfolio"]["test"]], flush=True)
    save_report(report, ROOT / "futures-slow-ensemble.json")


if __name__ == "__main__":
    main()
