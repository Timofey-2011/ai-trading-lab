"""Compare hourly entry selection, a weekly trade budget and a broader futures universe."""

from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np

from lab.intraday_evolution import HOUR, HourlyMarket, replay_month
from scripts.carry_market_data import PATH, fetch
from scripts.evaluate_five_percent import metrics
from scripts.evaluate_intraday_evolution import CONFIRMATION, EXTRA_PAIRS, OTHER, digest, periods
from scripts.evaluate_rotation_agents import TRANSFER
from scripts.evaluate_slow_trend import BUDGET, PAIRS, timestamp
from scripts.evaluate_spot_vs_futures import FUTURES, STRESS
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/adaptive-entries.json")
WEEK = 7 * 24 * HOUR
THURSDAY_TO_MONDAY = 3 * 24 * HOUR


@dataclass(frozen=True)
class Rule:
    threshold: float
    hold_hours: int


def signals(market, *, voters=None, confirmation=False):
    trend = market.trends[168]
    votes = trend if voters is None else trend[:, voters]
    majority = np.sign(np.sign(votes).sum(axis=1, keepdims=True))
    eligible = np.sign(trend) == majority
    if confirmation:
        eligible &= trend * market.trends[24] > 0
    return np.where(eligible, trend, 0)


def schedule(scores, times, start, stop, rule, review, weekly_limit, week_counts, *, reserve_slots=False,
             exit_on_weakness=False):
    """Choose one new position per review, with up to three concurrent positions."""
    targets = np.zeros_like(scores, dtype=np.int8)
    available = np.full(scores.shape[1], start, dtype=int)
    entries = []
    active = []
    review_stop = stop if exit_on_weakness else stop - rule.hold_hours + 1
    for index in range(start, review_stop, review):
        if exit_on_weakness:
            active = [trade for trade in active if available[trade[1]] > index+1]
            for entry, pair, score in active:
                if index-entry >= 24 and np.sign(score) * scores[index-1, pair] < rule.threshold / 2:
                    targets[index-1:available[pair]-2, pair] = 0
                    available[pair] = index+1
        if index + rule.hold_hours > stop:
            continue
        week, elapsed = divmod(int(times[index]) + THURSDAY_TO_MONDAY, WEEK)
        used = week_counts.get(week, 0)
        if (weekly_limit is not None and used >= weekly_limit) or np.count_nonzero(available > index + 1) >= 3:
            continue
        ranked = np.where(available <= index, np.abs(scores[index - 1]), 0)
        pair = int(ranked.argmax())
        threshold = rule.threshold + .2 * (1 - elapsed / WEEK) if reserve_slots else rule.threshold
        if ranked[pair] < threshold:
            continue
        exit_index = index + rule.hold_hours
        targets[index - 1:exit_index - 1, pair] = np.sign(scores[index - 1, pair])
        available[pair] = exit_index + 1
        week_counts[week] = used + 1
        entries.append((index, pair, float(scores[index - 1, pair])))
        if exit_on_weakness:
            active.append(entries[-1])
    return targets, entries


def play(market, months, pairs, rule, review, limit, costs, *, details=False, reserve_slots=False,
         forced_close=False, vol_target=None, voters=None, confirmation=False, weights=None, exit_on_weakness=False):
    scores = signals(market, voters=voters, confirmation=confirmation)
    weeks, rows = {}, []
    for label, start, stop in months:
        targets, entries = schedule(scores, market.times, start, stop, rule, review, limit, weeks,
                                    reserve_slots=reserve_slots, exit_on_weakness=exit_on_weakness)
        row = replay_month(market, targets, start, stop, 1, costs, BUDGET, details=details,
                           forced_close=forced_close, vol_target=vol_target, weights=weights)
        if row["trades"] != len(entries):
            raise ValueError("Scheduled entries and closed positions differ")
        rows.append({"month": label, **row})
        if details:
            for event in row.get("forced_closes", []):
                event["pair"] = pairs[event.pop("pair_index")]
            rows[-1]["entries"] = [{"time_utc": int(market.times[i]), "pair": pairs[p], "score": s}
                                   for i, p, s in entries]
    if limit is not None and max(weeks.values(), default=0) > limit:
        raise ValueError("Weekly entry budget exceeded")
    return {"series": rows, "summary": metrics(rows), "trades": sum(r["trades"] for r in rows),
            "active_weeks": len(weeks), "max_weekly_entries": max(weeks.values(), default=0)}


def main():
    primary = fetch()["pairs"]
    market = HourlyMarket(primary)
    train = periods(market, 2025)
    candidates = []
    for threshold, hours in product((.4, .6, .8), (24, 48, 72)):
        rule = Rule(threshold, hours)
        row = play(market, train, PAIRS, rule, 1, 5, STRESS)["summary"]
        candidates.append({"rule": asdict(rule), "summary": row})
    best = max(candidates, key=lambda x: (x["summary"]["at_target"], x["summary"]["geometric_pct"]))
    rule = Rule(**best["rule"])
    print("Frozen:", rule, flush=True)

    start, end = timestamp("2025-12-15"), timestamp("2026-12-01")
    transfer = fetch(OTHER, first=start, end=end, pairs=TRANSFER)["pairs"]
    extra = fetch(CONFIRMATION, first=start, end=end, pairs=EXTRA_PAIRS)["pairs"]
    wide_pairs = (*PAIRS, *TRANSFER, *EXTRA_PAIRS)
    wide = {p: {k: [row for row in rows if row.get("time", row.get("time_ms", 0)//1000) >= start]
                 for k, rows in data.items()} for p, data in {**primary, **transfer, **extra}.items()}
    comparisons = {}
    for pairs, current in ((PAIRS, market), (wide_pairs, HourlyMarket(wide))):
        months = periods(current, 2026, last_month=11)
        runs = {}
        for label, review, limit in (("hourly_five", 1, 5), ("hourly_unlimited", 1, None), ("daily_five", 24, 5),
                                     ("hourly_five_reserve", 1, 5)):
            runs[label] = {case: play(current, months, pairs, rule, review, limit, costs, details=True,
                                      reserve_slots=(label == "hourly_five_reserve"))
                           for case, costs in (("normal", FUTURES), ("stress", STRESS))}
            print(len(pairs), label, *(runs[label][case]["summary"]["mean_pct"] for case in ("normal", "stress")))
        comparisons[str(len(pairs))] = runs
    save_report({"adaptive_entry_rule": asdict(rule), "pairs": wide_pairs, "budget_cents": BUDGET,
                 "source": "binance-usdm-perpetual", "snapshots_sha256": {p.name: digest(p) for p in (PATH, OTHER, CONFIRMATION)},
                 "selection_period_utc": ["2025-01", "2025-12"], "test_period_utc": ["2026-01", "2026-11"],
                 "commission_spread_slippage": {"normal": asdict(FUTURES), "stress": asdict(STRESS)},
                 "candidates": candidates, "comparison": comparisons}, REPORT)


if __name__ == "__main__":
    main()
