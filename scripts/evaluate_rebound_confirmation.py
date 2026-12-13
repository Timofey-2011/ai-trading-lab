"""Compare immediate and confirmed rebound entries, then check exits on identical fills."""

from datetime import date
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from lab.main import create_app
from lab.research_archive import ROOT
from lab.walk_forward import portfolio
from scripts.evaluate_net_return import COSTS, PAIRS, STRESS, reframe
from scripts.evaluate_rl_entry_exit import paired
from scripts.evaluate_rl_meta import paired_results, portfolio_report
from scripts.evaluate_walk_forward import load_snapshot, save_report


VALIDATION = tuple(date(2026, 5, day) for day in (2, 5, 9, 13, 19, 25))
TEST = (
    tuple(date(2026, 6, day) for day in (2, 5, 9, 13, 19, 25)),
    tuple(date(2026, 7, day) for day in (2, 5, 9, 13, 19, 25)),
)
EXITS = ((6, None), (12, None), (12, "trail"), (12, "profit_or_cut"))


def rebound_entries(day):
    immediate, delayed, confirmed_initial = set(), set(), set()
    warmup = day.setup["warmup"]
    longest = max(horizon for horizon, _ in EXITS)
    for pair, bars in day.candles.items():
        for cursor in range(day.setup["count"] - longest - 2):
            index = warmup + cursor
            previous = bars[index - 1]["close"]
            current = bars[index]["close"]
            if day.votes[cursor][pair]["vote"] != "up" or not bars[index - 4]["close"] > previous < current:
                continue
            immediate.add((cursor, pair))
            if bars[index + 1]["close"] > current:
                # This order is queued only after the confirmation candle closes.
                delayed.add((cursor + 1, pair))
                confirmed_initial.add((cursor, pair))
    return immediate, delayed, confirmed_initial


def common_entry_diagnostic(days, schedules):
    early, late = [], []
    for day, (_, delayed, confirmed_initial) in zip(days, schedules, strict=True):
        setup = day.setup
        step = 300
        for points, destination in ((confirmed_initial, early), (delayed, late)):
            buys = [{"pair": pair, "at": setup["start"] + (cursor + 1) * step} for cursor, pair in sorted(points)]
            destination.extend(paired((setup, day.candles, None), buys, EXITS[0]))
    return {"entries": len(early), "immediate_mean_bps": float(np.mean(early)) if early else None,
            "confirmed_mean_bps": float(np.mean(late)) if late else None}


def selected_exit(validation, entries):
    fixed = [[fill for fill in portfolio(day, schedule)["fills"] if fill["side"] == "buy"]
             for day, schedule in zip(validation, entries, strict=True)]
    return max(EXITS, key=lambda rule: float(np.mean(paired_results(validation, fixed, rule))))


def main():
    assert VALIDATION[-1] < TEST[0][0] and TEST[0][-1] < TEST[1][0]
    report = {"pairs": PAIRS, "validation_dates": [day.isoformat() for day in VALIDATION],
              "snapshots": {}, "holdouts": []}
    with TestClient(create_app(ROOT / "market-cache.sqlite3", serve_ui=False)) as client:
        def load(dates):
            days = []
            for date_ in dates:
                data, _ = load_snapshot(client.app.state.market, date_, PAIRS, COSTS)
                days.append(reframe(data, EXITS[0][0], COSTS))
                report["snapshots"][date_.isoformat()] = data.provenance["minutes_sha256"]
                print("snapshot", date_, flush=True)
            return days

        validation = load(VALIDATION)
        val_schedules = list(map(rebound_entries, validation))
        val_candidates = [[row[index] for row in val_schedules] for index in (0, 1)]
        validation_scores = [portfolio_report(validation, rows, EXITS[0]) for rows in val_candidates]
        chosen = max(range(2), key=lambda index: validation_scores[index]["net_cents"]
                     if validation_scores[index]["trades"] else float("-inf"))
        exit_ = selected_exit(validation, val_candidates[chosen])
        report |= {"chosen_entry": ("immediate", "confirmed")[chosen], "chosen_exit": exit_,
                   "validation_portfolios": dict(zip(("immediate", "confirmed"), validation_scores, strict=True))}
        print("frozen", report["chosen_entry"], exit_, flush=True)
        for dates in TEST:
            days = load(dates)
            schedules = list(map(rebound_entries, days))
            chosen_entries = [row[chosen] for row in schedules]
            fixed = [[fill for fill in portfolio(day, points)["fills"] if fill["side"] == "buy"]
                     for day, points in zip(days, chosen_entries, strict=True)]
            exits = {}
            for rule in EXITS:
                results = paired_results(days, fixed, rule)
                exits[str(rule)] = {"entries": len(results), "mean_bps": float(np.mean(results)) if results else None}
            result = {
                "dates": [day.isoformat() for day in dates],
                "paired_entry_timing": common_entry_diagnostic(days, schedules),
                "immediate": portfolio_report(days, [row[0] for row in schedules], EXITS[0]),
                "confirmed": portfolio_report(days, [row[1] for row in schedules], EXITS[0]),
                "paired_exits": exits,
                "combined": portfolio_report(days, chosen_entries, exit_),
                "combined_higher_costs": portfolio_report(days, chosen_entries, exit_, STRESS),
            }
            report["holdouts"].append(result)
            save_report(report, Path(".local/rebound-confirmation.json"))
            print("holdout", result, flush=True)


if __name__ == "__main__":
    main()
