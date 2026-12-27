"""Screen breakout entry confirmation and export matched monthly comparisons."""

import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

from lab.intraday_evolution import HOUR, lag, replay_month, rolling_mean
from scripts.audit_adaptive_returns import load_baskets
from scripts.carry_market_data import PATH, fetch
from scripts.check_five_percent_history import DATA as MID
from scripts.evaluate_adaptive_entries import digest, periods, timestamp
from scripts.evaluate_bounded_coordinator import simulate
from scripts.evaluate_channel_breakouts import Breakout, study_data, targets
from scripts.evaluate_negative_months import span, summary
from scripts.evaluate_risk_history import HISTORY
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import FUTURES, STRESS
from scripts.evaluate_strategies_2023 import CORE as FULL_2023
from scripts.evaluate_trailing_exits import trail
from scripts.evaluate_trend_agreement import REPORT as ORIGINAL, Rule, replay
from scripts.evaluate_walk_forward import save_report


ROOT = Path(".local")
REPORT = ROOT / "breakout-confirmation.json"
CSV = ROOT / "breakout-confirmation-months.csv"
TRAIN = ("2023-01", "2024-12")
TEST = ("2025-01", "2026-11")
EARLY = ("2020-10", "2022-12")
BASE = (None, False)
SHORT_EXIT = "short_exit"
LONG_EXIT = "long_exit"


def entry_filter(volume, short_trends, minimum, breadth):
    allowed = np.full(volume.shape, 2, dtype=np.int8)  # 2 allows both directions, 0 blocks entry.
    if breadth:
        vote = np.sign(np.sign(short_trends).sum(axis=1)).astype(np.int8)
        allowed[:] = vote[:, None]
    if minimum is not None:
        relative = rolling_mean(volume, 6) / np.maximum(lag(rolling_mean(volume, 168), 6), 1e-10)
        allowed[relative < minimum] = 0
    return allowed


def run(archive, windows, settings, costs, agreement, *, exit_fraction=.09):
    data = study_data(archive)
    market, closes, bands, btc_trend = data
    volume = np.asarray([[row["volume"] for row in asset["trades"]] for asset in archive.values()]).T
    results = {}
    for spec in settings:
        allowed = entry_filter(volume, market.trends[24], *spec) if isinstance(spec, tuple) and spec != BASE else None
        rows = []
        for label, start, stop in windows(market):
            desired = targets(closes, bands, btc_trend, start, stop, Breakout(336, 24, True, .025),
                              entry_direction=allowed)
            if spec in (SHORT_EXIT, LONG_EXIT):
                desired = trail(desired, closes, market.opens, start, stop, exit_fraction,
                                side=-1 if spec == SHORT_EXIT else 1)
            outcome = replay_month(market, desired, start, stop, 1, costs, BUDGET,
                                   forced_close=True, margin_share=1, vol_target=.025)
            rows.append({"month": label, **outcome})
        results[spec] = rows
    return replay(market, windows(market), costs, agreement, margin_share=1), results


def combined(prices, forecast, spec):
    trend, breakout = prices
    stress_trend, stress_breakout = forecast
    return simulate(list(zip(trend, breakout[spec], strict=True)),
                    list(zip(stress_trend, stress_breakout[spec], strict=True)), 3, -1, threshold=.5)


def main():
    agreement = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    archives = [
        (fetch(HISTORY, first=timestamp("2020-09-16"), end=timestamp("2023-01-01"), allow_estimate=True)["pairs"],
         lambda market: periods(market, 2020, first_month=10) + periods(market, 2021) + periods(market, 2022)),
        (fetch(FULL_2023, first=timestamp("2022-12-15"), end=timestamp("2024-01-01"), allow_estimate=True)["pairs"],
         lambda market: periods(market, 2023)),
        (fetch(MID, first=timestamp("2023-01-01")-HOUR, end=timestamp("2025-01-01"), allow_estimate=True)["pairs"],
         lambda market: periods(market, 2024)),
        (load_baskets()[0], lambda market: periods(market, 2025) + periods(market, 2026, last_month=11)),
    ]

    def gather(settings, costs):
        batches = [run(rows, windows, settings, costs, agreement) for rows, windows in archives]
        return ([row for trend, _ in batches for row in trend],
                {spec: [row for _, by_rule in batches for row in by_rule[spec]] for spec in settings})

    settings = list(product((None, 1.15, 1.35, 1.6), (False, True)))
    stressed = gather([*settings, SHORT_EXIT, LONG_EXIT], STRESS)
    reference = summary(span(combined(stressed, stressed, BASE), *TRAIN))
    candidates = []
    for spec in settings:
        if spec == BASE:
            continue
        stats = summary(span(combined(stressed, stressed, spec), *TRAIN))
        eligible = stats["compounded_pct"] >= reference["compounded_pct"] and stats["negative"] < reference["negative"]
        candidates.append({"settings": spec, "selection": stats,
                           "score": (eligible, stats["compounded_pct"], -stats["negative"])})
    winner = max(candidates, key=lambda x: x["score"])
    selected = winner["settings"]
    print("Selected:", winner, flush=True)
    report = {"selection_utc": TRAIN, "test_utc": TEST, "early_utc": EARLY, "winner": winner,
              "snapshot_sha256": {p.name: digest(p) for p in (PATH, HISTORY, FULL_2023, MID, ORIGINAL)},
              "candidates": candidates, "comparison": {}}
    for case, prices in (("normal", gather([BASE, selected, SHORT_EXIT, LONG_EXIT], FUTURES)), ("stress", stressed)):
        report["comparison"][case] = {}
        for name, spec in (("baseline", BASE), ("candidate", selected), (SHORT_EXIT, SHORT_EXIT), (LONG_EXIT, LONG_EXIT)):
            rows = combined(prices, stressed, spec)
            result = {"series": rows, "early": summary(span(rows, *EARLY)), "test": summary(span(rows, *TEST))}
            report["comparison"][case][name] = result
            print(case, name, [(k, round(s["compounded_pct"], 2), s["negative"])
                                for k, s in result.items() if k != "series"], flush=True)
    save_report(report, REPORT)
    normal, stress = report["comparison"]["normal"], report["comparison"]["stress"]
    with CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, delimiter=";")
        names = ("baseline", "candidate", SHORT_EXIT, LONG_EXIT)
        writer.writerow(["month_utc", *(name+"_pct" for name in names), *(name+"_stress_pct" for name in names)])
        for parts in zip(*(case[name]["series"] for case in (normal, stress) for name in names), strict=True):
            writer.writerow([parts[0]["month"], *(round(row["return_pct"], 5) for row in parts)])


if __name__ == "__main__":
    main()
