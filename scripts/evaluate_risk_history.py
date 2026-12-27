"""Replay fixed virtual exposure levels across early and recent futures history."""

import json
from pathlib import Path

from scripts.audit_adaptive_returns import load_baskets
from scripts.carry_market_data import PATH, fetch
from scripts.check_five_percent_history import DATA as EARLY
from scripts.evaluate_adaptive_entries import HOUR, PAIRS, Rule as Adaptive, digest, periods, play, timestamp
from scripts.evaluate_channel_breakouts import Breakout, run as breakout, study_data
from scripts.evaluate_channel_expansion import performance
from scripts.evaluate_entry_quality import REPORT as FILTER
from scripts.evaluate_spot_vs_futures import FUTURES, STRESS
from scripts.evaluate_trend_agreement import REPORT as ORIGINAL, Rule, replay
from scripts.evaluate_walk_forward import save_report


HISTORY = Path(".local/risk-2020-22-futures.json")
REPORT = Path(".local/risk-history.json")


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    filter_settings = json.loads(FILTER.read_text(encoding="utf-8"))["winner"]["settings"]
    archive = fetch(HISTORY, first=timestamp("2020-09-16"), end=timestamp("2023-01-01"), allow_estimate=True)
    early = study_data(archive["pairs"])
    mid = study_data(fetch(EARLY, first=timestamp("2023-01-01")-HOUR, end=timestamp("2025-01-01"),
                           allow_estimate=True)["pairs"])
    recent = study_data(load_baskets()[0])
    report = {"source": archive["source"], "pairs": PAIRS,
              "snapshot_sha256": {p.name: digest(p) for p in (HISTORY, EARLY, PATH, ORIGINAL, FILTER)},
              "estimated_funding_marks": {p: sum("mark_source" in r for r in s["funding"]) for p, s in archive["pairs"].items()},
              "years": {}, "combined": {}}
    for data, year, first, last in ((early, 2020, 10, 12), (early, 2021, 1, 12), (early, 2022, 1, 12),
                                     (mid, 2024, 1, 12), (recent, 2025, 1, 12), (recent, 2026, 1, 11)):
        market = data[0]
        months = periods(market, year, first_month=first, last_month=last)
        result = {}
        for case, costs in (("normal", FUTURES), ("stress", STRESS)):
            modes = {}
            for name, run in {
                "signal_60": lambda m: replay(market, m, costs, frozen),
                "signal_75": lambda m: replay(market, m, costs, frozen, margin_share=.75),
                "signal_90": lambda m: replay(market, m, costs, frozen, margin_share=.90),
                "filtered_75": lambda m: replay(market, m, costs, frozen, margin_share=.75, **filter_settings),
                "breakout": lambda m: breakout(data, m, Breakout(336, 24, True, .025), costs)["series"],
                "adaptive": lambda m: play(market, m, PAIRS, Adaptive(.4, 72), 1, None, costs, forced_close=True)["series"],
                "adaptive_cap": lambda m: play(market, m, PAIRS, Adaptive(.4, 72), 1, 5, costs, forced_close=True)["series"],
            }.items():
                rows, errors = [], {}
                try:
                    rows = run(months)
                except ValueError as exc:
                    if str(exc) != "Position exhausted the virtual sleeve":
                        raise
                    for month in months:
                        try:
                            rows.extend(run([month]))
                        except ValueError as failed:
                            if str(failed) != str(exc):
                                raise
                            errors[month[0]] = str(failed)
                modes[name] = {"series": rows, "unresolved": errors,
                               "summary": performance(rows) if not errors else None}
            result[case] = modes
            print(year, case, {k: round(v["summary"]["compounded_pct"], 2) if v["summary"] else v["unresolved"]
                               for k, v in modes.items()}, flush=True)
        report["years"][str(year)] = result
    for label, years in (("early", ("2020", "2021", "2022")), ("recent", ("2024", "2025", "2026"))):
        report["combined"][label] = {}
        for case in ("normal", "stress"):
            result = {}
            for name in report["years"][years[0]][case]:
                runs = [report["years"][y][case][name] for y in years]
                result[name] = None if any(v["unresolved"] for v in runs) else performance(
                    [r for v in runs for r in v["series"]])
            report["combined"][label][case] = result
    save_report(report, REPORT)


if __name__ == "__main__":
    main()
