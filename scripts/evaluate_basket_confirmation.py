"""Separate market voting, position allocation and trend confirmation in the nine-coin basket."""

from itertools import product
from pathlib import Path
from statistics import mean

from lab.intraday_evolution import HourlyMarket
from scripts.audit_adaptive_returns import HISTORY, audit, load_baskets
from scripts.check_five_percent_history import DATA as EARLY
from scripts.evaluate_adaptive_entries import CONFIRMATION, OTHER, PAIRS, PATH, Rule, digest, fetch, periods, play, timestamp
from lab.intraday_evolution import HOUR
from scripts.evaluate_spot_vs_futures import FUTURES, STRESS
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/basket-confirmation.json")
BASE = Rule(.4, 72)


def simulate(market, pairs, months, costs, config, *, details=False):
    share = config["core_share"]
    weights = None
    if share is not None:
        weights = [share / len(PAIRS) if p in PAIRS else (1-share) / (len(pairs)-len(PAIRS)) for p in pairs]
    voters = [pairs.index(p) for p in PAIRS] if config["core_vote"] else None
    rule = Rule(config["threshold"], config["hours"])
    return play(market, months, pairs, rule, 1, None, costs, forced_close=True, details=details,
                voters=voters, confirmation=config["confirmation"], weights=weights,
                exit_on_weakness=config.get("exit_on_weakness", False))


def config(core_vote=False, core_share=None, confirmation=False, threshold=BASE.threshold, hours=BASE.hold_hours):
    return dict(core_vote=core_vote, core_share=core_share, confirmation=confirmation,
                threshold=threshold, hours=hours)


def main():
    primary, wide, _ = load_baskets()
    market, pairs = HourlyMarket(wide), tuple(wide)
    train = periods(market, 2025)
    candidates = []
    for args in product((False, True), (None, .6), (False, True), (.4, .6), (48, 72, 120)):
        setting = config(*args)
        run = simulate(market, pairs, train, STRESS, setting)
        rows = run["series"]
        halves = [mean(x["return_pct"] for x in segment) for segment in (rows[:6], rows[6:])]
        summary = run["summary"]
        score = (min(halves) > 0, summary["geometric_pct"] > 0, summary["at_target"],
                 min(halves), summary["geometric_pct"])
        candidates.append({"config": setting, "summary": summary, "half_means_pct": halves, "score": score})
    winner = max(candidates, key=lambda row: row["score"])
    print("Frozen:", winner, flush=True)
    controls = {"wide": config(), "core_vote": config(core_vote=True), "core_weight": config(core_share=.6),
                "confirmation": config(confirmation=True), "selected": winner["config"],
                "early_exit": {**config(), "exit_on_weakness": True}}
    core = HourlyMarket(primary)
    report = {"source": "binance-usdm-perpetual", "pairs": pairs, "selection_year": 2025, "test_year": 2026,
              "snapshot_sha256": {p.name: digest(p) for p in (PATH, HISTORY, OTHER, CONFIRMATION, EARLY)},
              "winner": winner, "candidates": candidates, "controls": controls, "results": {}}
    for year, last in ((2025, 12), (2026, 11)):
        months = periods(market, year, last_month=last)
        results = {name: {case: audit(simulate(market, pairs, months, costs, setting, details=True))
                          for case, costs in (("normal", FUTURES), ("stress", STRESS))}
                   for name, setting in controls.items()}
        for name, setting in (("three_coins", config()), ("three_early_exit", controls["early_exit"])):
            results[name] = {case: audit(simulate(core, PAIRS, periods(core, year, last_month=last), costs,
                                                 setting, details=True))
                             for case, costs in (("normal", FUTURES), ("stress", STRESS))}
        report["results"][str(year)] = results
        for name, cases in results.items():
            print(year, name, {case: round(row["summary"]["mean_pct"], 2) for case, row in cases.items()}, flush=True)
    history = HourlyMarket(fetch(EARLY, first=timestamp("2023-01-01")-HOUR, end=timestamp("2025-01-01"),
                                 allow_estimate=True)["pairs"])
    report["retrospective_2024"] = {}
    for name, setting in (("three_coins", config()), ("three_early_exit", controls["early_exit"])):
        report["retrospective_2024"][name] = {
            case: audit(simulate(history, PAIRS, periods(history, 2024), costs, setting, details=True))
            for case, costs in (("normal", FUTURES), ("stress", STRESS))}
        print(2024, name, {case: round(row["summary"]["mean_pct"], 2)
                           for case, row in report["retrospective_2024"][name].items()}, flush=True)
    save_report(report, REPORT)


if __name__ == "__main__":
    main()
