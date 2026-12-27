"""Compare a frozen short-only exit and the existing exit on matched virtual replays."""

import json
from pathlib import Path

from lab.execution import ExecutionCosts
from scripts.audit_adaptive_returns import load_baskets
from scripts.evaluate_adaptive_entries import HOUR, fetch, periods, timestamp
from scripts.evaluate_bounded_coordinator import simulate
from scripts.evaluate_breakout_confirmation import BASE, EARLY, FULL_2023, HISTORY, MID, SHORT_EXIT, TEST, run
from scripts.evaluate_monthly_rotation import intervals
from scripts.evaluate_negative_months import span, summary
from scripts.evaluate_spot_vs_futures import FUTURES, STRESS
from scripts.evaluate_trend_agreement import REPORT as ORIGINAL, Rule
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/short-exit-robustness.json")
EXTRA_COSTS = ExecutionCosts(15, 12, 9)


def gather(archives, costs, rule, *, exit_fraction=.09):
    batches = [run(rows, windows, (BASE, SHORT_EXIT), costs, rule, exit_fraction=exit_fraction)
               for rows, windows in archives]
    return ([row for trend, _ in batches for row in trend],
            {key: [row for _, modes in batches for row in modes[key]] for key in (BASE, SHORT_EXIT)})


def paired(prices, forecast, key, threshold):
    return simulate(list(zip(prices[0], prices[1][key], strict=True)),
                    list(zip(forecast[0], forecast[1][key], strict=True)), 3, -1, threshold=threshold)


def compare(prior, next_):
    pairs = list(zip(prior, next_, strict=True))
    for a, b in pairs:
        if a["month"] != b["month"]:
            raise ValueError("Comparison months differ")
    old, new = summary(prior), summary(next_)
    biggest = max(range(len(pairs)), key=lambda i: pairs[i][1]["return_pct"] - pairs[i][0]["return_pct"])
    old_without = summary(prior[:biggest] + prior[biggest+1:])
    new_without = summary(next_[:biggest] + next_[biggest+1:])
    rolling = []
    for i in range(len(pairs)-11):
        baseline = summary(prior[i:i+12])["compounded_pct"]
        candidate = summary(next_[i:i+12])["compounded_pct"]
        rolling.append(candidate-baseline)
    return {"baseline": old, "short_exit": new, "paired_ci95": intervals(next_, prior),
            "without_best_difference_month": {"month": prior[biggest]["month"],
                                             "baseline_pct": old_without["compounded_pct"],
                                             "short_exit_pct": new_without["compounded_pct"]},
            "rolling_12m": {"windows": len(rolling), "short_exit_higher": sum(delta > 0 for delta in rolling),
                            "worst_difference_pp": min(rolling) if rolling else None}}


def main():
    rule = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    primary, wide, _ = load_baskets()
    recent = lambda market: periods(market, 2025) + periods(market, 2026, last_month=11)
    archives = [
        (fetch(HISTORY, first=timestamp("2020-09-16"), end=timestamp("2023-01-01"), allow_estimate=True)["pairs"],
         lambda market: periods(market, 2020, first_month=10) + periods(market, 2021) + periods(market, 2022)),
        (fetch(FULL_2023, first=timestamp("2022-12-15"), end=timestamp("2024-01-01"), allow_estimate=True)["pairs"],
         lambda market: periods(market, 2023)),
        (fetch(MID, first=timestamp("2023-01-01")-HOUR, end=timestamp("2025-01-01"), allow_estimate=True)["pairs"],
         lambda market: periods(market, 2024)),
        (primary, recent),
    ]
    report = {"exit_fraction": .09, "costs_bps_fee_spread_slippage": {
        "normal": [5, 4, 3], "stress": [10, 8, 6], "extra": [15, 12, 9]},
        "comparisons": {}, "threshold_sensitivity": {}}
    for basket, inputs in (("primary", archives), ("expanded", [(wide, recent)])):
        stressed = gather(inputs, STRESS, rule)
        report["comparisons"][basket] = {}
        for case, costs in (("normal", FUTURES), ("stress", STRESS), ("extra", EXTRA_COSTS)):
            prices = stressed if case == "stress" else gather(inputs, costs, rule)
            report["comparisons"][basket][case] = {}
            for threshold in (.5, 1):
                old, new = (paired(prices, stressed, k, threshold) for k in (BASE, SHORT_EXIT))
                ranges = [("test", *TEST)]
                if basket == "primary":
                    ranges += [("all", "2020-10", "2026-11"), ("early", *EARLY), ("2022", "2022-01", "2022-12")]
                result = {label: compare(span(old, first, last), span(new, first, last))
                          for label, first, last in ranges}
                report["comparisons"][basket][case][str(threshold)] = result
                check = result["test"]
                print(basket, case, threshold, [(key, round(check[key]["compounded_pct"], 2), check[key]["negative"])
                                               for key in ("baseline", "short_exit")], flush=True)
    for fraction in (.06, .09, .12):
        stressed = gather(archives[-2:], STRESS, rule, exit_fraction=fraction)
        old, new = (paired(stressed, stressed, key, .5) for key in (BASE, SHORT_EXIT))
        report["threshold_sensitivity"][str(fraction)] = compare(span(old, *TEST), span(new, *TEST))
    save_report(report, REPORT)


if __name__ == "__main__":
    main()
