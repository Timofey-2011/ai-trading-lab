"""Compare confirmed reentry after structural breakout failures on matched replays."""

import json
from math import isclose
from pathlib import Path

from lab.intraday_evolution import replay_month
from scripts.audit_coordinator_losses import replay_archives
from scripts.audit_adaptive_returns import load_baskets
from scripts.check_short_exit_robustness import EXTRA_COSTS
from scripts.evaluate_adaptive_entries import periods
from scripts.evaluate_bounded_coordinator import BASE_REPORT, PRIMARY_LOOKBACK, PRIMARY_ORIENTATION, align, simulate
from scripts.evaluate_channel_breakouts import Breakout, run as breakout, study_data, targets
from scripts.evaluate_coordinator_chop import RANGES, diagnostics
from scripts.evaluate_negative_months import span
from scripts.evaluate_monthly_rotation import intervals
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import FUTURES, STRESS
from scripts.evaluate_trend_agreement import REPORT as ORIGINAL, Rule, replay
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/failed-breakout-reentry.json")
MODES = {
    "control": {},
    "two_closes": {"reentry_confirm_reviews": 2},
    "three_closes": {"reentry_confirm_reviews": 3},
    "long_only": {"reentry_confirm_reviews": 2, "reentry_confirm_side": 1},
    "short_only": {"reentry_confirm_reviews": 2, "reentry_confirm_side": -1},
    "failure_1pct": {"reentry_confirm_reviews": 2, "reentry_failure_depth": .01},
    "failure_2pct": {"reentry_confirm_reviews": 2, "reentry_failure_depth": .02},
    "expiry_24h": {"reentry_confirm_reviews": 2, "reentry_confirm_expiry": 24},
    "expiry_72h": {"reentry_confirm_reviews": 2, "reentry_confirm_expiry": 72},
    "expiry_168h": {"reentry_confirm_reviews": 2, "reentry_confirm_expiry": 168},
    "short_expiry_72h": {"reentry_confirm_reviews": 2, "reentry_confirm_side": -1, "reentry_confirm_expiry": 72},
    "fast_break_0_5pct": {"reentry_confirm_reviews": 2, "reentry_fast_break": .005},
    "fast_break_1pct": {"reentry_confirm_reviews": 2, "reentry_fast_break": .01},
    "short_fast_break_1pct": {"reentry_confirm_reviews": 2, "reentry_confirm_side": -1, "reentry_fast_break": .01},
}
CASES = {"normal": FUTURES, "stress": STRESS, "extra": EXTRA_COSTS}
CHANNEL_RULE = Breakout(336, 24, True, .025)
WIDE_YEARS = [(2025, 1, 12), (2026, 1, 11)]


def trade_attribution(old, new, weight):
    def by_entry(result):
        return {(trade["pair_index"], trade["direction"], trade["entry_utc"]): trade["net_cents"]
                for trade in result["trade_log"]}

    before, after = by_entry(old), by_entry(new)
    removed = [pnl for key, pnl in before.items() if key not in after]
    added = [pnl for key, pnl in after.items() if key not in before]
    retained_delta = sum(after[key]-pnl for key, pnl in before.items() if key in after)
    factor = 100*weight/BUDGET
    change = factor*(sum(added)-sum(removed)+retained_delta)
    if not isclose(change, weight*(new["return_pct"]-old["return_pct"]), abs_tol=1e-10):
        raise ValueError("Trade attribution does not reconcile")
    return {"removed_winners": sum(value > 0 for value in removed),
            "removed_losers": sum(value < 0 for value in removed),
            "added_winners": sum(value > 0 for value in added),
            "added_losers": sum(value < 0 for value in added),
            "removed_entries_pp": factor*sum(removed), "added_entries_pp": factor*sum(added),
            "retained_entries_delta_pp": factor*retained_delta}


def replay_basket(archives, rule, controls):
    series = {case: {mode: [] for mode in MODES} for case in CASES}
    for contracts, years in archives:
        market, closes, bands, btc_trend = study_data(contracts)
        months = [window for year, first, last in years
                  for window in periods(market, year, first_month=first, last_month=last)]
        trends = {case: replay(market, months, costs, rule, margin_share=1) for case, costs in CASES.items()}
        for index, (month, start, stop) in enumerate(months):
            trend_weight = controls["stress"][month]["trend_weight"]
            positions = {mode: targets(closes, bands, btc_trend, start, stop, CHANNEL_RULE, **option)
                         for mode, option in MODES.items()}
            for case, costs in CASES.items():
                outcomes = {mode: replay_month(market, signal, start, stop, 1, costs, BUDGET, forced_close=True,
                            margin_share=1, vol_target=.025, trade_details=True) for mode, signal in positions.items()}
                trend = trends[case][index]
                for mode, outcome in outcomes.items():
                    result = trend_weight*trend["return_pct"]+(1-trend_weight)*outcome["return_pct"]
                    changes = trade_attribution(outcomes["control"], outcome, 1-trend_weight)
                    if mode == "control" and case in controls:
                        if not isclose(result, controls[case][month]["return_pct"], abs_tol=1e-10):
                            raise ValueError(f"Unmatched control for {month} / {case}")
                    series[case][mode].append({"month": month, "trend_weight": trend_weight, "return_pct": result,
                                              "net_cents": result*BUDGET/100,
                                              "trades": trend["trades"]+outcome["trades"],
                                              "filter_activated": outcome["trade_log"] != outcomes["control"]["trade_log"],
                                              **changes})
    return series


def summarize(series, ranges, *, attribution_fields=()):
    output = {"monthly": series, "summary": {}}
    fields = ("removed_winners", "removed_losers", "added_winners", "added_losers",
              "removed_entries_pp", "added_entries_pp", "retained_entries_delta_pp", *attribution_fields)
    for case, variants in series.items():
        output["summary"][case] = {}
        for mode, rows in variants.items():
            groups = {label: span(rows, *bounds) for label, bounds in ranges.items()}
            output["summary"][case][mode] = {
                label: {**diagnostics(group), **{key: sum(r[key] for r in group) for key in fields}}
                for label, group in groups.items()
            }
        recent_control = span(variants["control"], *RANGES["recent"])
        paired = output.setdefault("paired_recent", {}).setdefault(case, {})
        for mode, rows in variants.items():
            if mode == "control":
                continue
            recent_candidate = span(rows, *RANGES["recent"])
            biggest = max(zip(recent_control, recent_candidate, strict=True),
                          key=lambda pair: pair[1]["return_pct"]-pair[0]["return_pct"])[0]["month"]
            paired[mode] = {
                "intervals": intervals(recent_candidate, recent_control),
                "omitted_month": biggest,
                "without_best_delta_month": {
                    name: diagnostics([r for r in recent if r["month"] != biggest])
                    for name, recent in (("control", recent_control), (mode, recent_candidate))
                },
            }
    return output


def main():
    reference = json.loads(BASE_REPORT.read_text(encoding="utf-8"))
    stressed = align(reference, "stress")
    controls = {case: {r["month"]: r for r in simulate(align(reference, case), stressed,
                PRIMARY_LOOKBACK, PRIMARY_ORIENTATION)} for case in ("normal", "stress")}
    rule = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    core = replay_basket(replay_archives(), rule, controls)
    _, wide, _ = load_baskets()
    data = study_data(wide)
    market = data[0]
    months = [window for year, first, last in WIDE_YEARS
              for window in periods(market, year, first_month=first, last_month=last)]
    wide_control = list(zip(replay(market, months, STRESS, rule, margin_share=1),
                            breakout(data, months, CHANNEL_RULE, STRESS, margin_share=1)["series"], strict=True))
    wide_decisions = simulate(wide_control, wide_control, PRIMARY_LOOKBACK, PRIMARY_ORIENTATION)
    # The stress replay provides weights. Only the stress returns are a reference for the expanded basket.
    expanded = replay_basket(((wide, WIDE_YEARS),), rule, {"stress": {r["month"]: r for r in wide_decisions}})
    output = {"primary": summarize(core, {**RANGES, "full": ("2020-10", "2026-11")}),
              "expanded": summarize(expanded, {"recent": RANGES["recent"]})}
    save_report(output, REPORT)
    for basket, artifact in output.items():
        for case, variants in artifact["summary"].items():
            for mode, results in variants.items():
                print(basket, case, mode, [(label, round(r["compounded_pct"], 2), r["negative"])
                                           for label, r in results.items()])


if __name__ == "__main__":
    main()
