"""Audit earlier exits in the long trend sleeve without changing its entries."""

import json
from math import isclose
from pathlib import Path

import numpy as np

from lab.intraday_evolution import lag, replay_month
from scripts.audit_adaptive_returns import load_baskets
from scripts.audit_coordinator_losses import replay_archives
from scripts.evaluate_adaptive_entries import periods
from scripts.evaluate_bounded_coordinator import BASE_REPORT, PRIMARY_LOOKBACK, PRIMARY_ORIENTATION, align, simulate
from scripts.evaluate_channel_breakouts import run as breakout, study_data, targets as channel_targets
from scripts.evaluate_coordinator_chop import RANGES, diagnostics
from scripts.evaluate_failed_breakout_reentry import CASES, CHANNEL_RULE, MODES, WIDE_YEARS, summarize, trade_attribution
from scripts.evaluate_trend_agreement import REPORT as ORIGINAL, Rule, targets
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_negative_months import span
from scripts.evaluate_spot_vs_futures import STRESS
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/trend-exit-guard.json")
EXIT_FIELDS = ("earlier_exits", "earlier_improved", "earlier_worsened", "trend_long_asset_hours",
               "shared_long_asset_hours")


def exit_masks(market, closes, bands, rule):
    fast = market.trends[rule.fast_hours]
    weekly = market.trends[168]
    btc_fast, btc_weekly = fast[:, :1], weekly[:, :1]
    log_price = np.log(closes)
    change = log_price-lag(log_price, 12)
    # Use the volatility estimate from before the move being measured.
    scale = np.maximum(lag(market.daily_vol, 12), 1e-10)*np.sqrt(.5)
    shock = change/scale
    shock[:180] = 0
    severe = shock <= -2.5
    return {
        "control": (None, None),
        "first_weak_daily": ((fast <= 0) | (weekly < rule.threshold) | (btc_weekly <= 0), 24),
        "weekly_12h": (weekly <= 0, 12),
        "weekly_6h": (weekly <= 0, 6),
        "weekly_confirmed_6h": ((weekly <= 0) & (lag(weekly, 6) <= 0), 6),
        "weekly_deep_6h": (weekly <= -.20, 6),
        "weekly_or_btc_6h": ((weekly <= 0) | (btc_weekly <= 0), 6),
        "fast_and_btc_daily": ((fast <= 0) & (btc_fast <= 0), 24),
        "fast_and_btc_6h": ((fast <= 0) & (btc_fast <= 0), 6),
        "local_shock_6h": (shock <= -2, 6),
        "local_shock_2_5_6h": (shock <= -2.5, 6),
        "local_shock_3_6h": (shock <= -3, 6),
        "shock_weak_fast_6h": (severe & (fast < rule.threshold), 6),
        "shock_weak_weekly_6h": (severe & (weekly < .65), 6),
        "shock_below_daily_low_6h": (severe & (closes < bands[24][1]), 6),
        "shared_shock_6h": ((shock <= -1) & (shock[:, :1] <= -1), 6),
        "shock_and_fast_6h": ((shock <= -1.5) & (fast <= 0), 6),
    }


def earlier_closures(old, new):
    def key(t):
        return t["pair_index"], t["direction"], t["entry_utc"]

    before = {key(t): t for t in old["trade_log"]}
    earlier = [t for t in new["trade_log"] if key(t) in before and t["exit_utc"] < before[key(t)]["exit_utc"]]
    return {"earlier_exits": len(earlier),
            "earlier_improved": sum(t["net_cents"] > before[key(t)]["net_cents"] for t in earlier),
            "earlier_worsened": sum(t["net_cents"] < before[key(t)]["net_cents"] for t in earlier)}


def replay_basket(archives, rule, primary_control=None, *, month_windows=periods):
    series = {}
    for contracts, years in archives:
        data = study_data(contracts)
        market, closes = data[:2]
        months = [window for year, first, last in years
                  for window in month_windows(market, year, first_month=first, last_month=last)]
        masks = exit_masks(market, closes, data[2], rule)
        core_assets = np.array([pair in ("BTCUSDT", "ETHUSDT", "SOLUSDT") for pair in contracts])
        transfer = not core_assets.all()
        prepared = []
        reentry_signals = []
        for month, start, stop in months:
            channel = channel_targets(closes, data[2], data[3], start, stop, CHANNEL_RULE)
            reentry = channel_targets(closes, data[2], data[3], start, stop, CHANNEL_RULE, **MODES["fast_break_1pct"])
            short_reentry = channel_targets(closes, data[2], data[3], start, stop, CHANNEL_RULE,
                                            **MODES["short_fast_break_1pct"])
            opportunities = {"all": reentry, "short": short_reentry}
            if transfer:
                opportunities["core"] = np.where(core_assets, reentry, channel)
            reentry_signals.append(opportunities)
            shared = lag(channel, 1) > 0
            conditional = {"shared_position_shock": (masks["local_shock_6h"][0] & shared, 6),
                           "shared_position_shock_2_5": (masks["local_shock_2_5_6h"][0] & shared, 6)}
            if transfer:
                guard, review = masks["local_shock_2_5_6h"]
                conditional["local_shock_2_5_core_only"] = (guard & core_assets, review)
            signals = {name: targets(market.trends[rule.fast_hours], market.trends[168], start, stop, rule,
                                     exit_guard=guard, exit_review_hours=review)
                       for name, (guard, review) in {**masks, **conditional}.items()}
            held_trend = signals["control"][start-1:stop-1] > 0
            both_held = held_trend & (channel[start-1:stop-1] > 0)
            exposure = {"trend_long_asset_hours": int(held_trend.sum()), "shared_long_asset_hours": int(both_held.sum())}
            prepared.append((month, start, stop, signals, exposure))
        breakouts = {case: breakout(data, months, CHANNEL_RULE, costs, margin_share=1)["series"]
                     for case, costs in CASES.items()}

        def replay_signals(signals, start, stop, costs):
            return replay_month(market, signals, start, stop, 1, costs, BUDGET,
                                forced_close=True, margin_share=1, vol_target=.025, trade_details=True)

        if primary_control is None:
            base_trend = [replay_signals(s["control"], start, stop, STRESS) for _, start, stop, s, _ in prepared]
            reference = list(zip(base_trend, breakouts["stress"], strict=True))
            for trend, (month, *_rest) in zip(base_trend, months, strict=True):
                trend["month"] = month
            decisions = simulate(reference, reference, PRIMARY_LOOKBACK, PRIMARY_ORIENTATION)
            weights = {r["month"]: r["trend_weight"] for r in decisions}
        else:
            weights = {r["month"]: r["trend_weight"] for r in primary_control["stress"].values()}
        for case, costs in CASES.items():
            combined = ("local_shock_6h", "local_shock_2_5_6h", "local_shock_3_6h", "shock_weak_fast_6h",
                        "shock_weak_weekly_6h", "shock_below_daily_low_6h")
            modes = [(name, name, None) for name in prepared[0][3]]
            modes += [(f"{name}_with_reentry", name, "all") for name in combined]
            modes.append(("shock_weak_fast_6h_with_short_reentry", "shock_weak_fast_6h", "short"))
            if transfer:
                modes.append(("local_shock_2_5_core_only_with_reentry", "local_shock_2_5_core_only", "core"))
            case_series = series.setdefault(case, {name: [] for name, *_ in modes})
            for (month, start, stop, signals, exposure), channel, reentry in zip(
                prepared, breakouts[case], reentry_signals, strict=True
            ):
                outcomes = {name: replay_signals(signal, start, stop, costs) for name, signal in signals.items()}
                confirmed = {scope: replay_signals(signal, start, stop, costs) for scope, signal in reentry.items()}
                weight = weights[month]
                for name, guard_name, scope in modes:
                    trend = outcomes[guard_name]
                    breakout_outcome = confirmed[scope] if scope else channel
                    result = weight*trend["return_pct"]+(1-weight)*breakout_outcome["return_pct"]
                    if name == "control" and primary_control is not None and case in primary_control:
                        if not isclose(result, primary_control[case][month]["return_pct"], abs_tol=1e-10):
                            raise ValueError(f"Unmatched control for {month} / {case}")
                    baseline = outcomes["control"]
                    case_series[name].append({
                        "month": month, "return_pct": result, "net_cents": result*BUDGET/100, "trend_weight": weight,
                        "trades": trend["trades"]+breakout_outcome["trades"],
                        "trend_result": {**{k: trend[k] for k in ("return_pct", "net_cents", "trades")}, "month": month},
                        "breakout_result": {**{k: breakout_outcome[k] for k in ("return_pct", "net_cents", "trades")},
                                            "month": month},
                        "filter_activated": (trend["trade_log"] != baseline["trade_log"]
                                             or breakout_outcome["return_pct"] != channel["return_pct"]),
                        **trade_attribution(baseline, trend, weight), **earlier_closures(baseline, trend), **exposure,
                    })
    return series


def adaptive_allocator(series, ranges):
    """Use the candidate's completed sleeve returns to inform its future weights."""
    mode = "local_shock_2_5_6h_with_reentry"

    def legs(rows):
        return [(r["trend_result"], r["breakout_result"]) for r in rows]

    stressed = legs(series["stress"][mode])
    output = {}
    for case, variants in series.items():
        fixed = variants[mode]
        adapted = simulate(legs(fixed), stressed, PRIMARY_LOOKBACK, PRIMARY_ORIENTATION)
        output[case] = {
            "changed_weight_months": sum(
                not isclose(weighted["trend_weight"], row["trend_weight"], abs_tol=1e-10)
                for weighted, row in zip(adapted, fixed, strict=True)
            ),
            "summary": {name: diagnostics(span(adapted, *bounds)) for name, bounds in ranges.items()},
            "monthly": adapted,
        }
    return output


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    baseline = json.loads(BASE_REPORT.read_text(encoding="utf-8"))
    stressed = align(baseline, "stress")
    control = {case: {r["month"]: r for r in simulate(align(baseline, case), stressed,
                PRIMARY_LOOKBACK, PRIMARY_ORIENTATION)} for case in ("normal", "stress")}
    core = replay_basket(replay_archives(), frozen, control)
    _, wide, _ = load_baskets()
    expanded = replay_basket(((wide, WIDE_YEARS),), frozen)
    calendar = {f"year_{year}": (f"{year}-01", f"{year}-12") for year in range(2020, 2027)}
    primary_ranges = {**RANGES, **calendar, "full": ("2020-10", "2026-11")}
    results = {"strategy_status": {
                   "primary_mode": "shock_weak_fast_6h_with_short_reentry",
                   "trend_exit": "12h adverse return <= -2.5 lagged 12h volatility units and 48h trend < 0.40",
                   "breakout_reentry": "two consecutive 6h closes confirm shorts; a 1% decisive break permits immediate reentry",
                   "coordinator": "original 40-60% allocation with 1 percentage point threshold and original frozen weights",
                   "cost_case_for_reported_primary": "stress",
                   "primary_pairs": ["BTCUSDT", "ETHUSDT", "SOLUSDT"],
               },
               "primary": summarize(core, primary_ranges, attribution_fields=EXIT_FIELDS),
               "expanded": summarize(expanded, {"recent": RANGES["recent"]}, attribution_fields=EXIT_FIELDS)}
    for basket, series, ranges in (("primary", core, primary_ranges), ("expanded", expanded, {"recent": RANGES["recent"]})):
        results[basket]["adaptive_allocator"] = adaptive_allocator(series, ranges)
    save_report(results, REPORT)
    for basket, artifact in results.items():
        if basket == "strategy_status":
            continue
        for mode, ranges in artifact["summary"]["stress"].items():
            print(basket, mode, [(label, round(r["compounded_pct"], 2), r["negative"]) for label, r in ranges.items()])


if __name__ == "__main__":
    main()
