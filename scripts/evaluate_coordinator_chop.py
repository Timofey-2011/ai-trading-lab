"""Screen causal BTC direction filters without changing the primary coordinator."""

import json
from math import isclose
from pathlib import Path
from statistics import mean

import numpy as np

from lab.intraday_evolution import replay_month
from scripts.audit_coordinator_losses import replay_archives
from scripts.evaluate_adaptive_entries import periods
from scripts.evaluate_bounded_coordinator import BASE_REPORT, PRIMARY_LOOKBACK, PRIMARY_ORIENTATION, align, simulate
from scripts.evaluate_channel_breakouts import Breakout, study_data, targets as breakout_targets
from scripts.evaluate_negative_months import span, summary
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import FUTURES, STRESS
from scripts.evaluate_trend_agreement import REPORT as ORIGINAL, Rule, targets as trend_targets
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/coordinator-chop.json")
RANGES = {"selection": ("2023-01", "2024-12"), "recent": ("2025-01", "2026-11"),
          "early": ("2020-10", "2022-12"), "2022": ("2022-01", "2022-12"), "2026": ("2026-01", "2026-11")}
LOOKBACKS = (7, 14)
BOUNDARIES = (.15, .25, .35)


def directionality(prices, days):
    """At each hourly close, compare net movement to the sum of daily moves."""
    logs = np.log(prices)
    window = days*24
    result = np.full(len(prices), np.nan)
    net = abs(logs[window:] - logs[:-window])
    travelled = np.zeros_like(net)
    for offset in range(0, window, 24):
        begin = window-offset
        travelled += abs(logs[begin:len(logs)-offset] - logs[begin-24:len(logs)-offset-24])
    result[window:] = np.divide(net, travelled, out=np.zeros_like(net), where=travelled > 0)
    return result


def study():
    reference = json.loads(BASE_REPORT.read_text(encoding="utf-8"))
    stressed = align(reference, "stress")
    rule = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    channel_rule = Breakout(336, 24, True, .025)
    cases = {"normal": FUTURES, "stress": STRESS}
    fixed = {case: {r["month"]: r for r in simulate(align(reference, case), stressed,
                                                   PRIMARY_LOOKBACK, PRIMARY_ORIENTATION)} for case in cases}
    series = {case: {"baseline": list(rows.values())} for case, rows in fixed.items()}

    def store(case, key, month, change, count, affected):
        base = fixed[case][month]
        result = base["return_pct"]+change
        series[case].setdefault(key, []).append({**base, "return_pct": result, "net_cents": result*BUDGET/100,
                                                 "trades": count, "filter_activated": affected})

    for contracts, years in replay_archives():
        market, closes, bands, btc_trend = study_data(contracts)
        btc = list(contracts).index("BTCUSDT")
        filters = {(days, level): np.where(np.isnan(values), True, values >= level)
                   for days in LOOKBACKS for values in (directionality(closes[:, btc], days),)
                   for level in BOUNDARIES}
        months = [window for year, first, last in years
                  for window in periods(market, year, first_month=first, last_month=last)]
        for month, start, stop in months:
            weight = fixed["normal"][month]["trend_weight"]
            fast, slow = market.trends[rule.fast_hours], market.trends[168]

            def settle(targets, costs):
                return replay_month(market, targets, start, stop, 1, costs, BUDGET,
                                    forced_close=True, margin_share=1, vol_target=.025)

            base_trend = trend_targets(fast, slow, start, stop, rule)
            base_channel = breakout_targets(closes, bands, btc_trend, start, stop, channel_rule)
            controls = {case: (settle(base_trend, costs), settle(base_channel, costs)) for case, costs in cases.items()}
            for case, (trend, channel) in controls.items():
                if not isclose(weight*trend["return_pct"]+(1-weight)*channel["return_pct"],
                               fixed[case][month]["return_pct"], abs_tol=1e-10):
                    raise ValueError(f"Unmatched baseline for {month} / {case}")
            for (days, level), allowed in filters.items():
                label = f"{days}d-{level:.2f}"
                at_open = not allowed[start-1]
                trend = trend_targets(fast, slow, start, stop, rule, entry_allowed=allowed)
                channel = breakout_targets(closes, bands, btc_trend, start, stop, channel_rule,
                                           entry_direction=np.where(allowed, 2, 0)[:, None])
                for case, costs in cases.items():
                    base = fixed[case][month]
                    for reserve in (.25, .50):
                        store(case, f"reserve-{reserve:.2f}-{label}", month,
                              -base["return_pct"]*reserve*at_open, base["trades"], bool(at_open))
                    a, b = controls[case]
                    filtered_trend, filtered_channel = settle(trend, costs), settle(channel, costs)
                    for name, first, second in (("breakout", a, filtered_channel),
                                                ("both", filtered_trend, filtered_channel)):
                        change = weight*(first["return_pct"]-a["return_pct"])
                        change += (1-weight)*(second["return_pct"]-b["return_pct"])
                        store(case, f"{name}-{label}", month, change, first["trades"]+second["trades"],
                              bool(change) or first["trades"]+second["trades"] != base["trades"])
            for hours in (12, 24, 48):
                channel = breakout_targets(closes, bands, btc_trend, start, stop, channel_rule,
                                           reentry_wait_hours=hours)
                for case, costs in cases.items():
                    a, b = controls[case]
                    filtered = settle(channel, costs)
                    change = (1-weight)*(filtered["return_pct"]-b["return_pct"])
                    store(case, f"pause-{hours}h", month, change, a["trades"]+filtered["trades"],
                          bool(change) or b["trades"] != filtered["trades"])
    return series


def diagnostics(rows):
    values = sorted(r["return_pct"] for r in rows)
    return {**summary(rows), "worst_quarter_mean_pct": mean(values[:max(1, len(values)//4)]),
            "affected_months": sum(r.get("filter_activated", False) for r in rows)}


def main():
    series = study()
    scores = {case: {name: {label: diagnostics(span(rows, *bounds)) for label, bounds in RANGES.items()}
                     for name, rows in variants.items()} for case, variants in series.items()}
    selection = scores["stress"]
    control = selection["baseline"]["selection"]
    qualified = [name for name, ranges in selection.items() if name != "baseline"
                 and ranges["selection"]["compounded_pct"] >= control["compounded_pct"]
                 and ranges["selection"]["negative"] < control["negative"]]

    def rank(name):
        r = selection[name]["selection"]
        return -r["negative"], r["worst_quarter_mean_pct"], r["compounded_pct"]

    winner = max(qualified, key=rank) if qualified else None
    finalists = [max((name for name in selection if name.startswith(prefix)), key=rank)
                 for prefix in ("reserve", "breakout", "both", "pause")]
    save_report({"ranges": RANGES, "qualified": qualified, "winner": winner, "family_finalists": finalists,
                 "scores": scores, "monthly": series}, REPORT)
    for name in dict.fromkeys(["baseline", *finalists, *([winner] if winner else [])]):
        print(name, [(case, label, round(d["compounded_pct"], 2), d["negative"],
                      round(d["month_end_drawdown_pct"], 2)) for case in scores
                     for label, d in scores[case][name].items()], flush=True)


if __name__ == "__main__":
    main()
