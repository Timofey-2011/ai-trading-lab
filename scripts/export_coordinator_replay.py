"""Export candle-close snapshots of the frozen coordinator portfolios."""

import gzip
import json
from argparse import ArgumentParser
from datetime import UTC, datetime
from functools import partial
from itertools import chain
from math import isclose
from pathlib import Path
from tempfile import NamedTemporaryFile

from lab.coordinator_replay import ARCHIVE_NAME
from lab.intraday_evolution import HOUR, replay_month
from scripts.audit_coordinator_losses import replay_archives
from scripts.evaluate_adaptive_entries import PAIRS, periods
from scripts.evaluate_bounded_coordinator import BASE_REPORT, PRIMARY_LOOKBACK, PRIMARY_ORIENTATION, align, simulate
from scripts.evaluate_breakout_ml_exit import primary_exit_signals
from scripts.evaluate_channel_breakouts import study_data, targets as breakout_targets
from scripts.evaluate_coordinator_costs import BREAKOUT_ENTRY_CUTOFF_HOURS, no_late_entries
from scripts.evaluate_coordinator_netting import CHANNEL_RULE, MODES, ORIGINAL, Rule, exit_masks, targets
from scripts.evaluate_primary_allocation import PRIMARY_MODE, REPORT
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import STRESS
from scripts.export_coordinator_operations import CUTOFF, EXTENSION, START, load_market


HYBRID_PORTFOLIO = "coordinator_hybrid"
DEFENSIVE_PORTFOLIO = "coordinator_defensive"
FILTERED_PORTFOLIO = "coordinator_filtered_90h"
TREND_FILTER_PORTFOLIO = "coordinator_filtered_trend"
ADAPTIVE_SHORT_PORTFOLIO = "coordinator_adaptive_short"
PORTFOLIOS = {"coordinator_75_25": PRIMARY_MODE, "coordinator_60_40": "control",
              HYBRID_PORTFOLIO: PRIMARY_MODE, DEFENSIVE_PORTFOLIO: PRIMARY_MODE, FILTERED_PORTFOLIO: PRIMARY_MODE,
              TREND_FILTER_PORTFOLIO: PRIMARY_MODE, ADAPTIVE_SHORT_PORTFOLIO: PRIMARY_MODE}


def hourly_windows(archives):
    for contracts, years in archives:
        data = study_data(contracts)
        market = data[0]
        for year, first_month, last_month in years:
            for label, first, last in periods(market, year, first_month, last_month):
                yield data, label, first, last


def source_signals(data, rule, first, signal_stop, *, settled=True):
    market, closes, bands, _ = data
    guard, cadence = exit_masks(market, closes, bands, rule)["shock_weak_fast_6h"]
    trend = targets(market.trends[rule.fast_hours], market.trends[168], first, signal_stop, rule,
                    exit_guard=guard, exit_review_hours=cadence)
    return trend, protected_breakout(data, bands, first, signal_stop, settled)


def protected_breakout(data, bands, first, signal_stop, settled):
    market, closes, _, btc_trend = data
    breakout = breakout_targets(closes, bands, btc_trend, first, signal_stop, CHANNEL_RULE,
                                **MODES["short_fast_break_1pct"])
    if settled:
        breakout = no_late_entries(breakout, first, signal_stop, BREAKOUT_ENTRY_CUTOFF_HOURS)
    return primary_exit_signals(breakout, market, closes, first, signal_stop)


def fill_events(result, share, *, final_open, settled):
    forced = {(item["pair_index"], item["entry_utc"]) for item in result["forced_closes"]}
    events = []
    for trade in result["trade_log"]:
        entry = trade["entry_utc"]
        exit_at = trade["exit_utc"]
        pair, direction = trade["pair_index"], trade["direction"]
        is_forced = (pair, entry) in forced
        for at, side, ref, action in ((entry, direction, trade["entry_reference"], "open"),
                                      (exit_at, -direction, trade["exit_reference"], "close")):
            if action == "close" and not settled and at >= final_open:
                continue
            price = ref * (1 + side*float(STRESS.edge))
            notional = share * trade["quantity"] * price
            events.append({"available_at": at+HOUR, "time": at, "asset": PAIRS[pair],
                           "side": "buy" if side > 0 else "sell", "action": action,
                           "forced": action == "close" and is_forced, "price": price,
                           "notional": notional, "fee": notional*float(STRESS.fee_rate)})
    return events


def extend_decisions(decisions):
    # December's original choice needs the same three unmodified completed sleeve returns.
    archived = align(json.loads(BASE_REPORT.read_text(encoding="utf-8")), "stress")
    dummy = {"month": "2026-12", "return_pct": 0, "net_cents": 0, "trades": 0}
    recent = archived[-PRIMARY_LOOKBACK:] + [(dummy, dummy)]
    weight = simulate(recent, recent, PRIMARY_LOOKBACK, PRIMARY_ORIENTATION)[-1]["trend_weight"]
    last_two = list(decisions["control"].values())[-2:]
    decisions["control"]["2026-12"] = {"trend_weight": weight, "invested_share": 1}
    decisions[PRIMARY_MODE]["2026-12"] = {
        "trend_weight": .75 if weight > .5 else .25 if weight < .5 else .5,
        "invested_share": .5 if all(row["return_pct"] < 0 for row in last_two) else 1,
    }


def december_window(through, extension):
    data = load_market(cutoff=through, extension_path=extension)
    market = data[0]
    first, last = market.times.searchsorted([START, through])
    # Build signals only to the end of the actual archive. December's true entry cutoff is still ahead.
    yield data, "2026-12", first, last, False


def latest_december_archive():
    candidates = EXTENSION.parent.glob("futures-december-hourly-*.json")
    cutoffs = [int(path.stem.rsplit("-", 1)[-1]) for path in candidates
               if path.stem.rsplit("-", 1)[-1].isdecimal()]
    return max(cutoffs, default=None)


def build(through=None):
    from scripts.evaluate_coordinator_hybrid import REFINEMENT, REFINEMENT_REPORT, REFINEMENTS, exit_and_entry_levels
    from scripts.evaluate_hybrid_signal_losses import (
        ADAPTIVE_REPORT, ADAPTIVE_RULES, HALF_PERCENT, breakout_signals, defensive_entry_gates, guarded_trend,
    )
    from scripts.evaluate_defensive_90h_drawdown import FILTERED_90H, RETURN_REPORT, keep_confirmed_entries
    from scripts.evaluate_defensive_profit import build_bands
    from scripts.evaluate_filtered_trend_forecast import BEST_RULE, REPORT as FORECAST_REPORT
    from scripts.filtered_coordinator_signals import (
        prepare_gates, signals as filtered_signals, settle as settle_filtered, weekly_reversal_gate,
    )

    references = {}
    for identifier, path, variant in ((HYBRID_PORTFOLIO, REFINEMENT_REPORT, REFINEMENT),
                                      (DEFENSIVE_PORTFOLIO, ADAPTIVE_REPORT, HALF_PERCENT),
                                      (FILTERED_PORTFOLIO, RETURN_REPORT, FILTERED_90H),
                                      (TREND_FILTER_PORTFOLIO, FORECAST_REPORT, BEST_RULE)):
        if path.is_file():
            saved = json.loads(path.read_text(encoding="utf-8"))
            key = "historical_monthly" if identifier == FILTERED_PORTFOLIO else "monthly"
            references[identifier] = {row["month"]: row["return_pct"] for row in saved[key][variant]}
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
    from scripts.evaluate_coordinator_range_combination import Comparison
    from scripts.evaluate_coordinator_calibrated_forecast import Comparison as ForecastComparison
    from scripts.evaluate_coordinator_context_range_combination import intersect_plans
    from scripts.evaluate_coordinator_similar_trades import train_neighbors
    from scripts.evaluate_coordinator_auxiliary import AuxiliaryComparison
    from scripts.publish_primary_coordinator import (
        BOTH_NEIGHBORS_MODE, BOTH_NEIGHBORS_FILTER, NEIGHBORS_MODE, NEIGHBORS_FILTER, CONTEXT_MODE, CONTEXT_TREND_MODE,
        RANGE_FILTER_MODE, RANGE_FILTER_RULE, JOINT_TREND_MODE, AUXILIARY_MODE, REPORT as PUBLISHED_REPORT,
    )
    published = json.loads(PUBLISHED_REPORT.read_text(encoding="utf-8"))
    for mode in (ADAPTIVE_SHORT_PORTFOLIO, RANGE_FILTER_MODE, NEIGHBORS_MODE, BOTH_NEIGHBORS_MODE, CONTEXT_MODE, CONTEXT_TREND_MODE, JOINT_TREND_MODE, AUXILIARY_MODE):
        references[mode] = {row["month"]: row["return_pct"] for row in published[mode]["monthly"]}
    range_filter = Comparison()
    neighbor_model = ForecastComparison(pooled=True, reliability_gate=True, trainer=partial(train_neighbors, neighbors=20))
    context_model = ForecastComparison(pooled=True, reliability_gate=True, trainer=partial(train_neighbors, neighbors=20, context=True))
    auxiliary_model = AuxiliaryComparison()
    portfolios = {**PORTFOLIOS, RANGE_FILTER_MODE: PRIMARY_MODE, NEIGHBORS_MODE: PRIMARY_MODE, BOTH_NEIGHBORS_MODE: PRIMARY_MODE,
                  CONTEXT_MODE: PRIMARY_MODE, CONTEXT_TREND_MODE: PRIMARY_MODE, JOINT_TREND_MODE: PRIMARY_MODE, AUXILIARY_MODE: PRIMARY_MODE}
    decisions = {key: {row["month"]: row for row in report[key]["monthly"]} for key in portfolios.values()}
    rule = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    windows = ((*window, True) for window in hourly_windows(replay_archives()))
    through = through or latest_december_archive()
    if through is not None or EXTENSION.is_file():
        extend_decisions(decisions)
        end = through or CUTOFF
        extension = EXTENSION if end == CUTOFF else EXTENSION.with_name(f"futures-december-hourly-{end}.json")
        windows = chain(windows, december_window(end, extension))

    values = {key: {"points": [], "fills": []} for key in portfolios}
    capital = dict.fromkeys(portfolios, float(BUDGET))
    entry_gate, adverse_move, review_until = ADAPTIVE_RULES[HALF_PERCENT]
    previous_market = None
    for data, month, first, last, settled in windows:
        market = data[0]
        if market is not previous_market:
            hybrid_bands = exit_and_entry_levels(data, {REFINEMENT: REFINEMENTS[REFINEMENT]})[REFINEMENT]
            defensive_gate = defensive_entry_gates(market)[entry_gate]
            filtered_bands = build_bands(data)["short_exit_90h"]
            adaptive_short_bands = exit_bands(data, filtered_bands, SETTINGS["adaptive_slow"])
            filtered_gates = prepare_gates(data)
            reversal_gate = weekly_reversal_gate(market)[:, 0]
            previous_market = market
        signals = source_signals(data, rule, first, last, settled=settled)
        hybrid_breakout = protected_breakout(data, hybrid_bands, first, last, settled)
        defensive_trend = guarded_trend(data, rule, hybrid_bands, first, last, defensive_gate)
        defensive_breakout = breakout_signals(data, hybrid_bands, first, last, failed_break=True, require_btc=True,
                                              settled=settled, adverse_move=adverse_move, review_until=review_until)
        trend, breakout, hybrid, cautious_trend, cautious_breakout = [
            replay_month(market, signal, first, last, 1, STRESS, BUDGET, forced_close=True,
                         margin_share=1, vol_target=.025, include_equity=True, fill_details=True)
            for signal in (*signals, hybrid_breakout, defensive_trend, defensive_breakout)]
        variant_legs = {HYBRID_PORTFOLIO: (trend, hybrid), DEFENSIVE_PORTFOLIO: (cautious_trend, cautious_breakout)}
        active = filtered_signals(data, rule, filtered_bands, filtered_gates, first, last,
                                  decisions[PRIMARY_MODE][month], settled=settled)
        variant_legs[FILTERED_PORTFOLIO] = tuple(settle_filtered(market, leg, first, last, fill_details=True) for leg in active)
        filtered_trend = keep_confirmed_entries(active[0], reversal_gate[first-1:last-1], first, last)
        variant_legs[TREND_FILTER_PORTFOLIO] = (settle_filtered(market, filtered_trend, first, last, fill_details=True),
                                               variant_legs[FILTERED_PORTFOLIO][1])
        adaptive = filtered_signals(data, rule, adaptive_short_bands, filtered_gates, first, last,
                                    decisions[PRIMARY_MODE][month], settled=settled)
        adaptive_trend = keep_confirmed_entries(adaptive[0], reversal_gate[first-1:last-1], first, last)
        range_plans = {}
        range_legs = range_filter.replays(data, adaptive_trend, adaptive[1], first, last,
                                         selected=(RANGE_FILTER_RULE,), fill_details=True, capture_plans=range_plans)
        variant_legs[ADAPTIVE_SHORT_PORTFOLIO] = range_legs["current"]
        variant_legs[RANGE_FILTER_MODE] = range_legs[RANGE_FILTER_RULE]
        neighbor_legs = neighbor_model.replays(data, adaptive_trend, adaptive[1], first, last,
                                               selected=(NEIGHBORS_FILTER, BOTH_NEIGHBORS_FILTER))
        variant_legs[NEIGHBORS_MODE] = neighbor_legs[NEIGHBORS_FILTER]
        variant_legs[BOTH_NEIGHBORS_MODE] = neighbor_legs[BOTH_NEIGHBORS_FILTER]
        context_plans = {}
        context_legs = context_model.replays(data, adaptive_trend, adaptive[1], first, last,
                                             selected=(BOTH_NEIGHBORS_FILTER, NEIGHBORS_FILTER), capture_plans=context_plans)
        variant_legs[CONTEXT_MODE] = context_legs[BOTH_NEIGHBORS_FILTER]
        variant_legs[CONTEXT_TREND_MODE] = context_legs[NEIGHBORS_FILTER]
        joint_trend = intersect_plans(context_plans[NEIGHBORS_FILTER][0], range_plans[RANGE_FILTER_RULE][0])
        variant_legs[JOINT_TREND_MODE] = (settle_filtered(market, joint_trend, first, last, fill_details=True),
                                         context_legs[NEIGHBORS_FILTER][1])
        variant_legs[AUXILIARY_MODE] = auxiliary_model.compare(data, joint_trend, context_plans[NEIGHBORS_FILTER][1], first, last)
        times = market.times[first:last+int(settled)] + HOUR
        for identifier, label in portfolios.items():
            decision = decisions[label][month]
            legs = variant_legs.get(identifier, (trend, breakout))
            weight, invested = decision["trend_weight"], decision["invested_share"]
            shares = weight*invested, (1-weight)*invested
            cash = (1-invested)*BUDGET
            previous = capital[identifier]
            equity = [a*shares[0]+b*shares[1]+cash for a, b in zip(*(leg["equity_cents"] for leg in legs), strict=True)]
            available = [a*shares[0]+b*shares[1]+cash for a, b in zip(*(leg["available_cents"] for leg in legs), strict=True)]
            expected = references.get(identifier, {}).get(month) if identifier in variant_legs else decision.get("return_pct")
            if settled and expected is not None and not isclose(100*(equity[-1]/BUDGET-1), expected, abs_tol=1e-9):
                raise ValueError(f"{month}: {identifier} does not match the published monthly result")
            factor = previous/BUDGET
            values[identifier]["points"].extend(
                [int(time), marked*factor, free*factor] for time, marked, free in zip(
                    times, equity[:len(times)], available[:len(times)], strict=True))
            values[identifier]["fills"].extend(event for leg, share in zip(legs, shares, strict=True)
                                               for event in fill_events(leg, share*factor,
                                                                        final_open=int(market.times[last]),
                                                                        settled=settled))
            capital[identifier] = equity[-1]*factor
    for value in values.values():
        value["fills"].sort(key=lambda event: event["available_at"])
    first_points = next(iter(values.values()))["points"]
    return {"version": 1, "source": "binance-usdm-perpetual", "pairs": PAIRS,
            "fee_bps": STRESS.fee_bps, "spread_bps": STRESS.spread_bps, "slippage_bps": STRESS.slippage_bps,
            "start": first_points[0][0]-HOUR, "end": first_points[-1][0],
            "budget": BUDGET, "portfolios": values}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--through", help="UTC close time in December 2026, for example 2026-12-18T19:00Z")
    args = parser.parse_args()
    through = None
    if args.through:
        end = datetime.fromisoformat(args.through)
        if end.utcoffset() != UTC.utcoffset(None) or end.minute or end.second or end.microsecond:
            parser.error("--through must be a whole UTC hour")
        through = int(end.timestamp())
        if not CUTOFF <= through <= min(int(datetime.now(UTC).timestamp()),
                                       int(datetime(2026, 12, 31, tzinfo=UTC).timestamp())-HOUR):
            parser.error("--through must be within the supported part of December 2026 and already closed")
    path = Path(".local") / ARCHIVE_NAME
    archive = build(through)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with gzip.open(temporary, "wt", encoding="utf-8") as handle:
            json.dump(archive, handle, separators=(",", ":"), allow_nan=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    print(path, len(next(iter(archive["portfolios"].values()))["points"]), "hourly snapshots per portfolio")


if __name__ == "__main__":
    main()
