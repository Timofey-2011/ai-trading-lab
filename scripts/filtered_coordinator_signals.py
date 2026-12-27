"""Candle-close signals for the promoted 90-hour coordinator."""

from lab.intraday_evolution import replay_month
from scripts.evaluate_defensive_90h_drawdown import (
    FILTERED_90H, RETURN_RULES, SHADOW_MODES, entry_filters, keep_confirmed_entries, shadow_drawdown_path,
)
from scripts.evaluate_hybrid_signal_losses import ADAPTIVE_RULES, HALF_PERCENT, breakout_signals, defensive_entry_gates, guarded_trend
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import STRESS


def settle(market, signal, first, last, *, margin_share=1, fill_details=False):
    return replay_month(market, signal, first, last, 1, STRESS, BUDGET, forced_close=True,
                        margin_share=margin_share, vol_target=.025, include_equity=True, fill_details=fill_details)


def prepare_gates(data, *, breadth_pairs=None):
    gate, _, _ = ADAPTIVE_RULES[HALF_PERCENT]
    base = defensive_entry_gates(data[0], breadth_pairs=breadth_pairs)[gate]
    trend_mode, _ = RETURN_RULES[FILTERED_90H]
    trend_filters, _ = entry_filters(data)
    return base, base & trend_filters[trend_mode]


def weekly_reversal_gate(market):
    return (market.trends[12][:, :1] >= -.25) | (market.trends[168][:, :1] >= .65)


def signals(data, frozen, bands, gates, first, last, allocation, *, settled=True, break_failures=None):
    _, adverse, review = ADAPTIVE_RULES[HALF_PERCENT]
    base_gate, filtered_gate = gates
    unfiltered_trend = guarded_trend(data, frozen, bands, first, last, base_gate)
    breakout = breakout_signals(data, bands, first, last, failed_break=True, require_btc=True,
                                settled=settled, adverse_move=adverse, review_until=review, failures=break_failures)
    market = data[0]
    shadow = shadow_drawdown_path(settle(market, unfiltered_trend, first, last), settle(market, breakout, first, last),
                                  allocation["trend_weight"], allocation["invested_share"])
    _, breakout_mode = RETURN_RULES[FILTERED_90H]
    permitted = shadow[:-1] < SHADOW_MODES[breakout_mode]
    trend = guarded_trend(data, frozen, bands, first, last, filtered_gate)
    return trend, keep_confirmed_entries(breakout, permitted, first, last)
