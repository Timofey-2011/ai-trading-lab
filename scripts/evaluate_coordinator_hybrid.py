"""Compare causal blends of the three virtual coordinator variants."""

import json
from argparse import ArgumentParser
from itertools import product
from math import isclose
from pathlib import Path
from statistics import median

import numpy as np

from lab.intraday_evolution import lag, replay_month, rolling_mean
from scripts.evaluate_breakout_ml_exit import PRIMARY_EXIT, REPORT as EXIT_REPORT, primary_exit_signals
from scripts.evaluate_channel_breakouts import targets
from scripts.evaluate_coordinator_chop import diagnostics
from scripts.evaluate_coordinator_costs import BREAKOUT_ENTRY_CUTOFF_HOURS, no_late_entries
from scripts.evaluate_coordinator_entry_quality import (
    REPORT as COMPARISON_REPORT,
    add_original_weights,
    historical_windows,
    synthetic_windows,
)
from scripts.evaluate_coordinator_netting import CHANNEL_RULE, MODES
from scripts.evaluate_primary_allocation import (
    MODES as ALLOCATIONS,
    PRIMARY_MODE,
    REPORT as ALLOCATION_REPORT,
    replay,
)
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import STRESS
from scripts.evaluate_synthetic_bear_year import REGIMES, bear_moves
from scripts.evaluate_synthetic_year import fictional_contracts
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/coordinator-hybrid.json")
REFINEMENT_REPORT = Path(".local/coordinator-hybrid-refinement.json")
REFINEMENT = "daily_exit_with_2pct_buffer"
CONTROLS = {
    "primary": ("never", "always_fast"),
    "a": ("always", "always_slow"),
    "b": ("never", "always_slow"),
}
RULES = {
    f"{long_mode}_{short_mode}": (long_mode, short_mode)
    for long_mode, short_mode in product(
        ("breadth", "rising_market", "local_strength"),
        ("quick_rebound", "broad_rebound", "confirmed_rebound", "confirmed_selloff", "always_slow"),
    )
}
HYBRID = ("rising_market", "always_slow")
REFINEMENTS = {
    "two_day_exit": ("rising_market", "two_day"),
    "daily_exit_with_1pct_buffer": ("rising_market", "buffer_1pct"),
    "daily_exit_with_1_5pct_buffer": ("rising_market", "buffer_1_5pct"),
    "daily_exit_with_2pct_buffer": ("rising_market", "buffer_2pct"),
    "daily_exit_with_2_5pct_buffer": ("rising_market", "buffer_2_5pct"),
    "daily_exit_with_3pct_buffer": ("rising_market", "buffer_3pct"),
    "strong_rebound_with_1pct_buffer": ("rising_market", "rebound_buffer"),
    "broad_rebound_with_1pct_buffer": ("rising_market", "broad_buffer"),
    "strong_rebound_two_day_exit": ("rising_market", "rebound_two_day"),
    "faster_long_with_breadth": ("rising_with_breadth", "always_slow"),
    "faster_long_with_day_strength": ("rising_with_strength", "always_slow"),
}
PERIODS = {
    "full": ("2020-10", "2026-11"),
    "development": ("2020-10", "2024-12"),
    "2022": ("2022-01", "2022-12"),
    "2023": ("2023-01", "2023-12"),
    "recent": ("2025-01", "2026-11"),
}


def exit_and_entry_levels(data, rules):
    market, closes, bands, btc_trend = data
    own_fast, btc_fast, btc_day = market.trends[6], market.trends[6][:, :1], market.trends[24][:, :1]
    breadth = (market.trends[24] > 0).sum(axis=1, keepdims=True) >= 2
    btc = closes[:, :1]
    market_average = rolling_mean(btc, 30*24)
    above_average = (btc > market_average) & (np.arange(len(btc))[:, None] >= 30*24)
    log_btc = np.log(btc)
    daily_btc_move = log_btc-lag(log_btc, 24)
    weekly_btc_move = log_btc-lag(log_btc, 168)
    travelled = sum(abs(lag(daily_btc_move, offset)) if offset else abs(daily_btc_move)
                    for offset in range(0, 168, 24))
    efficient_rise = weekly_btc_move >= .45*np.maximum(travelled, 1e-10)
    long_gates = {
        "never": False,
        "always": True,
        "breadth": breadth & (btc_day > 0),
        "rising_market": above_average & (btc_day > 0),
        "rising_efficiently": above_average & (btc_day > 0) & efficient_rise,
        "rising_with_breadth": above_average & (btc_day > 0) & breadth,
        "rising_with_strength": above_average & (btc_day > .40),
        "local_strength": (market.trends[24] > .50) & (btc_day > 0),
    }
    fast_exit_gates = {
        "always_fast": True,
        "always_slow": False,
        "quick_rebound": (own_fast > .50) | (btc_fast > .50),
        "broad_rebound": breadth | (btc_day > .40),
        "confirmed_rebound": (own_fast > .50) & (btc_fast > .30),
        "confirmed_selloff": (btc_trend[:, None] >= -.40) | (market.trends[48] >= 0),
    }
    daily_high, slow_high = bands[24][0], bands[72][0]
    short_levels = {}
    refinement_modes = {short_mode for _, short_mode in rules.values()} - fast_exit_gates.keys()
    if refinement_modes:
        buffered_high = np.minimum(slow_high, daily_high*1.01)
        two_day_high = np.maximum(daily_high, lag(daily_high, 24))
        strong_rebound = (own_fast > .50) & (btc_fast > .30)
        broad_rebound = breadth & (btc_day > .40)
        short_levels = {
            "two_day": two_day_high,
            "buffer_1pct": buffered_high,
            "buffer_1_5pct": np.minimum(slow_high, daily_high*1.015),
            "buffer_2pct": np.minimum(slow_high, daily_high*1.02),
            "buffer_during_selloff": np.where(
                (btc_trend[:, None] < -.40) & ((market.trends[48] < 0).sum(axis=1, keepdims=True) >= 2),
                np.minimum(slow_high, daily_high*1.02), daily_high),
            "buffer_2_5pct": np.minimum(slow_high, daily_high*1.025),
            "buffer_3pct": np.minimum(slow_high, daily_high*1.03),
            "rebound_buffer": np.where(strong_rebound, buffered_high, slow_high),
            "broad_buffer": np.where(broad_rebound, buffered_high, slow_high),
            "rebound_two_day": np.where(strong_rebound, two_day_high, slow_high),
        }
    for mode in {short_mode for _, short_mode in rules.values()} & fast_exit_gates.keys():
        short_levels[mode] = np.where(fast_exit_gates[mode], daily_high, slow_high)
    return {
        key: {
            **bands,
            336: (np.where(long_gates[long_mode], bands[168][0], bands[336][0]), bands[336][1]),
            24: (short_levels[short_mode], bands[24][1]),
        }
        for key, (long_mode, short_mode) in rules.items()
    }


def simulate(windows, reference, rules):
    by_month = {row["month"]: row for row in add_original_weights(reference)}
    monthly = {key: [] for key in rules}
    previous_market = None
    for data, _, month, first, last in windows:
        market, closes, _, btc_trend = data
        if market is not previous_market:
            ranges = exit_and_entry_levels(data, rules)
            previous_market = market
        allocation = by_month[month]
        trend_share = allocation["trend_weight"]
        trend_pnl = allocation["trend_contribution_pp"]/allocation["original_weight"]
        for key, bands in ranges.items():
            signal = targets(closes, bands, btc_trend, first, last, CHANNEL_RULE, **MODES["short_fast_break_1pct"])
            signal = no_late_entries(signal, first, last, BREAKOUT_ENTRY_CUTOFF_HOURS)
            signal = primary_exit_signals(signal, market, closes, first, last)
            result = replay_month(market, signal, first, last, 1, STRESS, BUDGET,
                                  forced_close=True, margin_share=1, vol_target=.025)
            net = allocation["invested_share"]*(trend_share*trend_pnl+(1-trend_share)*result["return_pct"])
            monthly[key].append({"month": month, "return_pct": net, "trades": result["trades"]})
    return monthly


def summarize(series):
    return {period: diagnostics([row for row in series if start <= row["month"] <= end])
            for period, (start, end) in PERIODS.items()}


def stress_test(rules):
    cases = json.loads(EXIT_REPORT.read_text(encoding="utf-8"))["synthetic_bear"][PRIMARY_EXIT]["runs"]
    stress = {key: [] for key in rules}
    for case in cases:
        seed = case["seed"]
        market = fictional_contracts(seed=seed, regimes=REGIMES, generate_moves=bear_moves)
        reference = replay(case["monthly"], *ALLOCATIONS[PRIMARY_MODE])
        for key, rows in simulate(synthetic_windows(market), reference, rules).items():
            stress[key].append({"seed": seed, "return_pct": diagnostics(rows)["compounded_pct"]})
    summary = {}
    for key, rows in stress.items():
        returns = [row["return_pct"] for row in rows]
        summary[key] = {"median_pct": median(returns), "worst_pct": min(returns),
                        "negative_years": sum(r < 0 for r in returns), "runs": rows}
    return summary


def refine():
    allocation = json.loads(ALLOCATION_REPORT.read_text(encoding="utf-8"))[PRIMARY_MODE]["monthly"]
    rules = {"hybrid": HYBRID, **REFINEMENTS}
    historical = simulate(historical_windows(), allocation, rules)
    original = json.loads(REPORT.read_text(encoding="utf-8"))["monthly"]["rising_market_always_slow"]
    for new, old in zip(historical["hybrid"], original, strict=True):
        if new["month"] != old["month"] or not isclose(new["return_pct"], old["return_pct"], abs_tol=1e-9):
            raise ValueError(f"Hybrid differs from the original in {new['month']}")
    scores = {key: summarize(rows) for key, rows in historical.items()}
    stress = stress_test(rules)
    save_report({"rules": rules, "scores": scores, "synthetic_bear": stress, "monthly": historical}, REFINEMENT_REPORT)
    for key, score in scores.items():
        print(key, *(round(score[window]["annualized_pct"], 2) for window in ("full", "development", "recent")),
              round(score["2022"]["compounded_pct"], 2), round(score["full"]["month_end_drawdown_pct"], 2),
              round(score["recent"]["month_end_drawdown_pct"], 2), round(stress[key]["median_pct"], 2),
              round(stress[key]["worst_pct"], 2), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--refine", action="store_true", help="Compare small refinements against the saved hybrid")
    if parser.parse_args().refine:
        refine()
        return
    allocation = json.loads(ALLOCATION_REPORT.read_text(encoding="utf-8"))[PRIMARY_MODE]["monthly"]
    compare = json.loads(COMPARISON_REPORT.read_text(encoding="utf-8"))
    all_rules = {**CONTROLS, **RULES}
    historical = simulate(historical_windows(), allocation, all_rules)
    for key, source in (("primary", "baseline"), ("a", "faster_longs_longer_shorts"), ("b", "longer_short_holds")):
        for new, old in zip(historical[key], compare[source]["monthly"], strict=True):
            if new["month"] != old["month"] or not isclose(new["return_pct"], old["return_pct"], abs_tol=1e-9):
                raise ValueError(f"{key} does not match the saved comparison in {new['month']}")
    scores = {key: summarize(rows) for key, rows in historical.items()}
    # Select once using only the 51 earlier months. Later history and synthetic scenarios are diagnostics.
    selected = max(RULES, key=lambda key: scores[key]["development"]["annualized_pct"])
    protected = [key for key in RULES
                 if scores[key]["2022"]["compounded_pct"] >= scores["primary"]["2022"]["compounded_pct"]]
    balanced = max(protected, key=lambda key: scores[key]["development"]["annualized_pct"], default=selected)
    stress_rules = {**CONTROLS, selected: RULES[selected], balanced: RULES[balanced]}
    stress_summary = stress_test(stress_rules)
    for key, source in (("primary", "baseline"), ("a", "faster_longs_longer_shorts"), ("b", "longer_short_holds")):
        if not isclose(stress_summary[key]["median_pct"], compare[source]["synthetic_median_pct"], abs_tol=1e-9):
            raise ValueError(f"{key} does not match the saved synthetic comparison")
    report = {"selected_for_return": selected, "selected_with_2022_floor": balanced,
              "selection_period": PERIODS["development"], "rules": all_rules, "scores": scores,
              "synthetic_bear": stress_summary, "monthly": historical}
    save_report(report, REPORT)
    print("Selected for return:", selected)
    print("Selected with 2022 floor:", balanced)
    for key, score in scores.items():
        print(key, *(round(score[window]["annualized_pct"], 2) for window in ("full", "development", "recent")),
              round(score["2022"]["compounded_pct"], 2), round(score["2023"]["compounded_pct"], 2),
              round(stress_summary[key]["median_pct"], 2) if key in stress_summary else None)


if __name__ == "__main__":
    main()
