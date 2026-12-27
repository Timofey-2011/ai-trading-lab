"""Screen profit improvements without altering the frozen main coordinator."""

import json
from dataclasses import replace
from math import isclose
from pathlib import Path
from statistics import median

import numpy as np

import numpy as np

from lab.intraday_evolution import replay_month
from scripts.evaluate_channel_breakouts import channels, study_data
from scripts.evaluate_coordinator_chop import diagnostics
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_hybrid import REFINEMENT, REFINEMENTS, exit_and_entry_levels
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_defensive_fictional_years import REPORT as ORIGINAL_SYNTHETIC, scenario_years
from scripts.evaluate_hybrid_signal_losses import ADAPTIVE_RULES, HALF_PERCENT, breakout_signals, defensive_entry_gates, guarded_trend
from scripts.evaluate_hybrid_synthetic_years import window_allocations
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import STRESS
from scripts.evaluate_synthetic_year import YEAR
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/defensive-profit-comparison.json")
# Trend configuration and breakout configuration are chosen independently.
CONFIG = {
    "defensive": ("original", "original"),
    "pause_12h": ("original", "pause_12h"),
    "pause_24h": ("original", "pause_24h"),
    "pause_48h": ("original", "pause_48h"),
    "faster_long_break": ("original", "faster_long"),
    "faster_short_break": ("original", "faster_short"),
    "slower_long_exit": ("original", "slower_long_exit"),
    "faster_long_and_slower_exit": ("original", "faster_long_and_slower_exit"),
    "faster_long_exit": ("original", "faster_long_exit"),
    "faster_short_exit": ("original", "faster_short_exit"),
    "long_exit_4d": ("original", "long_exit_4d"),
    "short_exit_4d": ("original", "short_exit_4d"),
    **{f"short_exit_{hours}h": ("original", f"short_exit_{hours}h") for hours in (90, 102, 120, 144)},
    "stronger_trend": ("stronger", "original"),
    "weaker_trend": ("weaker", "original"),
    "faster_trend": ("faster", "original"),
    "trend_review_12h": ("review_12h", "original"),
    "trend_review_6h": ("review_6h", "original"),
    "stronger_and_pause": ("stronger", "pause_24h"),
    "trend_review_12h_and_pause": ("review_12h", "pause_24h"),
    "trend_review_12h_and_faster_long": ("review_12h", "faster_long"),
    "trend_review_12h_and_slower_exit": ("review_12h", "slower_long_exit"),
    "trend_review_6h_and_pause": ("review_6h", "pause_24h"),
    "weaker_trend_and_slower_exit": ("weaker", "slower_long_exit"),
    "stronger_trend_and_faster_short": ("stronger", "faster_short"),
    "weaker_trend_and_faster_long_exit": ("weaker", "faster_long_exit"),
    "weaker_trend_and_faster_short_exit": ("weaker", "faster_short_exit"),
}
WINDOWS = {"full": ("2020-10", "2026-11"), "selection": ("2020-10", "2024-12"),
           "later": ("2025-01", "2026-11"), "2022": ("2022-01", "2022-12")}


def build_bands(data):
    _, closes, bands, _ = data
    guarded = exit_and_entry_levels(data, {REFINEMENT: REFINEMENTS[REFINEMENT]})[REFINEMENT]
    fast_high, fast_low = bands[168]
    supplemental = channels(closes, {12, 48, 90, 96, 102, 120, 144})
    long_exit_low = supplemental[48][1]
    faster_long = {**guarded, 336: (fast_high, guarded[336][1])}
    slower_exit = {24: (guarded[24][0], long_exit_low)}
    return {"original": guarded, "faster_long": faster_long,
            "faster_short": {**guarded, 336: (guarded[336][0], fast_low)},
            "faster_long_exit": {**guarded, 24: (guarded[24][0], supplemental[12][1])},
            "faster_short_exit": {**guarded, 24: (supplemental[12][0], guarded[24][1])},
            "long_exit_4d": {**guarded, 24: (guarded[24][0], supplemental[96][1])},
            "short_exit_4d": {**guarded, 24: (np.minimum(supplemental[96][0], bands[24][0]*1.02), guarded[24][1])},
            **{f"short_exit_{hours}h": {
                **guarded, 24: (np.minimum(supplemental[hours][0], bands[24][0]*1.02), guarded[24][1]),
            } for hours in (90, 102, 120, 144)},
            "slower_long_exit": {**guarded, **slower_exit},
            "faster_long_and_slower_exit": {**faster_long, **slower_exit}}


def evaluate(windows, allocations, frozen, configs, reference):
    trend_rules = {"original": frozen, "stronger": replace(frozen, threshold=frozen.threshold+.15),
                   "weaker": replace(frozen, threshold=max(.05, frozen.threshold-.15)),
                   "faster": replace(frozen, fast_hours=12), "review_12h": replace(frozen, review_hours=12),
                   "review_6h": replace(frozen, review_hours=6)}
    rows = {key: [] for key in configs}
    gate, adverse_move, review_until = ADAPTIVE_RULES[HALF_PERCENT]
    previous_market = None
    for (data, _, month, first, last), allocation, expected in zip(windows, allocations, reference, strict=True):
        if month != allocation["month"] or month != expected["month"]:
            raise ValueError(f"Unmatched month {month}")
        market = data[0]
        if market is not previous_market:
            bands = build_bands(data)
            gate_values = defensive_entry_gates(market)[gate]
            previous_market = market

        def settle(signal):
            return replay_month(market, signal, first, last, 1, STRESS, BUDGET,
                                forced_close=True, margin_share=1, vol_target=.025)

        trend_results, breakout_results = {}, {}
        for key, (trend_mode, breakout_mode) in configs.items():
            if trend_mode not in trend_results:
                signal = guarded_trend(data, trend_rules[trend_mode], bands["original"], first, last, gate_values)
                trend_results[trend_mode] = settle(signal)
            if breakout_mode not in breakout_results:
                pause = int(breakout_mode.removeprefix("pause_").removesuffix("h")) if breakout_mode.startswith("pause_") else 0
                signal = breakout_signals(data, bands.get(breakout_mode, bands["original"]), first, last,
                                           failed_break=True, require_btc=True, adverse_move=adverse_move,
                                           review_until=review_until, retry_delay=pause)
                breakout_results[breakout_mode] = settle(signal)
            trend, breakout = trend_results[trend_mode], breakout_results[breakout_mode]
            weight = allocation["trend_weight"]
            net = allocation["invested_share"]*(weight*trend["return_pct"]+(1-weight)*breakout["return_pct"])
            if key == "defensive" and not isclose(net, expected["return_pct"], abs_tol=1e-9):
                raise ValueError(f"Control differs in {month}: {net} versus {expected['return_pct']}")
            rows[key].append({"month": month, "return_pct": net, "trades": trend["trades"]+breakout["trades"]})
    return rows


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    allocations = json.loads(PRIMARY_REPORT.read_text(encoding="utf-8"))[MODE]["monthly"]
    monthly = evaluate(historical_windows(), allocations, frozen, CONFIG, allocations)
    scores = {key: {window: diagnostics([row for row in rows if start <= row["month"] <= end])
                    for window, (start, end) in WINDOWS.items()} for key, rows in monthly.items()}
    # Rank by the first 51 months alone. Full-history winner is also reported as a retrospective comparison.
    rank = sorted(CONFIG, key=lambda key: scores[key]["selection"]["annualized_pct"], reverse=True)
    overall = max(CONFIG, key=lambda key: scores[key]["full"]["annualized_pct"])
    later = max(CONFIG, key=lambda key: scores[key]["later"]["annualized_pct"])
    base = scores["defensive"]
    improves_both = [key for key, result in scores.items()
                     if all(result[window]["annualized_pct"] > base[window]["annualized_pct"]
                            and result[window]["month_end_drawdown_pct"] <= base[window]["month_end_drawdown_pct"]
                            for window in ("full", "later"))]
    balanced = max(improves_both, key=lambda key: scores[key]["full"]["annualized_pct"], default="defensive")
    finalists = {key: CONFIG[key] for key in dict.fromkeys(("defensive", *rank[:3], overall, later, balanced))}
    for key in CONFIG:
        print(key, [(window, round(scores[key][window]["annualized_pct"], 2),
                     round(scores[key][window]["month_end_drawdown_pct"], 2)) for window in WINDOWS], flush=True)
    print("Finalists:", list(finalists), flush=True)
    original = json.loads(ORIGINAL_SYNTHETIC.read_text(encoding="utf-8"))
    expected = {run["seed"]: run["monthly"]["defensive"] for scenario in original["scenarios"].values()
                for run in scenario["runs"]}
    synthetic = {}
    for scenario, seed, contracts in scenario_years():
        data = study_data(contracts)
        windows = [(data, None, *month) for month in periods(data[0], YEAR)]
        reference = window_allocations(windows, frozen)
        rows = evaluate(windows, reference, frozen, finalists, expected[seed])
        synthetic.setdefault(scenario, []).append({"seed": seed, "summary": {key: diagnostics(leg) for key, leg in rows.items()}})
    runs = [run["summary"] for scenario in synthetic.values() for run in scenario]
    pooled = {key: {"median_pct": median(row[key]["compounded_pct"] for row in runs),
                    "worst_pct": min(row[key]["compounded_pct"] for row in runs),
                    "negative_years": sum(row[key]["compounded_pct"] < 0 for row in runs),
                    "beats_defensive": sum(row[key]["compounded_pct"] > row["defensive"]["compounded_pct"] for row in runs)}
              for key in finalists}
    print("Synthetic:", pooled, flush=True)
    save_report({"score": scores, "configurations": CONFIG, "selected_early": rank[0],
                 "best_full_history": overall, "best_later": later, "best_on_full_and_later": balanced,
                 "synthetic_summary": pooled,
                 "synthetic": synthetic, "historical_monthly": monthly}, REPORT)


if __name__ == "__main__":
    main()
