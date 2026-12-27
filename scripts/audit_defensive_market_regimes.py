"""Attribute defensive hybrid results and test filters for directionless markets."""

import json
from math import isclose
from pathlib import Path
from statistics import median

import numpy as np

from lab.intraday_evolution import lag, replay_month
from scripts.evaluate_channel_breakouts import study_data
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


REPORT = Path(".local/defensive-market-regime-audit.json")
FILTERS = {
    "defensive": (0, False),
    "breakout_efficiency_25": (.25, False),
    "breakout_efficiency_40": (.40, False),
    "both_efficiency_25": (.25, True),
    "both_efficiency_40": (.40, True),
}
WINDOWS = {"full": ("2020-10", "2026-11"), "early": ("2020-10", "2024-12"),
           "recent": ("2025-01", "2026-11")}


def btc_path_efficiency(closes):
    log_price = np.log(closes[:, 0])
    daily = log_price-lag(log_price, 24)
    distance = abs(daily) + sum(abs(lag(daily, offset)) for offset in range(24, 168, 24))
    return abs(log_price-lag(log_price, 168))/np.maximum(distance, 1e-10)


def evaluate(windows, allocations, frozen, *, reference):
    rows = {key: [] for key in FILTERS}
    gate, adverse_move, review_until = ADAPTIVE_RULES[HALF_PERCENT]
    previous_market = None
    for (data, _, month, first, last), allocation, expected in zip(windows, allocations, reference, strict=True):
        market, closes = data[:2]
        if month != allocation["month"] or month != expected["month"]:
            raise ValueError(f"Unmatched month {month}")
        if market is not previous_market:
            bands = exit_and_entry_levels(data, {REFINEMENT: REFINEMENTS[REFINEMENT]})[REFINEMENT]
            entry_gate = defensive_entry_gates(market)[gate]
            efficiency = btc_path_efficiency(closes)
            previous_market = market

        def settle(signal):
            return replay_month(market, signal, first, last, 1, STRESS, BUDGET, forced_close=True,
                                margin_share=1, vol_target=.025, trade_details=True)

        trends, breakouts = {}, {}
        for key, (threshold, both) in FILTERS.items():
            allowed = (efficiency >= threshold)[:, None]
            trend_threshold = threshold if both else 0
            if trend_threshold not in trends:
                trends[trend_threshold] = settle(guarded_trend(data, frozen, bands, first, last,
                                                              entry_gate & allowed if both else entry_gate))
            if threshold not in breakouts:
                entry_direction = np.where(allowed, 2, 0) if threshold else None
                signals = breakout_signals(data, bands, first, last, entry_direction, failed_break=True,
                                            require_btc=True, adverse_move=adverse_move, review_until=review_until)
                breakouts[threshold] = settle(signals)
            trend, breakout = trends[trend_threshold], breakouts[threshold]
            weight = allocation["trend_weight"]
            legs = [(share, trade) for share, result in ((weight, trend), (1-weight, breakout))
                    for trade in result["trade_log"]]
            scale = allocation["invested_share"]*100/BUDGET
            pnl = {key: scale*sum(share*trade[field] for share, trade in legs) for key, field in
                   (("return_pct", "net_cents"), ("price_pp", "price_pnl_cents"),
                    ("cost_pp", "cost_cents"), ("funding_pp", "funding_cents"))}
            if key == "defensive" and not isclose(pnl["return_pct"], expected["return_pct"], abs_tol=1e-9):
                raise ValueError(f"Control differs in {month}: {pnl['return_pct']} versus {expected['return_pct']}")
            rows[key].append({"month": month, **pnl, "trades": len(legs),
                              "wrong_way_trades": sum(trade["price_pnl_cents"] < 0 for _, trade in legs),
                              "btc_efficiency": float(efficiency[first:last].mean())})
    return rows


def attribution(rows):
    return {**diagnostics(rows),
            **{name: sum(row[name] for row in rows) for name in ("price_pp", "cost_pp", "funding_pp", "wrong_way_trades")},
            "mean_btc_efficiency": sum(row["btc_efficiency"] for row in rows)/len(rows)}


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    historical = json.loads(PRIMARY_REPORT.read_text(encoding="utf-8"))[MODE]["monthly"]
    historical_rows = evaluate(historical_windows(), historical, frozen, reference=historical)
    scores = {key: {window: attribution([row for row in rows if start <= row["month"] <= end])
                    for window, (start, end) in WINDOWS.items()} for key, rows in historical_rows.items()}
    original = json.loads(ORIGINAL_SYNTHETIC.read_text(encoding="utf-8"))
    expected = {run["seed"]: run["monthly"]["defensive"] for scenario in original["scenarios"].values()
                for run in scenario["runs"]}
    synthetic = {}
    for scenario, seed, contracts in scenario_years():
        data = study_data(contracts)
        windows = [(data, None, *month) for month in periods(data[0], YEAR)]
        allocations = window_allocations(windows, frozen)
        rows = evaluate(windows, allocations, frozen, reference=expected[seed])
        synthetic.setdefault(scenario, []).append({"seed": seed, "summary": {key: attribution(leg) for key, leg in rows.items()}})
    pooled = {key: {field: median(row["summary"][key][field] for runs in synthetic.values() for row in runs)
                    for field in ("compounded_pct", "month_end_drawdown_pct", "price_pp", "cost_pp", "funding_pp",
                                  "mean_btc_efficiency")} for key in FILTERS}
    save_report({"filters": FILTERS, "historical": scores, "historical_monthly": historical_rows,
                 "synthetic": synthetic, "synthetic_medians": pooled}, REPORT)
    for key in FILTERS:
        print(key, [(window, round(scores[key][window]["annualized_pct"], 2),
                     round(scores[key][window]["month_end_drawdown_pct"], 2)) for window in WINDOWS],
              {field: round(value, 3) for field, value in pooled[key].items()}, flush=True)


if __name__ == "__main__":
    main()
