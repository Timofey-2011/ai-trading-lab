"""Compare mechanical risk limits for the active 90-hour coordinator."""

import json
from math import isclose
from pathlib import Path
from statistics import median

import numpy as np

from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_defensive_90h_drawdown import FILTERED_90H, WINDOWS, keep_confirmed_entries, shadow_drawdown_path, summary
from scripts.evaluate_defensive_fictional_years import scenario_years
from scripts.evaluate_defensive_profit import build_bands
from scripts.evaluate_hybrid_synthetic_years import window_allocations
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_synthetic_year import YEAR
from scripts.evaluate_walk_forward import save_report
from scripts.filtered_coordinator_signals import prepare_gates, settle, signals
from scripts.publish_primary_coordinator import PREVIOUS_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/filtered-coordinator-risk-limits.json")
RULES = {
    "main": (1., None, None),
    "cap_85": (.85, None, None),
    "cap_75": (.75, None, None),
    "pause_new_entries_at_4pct": (1., .04, None),
    "pause_new_entries_at_5pct": (1., .05, None),
    "close_month_at_4pct": (1., None, .04),
    "close_month_at_5pct": (1., None, .05),
    "close_month_at_6pct": (1., None, .06),
}


def evaluate(windows, allocations, frozen, configs, *, verify=False):
    results = {key: [] for key in configs}
    previous_market = None
    for (data, _, month, first, last), allocation in zip(windows, allocations, strict=True):
        if month != allocation["month"]:
            raise ValueError(f"Unmatched allocation in {month}")
        market = data[0]
        if previous_market is not market:
            bands, gates = build_bands(data)["short_exit_90h"], prepare_gates(data)
            previous_market = market
        base_signals = signals(data, frozen, bands, gates, first, last, allocation)
        base = tuple(settle(market, signal, first, last) for signal in base_signals)
        weight, invested = allocation["trend_weight"], allocation["invested_share"]
        realized = invested*(weight*np.array(base[0]["equity_cents"])+(1-weight)*np.array(base[1]["equity_cents"]))/BUDGET
        drawdown = shadow_drawdown_path(*base, weight, invested)[:-1]
        # A mark is available only after its hour closes.
        monthly_return = np.r_[0, realized[:-2]-invested]
        for key, (cap, pause, floor) in configs.items():
            active = base_signals
            if pause is not None:
                active = tuple(keep_confirmed_entries(signal, drawdown < pause, first, last) for signal in active)
            if floor is not None:
                breached = np.flatnonzero(monthly_return <= -floor)
                if breached.size:
                    cutoff = first-1+int(breached[0])
                    active = tuple(np.r_[signal[:cutoff], np.zeros_like(signal[cutoff:])] for signal in active)
            legs = base if active is base_signals and cap == 1 else tuple(
                settle(market, signal, first, last, margin_share=cap) for signal in active)
            path = (1-invested) + invested*(weight*np.array(legs[0]["equity_cents"])
                                            + (1-weight)*np.array(legs[1]["equity_cents"]))/BUDGET
            net = float(100*(path[-1]-1))
            if verify and key == "main" and not isclose(net, allocation["return_pct"], abs_tol=1e-9):
                raise ValueError(f"Published strategy differs in {month}")
            results[key].append({"month": month, "return_pct": net, "hourly_factors": path.tolist(),
                                 "trades": legs[0]["trades"]+legs[1]["trades"]})
    return results


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    allocations = json.loads(PRIMARY_REPORT.read_text(encoding="utf-8"))[PREVIOUS_MODE]["monthly"]
    historical = evaluate(historical_windows(), allocations, frozen, RULES, verify=True)
    stats = {key: {label: summary([row for row in rows if start <= row["month"] <= end], factor_field="hourly_factors")
                   for label, (start, end) in WINDOWS.items()} for key, rows in historical.items()}
    for key, score in stats.items():
        print(key, [(window, round(value["annualized_pct"], 2), round(value["hourly_drawdown_pct"], 2))
                    for window, value in score.items()], flush=True)
    finalists = {key: RULES[key] for key in ("main", "cap_85", "cap_75", "pause_new_entries_at_4pct", "close_month_at_5pct")}
    synthetic = []
    for scenario, seed, contracts in scenario_years():
        data = study_data(contracts)
        windows = [(data, None, *month) for month in periods(data[0], YEAR)]
        allocations = window_allocations(windows, frozen)
        rows = evaluate(windows, allocations, frozen, finalists)
        synthetic.append({"scenario": scenario, "seed": seed,
                          "results": {key: summary(leg, factor_field="hourly_factors") for key, leg in rows.items()}})
    pooled = {key: {"median_pct": median(row["results"][key]["compounded_pct"] for row in synthetic),
                    "worst_hourly_drawdown_pct": max(row["results"][key]["hourly_drawdown_pct"] for row in synthetic)}
              for key in finalists}
    print("Synthetic:", pooled)
    compact = {key: [{field: value for field, value in row.items() if field != "hourly_factors"}
                     for row in rows] for key, rows in historical.items()}
    save_report({"strategy": FILTERED_90H, "rules": RULES, "historical": stats,
                 "historical_monthly": compact, "synthetic_summary": pooled, "synthetic": synthetic}, REPORT)


if __name__ == "__main__":
    main()
