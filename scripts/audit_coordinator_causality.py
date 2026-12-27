"""Check that changes in future fictional candles cannot affect earlier virtual decisions."""

import copy
import json
from pathlib import Path

import numpy as np

from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_calibrated_forecast import describe
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_defensive_90h_drawdown import keep_confirmed_entries
from scripts.evaluate_defensive_profit import build_bands
from scripts.evaluate_filtered_trend_forecast import forecast_features
from scripts.evaluate_hybrid_synthetic_years import window_allocations
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report
from scripts.filtered_coordinator_signals import prepare_gates, settle, signals, weekly_reversal_gate


REPORT = Path(".local/coordinator-causality-audit.json")


def perturb_future(contracts, cutoff):
    altered = copy.deepcopy(contracts)
    for pair_index, contract in enumerate(altered.values()):
        for kind in ("trades", "marks"):
            for bar in contract[kind]:
                if bar["time"] >= cutoff:
                    hours = (bar["time"]-cutoff)/3600
                    factor = 1+.08*np.sin(hours/8+pair_index)+.03*(pair_index-1)
                    for field in ("open", "high", "low", "close"):
                        bar[field] *= factor
                    bar["volume"] *= 1.5+pair_index
        for payment in contract["funding"]:
            if payment["time_ms"] >= cutoff*1000:
                payment["rate"] += .0001*(pair_index+1)
    return altered


def plans(data, allocation, frozen, first, last):
    bands = exit_bands(data, build_bands(data)["short_exit_90h"], SETTINGS["adaptive_slow"])
    trend, breakout = signals(data, frozen, bands, prepare_gates(data), first, last, allocation)
    trend = keep_confirmed_entries(trend, weekly_reversal_gate(data[0])[first-1:last-1], first, last)
    return trend, breakout


def audit_case(seed, month_index, frozen):
    contracts = fictional_contracts(seed=seed, warmup_days=45)
    original = study_data(contracts)
    windows = [(original, None, *month) for month in periods(original[0], YEAR)]
    _, _, month, first, last = windows[month_index]
    boundary = first+(last-first)//2
    cutoff = int(original[0].times[boundary])
    changed = study_data(perturb_future(contracts, cutoff))
    changed_windows = [(changed, None, *month) for month in periods(changed[0], YEAR)]
    reference = window_allocations(windows, frozen)
    modified = window_allocations(changed_windows, frozen)
    checks = {}
    for name in ("trend_weight", "invested_share"):
        checks[f"allocation_{name}"] = sum(a[name] != b[name] for a, b in zip(reference[:month_index+1], modified[:month_index+1], strict=True))
    a = plans(original, reference[month_index], frozen, first, last)
    b = plans(changed, modified[month_index], frozen, first, last)
    indices = np.repeat(np.arange(first-1, boundary), original[0].opens.shape[1])
    pairs = np.tile(np.arange(original[0].opens.shape[1]), boundary-first+1)
    checks["raw_features_changed"] = int(np.count_nonzero(~np.isclose(forecast_features(original, indices, pairs),
                                                                     forecast_features(changed, indices, pairs), atol=1e-10, rtol=0)))
    for index, leg in enumerate(("trend", "breakout")):
        checks[f"{leg}_signals_changed"] = int(np.count_nonzero(a[index][first-1:boundary] != b[index][first-1:boundary]))
        left = describe(original, a[index], a[1-index], first, last)
        right = describe(changed, b[index], b[1-index], first, last)
        ma = first-1+left[0] < boundary
        mb = first-1+right[0] < boundary
        same_entries = np.array_equal(left[0][ma], right[0][mb]) and np.array_equal(left[1][ma], right[1][mb])
        checks[f"{leg}_entry_features_changed"] = int(not same_entries or not np.allclose(left[2][ma], right[2][mb], atol=1e-10, rtol=0))
        before = settle(original[0], a[index], first, last)["equity_cents"][:boundary-first]
        after = settle(changed[0], b[index], first, last)["equity_cents"][:boundary-first]
        checks[f"{leg}_equity_changed"] = int(np.count_nonzero(~np.isclose(before, after, atol=1e-8, rtol=0)))
    return {"seed": seed, "month": month, "cutoff_utc": cutoff, "tested_feature_rows": len(indices), "mismatches": checks}


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    cases = [audit_case(seed, month, frozen) for seed in (1107301, 1107302) for month in (1, 5, 10)]
    passed = all(not any(row["mismatches"].values()) for row in cases)
    save_report({"source": "fictional contracts with perturbed future suffix", "cases": cases,
                 "passed": passed}, REPORT)
    for row in cases:
        print(row, flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
