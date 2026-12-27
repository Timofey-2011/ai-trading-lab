"""Reconcile current coordinator costs and test two entry restrictions."""

import json
from math import fsum, isclose
from pathlib import Path
from statistics import median

import numpy as np

from lab.intraday_evolution import replay_month
from scripts.audit_coordinator_losses import replay_archives
from scripts.evaluate_adaptive_entries import periods
from scripts.evaluate_channel_breakouts import study_data, targets as breakout_targets
from scripts.evaluate_coordinator_chop import diagnostics
from scripts.evaluate_coordinator_costs import (
    BREAKOUT_ENTRY_CUTOFF_HOURS, CHANNEL_RULE, MODES, ORIGINAL, PRIMARY_MODE, REPORT as CURRENT,
    Rule, exit_masks, no_late_entries, targets,
)
from scripts.evaluate_coordinator_netting import settle_fills
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import STRESS
from scripts.evaluate_synthetic_bear_year import REGIMES, REPORT as BEAR_REPORT, bear_moves
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts, full_months
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/coordinator-loss-sources.json")
FUNDING_LIMIT = .0003


def published_rates(contracts, times):
    """Use only the last settled rate at each signal's closing time."""
    columns = []
    for coin in contracts.values():
        funding = coin["funding"]
        timestamps = np.asarray([row["time_ms"] for row in funding], dtype=np.int64)
        if np.any(np.diff(timestamps) < 0):
            raise ValueError("Funding observations are not sorted")
        rates = np.asarray([0.0, *[row["rate"] for row in funding]])
        indices = np.searchsorted(timestamps, (times+3600)*1000, side="left")
        columns.append(rates[indices])
    return np.column_stack(columns)


def restrict_entries(original, disallowed, start, stop):
    limited = original.copy()
    for pair in range(limited.shape[1]):
        signal = original[start-1:stop-1, pair]
        boundaries = np.r_[0, np.flatnonzero(signal[1:] != signal[:-1])+1, len(signal)]
        for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
            if disallowed[start-1+left, pair]:
                limited[start-1+left:start-1+right, pair] = 0
    return limited


def exit_fast_failure(original, closes, start, stop, threshold):
    """Exit an early adverse move and wait for an independent breakout."""
    limited = original.copy()
    previous = np.zeros(original.shape[1], dtype=original.dtype)
    entry_close = np.zeros_like(previous, dtype=float)
    signal_hour = np.zeros_like(previous, dtype=int)
    aborted = np.zeros_like(previous, dtype=bool)
    for i in range(start-1, stop-1, 6):
        desired = original[i]
        changed = desired != previous
        entry_close[changed] = closes[i, changed]
        signal_hour[changed] = i
        aborted[changed] = False
        adverse = desired*(entry_close-closes[i]) >= entry_close*threshold
        aborted |= (desired != 0) & (i-signal_hour <= 24) & adverse
        limited[i:min(i+6, stop-1)] = np.where(aborted, 0, desired)
        previous = desired
    return limited


def replay(archives, windows, frozen, baseline, *, verify_control=True):
    reference = {r["month"]: r for r in baseline}
    out = {}
    for contracts, years in archives:
        market, closes, bands, btc_trend = study_data(contracts)
        funding = published_rates(contracts, market.times)
        guard, cadence = exit_masks(market, closes, bands, frozen)["shock_weak_fast_6h"]
        for year, first, last in years:
            for month, start, stop in windows(market, year, first, last):
                row = reference[month]
                weight = row["trend_weight"]
                trend = targets(market.trends[frozen.fast_hours], market.trends[168], start, stop, frozen,
                                exit_guard=guard, exit_review_hours=cadence)
                raw = breakout_targets(closes, bands, btc_trend, start, stop, CHANNEL_RULE,
                                       **MODES["short_fast_break_1pct"])
                breakout = no_late_entries(raw, start, stop, BREAKOUT_ENTRY_CUTOFF_HOURS)
                duplicate = (trend > 0) & (breakout > 0)
                funding_trend = trend*funding >= FUNDING_LIMIT
                funding_breakout = breakout*funding >= FUNDING_LIMIT
                alternatives = {
                    "control": (trend, breakout),
                    "no_duplicate_longs": (trend, restrict_entries(breakout, duplicate, start, stop)),
                    "funding_filter": (restrict_entries(trend, funding_trend, start, stop),
                                       restrict_entries(breakout, funding_breakout, start, stop)),
                    "breakout_funding_filter": (trend, restrict_entries(breakout, funding_breakout, start, stop)),
                    "early_failure_1_5pct": (trend, exit_fast_failure(breakout, closes, start, stop, .015)),
                    "early_failure_3pct": (trend, exit_fast_failure(breakout, closes, start, stop, .03)),
                }

                def settle(signal):
                    return replay_month(market, signal, start, stop, 1, STRESS, BUDGET, forced_close=True,
                                        margin_share=1, vol_target=.025, fill_details=True)

                trend_base, breakout_base = settle(trend), settle(breakout)
                for name, (a, b) in alternatives.items():
                    left = trend_base if a is trend else settle(a)
                    right = breakout_base if b is breakout else settle(b)
                    legs = ((weight, left), (1-weight, right))
                    value = fsum(share*result["return_pct"] for share, result in legs)
                    if name == "control" and verify_control and not isclose(value, row["return_pct"], abs_tol=1e-10):
                        raise ValueError(f"Unmatched control {month}")
                    pnl = {key: 100/BUDGET*fsum(share*t[key] for share, result in legs for t in result["trade_log"])
                           for key in ("price_pnl_cents", "funding_cents", "cost_cents")}
                    if not isclose(value, pnl["price_pnl_cents"]+pnl["funding_cents"]-pnl["cost_cents"], abs_tol=1e-10):
                        raise ValueError(f"Unmatched ledger for {month}")
                    fills = settle_fills(legs, STRESS)
                    out.setdefault(name, []).append({
                        "month": month, "return_pct": value, "trades": left["trades"]+right["trades"],
                        "price_pnl_pp": pnl["price_pnl_cents"], "funding_pnl_pp": pnl["funding_cents"],
                        "execution_cost_pp": pnl["cost_cents"], "trend_pp": weight*left["return_pct"],
                        "breakout_pp": (1-weight)*right["return_pct"],
                        "netted_pct": value+100/BUDGET*(fills["gross_cost_cents"]-fills["net_cost_cents"]),
                        **fills,
                    })
    return out


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    data = json.loads(CURRENT.read_text(encoding="utf-8"))
    variants = replay(replay_archives(), periods, frozen, data["stress"][PRIMARY_MODE]["monthly"])
    bear = {name: [] for name in variants}
    expected_bear = {r["seed"]: r["compounded_pct"] for r in data["synthetic_bear"][PRIMARY_MODE]["runs"]}
    original_bear = json.loads(BEAR_REPORT.read_text(encoding="utf-8"))["runs"]
    for run in original_bear:
        contracts = fictional_contracts(seed=run["seed"], regimes=REGIMES, generate_moves=bear_moves)
        replayed = replay(((contracts, [(YEAR, 1, 12)]),), full_months, frozen,
                          run["cases"]["stress"]["monthly"], verify_control=False)
        if not isclose(diagnostics(replayed["control"])["compounded_pct"], expected_bear[run["seed"]], abs_tol=1e-10):
            raise ValueError(f"Unmatched bear control for seed {run['seed']}")
        for name, rows in replayed.items():
            bear[name].append(diagnostics(rows)["compounded_pct"])
    report = {}
    for name, rows in variants.items():
        losses = [r for r in rows if r["return_pct"] < 0]
        report[name] = {
            "history": diagnostics(rows), "2022": diagnostics([r for r in rows if r["month"].startswith("2022-")]),
            "recent": diagnostics([r for r in rows if r["month"] >= "2025-01"]),
            "bear": {"median_pct": median(bear[name]), "worst_pct": min(bear[name]),
                      "negative_years": sum(r < 0 for r in bear[name])},
            "netted": diagnostics([{**r, "return_pct": r["netted_pct"]} for r in rows]),
            "offset_groups": sum(r["offset_groups"] for r in rows),
            "losing_months": {key: fsum(r[key] for r in losses) for key in
                              ("price_pnl_pp", "funding_pnl_pp", "execution_cost_pp")},
            "negative_price_months": sum(r["price_pnl_pp"] < 0 for r in losses),
            "both_legs_negative_months": sum(r["trend_pp"] < 0 and r["breakout_pp"] < 0 for r in losses),
            "monthly": rows,
        }
    save_report(report, REPORT)
    for name, stats in report.items():
        print(name, *(round(stats[field]["compounded_pct"], 2) for field in ("history", "2022", "recent", "netted")),
              stats["offset_groups"], stats["bear"], stats["losing_months"])


if __name__ == "__main__":
    main()
