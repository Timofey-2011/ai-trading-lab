"""Compare frozen breakout-entry hypotheses with unchanged monthly allocations."""

import json
from math import isclose
from pathlib import Path
from statistics import median

import numpy as np

from lab.intraday_evolution import lag, replay_month, rolling_mean
from scripts.audit_coordinator_losses import replay_archives
from scripts.evaluate_breakout_ml_exit import primary_exit_signals
from scripts.evaluate_channel_breakouts import Breakout, study_data, targets
from scripts.evaluate_coordinator_chop import diagnostics
from scripts.evaluate_coordinator_costs import BREAKOUT_ENTRY_CUTOFF_HOURS, no_late_entries
from scripts.evaluate_coordinator_netting import CHANNEL_RULE, MODES
from scripts.evaluate_primary_allocation import PRIMARY_MODE, REPORT as ALLOCATION_REPORT
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import STRESS
from scripts.evaluate_synthetic_bear_year import REGIMES, REPORT as BEAR_REPORT, bear_moves
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts, full_months
from scripts.evaluate_walk_forward import save_report
from scripts.export_coordinator_replay import hourly_windows

REPORT = Path(".local/coordinator-entry-quality.json")
VARIANTS = ("baseline", "exhaustion_1_25", "exhaustion_2", "volume_confirmation",
            "two_coin_confirmation", "funding_filter", "delay_6h",
            "faster_breaks_7d", "faster_breaks_4d", "let_winners_run_3d", "faster_entry_slower_exit",
            "faster_shorts", "faster_longs", "faster_confirmed_acceleration",
            "longer_short_holds", "longer_long_holds", "faster_longs_longer_shorts",
            "hold_shorts_while_btc_weak", "faster_longs_hold_shorts_while_btc_weak")
CHANNELS = {
    "faster_breaks_7d": Breakout(168, 24, True, .025),
    "faster_breaks_4d": Breakout(96, 24, True, .025),
    "let_winners_run_3d": Breakout(336, 72, True, .025),
    "faster_entry_slower_exit": Breakout(168, 72, True, .025),
}
WINDOWS = {"early": ("2020-10", "2022-12"), "selection": ("2023-01", "2024-12"),
           "recent": ("2025-01", "2026-11"), "full": ("2020-10", "2026-11")}


def filters(market, closes, volumes):
    log_price = np.log(closes)
    impulse = (log_price-lag(log_price, 6))/np.maximum(lag(market.daily_vol, 6)*.5, 1e-10)
    # Six completed hourly candles compared with the 14 days ending before them.
    volume_ratio = rolling_mean(volumes, 6)/np.maximum(lag(rolling_mean(volumes, 336), 6), 1e-10)
    same_direction = np.sign(market.trends[24])
    majority = np.where((same_direction > 0).sum(axis=1, keepdims=True) >= 2, 1,
                        np.where((same_direction < 0).sum(axis=1, keepdims=True) >= 2, -1, 0))
    # Historical 24-hour funding known at the close, expressed as percent of the entry reference.
    funding = 100*(market.funding_at_close-lag(market.funding_at_close, 24))/closes
    return {
        "exhaustion_1_25": np.where(abs(impulse) > 1.25, -np.sign(impulse), 2),
        "exhaustion_2": np.where(abs(impulse) > 2, -np.sign(impulse), 2),
        "volume_confirmation": np.where(volume_ratio >= 1.25, 2, 0),
        "two_coin_confirmation": np.broadcast_to(majority, closes.shape),
        "funding_filter": np.where(abs(funding) > .12, -np.sign(funding), 2),
    }


def delayed(signals, first, last):
    result = signals.copy()
    seen = signals[first-1:last-1]
    previous = np.concatenate((np.zeros((6, seen.shape[1])), seen[:-6]), axis=0)
    result[first-1:last-1] = np.where(seen == previous, seen, 0)
    return result


def variants(data, first, last, gates):
    market, closes, bands, btc_trend = data
    wide_high, wide_low = bands[336]
    fast_high, fast_low = bands[168]
    fast_accel = ((np.sign(market.trends[24]) == np.sign(btc_trend[:, None]))
                  & (abs(market.trends[24]) >= .75) & (abs(btc_trend[:, None]) < .65))
    adaptive_bands = {
        "faster_shorts": (wide_high, fast_low),
        "faster_longs": (fast_high, wide_low),
        "faster_longs_longer_shorts": (fast_high, wide_low),
        "faster_longs_hold_shorts_while_btc_weak": (fast_high, wide_low),
        "faster_confirmed_acceleration": (np.where(fast_accel, fast_high, wide_high),
                                          np.where(fast_accel, fast_low, wide_low)),
    }
    daily_high, daily_low = bands[24]
    three_day_high, three_day_low = bands[72]
    adaptive_short_high = np.where(btc_trend[:, None] < -.40, three_day_high, daily_high)
    adaptive_exits = {
        "longer_short_holds": (three_day_high, daily_low),
        "longer_long_holds": (daily_high, three_day_low),
        "faster_longs_longer_shorts": (three_day_high, daily_low),
        "hold_shorts_while_btc_weak": (adaptive_short_high, daily_low),
        "faster_longs_hold_shorts_while_btc_weak": (adaptive_short_high, daily_low),
    }
    for key in VARIANTS:
        ranges = {**bands, 336: adaptive_bands[key]} if key in adaptive_bands else bands
        if key in adaptive_exits:
            ranges = {**ranges, 24: adaptive_exits[key]}
        signal = targets(closes, ranges, btc_trend, first, last, CHANNELS.get(key, CHANNEL_RULE), entry_direction=gates.get(key),
                         **MODES["short_fast_break_1pct"])
        if key == "delay_6h":
            signal = delayed(signal, first, last)
        signal = no_late_entries(signal, first, last, BREAKOUT_ENTRY_CUTOFF_HOURS)
        signal = primary_exit_signals(signal, market, closes, first, last)
        result = replay_month(market, signal, first, last, 1, STRESS, BUDGET,
                              forced_close=True, margin_share=1, vol_target=.025)
        yield key, result


def compare(windows, reference):
    by_month = {row["month"]: row for row in reference}
    series = {key: [] for key in VARIANTS}
    previous = None
    for data, volumes, month, first, last in windows:
        market, closes = data[:2]
        if market is not previous:
            gates = filters(market, closes, volumes)
            previous = market
        row = by_month[month]
        outcomes = dict(variants(data, first, last, gates))
        baseline = outcomes["baseline"]["return_pct"]
        trend_share, invested = row["trend_weight"], row["invested_share"]
        # Published contribution was measured before the newer early exit; check from the stored trend leg.
        original_weight = row["original_weight"]
        expected_total = invested*(trend_share*row["trend_contribution_pp"]/original_weight+(1-trend_share)*baseline)
        if not isclose(expected_total, row["return_pct"], abs_tol=1e-9):
            raise ValueError(f"{month}: breakout baseline does not match the published coordinator")
        for key, result in outcomes.items():
            net = row["return_pct"]+invested*(1-trend_share)*(result["return_pct"]-baseline)
            series[key].append({"month": month, "return_pct": net, "trades": result["trades"]})
    return series


def historical_windows():
    for contracts, years in replay_archives():
        volumes = np.array([[bar["volume"] for bar in c["trades"]] for c in contracts.values()]).T
        for data, month, start, stop in hourly_windows(((contracts, years),)):
            yield data, volumes, month, start, stop


def synthetic_windows(contracts):
    volumes = np.array([[bar["volume"] for bar in c["trades"]] for c in contracts.values()]).T
    data = study_data(contracts)
    for month, start, stop in full_months(data[0], YEAR, 1, 12):
        yield data, volumes, month, start, stop


def add_original_weights(rows):
    # Recover the 60/40 weight that applied to the pre-allocation trend contribution.
    return [{**row, "original_weight": .6 if row["trend_weight"] > .5 else .4 if row["trend_weight"] < .5 else .5}
            for row in rows]


def main():
    from scripts.evaluate_breakout_ml_exit import PRIMARY_EXIT, REPORT as EXIT_REPORT
    from scripts.evaluate_primary_allocation import MODES, replay

    reference = json.loads(ALLOCATION_REPORT.read_text(encoding="utf-8"))[PRIMARY_MODE]["monthly"]
    historical = compare(historical_windows(), add_original_weights(reference))
    cases = json.loads(EXIT_REPORT.read_text(encoding="utf-8"))["synthetic_bear"][PRIMARY_EXIT]["runs"]
    seeds = [run["seed"] for run in json.loads(BEAR_REPORT.read_text(encoding="utf-8"))["runs"]]
    synthetic = {key: [] for key in VARIANTS}
    for seed, case in zip(seeds, cases, strict=True):
        if seed != case["seed"]:
            raise ValueError("Synthetic seed order differs")
        contracts = fictional_contracts(seed=seed, regimes=REGIMES, generate_moves=bear_moves)
        rows = replay(case["monthly"], *MODES[PRIMARY_MODE])
        for key, series in compare(synthetic_windows(contracts), add_original_weights(rows)).items():
            synthetic[key].append(diagnostics(series)["compounded_pct"])
    report = {}
    for key, rows in historical.items():
        periods = {label: diagnostics([row for row in rows if first <= row["month"] <= last])
                   for label, (first, last) in WINDOWS.items()}
        stress = synthetic[key]
        report[key] = {"periods": periods, "synthetic_median_pct": median(stress), "synthetic_worst_pct": min(stress),
                       "negative_synthetic_years": sum(r < 0 for r in stress), "monthly": rows}
        print(key, *(round(periods[label]["annualized_pct"], 2) for label in WINDOWS),
              round(median(stress), 2), round(min(stress), 2))
    save_report(report, REPORT)


if __name__ == "__main__":
    main()
