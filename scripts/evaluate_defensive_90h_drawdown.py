"""Measure daily drawdown and screen risk controls for the frozen 90-hour variant."""

import json
from argparse import ArgumentParser
from math import isclose
from pathlib import Path
from statistics import median

import numpy as np

from lab.intraday_evolution import lag, replay_month
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_chop import diagnostics
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_defensive_fictional_years import scenario_years
from scripts.evaluate_defensive_profit import REPORT as PROFIT_REPORT, build_bands
from scripts.evaluate_hybrid_signal_losses import ADAPTIVE_RULES, HALF_PERCENT, breakout_signals, defensive_entry_gates, guarded_trend
from scripts.evaluate_hybrid_synthetic_years import window_allocations
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import STRESS
from scripts.evaluate_synthetic_year import YEAR
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/defensive-90h-drawdown.json")
RETURN_REPORT = Path(".local/defensive-90h-keep-return.json")
WINDOWS = {"full": ("2020-10", "2026-11"), "early": ("2020-10", "2024-12"),
           "later": ("2025-01", "2026-11")}
RULES = {
    "90h": ("none", "none"),
    "current_defensive": ("none", "original_breakout"),
    "90h_risk_2_25": ("risk_2_25", "risk_2_25"),
    "90h_risk_2": ("risk_2", "risk_2"),
    "90h_risk_1_75": ("risk_1_75", "risk_1_75"),
    "90h_breakout_risk_2": ("none", "risk_2"),
    "90h_trend_risk_2": ("risk_2", "none"),
    "90h_cap_85": ("cap_85", "cap_85"),
    "90h_cap_75": ("cap_75", "cap_75"),
    "90h_breakout_cap_85": ("none", "cap_85"),
    "breakout_stop_3pct": ("none", "stop_3pct"),
    "breakout_stop_5pct": ("none", "stop_5pct"),
    "breakout_stop_7pct": ("none", "stop_7pct"),
    "breakout_stop_5pct_confirmed": ("none", "confirmed_5pct"),
    "breakout_volatility_stop": ("none", "volatility"),
    "breakout_trailing_exit": ("none", "trailing"),
    "trend_stop_5pct": ("stop_5pct", "none"),
    "trend_volatility_stop": ("volatility", "none"),
    "both_stop_5pct": ("stop_5pct", "stop_5pct"),
    "both_volatility_stop": ("volatility", "volatility"),
    "both_trailing_exit": ("trailing", "trailing"),
}
RISK_TARGETS = {"risk_2_25": .0225, "risk_2": .02, "risk_1_75": .0175}
POSITION_CAPS = {"cap_85": .85, "cap_75": .75}
RETURN_RULES = {
    "90h": ("none", "none"),
    "exit_96h": ("none", "exit_96h"),
    "exit_102h": ("none", "exit_102h"),
    "trend_avoid_shock": ("avoid_shock", "none"),
    "trend_avoid_btc_reversal": ("avoid_btc_reversal", "none"),
    "breakout_wait_for_btc": ("none", "require_btc_direction"),
    "breakout_avoid_exhaustion": ("none", "avoid_exhaustion"),
    "both_avoid_shock": ("avoid_shock", "avoid_exhaustion"),
    "96h_avoid_shock": ("avoid_shock", "exit_96h"),
    "102h_avoid_shock": ("avoid_shock", "exit_102h"),
    "pause_new_breakouts_after_3pct": ("none", "shadow_pause_3"),
    "pause_new_breakouts_after_4pct": ("none", "shadow_pause_4"),
    "pause_all_after_3pct": ("shadow_pause_3", "shadow_pause_3"),
    "pause_all_after_4pct": ("shadow_pause_4", "shadow_pause_4"),
    "pause_new_breakouts_after_2_5pct": ("none", "shadow_pause_2_5"),
    "pause_new_breakouts_after_3_5pct": ("none", "shadow_pause_3_5"),
    "pause_all_after_2pct": ("shadow_pause_2", "shadow_pause_2"),
    "pause_all_after_2_5pct": ("shadow_pause_2_5", "shadow_pause_2_5"),
    "pause_all_after_3_5pct": ("shadow_pause_3_5", "shadow_pause_3_5"),
    "avoid_shock_and_pause_breakouts": ("avoid_shock", "shadow_pause_3"),
    "avoid_btc_reversal_and_pause_breakouts": ("avoid_btc_reversal", "shadow_pause_3"),
}
SHADOW_MODES = {"shadow_pause_2": .02, "shadow_pause_2_5": .025, "shadow_pause_3": .03,
                "shadow_pause_3_5": .035, "shadow_pause_4": .04}
FILTERED_90H = "avoid_shock_and_pause_breakouts"


def shadow_drawdown_path(trend, breakout, weight, invested):
    shadow = np.r_[1, (weight*np.array(trend["equity_cents"][:-1])
                       + (1-weight)*np.array(breakout["equity_cents"][:-1]))/BUDGET]
    peak = np.lib.stride_tricks.sliding_window_view(np.pad(shadow, (167, 0), constant_values=1), 168).max(axis=1)
    return invested*(peak-shadow)/((1-invested)+invested*peak)


def keep_confirmed_entries(signals, allowed, first, last):
    """Keep already accepted positions and reevaluate only on a fresh signal."""
    start, stop = first-1, last-1
    active = signals[start:stop]
    changed = np.vstack((np.ones_like(active[:1], dtype=bool), active[1:] != active[:-1]))
    last_change = np.maximum.accumulate(np.where(changed, np.arange(len(active))[:, None], 0), axis=0)
    filtered = signals.copy()
    permitted = allowed[last_change] if allowed.ndim == 1 else np.take_along_axis(allowed, last_change, axis=0)
    filtered[start:stop] = np.where(permitted, active, 0)
    return filtered


def entry_filters(data):
    market, closes = data[:2]
    log_price = np.log(closes)
    move = log_price-lag(log_price, 6)
    volatility = np.maximum(lag(market.daily_vol, 6)/2, 1e-10)
    impulse = move/volatility
    return ({"avoid_shock": (impulse < 2) & (impulse[:, :1] > -1.5),
             "avoid_btc_reversal": market.trends[6][:, :1] > -.40},
            {"require_btc_direction": np.sign(market.trends[6][:, :1]),
             "avoid_exhaustion": np.where(abs(impulse) >= 2, -np.sign(impulse), 2)})


def stopped_signals(signals, data, first, last, mode):
    """Keep the original signal in shadow after the first causal stop in each position."""
    market, closes = data[:2]
    output = signals.copy()
    start, end = first-1, last-1
    for pair, series in enumerate(signals[start:end].T):
        boundaries = np.r_[0, np.flatnonzero(series[1:] != series[:-1])+1, len(series)]
        for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
            direction = series[left]
            if direction == 0 or right-left <= 1:
                continue
            entry = start+left+1
            decision_end = start+right
            signed = direction*(closes[entry:decision_end, pair]/market.opens[entry, pair]-1)
            if mode == "trailing":
                peak = np.maximum.accumulate(signed)
                hit = (peak >= .05) & (peak-signed >= .04)
            elif mode == "volatility":
                threshold = np.clip(1.5*market.daily_vol[entry-1, pair], .035, .075)
                hit = signed <= -threshold
            else:
                threshold = int(mode.split("_")[1].removesuffix("pct"))/100
                hit = signed <= -threshold
                if mode.startswith("confirmed"):
                    hit &= direction*(closes[entry:decision_end, 0]/market.opens[entry, 0]-1) < 0
            decisions = np.flatnonzero(hit)
            if decisions.size:
                output[entry+decisions[0]:decision_end, pair] = 0
    return output


def evaluate(windows, allocations, frozen, configs, reference=None, *, test_entries=False, costs=STRESS,
             include_hourly=False):
    rows = {key: [] for key in configs}
    gate, adverse_move, review_until = ADAPTIVE_RULES[HALF_PERCENT]
    previous_market = None
    for index, ((data, _, month, first, last), allocation) in enumerate(zip(windows, allocations, strict=True)):
        if month != allocation["month"]:
            raise ValueError(f"Unmatched allocation {month}")
        market = data[0]
        if market is not previous_market:
            prepared_bands = build_bands(data)
            bands = prepared_bands["short_exit_90h"]
            gates = defensive_entry_gates(market)[gate]
            if test_entries:
                trend_filters, breakout_filters = entry_filters(data)
            previous_market = market
        trend_signal = guarded_trend(data, frozen, bands, first, last, gates)
        def form_breakout(selected_bands, entry_direction=None):
            return breakout_signals(data, selected_bands, first, last, entry_direction, failed_break=True, require_btc=True,
                                    adverse_move=adverse_move, review_until=review_until)

        breakout_signal = form_breakout(bands)

        def settle(signal, mode):
            if mode != "none" and mode not in RISK_TARGETS and mode not in POSITION_CAPS:
                signal = stopped_signals(signal, data, first, last, mode)
            return replay_month(market, signal, first, last, 1, costs, BUDGET,
                                forced_close=True, margin_share=POSITION_CAPS.get(mode, 1),
                                vol_target=RISK_TARGETS.get(mode, .025),
                                include_equity=True)

        weight, invested = allocation["trend_weight"], allocation["invested_share"]
        if test_entries:
            trend = {"none": settle(trend_signal, "none")}
            breakout = {"none": settle(breakout_signal, "none")}
            shadow_drawdown = shadow_drawdown_path(trend["none"], breakout["none"], weight, invested)
            for mode in {a for a, _ in configs.values()} - {"none"}:
                signal = (keep_confirmed_entries(trend_signal, shadow_drawdown[:-1] < SHADOW_MODES[mode], first, last)
                          if mode in SHADOW_MODES else
                          guarded_trend(data, frozen, bands, first, last, gates & trend_filters[mode]))
                trend[mode] = settle(signal, "none")
            for mode in {b for _, b in configs.values()} - {"none"}:
                if mode in SHADOW_MODES:
                    signal = keep_confirmed_entries(breakout_signal, shadow_drawdown[:-1] < SHADOW_MODES[mode], first, last)
                elif mode in ("exit_96h", "exit_102h"):
                    signal = form_breakout(prepared_bands["short_exit_4d" if mode == "exit_96h" else "short_exit_102h"])
                elif mode == "original_breakout":
                    signal = form_breakout(prepared_bands["original"])
                else:
                    signal = form_breakout(bands, breakout_filters[mode])
                breakout[mode] = settle(signal, "none")
        else:
            trend = {mode: settle(trend_signal, mode) for mode in {a for a, _ in configs.values()}}
            breakout = {mode: settle(breakout_signal, mode) for mode in {b for _, b in configs.values()}
                        if mode != "original_breakout"}
            if "current_defensive" in configs:
                breakout["original_breakout"] = settle(form_breakout(prepared_bands["original"]), "none")
        for key, (trend_mode, breakout_mode) in configs.items():
            path = (1-invested) + invested*(weight*np.array(trend[trend_mode]["equity_cents"])
                                            + (1-weight)*np.array(breakout[breakout_mode]["equity_cents"]))/BUDGET
            net = float(100*(path[-1]-1))
            if key == "current_defensive" and reference is not None and not isclose(
                net, allocation["return_pct"], abs_tol=1e-9
            ):
                raise ValueError(f"Current strategy differs in {month}")
            if key == "90h" and reference is not None:
                if month != reference[index]["month"] or not isclose(net, reference[index]["return_pct"], abs_tol=1e-9):
                    raise ValueError(f"90-hour variant differs in {month}")
            daily = path[23:-1:24]
            row = {"month": month, "return_pct": net, "daily_factors": np.r_[daily, path[-1]].tolist(),
                   "trades": trend[trend_mode]["trades"]+breakout[breakout_mode]["trades"]}
            if include_hourly:
                row["hourly_factors"] = path.tolist()
            rows[key].append(row)
    return rows


def summary(rows, *, factor_field="daily_factors"):
    monthly = diagnostics(rows)
    capital, path = 1., [1.]
    for row in rows:
        path.extend(capital*factor for factor in row[factor_field])
        capital *= 1 + row["return_pct"]/100
    value = np.asarray(path)
    cadence = "hourly" if factor_field == "hourly_factors" else "daily"
    return {**monthly, f"{cadence}_drawdown_pct": float(100*np.max(1-value/np.maximum.accumulate(value)))}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--keep-return", action="store_true")
    keep_return = parser.parse_args().keep_return
    rules = RETURN_RULES if keep_return else RULES
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    allocations = json.loads(PRIMARY_REPORT.read_text(encoding="utf-8"))[MODE]["monthly"]
    reference = json.loads(PROFIT_REPORT.read_text(encoding="utf-8"))["historical_monthly"]["short_exit_90h"]
    monthly = evaluate(historical_windows(), allocations, frozen, rules, reference, test_entries=keep_return)
    scores = {key: {window: summary([row for row in rows if start <= row["month"] <= end])
                    for window, (start, end) in WINDOWS.items()} for key, rows in monthly.items()}
    base = scores["90h"]
    candidates = [key for key, windows in scores.items() if key != "90h"
                  and windows["early"]["annualized_pct"] >= base["early"]["annualized_pct"]-(0 if keep_return else 1)
                  and windows["early"]["daily_drawdown_pct"] < base["early"]["daily_drawdown_pct"]]
    candidate = min(candidates, key=lambda key: scores[key]["early"]["daily_drawdown_pct"], default=None)
    best_full = max(rules, key=lambda key: scores[key]["full"]["annualized_pct"])
    best_drawdown = min(rules, key=lambda key: scores[key]["full"]["daily_drawdown_pct"])
    both = [key for key, windows in scores.items()
            if all(windows[period]["annualized_pct"] >= base[period]["annualized_pct"]
                   and windows[period]["daily_drawdown_pct"] < base[period]["daily_drawdown_pct"]
                   for period in ("full", "later"))]
    best_both = min(both, key=lambda key: scores[key]["full"]["daily_drawdown_pct"], default=None)
    finalists = {key: rules[key] for key in dict.fromkeys(
        (("90h", candidate, best_full, best_drawdown, best_both) if keep_return else
         ("90h", "current_defensive", "90h_risk_2_25", "90h_risk_2", "90h_cap_85", "90h_cap_75",
          candidate, best_full, best_drawdown)))
                 if key is not None}
    for key, score in scores.items():
        print(key, [(window, round(score[window]["annualized_pct"], 2), round(score[window]["daily_drawdown_pct"], 2),
                     round(score[window]["month_end_drawdown_pct"], 2)) for window in WINDOWS], flush=True)
    print("Finalists:", list(finalists), "early candidate:", candidate, flush=True)
    synthetic = {}
    for name, seed, contracts in scenario_years():
        data = study_data(contracts)
        windows = [(data, None, *month) for month in periods(data[0], YEAR)]
        allocations = window_allocations(windows, frozen)
        rows = evaluate(windows, allocations, frozen, finalists, test_entries=keep_return)
        synthetic.setdefault(name, []).append({"seed": seed, "summary": {key: summary(leg) for key, leg in rows.items()}})
    runs = [row["summary"] for scenario in synthetic.values() for row in scenario]
    pooled = {key: {"median_pct": median(row[key]["compounded_pct"] for row in runs),
                    "worst_pct": min(row[key]["compounded_pct"] for row in runs),
                    "median_daily_drawdown_pct": median(row[key]["daily_drawdown_pct"] for row in runs),
                    "worst_daily_drawdown_pct": max(row[key]["daily_drawdown_pct"] for row in runs)}
              for key in finalists}
    print("Synthetic:", pooled)
    save_report({"rules": rules, "scores": scores, "historical_monthly": monthly, "both_windows": best_both,
                 "selected_early": candidate, "best_return": best_full, "best_drawdown": best_drawdown,
                 "synthetic_summary": pooled, "synthetic": synthetic}, RETURN_REPORT if keep_return else REPORT)


if __name__ == "__main__":
    main()
