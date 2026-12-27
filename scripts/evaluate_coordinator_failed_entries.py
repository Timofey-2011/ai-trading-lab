"""Screen a causal early exit, then check it on later months and fictional years."""

import json
from functools import partial
from itertools import product
from math import prod
from pathlib import Path

import numpy as np

from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import BASE, VALIDATION_SEEDS, aggregate, evaluate, simulated
from scripts.evaluate_defensive_90h_drawdown import summary
from scripts.evaluate_primary_synthetic_years import SEEDS
from scripts.evaluate_walk_forward import save_report
from scripts.filtered_coordinator_signals import settle
from scripts.publish_primary_coordinator import ACTIVE_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-failed-entries.json")
WINDOWS = {"development": ("2020-10", "2024-12"), "later": ("2025-01", "2026-11"),
           "2026": ("2026-01", "2026-11"), "full": ("2020-10", "2026-11")}
SETTINGS = {
    f"{risk}bp_{hours}h_{confirmation}_{'retry' if retry else 'once'}": (risk/10_000, hours, confirmation, retry)
    for risk, hours, confirmation, retry in product(
        (35, 75, 120), (24, 48), ("asset", "market"), (False, True)
    )
}


def exit_on_failure(targets, data, first, last, settings):
    """Review closed candles up to the deadline and use the next open to execute."""
    market, closes = data[:2]
    loss_floor, deadline, confirmation, retry = settings
    result = targets.copy()
    start, stop = first-1, last-1
    for pair, active in enumerate(targets[start:stop].T):
        boundaries = np.r_[0, np.flatnonzero(active[1:] != active[:-1])+1, len(active)] + start
        for left, right in zip(boundaries[:-1], boundaries[1:], strict=True):
            direction = targets[left, pair]
            entry = left+1
            if direction == 0 or right-entry < 6:
                continue
            checks = np.arange(entry+5, right, 6)
            move = direction*(closes[entry:right, pair]/market.opens[entry, pair]-1)
            loss_limit = max(loss_floor, .30*market.daily_vol[left, pair])
            adverse = move[checks-entry] <= -loss_limit
            unproven = np.maximum.accumulate(move)[checks-entry] < loss_limit
            coin_turn = direction*market.trends[12][checks, pair] < 0
            if confirmation == "market":
                coin_turn &= direction*market.trends[12][checks, 0] < 0
            cuts = checks[adverse & unproven & coin_turn & (checks-left <= deadline)]
            if not cuts.size:
                continue
            cut = cuts[0]
            resume = right
            if retry:
                recovered = checks[(checks >= cut+12) & (move[checks-entry] >= 0)
                                   & (direction*market.trends[12][checks, pair] > .25)
                                   & (direction*market.trends[12][checks, 0] > 0)]
                if recovered.size:
                    resume = recovered[0]
            result[cut:resume, pair] = 0
    return result


def replays(data, trend, breakout, first, last, *, selected=None):
    market = data[0]
    base_trend = settle(market, trend, first, last)
    base_breakout = settle(market, breakout, first, last)
    yield BASE, (base_trend, base_breakout)
    for name, settings in SETTINGS.items():
        keys = [f"{sleeve}_{name}" for sleeve in ("trend", "breakout", "both")]
        wanted = [selected is None or key in selected for key in keys]
        if not any(wanted):
            continue
        early_trend = (settle(market, exit_on_failure(trend, data, first, last, settings), first, last)
                       if wanted[0] or wanted[2] else None)
        early_breakout = (settle(market, exit_on_failure(breakout, data, first, last, settings), first, last)
                          if wanted[1] or wanted[2] else None)
        for key, keep, legs in zip(keys, wanted, ((early_trend, base_breakout), (base_trend, early_breakout),
                                                 (early_trend, early_breakout)), strict=True):
            if keep:
                yield key, legs


def score(monthly, first, last):
    subset = [row for row in monthly if first <= row["month"] <= last]
    losses = [row["return_pct"] for row in subset if row["return_pct"] < 0]
    return {**summary(subset, factor_field="hourly_factors"),
            "downside_per_month_pp": -sum(losses)/len(subset)}


def select(development):
    control = development[BASE]
    improved = [key for key, row in development.items() if key != BASE
                and row["annualized_pct"] >= control["annualized_pct"]
                and row["downside_per_month_pp"] < control["downside_per_month_pp"]
                and row["hourly_drawdown_pct"] <= control["hourly_drawdown_pct"]]
    def rank(key):
        return development[key]["downside_per_month_pp"], -development[key]["annualized_pct"]

    if improved:
        return sorted(improved, key=rank)[:4]
    candidates = [key for key in development if key != BASE]
    return sorted(candidates, key=lambda key: (-development[key]["annualized_pct"], *rank(key)))[:4]


def run_experiment(settings, replay_candidates, output, *, capture_break_failures=False, fresh_seeds=VALIDATION_SEEDS,
                   compare_top_months=False, mode=ACTIVE_MODE, band_transform=None):
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    published = json.loads(PRIMARY_REPORT.read_text(encoding="utf-8"))
    rows = evaluate(historical_windows(), published[mode]["monthly"], frozen,
                    historical=True, exit_candidates=replay_candidates, capture_break_failures=capture_break_failures,
                    band_transform=band_transform)
    development = {key: score(months, *WINDOWS["development"]) for key, months in rows.items()}
    selected = select(development)
    historical = {key: {period: score(rows[key], first, last) for period, (first, last) in WINDOWS.items()}
                  for key in [BASE, *selected]}
    print("Selected using 2020-10 through 2024-12:", selected, flush=True)
    for key, values in historical.items():
        print(key, {period: [round(result[field], 3) for field in
                              ("annualized_pct", "hourly_drawdown_pct", "downside_per_month_pp", "negative")]
                    for period, result in values.items()}, flush=True)
    evaluator = partial(evaluate, exit_candidates=partial(replay_candidates, selected=selected),
                        capture_break_failures=capture_break_failures, band_transform=band_transform)
    stress = simulated(frozen, SEEDS, evaluator=evaluator)
    fresh = simulated(frozen, fresh_seeds, evaluator=evaluator)
    report = {"strategy": mode, "windows": WINDOWS, "settings": settings,
              "development": development, "selected": selected, "historical": historical,
              "original_stress": aggregate(stress), "new_stress": aggregate(fresh),
              "synthetic_runs": stress, "new_synthetic_runs": fresh}
    if compare_top_months:
        top = sorted(rows[BASE], key=lambda row: row["return_pct"], reverse=True)[:6]
        months = {row["month"] for row in top}
        report["top_six_baseline"] = sorted(months)
        report["top_months_comparison"] = {}
        for key in historical:
            kept = [1+row["return_pct"]/100 for row in rows[key] if row["month"] not in months]
            best = [1+row["return_pct"]/100 for row in rows[key] if row["month"] in months]
            report["top_months_comparison"][key] = {
                "top_six_compounded_pct": 100*(prod(best)-1),
                "without_top_six_annualized_pct": 100*(prod(kept)**(12/len(kept))-1)}
    save_report(report, output)


def exit_replays(data, trend, breakout, first, last, *, selected=None):
    return dict(replays(data, trend, breakout, first, last, selected=selected))


if __name__ == "__main__":
    run_experiment(SETTINGS, exit_replays, REPORT)
