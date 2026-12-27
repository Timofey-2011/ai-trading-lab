"""Combine the promoted coordinator with a causal range forecast."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_failed_entries import WINDOWS, score
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import BASE, aggregate, evaluate, simulated
from scripts.evaluate_defensive_90h_drawdown import keep_confirmed_entries
from scripts.evaluate_defensive_90h_drawdown import summary
from scripts.evaluate_hybrid_synthetic_years import window_allocations
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_range_forecast import forecast, forecast_targets, predictors
from scripts.evaluate_range_forecast_robustness import SCENARIOS, irregular_moves
from scripts.evaluate_range_stability_gate import stable
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report
from scripts.filtered_coordinator_signals import settle
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-range-combination.json")
IRREGULAR_REPORT = Path(".local/coordinator-range-combination-irregular.json")
RULES = ("reserve", "reserve_idle", "breakout_veto", "breakout_veto_reserve", "both_veto",
         "both_veto_90bp", "breakout_veto_90bp", "both_veto_120bp", "reserve_idle_90bp")


class Comparison:
    def __init__(self):
        self.market = None

    def replays(self, data, trend, breakout, first, last, *, selected=RULES, fill_details=False, capture_plans=None):
        market = data[0]
        if market is not self.market:
            self.prices, self.features, self.range_ok = predictors(data)
            self.range_ok &= stable(self.prices, market, settings=(168, .35))
            self.market = market
        indices = np.arange(first-1, last-1, 6)
        expected = forecast(indices, self.features, self.prices, first, 48)
        thresholds = {"90bp": .009, "120bp": .012}
        targets = {minimum: forecast_targets(self.prices, self.range_ok, indices, expected, first, last, 48, minimum)
                   for minimum in {thresholds.get(rule.rsplit("_", 1)[-1], .0065) for rule in selected}}
        active = slice(first-1, last-1)
        execute = partial(settle, market, first=first, last=last, fill_details=fill_details)
        trend_result, break_result = [execute(plan) for plan in (trend, breakout)]
        result = {BASE: (trend_result, break_result)}
        if capture_plans is not None:
            capture_plans[BASE] = trend, breakout
        filtered_breakouts = {}
        for rule in selected:
            minimum = thresholds.get(rule.rsplit("_", 1)[-1], .0065)
            target = targets[minimum]
            if "veto" in rule and minimum not in filtered_breakouts:
                filtered = keep_confirmed_entries(breakout, breakout[active]*target[active] >= 0, first, last)
                filtered_breakouts[minimum] = (filtered, execute(filtered))
            break_plan, break_outcome = filtered_breakouts[minimum] if "veto" in rule else (breakout, break_result)
            trend_plan = trend
            legs = (trend_result, break_outcome)
            if rule.startswith("both_veto"):
                trend_plan = keep_confirmed_entries(trend, trend[active]*target[active] >= 0, first, last)
                legs = (execute(trend_plan), legs[1])
            plans = (trend_plan, break_plan)
            if "reserve" in rule:
                reserve = target
                if rule.startswith("reserve_idle"):
                    eligible = (trend[active] == 0) & (breakout[active] == 0)
                    reserve = keep_confirmed_entries(target, eligible, first, last)
                legs = (*legs, execute(reserve, margin_share=.50))
                plans = (*plans, reserve)
            result[rule] = legs
            if capture_plans is not None:
                capture_plans[rule] = plans
        return result


def irregular(frozen, evaluator):
    results = {}
    for index, scenario in enumerate(SCENARIOS):
        generator = partial(irregular_moves, scenario=scenario)
        runs = []
        for seed in range(1016901+100*index, 1016907+100*index):
            contracts = fictional_contracts(seed=seed, regimes=[(scenario, 0., .0022, 0.)]*12,
                                           generate_moves=generator, warmup_days=45)
            data = study_data(contracts)
            windows = [(data, None, *month) for month in periods(data[0], YEAR)]
            rows = evaluator(windows, window_allocations(windows, frozen), frozen,
                             exit_candidates=Comparison().replays)
            runs.append({"seed": seed, "scores": {key: summary(series, factor_field="hourly_factors")
                                                for key, series in rows.items()}})
        results[scenario] = runs
        print("Completed", scenario, flush=True)
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "source": "synthetic irregular ranges", "results": results},
                IRREGULAR_REPORT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--irregular", action="store_true", help="Run the independent irregular range comparison.")
    args = parser.parse_args()
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    evaluator = partial(evaluate, band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]))
    if args.irregular:
        irregular(frozen, evaluator)
        return
    allocations = json.loads(PRIMARY_REPORT.read_bytes())[ADAPTIVE_SHORT_MODE]["monthly"]
    comparison = Comparison()
    rows = evaluator(historical_windows(), allocations, frozen, historical=True, exit_candidates=comparison.replays)
    scores = {key: {label: score(months, *span) for label, span in WINDOWS.items()} for key, months in rows.items()}
    for key, periods in scores.items():
        print(key, [(label, round(result["annualized_pct"], 2), round(result["hourly_drawdown_pct"], 2),
                     result["negative"]) for label, result in periods.items()], flush=True)
    control = scores[BASE]["development"]
    shortlisted = [key for key in RULES if scores[key]["development"]["annualized_pct"] >= control["annualized_pct"]]
    if not shortlisted:
        shortlisted = sorted(RULES, key=lambda key: scores[key]["development"]["annualized_pct"], reverse=True)[:3]
    replay = partial(Comparison().replays, selected=shortlisted)
    fresh = simulated(frozen, tuple(range(1014401, 1014407)), evaluator=partial(evaluator, exit_candidates=replay))
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "shortlisted": shortlisted, "history": scores,
                 "synthetic": aggregate(fresh), "runs": fresh}, REPORT)


if __name__ == "__main__":
    main()
