"""Screen a faster short exit during repeated reversals."""

import argparse
import json
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from scripts.evaluate_channel_breakouts import channels, study_data
from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS as SHORT_SETTINGS, exit_bands
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_failed_entries import WINDOWS, score
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import BASE, aggregate, evaluate, simulated
from scripts.evaluate_coordinator_relative_pairs import control_replays
from scripts.evaluate_coordinator_whipsaw_gate import reversals
from scripts.evaluate_defensive_90h_drawdown import summary
from scripts.evaluate_hybrid_synthetic_years import window_allocations
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_range_forecast_robustness import SCENARIOS, irregular_moves
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-whipsaw-exit.json")
IRREGULAR_REPORT = Path(".local/coordinator-whipsaw-exit-irregular.json")
RULES = {f"{hours}h_{turns}turns": (hours, turns) for hours, turns in product((24, 48, 60), (2, 3))}


def bands_for(data, bands, *, rule=None):
    baseline = exit_bands(data, bands, SHORT_SETTINGS["adaptive_slow"])
    if rule is None:
        return baseline
    hours, turns = rule
    market, closes, original, _ = data
    weekly = abs(market.trends[168])
    unstable = (reversals(market, 96) >= turns) & (weekly <= .65) & (weekly[:, :1] <= .65)
    faster = np.minimum(channels(closes, {hours})[hours][0], original[24][0]*1.02)
    high, low = baseline[24]
    return {**baseline, 24: (np.where(unstable, faster, high), low)}


def compare(windows, allocations, frozen, *, selected=RULES, historical=False):
    output = {}
    for key in (BASE, *selected):
        bands = partial(bands_for, rule=RULES.get(key))
        output[key] = evaluate(windows, allocations, frozen, exit_candidates=control_replays,
                               historical=historical and key == BASE, band_transform=bands)[BASE]
    return output


def irregular(frozen, selected):
    results = {}
    for index, scenario in enumerate(SCENARIOS):
        generator = partial(irregular_moves, scenario=scenario)
        runs = []
        for seed in range(1047101+100*index, 1047107+100*index):
            data = study_data(fictional_contracts(seed=seed, regimes=[(scenario, 0., .0022, 0.)]*12,
                                                 generate_moves=generator, warmup_days=45))
            windows = [(data, None, *month) for month in periods(data[0], YEAR)]
            rows = compare(windows, window_allocations(windows, frozen), frozen, selected=selected)
            runs.append({"seed": seed, "scores": {key: summary(series, factor_field="hourly_factors")
                                                for key, series in rows.items()}})
        results[scenario] = runs
        print("Completed", scenario, flush=True)
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "source": "synthetic irregular ranges", "results": results},
                IRREGULAR_REPORT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--irregular", action="store_true", help="Check finalists on irregular markets.")
    args = parser.parse_args()
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    if args.irregular:
        irregular(frozen, json.loads(REPORT.read_bytes())["shortlisted"])
        return
    published = json.loads(PRIMARY_REPORT.read_bytes())[ADAPTIVE_SHORT_MODE]["monthly"]
    rows = compare(list(historical_windows()), published, frozen, historical=True)
    history = {key: {label: score(series, *span) for label, span in WINDOWS.items()} for key, series in rows.items()}
    shortlist = sorted(RULES, key=lambda rule: history[rule]["development"]["annualized_pct"], reverse=True)[:3]
    for key, periods in history.items():
        print(key, [(label, round(item["annualized_pct"], 2), round(item["hourly_drawdown_pct"], 2))
                    for label, item in periods.items()], flush=True)
    runs = simulated(frozen, tuple(range(1044701, 1044707)), evaluator=partial(compare, selected=shortlist))
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "rules": RULES, "shortlisted": shortlist,
                 "history": history, "synthetic": aggregate(runs), "runs": runs}, REPORT)


if __name__ == "__main__":
    main()
