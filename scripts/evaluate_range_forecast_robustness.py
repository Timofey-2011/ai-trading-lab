"""Check the frozen range forecast on irregular synthetic ranges."""

import json
from functools import partial
from pathlib import Path

import numpy as np

from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_range_edge import metrics
from scripts.evaluate_range_forecast import REPORT as ORIGINAL_REPORT, evaluate_ranges
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/range-forecast-robustness.json")
SCENARIOS = ("random_range", "shifting_range", "range_to_trend")
SEEDS = range(1005401, 1005407)


def irregular_moves(rng, hours, month, drift, noise, *, scenario, reversion_bounds=(.008, .035)):
    log_level = np.zeros(hours+1)
    centers = np.zeros(hours)
    if scenario == "shifting_range" and hours >= 123:
        for at in sorted(rng.choice(np.arange(72, hours-48), size=3, replace=False)):
            centers[at:] += rng.normal(0, .018)
    trend = scenario == "range_to_trend" and month >= 7
    slope = rng.uniform(.000035, .00014) * (1 if month < 10 else -1) if trend else drift
    reversion = rng.uniform(*reversion_bounds)
    shocks = rng.normal(0, noise, hours)
    for at in range(hours):
        mean = centers[at] + slope*at
        log_level[at+1] = log_level[at]+reversion*(mean-log_level[at])+shocks[at]
    exposure = np.array([1., 1.15, 1.3])
    noise_by_coin = np.array([.15, .55, .8])
    changes = np.diff(log_level)[:, None]*exposure + rng.normal(0, noise, (hours, 3))*noise_by_coin
    return changes, np.zeros_like(changes)


def main():
    frozen = json.loads(ORIGINAL_REPORT.read_bytes())["chosen"]
    results = {}
    for index, scenario in enumerate(SCENARIOS):
        generator = partial(irregular_moves, scenario=scenario)
        regimes = [(scenario, 0., .0022, 0.)]*12
        outcomes = []
        for seed in SEEDS:
            contracts = fictional_contracts(seed=seed+100*index, regimes=regimes,
                                           generate_moves=generator, warmup_days=45)
            data = study_data(contracts)
            windows = [(data, None, *month) for month in periods(data[0], YEAR)]
            rows = evaluate_ranges(windows, selected=frozen)
            outcomes.append({"seed": seed+100*index, "scores": {rule: metrics(series) for rule, series in rows.items()}})
        results[scenario] = outcomes
        print(scenario, {key: [
            round(float(np.median([row["scores"][key]["compounded_pct"] for row in outcomes])), 2),
            sum(row["scores"][key]["compounded_pct"] < 0 for row in outcomes)] for key in frozen}, flush=True)
    save_report({"source": "synthetic irregular ranges", "frozen_settings": frozen, "results": results}, REPORT)


if __name__ == "__main__":
    main()
