"""Evaluate rare-tail coverage of virtual predictive intervals on synthetic controls."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from scripts.audit_virtual_range_uncertainty import ROBUST_METHODS, observations, summarize
from scripts.audit_virtual_uncertainty_repeated import SCALES, movement
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report


LEVELS = (.95, .99)


def clustered_extremes(rng, hours, month, drift, noise):
    changes, gaps = movement(rng, hours, month, drift, noise, scales=SCALES["sporadic"])
    if month in (3, 7, 11):
        at = int(rng.integers(48, hours-48))
        shock = rng.choice((-1, 1))*.08*np.array([1., 1.15, 1.3])
        gaps[at] += shock
        gaps[at+6] += shock*.5
        gaps[at+18] -= shock*.8
    return changes, gaps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Use an independent second group.")
    args = parser.parse_args()
    observe = partial(observations, robust=True, levels=LEVELS)
    history = observe(historical_windows())
    report = {"scope": "empirical rare-tail coverage on virtual observations, not a coverage guarantee", "levels": LEVELS,
              "historical": summarize([r for r in history if r["month"] >= "2024-01"], methods=ROBUST_METHODS, levels=LEVELS),
              "artificial": {}, "runs": {}}
    start = 1334501 if args.fresh else 1332501
    cases = {"stable": partial(movement, scales=SCALES["stable"]),
             "repeated": partial(movement, scales=SCALES["repeated"]),
             "isolated_extremes": partial(movement, scales=SCALES["stable"], jumps=True), "clustered_extremes": clustered_extremes}
    for index, (name, generator) in enumerate(cases.items()):
        runs = []
        for seed in range(start+index*100, start+index*100+12):
            data = study_data(fictional_contracts(seed=seed, regimes=[(name, 0., .0022, 0.)]*12,
                                                 generate_moves=generator, warmup_days=45))
            runs.append({"seed": seed, "months": observe([(data, None, *month) for month in periods(data[0], YEAR)])})
        report["runs"][name] = runs
        report["artificial"][name] = summarize([row for run in runs for row in run["months"]], methods=ROBUST_METHODS, levels=LEVELS)
        print("Completed", name, flush=True)
    path = Path(".local/virtual-uncertainty-extremes-fresh.json" if args.fresh else ".local/virtual-uncertainty-extremes.json")
    save_report(report, path)


if __name__ == "__main__":
    main()
