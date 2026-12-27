"""Compare pooled and instrument-specific virtual interval calibration."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from scripts.audit_virtual_range_uncertainty import ASSET_METHODS, GROUPS, observations, summarize
from scripts.audit_virtual_uncertainty_repeated import SCALES, movement, paired_score_interval
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_synthetic_year import PAIRS, YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report


def heterogeneous(rng, hours, month, drift, noise, *, switching):
    changes, gaps = movement(rng, hours, month, drift, noise, scales=SCALES["repeated"])
    factors = np.array([1., .6, 2.4]) if not switching or month < 7 else np.array([1., 2.4, .6])
    return changes*factors, gaps*factors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Use an independent second group.")
    args = parser.parse_args()
    observe = partial(observations, per_asset=True)
    history = [row for row in observe(historical_windows()) if row["month"] >= "2024-01"]
    groups = (*GROUPS, *PAIRS)
    report = {"scope": "virtual prediction intervals; instrument comparisons use stable-range observations",
              "historical": summarize(history, methods=ASSET_METHODS, groups=groups),
              "historical_paired_95": {name: paired_score_interval([[row] for row in history], name, "robust_blend", group="stable_range")
                                        for name in ("asset_blend", "asset_shrink")}, "artificial": {}, "runs": {}}
    start = 1330501 if args.fresh else 1328501
    cases = {"stable": partial(movement, scales=SCALES["stable"]), "heterogeneous": partial(heterogeneous, switching=False),
             "switching": partial(heterogeneous, switching=True)}
    for index, (name, generator) in enumerate(cases.items()):
        runs = []
        for seed in range(start+index*100, start+index*100+12):
            contracts = fictional_contracts(seed=seed, regimes=[(name, 0., .0022, 0.)]*12, generate_moves=generator, warmup_days=45)
            data = study_data(contracts)
            runs.append({"seed": seed, "months": observe([(data, None, *month) for month in periods(data[0], YEAR)])})
        report["runs"][name] = runs
        report["artificial"][name] = {"scores": summarize([row for run in runs for row in run["months"]], methods=ASSET_METHODS, groups=groups),
                                      "paired_95": {candidate: paired_score_interval([run["months"] for run in runs], candidate, "robust_blend")
                                                    for candidate in ("asset_blend", "asset_shrink")}}
        print("Completed", name, flush=True)
    path = Path(".local/virtual-uncertainty-instruments-fresh.json" if args.fresh else ".local/virtual-uncertainty-instruments.json")
    save_report(report, path)


if __name__ == "__main__":
    main()
