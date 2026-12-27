"""Check whether artificial range predictability survives reduced mean reversion."""

import argparse
from functools import partial
from pathlib import Path

from scripts.audit_virtual_range_forecasts import (MULTISCALE_METHODS, NORMALIZED_METHODS, RELIABILITY_METHODS,
                                                   combine, groups, observations, stressed_moves)
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_range_forecast_robustness import SCENARIOS, irregular_moves
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report


REVERSION = {"original": (.008, .035), "weak": (.001, .004), "absent": (0., 0.)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Use a new independent seed group.")
    parser.add_argument("--reliability", action="store_true", help="Evaluate a causal forecast reliability estimate on new paths.")
    parser.add_argument("--multiscale", action="store_true", help="Compare reliability estimates at several fixed historical horizons.")
    args = parser.parse_args()
    methods = MULTISCALE_METHODS if args.multiscale else RELIABILITY_METHODS if args.reliability else NORMALIZED_METHODS
    observe = partial(observations, normalized=True, reliability=args.reliability, multiscale=args.multiscale)
    history = observe(historical_windows())
    results = {}
    runs_by_process = {}
    start = 1245501 if args.fresh else 1243501
    if args.reliability:
        start = 1254501 if args.fresh else 1252501
    if args.multiscale:
        start = 1258501 if args.fresh else 1256501
    for label, bounds in REVERSION.items():
        runs = []
        for index, scenario in enumerate(SCENARIOS):
            generator = partial(stressed_moves, generator=partial(irregular_moves, scenario=scenario, reversion_bounds=bounds))
            for seed in range(start+index*100, start+index*100+6):
                contracts = fictional_contracts(seed=seed, regimes=[(scenario, 0., .0022, 0.)]*12,
                                               generate_moves=generator, warmup_days=45)
                data = study_data(contracts)
                runs.append({"scenario": scenario, "seed": seed,
                             "months": observe([(data, None, *month) for month in periods(data[0], YEAR)])})
        results[label] = groups(runs, methods=methods)
        runs_by_process[label] = runs
        print(label, results[label]["all"]["stable_range"], flush=True)
    report = {"source": "archived and artificial virtual price observations", "reversion_bounds": REVERSION,
              "artificial_movement_scale": 2.5, "historical": combine([row for row in history if row["month"] >= "2024-01"], methods=methods),
              "artificial": results, "runs": runs_by_process, "historical_months": history}
    path = Path(".local/virtual-range-reversion-fresh.json" if args.fresh else ".local/virtual-range-reversion.json")
    if args.reliability:
        path = Path(".local/virtual-range-reliability-fresh.json" if args.fresh else ".local/virtual-range-reliability.json")
    if args.multiscale:
        path = Path(".local/virtual-range-multiscale-fresh.json" if args.fresh else ".local/virtual-range-multiscale.json")
    save_report(report, path)


if __name__ == "__main__":
    main()
