"""Check virtual interval quality through abrupt artificial volatility changes."""

import argparse
from functools import partial
from pathlib import Path

from scripts.audit_virtual_range_uncertainty import STRESS_METHODS, observations, summarize
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_range_forecast_robustness import irregular_moves
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report


def volatility_shift(rng, hours, month, drift, noise, *, before, after):
    change, gap = irregular_moves(rng, hours, month, drift, noise, scenario="shifting_range", reversion_bounds=(.001, .004))
    scale = before if month < 7 else after
    return scale*change, scale*gap


def phases(rows):
    return {"before": [r for r in rows if r["month"][-2:] < "07"],
            "transition": [r for r in rows if r["month"][-2:] == "07"],
            "after": [r for r in rows if r["month"][-2:] > "07"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Use an independent second group.")
    args = parser.parse_args()
    history = observations(historical_windows(), stress=True)
    report = {"scope": "virtual predictive intervals under artificial volatility transitions",
              "historical": summarize([r for r in history if r["month"] >= "2024-01"], methods=STRESS_METHODS),
              "artificial": {}, "runs": {}}
    first = 1314501 if args.fresh else 1312501
    for index, (name, before, after) in enumerate((("expansion", .8, 3.5), ("contraction", 3.5, .8))):
        runs = []
        for seed in range(first+index*100, first+index*100+16):
            contracts = fictional_contracts(seed=seed, regimes=[(name, 0., .0022, 0.)]*12,
                                           generate_moves=partial(volatility_shift, before=before, after=after), warmup_days=45)
            data = study_data(contracts)
            rows = observations([(data, None, *month) for month in periods(data[0], YEAR)], stress=True)
            runs.append({"seed": seed, "months": rows})
        report["runs"][name] = runs
        report["artificial"][name] = {phase: summarize(rows, methods=STRESS_METHODS)
                                      for phase, rows in phases([row for run in runs for row in run["months"]]).items()}
        print("Completed", name, flush=True)
    path = Path(".local/virtual-uncertainty-transitions-fresh.json" if args.fresh else ".local/virtual-uncertainty-transitions.json")
    save_report(report, path)


if __name__ == "__main__":
    main()
