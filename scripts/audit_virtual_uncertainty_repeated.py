"""Verify interval blends on recurrent and stable artificial volatility settings."""

import argparse
from functools import partial
from pathlib import Path
import numpy as np

from scripts.audit_virtual_range_uncertainty import ASYMMETRIC_METHODS, MIX_METHODS, ROBUST_METHODS, observations, summarize
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_range_forecast_robustness import irregular_moves
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report


SCALES = {"stable": (1.8,)*12, "repeated": (.8, .8, 3.5, 3.5, .8, .8, 3.5, 3.5, .8, .8, 3.5, 3.5),
          "sporadic": (1., 1., 1., 3., 1., 1., 2.8, 1., 1., 1., 3.5, 1.)}


def movement(rng, hours, month, drift, noise, *, scales, jumps=False, jump_direction=0):
    changes, gaps = irregular_moves(rng, hours, month, drift, noise, scenario="shifting_range", reversion_bounds=(.001, .004))
    scale = scales[min(max(month-1, 0), 11)]
    if jumps and month in (2, 4, 6, 8, 10, 12):
        at = int(rng.integers(24, hours-24))
        gaps[at] += (jump_direction or rng.choice((-1, 1)))*.07*np.array([1., 1.15, 1.3])
    return scale*changes, scale*gaps


def classify_month(month, scales):
    index = int(month[-2:])-1
    return "transition" if index and scales[index] != scales[index-1] else "stable"


def paired_score_interval(blocks, candidate, reference, *, group="all", trials=5000):
    rows = [np.sum([[r["levels"]["0.9"][group][candidate]["score_sum"]-r["levels"]["0.9"][group][reference]["score_sum"],
                    r["levels"]["0.9"][group][candidate]["count"]] for r in block], axis=0) for block in blocks]
    values = np.asarray(rows)
    values = values[values[:, 1] > 0]
    if not len(values):
        return None
    selections = np.random.default_rng(1324101).integers(len(values), size=(trials, len(values)))
    totals = values[selections].sum(axis=1)
    return (1e4*np.quantile(totals[:, 0]/totals[:, 1], [.025, .975])).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Use an independent second group.")
    parser.add_argument("--robust", action="store_true", help="Compare robust absolute-movement scales on new paths.")
    parser.add_argument("--asymmetric", action="store_true", help="Compare separate lower and upper interval estimates on new paths.")
    args = parser.parse_args()
    methods = ASYMMETRIC_METHODS if args.asymmetric else ROBUST_METHODS if args.robust else MIX_METHODS
    observe = partial(observations, mix=True, robust=args.robust, asymmetric=args.asymmetric)
    historical = observe(historical_windows())
    report = {"scope": "virtual predictive intervals under stable and recurrent artificial volatility",
              "historical": summarize([r for r in historical if r["month"] >= "2024-01"], methods=methods),
              "artificial": {}, "runs": {}}
    if args.asymmetric:
        report["historical_paired_95"] = paired_score_interval([[r] for r in historical if r["month"] >= "2024-01"],
                                                               "asymmetric_blend", "robust_blend", group="stable_range")
        report["artificial_paired_95"] = {}
    start = 1318501 if args.fresh else 1316501
    scenarios = dict(SCALES)
    if args.robust:
        start = 1322501 if args.fresh else 1320501
        scenarios["isolated_jumps"] = (1.8,)*12
    if args.asymmetric:
        start = 1326501 if args.fresh else 1324501
        scenarios = {"stable": SCALES["stable"], "repeated": SCALES["repeated"],
                     "negative_jumps": SCALES["stable"], "positive_jumps": SCALES["stable"]}
    for index, (name, scales) in enumerate(scenarios.items()):
        runs = []
        for seed in range(start+index*100, start+index*100+12):
            contracts = fictional_contracts(seed=seed, regimes=[(name, 0., .0022, 0.)]*12,
                                           generate_moves=partial(movement, scales=scales, jumps=name.endswith("jumps"),
                                                                  jump_direction=-1 if name == "negative_jumps" else 1 if name == "positive_jumps" else 0), warmup_days=45)
            data = study_data(contracts)
            rows = observe([(data, None, *month) for month in periods(data[0], YEAR)])
            runs.append({"seed": seed, "months": rows})
        all_rows = [row for run in runs for row in run["months"]]
        report["runs"][name] = runs
        if args.asymmetric:
            report["artificial_paired_95"][name] = paired_score_interval([run["months"] for run in runs], "asymmetric_blend", "robust_blend")
        report["artificial"][name] = {"all": summarize(all_rows, methods=methods),
                                      **{phase: summarize([row for row in all_rows if classify_month(row["month"], scales) == phase], methods=methods)
                                         for phase in ("stable", "transition")}}
        print("Completed", name, flush=True)
    path = Path(".local/virtual-uncertainty-repeated-fresh.json" if args.fresh else ".local/virtual-uncertainty-repeated.json")
    if args.robust:
        path = Path(".local/virtual-uncertainty-robust-fresh.json" if args.fresh else ".local/virtual-uncertainty-robust.json")
    if args.asymmetric:
        path = Path(".local/virtual-uncertainty-asymmetric-fresh.json" if args.fresh else ".local/virtual-uncertainty-asymmetric.json")
    save_report(report, path)


if __name__ == "__main__":
    main()
