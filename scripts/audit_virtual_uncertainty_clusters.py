"""Check clustering of virtual interval misses on non-overlapping forecast times."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from scripts.audit_virtual_range_uncertainty import observations
from scripts.audit_virtual_uncertainty_extremes import clustered_extremes
from scripts.audit_virtual_uncertainty_repeated import SCALES, movement
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report


LEVELS = (.95, .99)
METHODS = ("calibrated_zero", "adaptive_blend", "robust_blend")


def measure_runs(values):
    values = np.asarray(values, dtype=bool)
    previous, current = values[:-1], values[1:]
    length = longest = 0
    for column in values.T:
        length = 0
        for missed in column:
            length = length+1 if missed else 0
            longest = max(longest, length)
    return {"observations": values.size, "misses": int(values.sum()), "following_miss": int(previous.sum()),
            "consecutive_misses": int(np.count_nonzero(previous & current)), "longest_run": longest}


def summarize(rows):
    result = {}
    for level in map(str, LEVELS):
        result[level] = {}
        for name in METHODS:
            values = [measure_runs(row["miss_sequences"][level][name]) for row in rows]
            totals = {field: sum(row[field] for row in values) for field in ("observations", "misses", "following_miss", "consecutive_misses")}
            totals["longest_run"] = max(row["longest_run"] for row in values)
            totals["miss_rate"] = totals["misses"]/totals["observations"]
            totals["miss_after_miss_rate"] = totals["consecutive_misses"]/totals["following_miss"] if totals["following_miss"] else None
            result[level][name] = totals
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Use an independent second group.")
    args = parser.parse_args()
    observe = partial(observations, robust=True, levels=LEVELS, sequence=True)
    historical = [row for row in observe(historical_windows()) if row["month"] >= "2024-01"]
    report = {"scope": "consecutive non-overlapping 12-hour virtual interval misses within each asset and month",
              "historical": summarize(historical), "artificial": {}, "runs": {}}
    start = 1338501 if args.fresh else 1336501
    cases = {"stable": partial(movement, scales=SCALES["stable"]), "repeated": partial(movement, scales=SCALES["repeated"]),
             "clustered_extremes": clustered_extremes}
    for index, (name, generator) in enumerate(cases.items()):
        runs = []
        for seed in range(start+index*100, start+index*100+12):
            data = study_data(fictional_contracts(seed=seed, regimes=[(name, 0., .0022, 0.)]*12,
                                                 generate_moves=generator, warmup_days=45))
            rows = observe([(data, None, *month) for month in periods(data[0], YEAR)])
            runs.append({"seed": seed, "summary": summarize(rows)})
        report["runs"][name] = runs
        result = {}
        for level in map(str, LEVELS):
            result[level] = {}
            for method in METHODS:
                records = [run["summary"][level][method] for run in runs]
                total = {field: sum(row[field] for row in records) for field in ("observations", "misses", "following_miss", "consecutive_misses")}
                total["longest_run"] = max(row["longest_run"] for row in records)
                total["miss_rate"] = total["misses"]/total["observations"]
                total["miss_after_miss_rate"] = total["consecutive_misses"]/total["following_miss"] if total["following_miss"] else None
                result[level][method] = total
        report["artificial"][name] = result
        print("Completed", name, flush=True)
    path = Path(".local/virtual-uncertainty-clusters-fresh.json" if args.fresh else ".local/virtual-uncertainty-clusters.json")
    save_report(report, path)


if __name__ == "__main__":
    main()
