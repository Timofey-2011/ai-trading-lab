"""Evaluate online virtual interval calibration with strictly completed observations."""

import argparse
from functools import partial
from pathlib import Path

from scripts.audit_virtual_range_uncertainty import ONLINE_METHODS, observations, summarize
from scripts.audit_virtual_uncertainty_clusters import measure_runs
from scripts.audit_virtual_uncertainty_extremes import clustered_extremes
from scripts.audit_virtual_uncertainty_repeated import SCALES, movement
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report


LEVELS = (.90, .95, .99)
COMPARE = ("robust_blend", "online_short", "online_long")


def clusters(rows):
    result = {}
    for level in map(str, LEVELS):
        result[level] = {}
        for name in COMPARE:
            records = [measure_runs(row["miss_sequences"][level][name]) for row in rows]
            following = sum(record["following_miss"] for record in records)
            result[level][name] = {"following_miss": following, "consecutive_misses": sum(record["consecutive_misses"] for record in records),
                                   "conditional_miss_rate": sum(record["consecutive_misses"] for record in records)/following if following else None}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Use an independent second group.")
    args = parser.parse_args()
    observe = partial(observations, online=True, levels=LEVELS, sequence=True)
    historical = [row for row in observe(historical_windows()) if row["month"] >= "2024-01"]
    report = {"scope": "virtual interval diagnostics using completed, non-overlapping 12-hour outcomes",
              "historical": summarize(historical, methods=ONLINE_METHODS, levels=LEVELS),
              "historical_clusters": clusters(historical), "artificial": {}}
    start = 1342501 if args.fresh else 1340501
    cases = {"stable": partial(movement, scales=SCALES["stable"]), "repeated": partial(movement, scales=SCALES["repeated"]),
             "clustered_extremes": clustered_extremes}
    for index, (name, generator) in enumerate(cases.items()):
        rows = []
        for seed in range(start+index*100, start+index*100+12):
            data = study_data(fictional_contracts(seed=seed, regimes=[(name, 0., .0022, 0.)]*12,
                                                 generate_moves=generator, warmup_days=45))
            rows.extend(observe([(data, None, *month) for month in periods(data[0], YEAR)]))
        report["artificial"][name] = {"scores": summarize(rows, methods=ONLINE_METHODS, levels=LEVELS), "clusters": clusters(rows)}
        print("Completed", name, flush=True)
    path = Path(".local/virtual-uncertainty-online-fresh.json" if args.fresh else ".local/virtual-uncertainty-online.json")
    save_report(report, path)


if __name__ == "__main__":
    main()
