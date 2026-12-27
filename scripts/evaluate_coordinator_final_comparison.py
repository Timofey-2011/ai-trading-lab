"""Compare previously frozen virtual coordinator modes on identical scenarios."""

import argparse
import json
from functools import partial
from pathlib import Path

from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_calibrated_forecast import BASE, Comparison as NeighborComparison
from scripts.evaluate_coordinator_context_neighbors import comparison_results
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_failed_entries import WINDOWS, score
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_range_combination import Comparison as RangeComparison
from scripts.evaluate_coordinator_regime_defense import aggregate, evaluate, simulated
from scripts.evaluate_coordinator_relative_pairs import control_replays
from scripts.evaluate_coordinator_similar_trades import train_neighbors
from scripts.evaluate_defensive_90h_drawdown import summary
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ACTIVE_MODE, ADAPTIVE_SHORT_MODE, RANGE_FILTER_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-final-comparison.json")
SEEDS = tuple(range(1110101, 1110105))


def combined_replays(models, range_model, data, trend, breakout, first, last):
    result = comparison_results(models, data, trend, breakout, first, last)
    range_result = range_model.replays(data, trend, breakout, first, last, selected=("both_veto",))
    result[RANGE_FILTER_MODE] = range_result["both_veto"]
    return result


def compare_windows(windows, allocations, frozen, *, models, historical=False):
    windows = list(windows)
    adaptive = evaluate(windows, allocations, frozen, historical=historical,
                        band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]),
                        exit_candidates=partial(combined_replays, models, RangeComparison()))
    previous = evaluate(windows, allocations, frozen, exit_candidates=control_replays)
    adaptive[ACTIVE_MODE] = previous[BASE]
    return adaptive


def yearly(rows):
    years = sorted({row["month"][:4] for row in rows})
    return {year: summary([row for row in rows if row["month"].startswith(year)], factor_field="hourly_factors")
            for year in years}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-start", type=int, default=SEEDS[0])
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    published = json.loads(PRIMARY_REPORT.read_bytes())
    allocations = published[ADAPTIVE_SHORT_MODE]["monthly"]
    models = {name: NeighborComparison(pooled=True, reliability_gate=True,
                                       trainer=partial(train_neighbors, neighbors=20, context=context))
              for name, context in (("previous_neighbors", False), ("context_neighbors", True))}
    rows = compare_windows(historical_windows(), allocations, frozen, models=models, historical=True)
    historical = {name: {"periods": {period: score(series, *span) for period, span in WINDOWS.items()},
                         "years": yearly(series)} for name, series in rows.items()}
    for mode, name in ((ADAPTIVE_SHORT_MODE, BASE), (RANGE_FILTER_MODE, RANGE_FILTER_MODE), (ACTIVE_MODE, ACTIVE_MODE)):
        expected = published[mode]["full"]["compounded_pct"]
        actual = historical[name]["periods"]["full"]["compounded_pct"]
        if abs(actual-expected) > 1e-8:
            raise ValueError(f"Published {mode} differs from re-evaluation: {actual} vs {expected}")
    replay_models = {name: NeighborComparison(model.history, initial_audit=model.audit, reliability_gate=True,
                                              pooled=True, trainer=model.trainer) for name, model in models.items()}
    runs = simulated(frozen, tuple(range(args.seed_start, args.seed_start+len(SEEDS))), evaluator=partial(compare_windows, models=replay_models))
    synthetic = aggregate(runs)
    all_published = {name: {"full": record["full"], "years": record["years"]}
                     for name, record in published.items() if isinstance(record, dict) and "full" in record}
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "historical": historical, "all_published_history": all_published,
                 "synthetic": synthetic, "synthetic_runs": runs}, args.report)
    for name, result in historical.items():
        print(name, round(result["periods"]["full"]["annualized_pct"], 2), synthetic["all"][name], flush=True)


if __name__ == "__main__":
    main()
