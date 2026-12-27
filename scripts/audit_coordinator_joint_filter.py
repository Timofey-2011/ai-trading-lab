"""Attribute differences between fixed virtual context and combined filters to shadow outcomes."""

import json
from collections import defaultdict
from functools import partial
from math import isclose
from pathlib import Path

from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_calibrated_forecast import Comparison
from scripts.evaluate_coordinator_context_range_combination import replays
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_range_combination import Comparison as RangeComparison
from scripts.evaluate_coordinator_regime_defense import evaluate, simulated
from scripts.evaluate_coordinator_similar_trades import train_neighbors
from scripts.evaluate_hybrid_synthetic_years import window_allocations
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_range_forecast_robustness import SCENARIOS, irregular_moves
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, CONTEXT_TREND_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-joint-filter-audit.json")
AMOUNTS = ("omitted_net_pp", "added_net_pp", "shared_change_pp", "difference_pp")
COUNTS = ("reference_entries", "joint_entries", "omitted_winners", "omitted_losers", "added_entries")


def entry_key(trade):
    return trade["entry_utc"], trade["pair_index"], trade["direction"]


def attribution(reference, candidate, weight):
    base = {entry_key(trade): trade for trade in reference["trade_log"]}
    joint = {entry_key(trade): trade for trade in candidate["trade_log"]}
    if len(base) != len(reference["trade_log"]) or len(joint) != len(candidate["trade_log"]):
        raise ValueError("Duplicate virtual trade identity")
    omitted = [base[key] for key in base.keys()-joint.keys()]
    added = [joint[key] for key in joint.keys()-base.keys()]
    unit = 100*weight/BUDGET
    result = {"reference_entries": len(base), "joint_entries": len(joint),
              "omitted_winners": sum(row["net_cents"] > 0 for row in omitted),
              "omitted_losers": sum(row["net_cents"] <= 0 for row in omitted), "added_entries": len(added),
              "omitted_net_pp": unit*sum(row["net_cents"] for row in omitted),
              "added_net_pp": unit*sum(row["net_cents"] for row in added),
              "shared_change_pp": unit*sum(joint[key]["net_cents"]-base[key]["net_cents"] for key in joint.keys() & base.keys()),
              "difference_pp": unit*(candidate["net_cents"]-reference["net_cents"])}
    reconciled = -result["omitted_net_pp"]+result["added_net_pp"]+result["shared_change_pp"]
    if not isclose(reconciled, result["difference_pp"], abs_tol=1e-9, rel_tol=0):
        raise ValueError("Trade difference attribution does not reconcile")
    return result


def collect(captured, context, ranges, data, trend, breakout, first, last):
    result = replays(context, ranges, data, trend, breakout, first, last, fill_details=True)
    captured.append((result[CONTEXT_TREND_MODE], result["joint_both"]))
    return result


def aggregate(rows):
    return {leg: {key: sum(row[leg][key] for row in rows) for key in (*COUNTS, *AMOUNTS)}
            for leg in ("trend", "breakout")}


def analyze(captured, outcomes, allocations, *, historical=False):
    months = []
    for (reference, joint), allocation, old, new in zip(captured, allocations, outcomes[CONTEXT_TREND_MODE], outcomes["joint_both"], strict=True):
        weights = (allocation["trend_weight"], 1-allocation["trend_weight"])
        row = {"month": old["month"]}
        for leg, left, right, weight in zip(("trend", "breakout"), reference, joint, weights, strict=True):
            row[leg] = attribution(left, right, weight*allocation["invested_share"])
        difference = row["trend"]["difference_pp"]+row["breakout"]["difference_pp"]
        if not isclose(difference, new["return_pct"]-old["return_pct"], abs_tol=1e-9, rel_tol=0):
            raise ValueError("Monthly result difference does not reconcile")
        months.append(row)
    result = aggregate(months)
    if historical:
        years = sorted({row["month"][:4] for row in months})
        return {"all": result, "years": {year: aggregate([row for row in months if row["month"].startswith(year)]) for year in years},
                "months": months}
    return result


def group_results(records):
    groups = defaultdict(list)
    for record in records:
        groups[record["scenario"]].append(record["diagnostic"])
    groups["all"] = [record["diagnostic"] for record in records]
    return {name: aggregate(rows) for name, rows in groups.items()}


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    published = json.loads(PRIMARY_REPORT.read_bytes())
    trainer = partial(train_neighbors, neighbors=20, context=True)
    context = Comparison(pooled=True, reliability_gate=True, trainer=trainer)
    evaluator = partial(evaluate, band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]))
    captured = []
    allocations = published[ADAPTIVE_SHORT_MODE]["monthly"]
    history = evaluator(historical_windows(), allocations, frozen, historical=True,
                        exit_candidates=partial(collect, captured, context, RangeComparison()))
    historical = analyze(captured, history, allocations, historical=True)
    collected = []

    def replay(windows, allocations, frozen):
        trial = Comparison(context.history, initial_audit=context.audit, pooled=True, reliability_gate=True, trainer=trainer)
        capture = []
        results = evaluator(windows, allocations, frozen, exit_candidates=partial(collect, capture, trial, RangeComparison()))
        collected.append(analyze(capture, results, allocations))
        return results

    standard = simulated(frozen, tuple(range(1150101, 1150107)), evaluator=replay)
    standard_records = [{"scenario": run["scenario"], "seed": run["seed"], "diagnostic": diagnostic}
                        for run, diagnostic in zip(standard, collected, strict=True)]
    irregular_records = []
    for index, scenario in enumerate(SCENARIOS):
        for seed in range(1151201+100*index, 1151207+100*index):
            contracts = fictional_contracts(seed=seed, regimes=[(scenario, 0., .0022, 0.)]*12,
                                           generate_moves=partial(irregular_moves, scenario=scenario), warmup_days=45)
            data = study_data(contracts)
            windows = [(data, None, *month) for month in periods(data[0], YEAR)]
            replay(windows, window_allocations(windows, frozen), frozen)
            irregular_records.append({"scenario": scenario, "seed": seed, "diagnostic": collected[-1]})
        print("Completed", scenario, flush=True)
    standard_summary, irregular_summary = group_results(standard_records), group_results(irregular_records)
    save_report({"strategy": CONTEXT_TREND_MODE, "units": "sum of percentage points relative to each month's opening virtual capital",
                 "historical": historical, "standard": standard_summary, "irregular": irregular_summary,
                 "standard_runs": standard_records, "irregular_runs": irregular_records}, REPORT)
    print("history", historical["all"], flush=True)
    print("standard", standard_summary["all"], flush=True)
    print("irregular", irregular_summary["all"], flush=True)


if __name__ == "__main__":
    main()
