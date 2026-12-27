"""Audit the published virtual analogue model's coverage and shadow outcomes."""

import argparse
import json
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np

from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_calibrated_forecast import BASE, Comparison
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import evaluate, simulated
from scripts.evaluate_coordinator_similar_trades import train_neighbors
from scripts.evaluate_hybrid_synthetic_years import window_allocations
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_range_forecast_robustness import SCENARIOS, irregular_moves
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import (
    ADAPTIVE_SHORT_MODE, NEIGHBORS_MODE, NEIGHBORS_FILTER, BOTH_NEIGHBORS_MODE, BOTH_NEIGHBORS_FILTER,
    REPORT as PRIMARY_REPORT,
)


REPORT = Path(".local/coordinator-primary-forecast-audit.json")
CUTOFF = 1735689600
STANDARD_SEEDS = tuple(range(1118101, 1118107))
IRREGULAR_SEEDS = tuple(range(1119201, 1119207))


def trade_key(leg, trade):
    return leg, trade["entry_utc"], trade["pair_index"]


def collect(captured, model, data, trend, breakout, first, last, *, rule=NEIGHBORS_FILTER):
    replay = model.replays(data, trend, breakout, first, last, selected=(rule,))
    for index, leg in enumerate(("trend", "breakout")):
        candidate = {trade_key(leg, row) for row in replay[rule][index]["trade_log"]}
        reference = replay[BASE][index]["trade_log"]
        for row in reference:
            key = trade_key(leg, row)
            notional = row["entry_reference"]*row["quantity"]
            captured.append({"leg": leg, "utc": row["entry_utc"], "pair_index": row["pair_index"],
                             "skipped": key not in candidate, "win": row["net_cents"] > 0,
                             "adverse_direction": row["price_pnl_cents"] <= 0,
                             "net_pct": 100*row["net_cents"]/notional if notional else 0.})
    return replay


def metrics(audit, trades, cutoff):
    lookup = {(row["leg"], row["utc"], row["pair_index"]): row for row in audit if row["utc"] >= cutoff}
    result = {}
    for leg in ("trend", "breakout"):
        rows = [r for r in trades if r["leg"] == leg and r["utc"] >= cutoff]
        seen = [lookup[(r["leg"], r["utc"], r["pair_index"])] for r in rows
                if (r["leg"], r["utc"], r["pair_index"]) in lookup]
        enabled = [r for r in seen if r["filter_enabled"]]
        skipped = [r for r in rows if r["skipped"]]
        result[leg] = {"shadow_entries": len(rows), "predictions": len(seen), "trust_enabled": len(enabled),
                       "skipped": len(skipped), "skipped_winners": sum(r["win"] for r in skipped),
                       "skipped_losers": sum(not r["win"] for r in skipped),
                       "adverse_direction": sum(r["adverse_direction"] for r in rows),
                       "brier_sum": sum((r["probability"]-r["win"])**2 for r in seen),
                       "baseline_brier_sum": sum((r["baseline_probability"]-r["win"])**2 for r in seen)}
    return result


def aggregate(records):
    output = {}
    for leg in ("trend", "breakout"):
        rows = [record[leg] for record in records]
        totals = {key: sum(row[key] for row in rows) for key in rows[0]}
        count = totals["predictions"]
        totals["brier"] = totals["brier_sum"]/count if count else None
        totals["baseline_brier"] = totals["baseline_brier_sum"]/count if count else None
        output[leg] = totals
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--both", action="store_true", help="Audit the both-role mode on the new scenario group.")
    args = parser.parse_args()
    mode = BOTH_NEIGHBORS_MODE if args.both else NEIGHBORS_MODE
    rule = BOTH_NEIGHBORS_FILTER if args.both else NEIGHBORS_FILTER
    standard_seeds = tuple(range(1122101, 1122107)) if args.both else STANDARD_SEEDS
    irregular_seeds = tuple(range(1123201, 1123207)) if args.both else IRREGULAR_SEEDS
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    published = json.loads(PRIMARY_REPORT.read_bytes())
    allocations = published[ADAPTIVE_SHORT_MODE]["monthly"]
    evaluator = partial(evaluate, band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]))
    trained = Comparison(pooled=True, reliability_gate=True, trainer=partial(train_neighbors, neighbors=20))
    history = []
    historical = evaluator(historical_windows(), allocations, frozen, historical=True,
                           exit_candidates=partial(collect, history, trained, rule=rule))
    expected = published[mode]["monthly"]
    if not np.allclose([r["return_pct"] for r in historical[rule]], [r["return_pct"] for r in expected], atol=1e-9, rtol=0):
        raise ValueError("Published primary differs from audit replay")
    history_metrics = aggregate([metrics(trained.audit, history, CUTOFF)])
    standard_records = []

    def replay(windows, allocations, frozen):
        model = Comparison(trained.history, initial_audit=trained.audit, pooled=True, reliability_gate=True, trainer=trained.trainer)
        entries = []
        result = evaluator(windows, allocations, frozen, exit_candidates=partial(collect, entries, model, rule=rule))
        start = min(row["utc"] for row in entries)
        standard_records.append(metrics(model.audit, entries, start))
        return result

    standard_runs = simulated(frozen, standard_seeds, evaluator=replay)
    standard_groups = defaultdict(list)
    for run, record in zip(standard_runs, standard_records, strict=True):
        standard_groups[run["scenario"]].append(record)
    irregular_groups = defaultdict(list)
    for index, scenario in enumerate(SCENARIOS):
        for seed in irregular_seeds:
            contracts = fictional_contracts(seed=seed+100*index, regimes=[(scenario, 0., .0022, 0.)]*12,
                                           generate_moves=partial(irregular_moves, scenario=scenario), warmup_days=45)
            data = study_data(contracts)
            windows = [(data, None, *month) for month in periods(data[0], YEAR)]
            model = Comparison(trained.history, initial_audit=trained.audit, pooled=True, reliability_gate=True, trainer=trained.trainer)
            entries = []
            evaluator(windows, window_allocations(windows, frozen), frozen, exit_candidates=partial(collect, entries, model, rule=rule))
            irregular_groups[scenario].append(metrics(model.audit, entries, min(row["utc"] for row in entries)))
        print("Completed", scenario, flush=True)
    standard = {name: aggregate(records) for name, records in {**standard_groups, "all": standard_records}.items()}
    irregular = {name: aggregate(records) for name, records in {**irregular_groups,
                 "all": [record for group in irregular_groups.values() for record in group]}.items()}
    report_path = Path(".local/coordinator-primary-forecast-audit-both.json") if args.both else REPORT
    save_report({"strategy": mode, "historical_later": history_metrics, "standard": standard,
                 "irregular": irregular}, report_path)
    print("history", history_metrics, flush=True)
    print("standard", standard["all"], flush=True)
    print("irregular", irregular["all"], flush=True)


if __name__ == "__main__":
    main()
