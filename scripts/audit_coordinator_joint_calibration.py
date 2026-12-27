"""Evaluate probability calibration of the published virtual trend forecast."""

import argparse
import json
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np

from scripts.audit_coordinator_forecast_quality import quality
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_calibrated_forecast import Comparison, recent_completed_forecasts
from scripts.evaluate_coordinator_context_range_combination import replays
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_online_calibration import adaptive_weight
from scripts.evaluate_coordinator_range_combination import Comparison as RangeComparison
from scripts.evaluate_coordinator_regime_defense import evaluate, simulated
from scripts.evaluate_coordinator_similar_trades import train_neighbors
from scripts.evaluate_hybrid_synthetic_years import window_allocations
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_primary_synthetic_years import moves as trending_moves
from scripts.evaluate_range_forecast_robustness import SCENARIOS, irregular_moves
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, JOINT_TREND_MODE, REPORT as PRIMARY_REPORT


METHODS = ("baseline", "raw", "recent", "half", "adaptive", "fast", "residual")
CUTOFF = 1735689600
TRANSITIONS = {"rise_to_range": (.035, 0.), "range_to_rise": (0., .035),
               "fall_to_range": (-.035, 0.), "range_to_fall": (0., -.035)}


def transition_moves(rng, hours, month, drift, noise):
    if drift == 0:
        return irregular_moves(rng, hours, month, drift, noise, scenario="shifting_range")
    return trending_moves(rng, hours, month, drift, noise, scenario="uptrend" if drift > 0 else "bear_market",
                          relative=(0., 0.))


def transition_phases(records):
    # July is the switch in each synthetic year. Phase labels are diagnostic only.
    from datetime import UTC, datetime
    result = {"before": [], "early_after": [], "late_after": []}
    for row in records:
        month = datetime.fromtimestamp(row["forecast_utc"], UTC).month
        phase = "before" if month <= 6 else "early_after" if month <= 9 else "late_after"
        result[phase].append(row)
    return {phase: errors(rows) for phase, rows in result.items()}


def collect(records, model, ranges, data, trend, breakout, first, last):
    before = len(model.audit)
    result = replays(model, ranges, data, trend, breakout, first, last, trend_study=True)
    records.extend({**row, "forecast_utc": int(data[0].times[first])} for row in model.audit[before:])
    return result


def recalibrate(records, initial=()):
    """Use only forecasts whose outcomes had completed before the monthly model fit."""
    months = defaultdict(list)
    for row in records:
        months[row["forecast_utc"]].append(row)
    log = list(initial)
    for now, entries in sorted(months.items()):
        batch = []
        for leg in ("trend", "breakout"):
            past = recent_completed_forecasts(log, leg, now)
            weight = adaptive_weight(log, leg, now)
            ages = np.asarray([(now-r["exit_utc"])/86400 for r in past])
            weights = np.exp2(-ages/30)
            outcomes = np.asarray([r["win"] for r in past])
            prior_predictions = np.asarray([r["raw"] for r in past])
            mass = weights.sum()
            for row in entries:
                if row["leg"] != leg:
                    continue
                baseline, raw = row["baseline_probability"], row["probability"]
                recent = (sum(r["win"] for r in past)+30*baseline)/(len(past)+30)
                fast = float((np.dot(weights, outcomes)+10*baseline)/(mass+10))
                residual = float(np.clip(raw+np.dot(weights, outcomes-prior_predictions)/(mass+10), 0., 1.))
                batch.append({**row, "baseline": baseline, "raw": raw, "recent": recent,
                              "half": (recent+raw)/2, "adaptive": recent+weight*(raw-recent),
                              "fast": fast, "residual": residual, "model_weight": weight})
        log.extend(batch)
    return log[len(initial):]


def historical_quality(records):
    return {leg: {method: quality([{**row, "probability": row[method]} for row in records
                                   if row["leg"] == leg and row["utc"] >= CUTOFF])
                  for method in METHODS} for leg in ("trend", "breakout")}


def errors(records):
    result = {}
    for leg in ("trend", "breakout"):
        rows = [r for r in records if r["leg"] == leg]
        outcome = np.asarray([r["win"] for r in rows])
        result[leg] = {"count": len(rows), "wins": int(outcome.sum()), "methods": {}}
        for method in METHODS:
            prediction = np.asarray([r[method] for r in rows])
            clipped = np.clip(prediction, 1e-8, 1-1e-8)
            result[leg]["methods"][method] = {
                "squared_error": float(np.sum((prediction-outcome)**2)),
                "log_loss": float(-np.sum(np.where(outcome, np.log(clipped), np.log1p(-clipped)))),
                "prediction_sum": float(prediction.sum()),
            }
    return result


def group_quality(runs):
    groups = {"all": runs}
    for scenario in sorted({run["scenario"] for run in runs}):
        groups[scenario] = [run for run in runs if run["scenario"] == scenario]
    result = {}
    for name, group in groups.items():
        result[name] = {}
        for leg in ("trend", "breakout"):
            samples = [run["errors"][leg] for run in group]
            count = sum(row["count"] for row in samples)
            if not count:
                continue
            rates = {"count": count, "years": len(group), "win_rate": sum(r["wins"] for r in samples)/count}
            for method in METHODS:
                rates[method] = {"brier": sum(r["methods"][method]["squared_error"] for r in samples)/count,
                                 "log_loss": sum(r["methods"][method]["log_loss"] for r in samples)/count,
                                 "mean_probability": sum(r["methods"][method]["prediction_sum"] for r in samples)/count,
                                 "better_than_raw_years": sum(r["methods"][method]["squared_error"] <
                                                              r["methods"]["raw"]["squared_error"] for r in samples)}
            result[name][leg] = rates
    return result


def paired_intervals(runs, *, trials=5000):
    groups = defaultdict(list)
    for run in runs:
        groups[run["scenario"]].append(run["errors"])
    rng = np.random.default_rng(1172301)
    result = {}
    for leg in ("trend", "breakout"):
        result[leg] = {}
        for method in METHODS:
            differences = []
            counts = []
            for group in groups.values():
                rows = [row[leg] for row in group]
                selections = rng.integers(len(rows), size=(trials, len(rows)))
                delta = np.asarray([r["methods"][method]["squared_error"]-r["methods"]["raw"]["squared_error"] for r in rows])
                count = np.asarray([r["count"] for r in rows])
                differences.append(delta[selections].sum(axis=1))
                counts.append(count[selections].sum(axis=1))
            totals = np.sum(counts, axis=0)
            samples = np.sum(differences, axis=0)[totals > 0]/totals[totals > 0]
            if len(samples):
                result[leg][method] = np.quantile(samples, [.025, .975]).tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Use the second independent group of virtual years.")
    parser.add_argument("--transitions", action="store_true", help="Audit six-month transitions on new artificial trajectories.")
    parser.add_argument("--fast-study", action="store_true", help="Use new trajectories for the faster calibration comparison.")
    args = parser.parse_args()
    published = json.loads(PRIMARY_REPORT.read_bytes())
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    trainer = partial(train_neighbors, neighbors=20, context=True)
    model = Comparison(pooled=True, reliability_gate=True, trainer=trainer)
    evaluator = partial(evaluate, band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]))
    records = []
    outcomes = evaluator(historical_windows(), published[ADAPTIVE_SHORT_MODE]["monthly"], frozen,
                         historical=True, exit_candidates=partial(collect, records, model, RangeComparison()))
    if not np.allclose([r["return_pct"] for r in outcomes["joint_trend"]],
                       [r["return_pct"] for r in published[JOINT_TREND_MODE]["monthly"]], atol=1e-9, rtol=0):
        raise ValueError("Published virtual strategy differs from diagnostic replay")
    calibrated = recalibrate(records)
    if args.transitions or args.fast_study:
        runs = []
        start = 1182101 if args.fresh else 1181101
        if args.fast_study:
            start = 1184101 if args.fresh else 1183101
        for index, (scenario, (before, after)) in enumerate(TRANSITIONS.items()):
            regimes = [(scenario, drift/730, .0022, 0.) for drift in (before, after) for _ in range(6)]
            for seed in range(start+index*100, start+index*100+6):
                contracts = fictional_contracts(seed=seed, regimes=regimes, generate_moves=transition_moves, warmup_days=45)
                data = study_data(contracts)
                windows = [(data, None, *month) for month in periods(data[0], YEAR)]
                trial = Comparison(model.history, initial_audit=model.audit, pooled=True, reliability_gate=True, trainer=trainer)
                audit = []
                evaluator(windows, window_allocations(windows, frozen), frozen,
                          exit_candidates=partial(collect, audit, trial, RangeComparison()))
                runs.append({"scenario": scenario, "seed": seed, "phases": transition_phases(recalibrate(audit, initial=calibrated))})
            print("Completed", scenario, flush=True)
        phases = {}
        for phase in ("before", "early_after", "late_after"):
            trials = [{**run, "errors": run["phases"][phase]} for run in runs]
            phases[phase] = {"quality": group_quality(trials), "paired_brier_difference_95": paired_intervals(trials)}
        path = Path(".local/coordinator-joint-transitions-fresh.json" if args.fresh else ".local/coordinator-joint-transitions.json")
        if args.fast_study:
            path = Path(".local/coordinator-joint-fast-fresh.json" if args.fresh else ".local/coordinator-joint-fast.json")
        save_report({"strategy": JOINT_TREND_MODE, "purpose": "shadow calibration under synthetic regime transitions",
                     "phases": phases, "runs": runs}, path)
        return
    standard_first = 1174501 if args.fresh else 1172501
    irregular_first = 1175601 if args.fresh else 1173601
    collected = []

    def replay(windows, allocations, frozen):
        trial = Comparison(model.history, initial_audit=model.audit, pooled=True, reliability_gate=True, trainer=trainer)
        audit = []
        results = evaluator(windows, allocations, frozen, exit_candidates=partial(collect, audit, trial, RangeComparison()))
        collected.append(errors(recalibrate(audit, initial=calibrated)))
        return {JOINT_TREND_MODE: results["joint_trend"]}

    standard_runs = simulated(frozen, tuple(range(standard_first, standard_first+4)), evaluator=replay)
    for run, diagnostic in zip(standard_runs, collected, strict=True):
        run["errors"] = diagnostic
    irregular_runs = []
    for index, scenario in enumerate(SCENARIOS):
        for seed in range(irregular_first+100*index, irregular_first+100*index+4):
            contracts = fictional_contracts(seed=seed, regimes=[(scenario, 0., .0022, 0.)]*12,
                                           generate_moves=partial(irregular_moves, scenario=scenario), warmup_days=45)
            data = study_data(contracts)
            windows = [(data, None, *month) for month in periods(data[0], YEAR)]
            replay(windows, window_allocations(windows, frozen), frozen)
            irregular_runs.append({"scenario": scenario, "seed": seed, "errors": collected[-1]})
        print("Completed", scenario, flush=True)
    historical = historical_quality(calibrated)
    standard, irregular = group_quality(standard_runs), group_quality(irregular_runs)
    path = Path(".local/coordinator-joint-calibration-fresh.json" if args.fresh else ".local/coordinator-joint-calibration.json")
    save_report({"strategy": JOINT_TREND_MODE, "purpose": "shadow probability calibration, no execution changes",
                 "historical": historical, "standard": standard, "irregular": irregular,
                 "paired_brier_difference_95": {"standard": paired_intervals(standard_runs),
                                                "irregular": paired_intervals(irregular_runs)},
                 "standard_runs": standard_runs, "irregular_runs": irregular_runs}, path)
    for leg in ("trend", "breakout"):
        for name, group in (("history", historical), ("standard", standard["all"]), ("irregular", irregular["all"])):
            print(leg, name, {method: round(group[leg][method]["brier"], 5) for method in METHODS}, flush=True)


if __name__ == "__main__":
    main()
