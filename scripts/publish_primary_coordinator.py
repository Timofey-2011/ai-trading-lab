"""Publish the frozen hybrid to the local simulator and paper exchange."""

import json
from pathlib import Path

from scripts.evaluate_coordinator_chop import diagnostics
from scripts.evaluate_coordinator_hybrid import REFINEMENT, REFINEMENT_REPORT
from scripts.evaluate_hybrid_signal_losses import ADAPTIVE_REPORT, HALF_PERCENT
from scripts.evaluate_primary_allocation import PRIMARY_MODE, REPORT as ALLOCATION_REPORT
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/coordinator-primary.json")
MODE = "coordinator_defensive"
PREVIOUS_MODE = "coordinator_filtered_90h"
ACTIVE_MODE = "coordinator_filtered_trend"
ADAPTIVE_SHORT_MODE = "coordinator_adaptive_short"
RANGE_FILTER_MODE = "coordinator_range_filter"
RANGE_FILTER_RULE = "both_veto"
NEIGHBORS_MODE = "coordinator_similar_trades"
NEIGHBORS_FILTER = "trend_probability_10pct"
BOTH_NEIGHBORS_MODE = "coordinator_similar_trades_both"
BOTH_NEIGHBORS_FILTER = "both_probability_10pct"
CONTEXT_MODE = "coordinator_similar_trades_context"
CONTEXT_TREND_MODE = "coordinator_similar_trades_context_trend"
JOINT_TREND_MODE = "coordinator_context_range_trend"
AUXILIARY_MODE = "coordinator_auxiliary_breakout"
COMPARISON = JOINT_TREND_MODE


def combine_months(rows, allocations):
    monthly = []
    for result, allocation in zip(rows, allocations, strict=True):
        if result["month"] != allocation["month"]:
            raise ValueError(f"Allocation history is out of sync in {result['month']}")
        monthly.append({**result, "trend_weight": allocation["trend_weight"], "invested_share": allocation["invested_share"]})
    years = sorted({row["month"][:4] for row in monthly})
    return {"months": len(monthly), "full": diagnostics(monthly),
            "years": {year: diagnostics([row for row in monthly if row["month"].startswith(year)]) for year in years},
            "monthly": monthly}


def main():
    from math import isclose
    from functools import partial
    from scripts.evaluate_coordinator_adaptive_short_exit import REPORT as SHORT_REPORT, SETTINGS, compare, exit_bands
    from scripts.evaluate_coordinator_entry_quality import historical_windows
    from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
    from scripts.evaluate_coordinator_range_combination import REPORT as RANGE_REPORT, Comparison
    from scripts.evaluate_coordinator_calibrated_forecast import Comparison as ForecastComparison
    from scripts.evaluate_coordinator_context_range_combination import replays as joint_replays
    from scripts.evaluate_coordinator_auxiliary import AuxiliaryComparison, replays as auxiliary_replays
    from scripts.audit_coordinator_flow_direction import portfolio_diagnostic
    from scripts.evaluate_coordinator_similar_trades import train_neighbors
    from scripts.evaluate_coordinator_regime_defense import evaluate
    from scripts.evaluate_defensive_90h_drawdown import FILTERED_90H, RETURN_REPORT
    from scripts.evaluate_filtered_trend_forecast import BEST_RULE, REPORT as FORECAST_REPORT

    allocations = json.loads(ALLOCATION_REPORT.read_text(encoding="utf-8"))
    reference = allocations[PRIMARY_MODE]["monthly"]
    refinement = json.loads(REFINEMENT_REPORT.read_text(encoding="utf-8"))
    adaptive = json.loads(ADAPTIVE_REPORT.read_text(encoding="utf-8"))
    primary = combine_months(adaptive["monthly"][HALF_PERCENT], reference)
    comparison = combine_months(refinement["monthly"][REFINEMENT], reference)
    comparison["synthetic_bear"] = refinement["synthetic_bear"][REFINEMENT]
    filtered = json.loads(RETURN_REPORT.read_text(encoding="utf-8"))
    previous = combine_months(({key: row[key] for key in ("month", "return_pct", "trades")}
                               for row in filtered["historical_monthly"][FILTERED_90H]), reference)
    forecast = json.loads(FORECAST_REPORT.read_text(encoding="utf-8"))
    active = combine_months(forecast["monthly"][BEST_RULE], reference)
    rule = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    windows = list(historical_windows())
    short_rows = compare(windows, active["monthly"], rule, selected=("adaptive_slow",),
                         historical=True)["adaptive_slow"]
    new_primary = combine_months(({key: row[key] for key in ("month", "return_pct", "trades")}
                                  for row in short_rows), reference)
    if SHORT_REPORT.is_file():
        expected = json.loads(SHORT_REPORT.read_text(encoding="utf-8"))["historical"]["adaptive_slow"]["full"]
        if not isclose(new_primary["full"]["compounded_pct"], expected["compounded_pct"], abs_tol=1e-9):
            raise ValueError("Adaptive short report differs from the publication replay")
    filtered_rows = evaluate(windows, new_primary["monthly"], rule, historical=True,
                             band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]),
                             exit_candidates=partial(Comparison().replays, selected=(RANGE_FILTER_RULE,)))
    range_primary = combine_months(({key: row[key] for key in ("month", "return_pct", "trades")}
                                    for row in filtered_rows[RANGE_FILTER_RULE]), reference)
    if RANGE_REPORT.is_file():
        expected = json.loads(RANGE_REPORT.read_bytes())["history"][RANGE_FILTER_RULE]["full"]
        if not isclose(range_primary["full"]["compounded_pct"], expected["compounded_pct"], abs_tol=1e-9):
            raise ValueError("Range filter report differs from the publication replay")
    neighbor_model = ForecastComparison(pooled=True, reliability_gate=True, trainer=partial(train_neighbors, neighbors=20))
    neighbor_rows = evaluate(windows, new_primary["monthly"], rule, historical=True,
                             band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]),
                             exit_candidates=partial(neighbor_model.replays, selected=(NEIGHBORS_FILTER, BOTH_NEIGHBORS_FILTER)))
    neighbor_primary = combine_months(({key: row[key] for key in ("month", "return_pct", "trades")}
                                       for row in neighbor_rows[NEIGHBORS_FILTER]), reference)
    both_primary = combine_months(({key: row[key] for key in ("month", "return_pct", "trades")}
                                  for row in neighbor_rows[BOTH_NEIGHBORS_FILTER]), reference)
    context_model = ForecastComparison(pooled=True, reliability_gate=True, trainer=partial(train_neighbors, neighbors=20, context=True))
    context_rows = evaluate(windows, new_primary["monthly"], rule, historical=True,
                            band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]),
                            exit_candidates=partial(context_model.replays, selected=(BOTH_NEIGHBORS_FILTER, NEIGHBORS_FILTER)))
    context_primary = combine_months(({key: row[key] for key in ("month", "return_pct", "trades")}
                                     for row in context_rows[BOTH_NEIGHBORS_FILTER]), reference)
    context_trend = combine_months(({key: row[key] for key in ("month", "return_pct", "trades")}
                                   for row in context_rows[NEIGHBORS_FILTER]), reference)
    joint_context = ForecastComparison(pooled=True, reliability_gate=True, trainer=partial(train_neighbors, neighbors=20, context=True))
    joint_rows = evaluate(windows, new_primary["monthly"], rule, historical=True,
                          band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]),
                          exit_candidates=partial(joint_replays, joint_context, Comparison(), trend_study=True))
    joint_trend = combine_months(({key: row[key] for key in ("month", "return_pct", "trades")}
                                  for row in joint_rows["joint_trend"]), reference)
    joint_report = Path(".local/coordinator-context-range-role-study-fresh.json")
    if joint_report.is_file():
        expected = json.loads(joint_report.read_bytes())["history"]["joint_trend"]["full"]["compounded_pct"]
        if not isclose(joint_trend["full"]["compounded_pct"], expected, abs_tol=1e-9):
            raise ValueError("Joint trend report differs from the publication replay")
    auxiliary_context = ForecastComparison(pooled=True, reliability_gate=True, trainer=partial(train_neighbors, neighbors=20, context=True))
    auxiliary_rows = evaluate(windows, new_primary["monthly"], rule, historical=True,
                              band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]),
                              exit_candidates=partial(auxiliary_replays, auxiliary_context, Comparison(), AuxiliaryComparison()))
    auxiliary_primary = combine_months(({key: row[key] for key in ("month", "return_pct", "trades")}
                                       for row in auxiliary_rows[AUXILIARY_MODE]), reference)
    auxiliary_report = Path('.local/coordinator-auxiliary-portfolio-impact.json')
    if auxiliary_report.is_file():
        expected = json.loads(auxiliary_report.read_bytes())['archive']['auxiliary_20pct']['compounded_pct']
        if not isclose(auxiliary_primary['full']['compounded_pct'], expected, abs_tol=1e-9):
            raise ValueError('Auxiliary candidate differs from the publication replay')
    settings = {**allocations["primary_allocation"], "mode": AUXILIARY_MODE, "comparison": COMPARISON,
                "label": "Координатор · дополнительная оценка пробойного агента (кандидат B)"}
    flow_diagnostic = portfolio_diagnostic(windows, new_primary['monthly'], rule, joint_trend['full']['compounded_pct'])
    save_report({"primary_allocation": settings, AUXILIARY_MODE: auxiliary_primary, JOINT_TREND_MODE: joint_trend, CONTEXT_TREND_MODE: context_trend, CONTEXT_MODE: context_primary, BOTH_NEIGHBORS_MODE: both_primary, NEIGHBORS_MODE: neighbor_primary,
                 RANGE_FILTER_MODE: range_primary, ADAPTIVE_SHORT_MODE: new_primary,
                 ACTIVE_MODE: active, MODE: primary,
                 PREVIOUS_MODE: previous, "coordinator_hybrid": comparison,
                 'forecast_diagnostics': {'trend_hourly_flow': flow_diagnostic}}, REPORT)
    print(REPORT, round(auxiliary_primary["full"]["compounded_pct"], 2))


if __name__ == "__main__":
    main()
