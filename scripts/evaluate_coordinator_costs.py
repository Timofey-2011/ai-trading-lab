"""Attribute historical costs and screen entries close to monthly settlement."""

import json
from math import fsum, isclose
from pathlib import Path
from statistics import median

import numpy as np

from lab.intraday_evolution import replay_month
from scripts.audit_coordinator_losses import replay_archives
from scripts.evaluate_adaptive_entries import periods
from scripts.evaluate_aggressive_coordinator import replay as reweight
from scripts.evaluate_channel_breakouts import study_data, targets as breakout_targets
from scripts.evaluate_coordinator_chop import diagnostics
from scripts.evaluate_coordinator_netting import BASELINE, CHANNEL_RULE, MODES, ORIGINAL, PRIMARY, Rule, exit_masks, targets
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import FUTURES, STRESS
from scripts.evaluate_synthetic_bear_year import REGIMES, REPORT as BEAR_REPORT, bear_moves
from scripts.evaluate_synthetic_year import REPORT as MIXED_REPORT, YEAR, fictional_contracts, full_months
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/coordinator-costs.json")
BREAKOUT_ENTRY_CUTOFF_HOURS = 24
PRIMARY_MODE = f"breakout_{BREAKOUT_ENTRY_CUTOFF_HOURS}h"
HOURS = (6, 12, 24, 48)
CASES = {"normal": FUTURES, "stress": STRESS}
COMPONENTS = ("fee_cents", "spread_cents", "slippage_cents", "funding_pnl_cents")
LABELS = {"control": (0, 0), **{f"{part}_{h}h": budgets
          for h in HOURS for part, budgets in (("trend", (h, 0)), ("breakout", (0, h)), ("both", (h, h)))}}


def no_late_entries(signals, start, stop, hours):
    """Keep positions open before the cutoff until their ordinary exit."""
    first = max(start-1, stop-hours-1)
    held = signals[first-1] if first > start-1 else np.zeros(signals.shape[1], dtype=signals.dtype)
    tail = signals[first:stop-1]
    open_from_before = np.logical_and.accumulate(tail == held, axis=0)
    limited = signals.copy()
    limited[first:stop-1] = np.where(open_from_before, tail, 0)
    return limited


def cost_breakdown(result, costs):
    spread = costs.spread_bps/20_000
    slippage = costs.slippage_bps/10_000
    turnover = fsum(t["quantity"]*(t["entry_reference"]+t["exit_reference"]) for t in result["trade_log"])
    execution_total = fsum(t["cost_cents"] for t in result["trade_log"])
    funding = fsum(t["funding_cents"] for t in result["trade_log"])
    price = fsum(t["price_pnl_cents"] for t in result["trade_log"])
    if not isclose(price+funding-execution_total, result["net_cents"], abs_tol=1e-8):
        raise ValueError("Trade ledger does not reconcile")
    return {
        "fee_cents": execution_total-turnover*(spread+slippage),
        "spread_cents": turnover*spread, "slippage_cents": turnover*slippage,
        "funding_pnl_cents": funding,
    }


def replay(archives, windows, frozen, baseline, cases, labels):
    control = {case: {row["month"]: row for row in baseline[case]} for case in cases}
    out = {case: {} for case in cases}
    trend_hours = {a for a, _ in labels.values()}
    breakout_hours = {b for _, b in labels.values()}
    for contracts, years in archives:
        market, closes, bands, btc_trend = study_data(contracts)
        guard, cadence = exit_masks(market, closes, bands, frozen)["shock_weak_fast_6h"]
        for year, first, last in years:
            for month, start, stop in windows(market, year, first, last):
                trend = targets(market.trends[frozen.fast_hours], market.trends[168], start, stop, frozen,
                                exit_guard=guard, exit_review_hours=cadence)
                breakout = breakout_targets(closes, bands, btc_trend, start, stop, CHANNEL_RULE,
                                            **MODES["short_fast_break_1pct"])
                trend_versions = {h: no_late_entries(trend, start, stop, h) if h else trend for h in sorted(trend_hours)}
                break_versions = {h: no_late_entries(breakout, start, stop, h) if h else breakout
                                  for h in sorted(breakout_hours)}
                for case, costs in cases.items():
                    base_row = control[case][month]
                    weight = base_row["trend_weight"]

                    def run(versions):
                        outcomes = {}
                        for hours, signals in versions.items():
                            result = replay_month(market, signals, start, stop, 1, costs, BUDGET,
                                                  forced_close=True, margin_share=1, vol_target=.025,
                                                  fill_details=True)
                            outcomes[hours] = {**result, **cost_breakdown(result, costs)}
                        return outcomes

                    trend_results, break_results = run(trend_versions), run(break_versions)
                    for label, (a, b) in labels.items():
                        left, right = trend_results[a], break_results[b]
                        value = weight*left["return_pct"]+(1-weight)*right["return_pct"]
                        if label == "control" and not isclose(value, base_row["return_pct"], abs_tol=1e-10):
                            raise ValueError(f"Unmatched control {case} {month}")
                        row = {"month": month, "return_pct": value, "trades": left["trades"]+right["trades"],
                               "trend_weight": weight, "trend_contribution_pp": weight*left["return_pct"],
                               "breakout_contribution_pp": (1-weight)*right["return_pct"],
                               "trend_trades": left["trades"], "breakout_trades": right["trades"],
                               "trend_costs_cents": {key: weight*left[key] for key in COMPONENTS},
                               "breakout_costs_cents": {key: (1-weight)*right[key] for key in COMPONENTS}}
                        row.update({key: weight*left[key]+(1-weight)*right[key] for key in COMPONENTS})
                        out[case].setdefault(label, []).append(row)
    return out


def summary(rows):
    totals = {key: fsum(r[key] for r in rows) for key in COMPONENTS}
    return {**diagnostics(rows), **totals,
            "execution_cost_cents": fsum(totals[k] for k in COMPONENTS if k != "funding_pnl_cents"),
            **{name+"_costs_cents": {key: fsum(r[name+"_costs_cents"][key] for r in rows) for key in COMPONENTS}
               for name in ("trend", "breakout")}}


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    base = json.loads(BASELINE.read_text(encoding="utf-8"))["primary"]["monthly"]
    baseline = {case: base[case][PRIMARY] for case in CASES}
    data = {}
    for case, variants in replay(replay_archives(), periods, frozen, baseline, CASES, LABELS).items():
        data[case] = {}
        for name, rows in variants.items():
            groups = {"full": rows, "2022": [r for r in rows if r["month"].startswith("2022-")],
                      "recent": [r for r in rows if r["month"] >= "2025-01"]}
            results = {label: summary(group) for label, group in groups.items()}
            data[case][name] = {"summary": results, "monthly": rows}
            print(case, name, *(round(results[label]["compounded_pct"], 2) for label in groups),
                  results["full"]["trades"], round(results["full"]["execution_cost_cents"]/100, 2))
    stress_labels = {name: LABELS[name] for name in ("control", "breakout_24h", "both_24h", "both_48h")}
    mixed_baseline = json.loads(MIXED_REPORT.read_text(encoding="utf-8"))["cases"]["stress"]["monthly"]
    mixed = replay(((fictional_contracts(), [(YEAR, 1, 12)]),), full_months, frozen,
                   {"stress": mixed_baseline}, {"stress": STRESS},
                   {name: LABELS[name] for name in ("control", PRIMARY_MODE)})
    data["synthetic_mixed"] = {name: {"summary": summary(rows), "monthly": rows}
                               for name, rows in mixed["stress"].items()}
    comparisons = {name: [] for name in stress_labels}
    weighted_bear = {limit: [] for limit in (.60, .70, .75, .85)}
    for run in json.loads(BEAR_REPORT.read_text(encoding="utf-8"))["runs"]:
        contracts = fictional_contracts(seed=run["seed"], regimes=REGIMES, generate_moves=bear_moves)
        input_rows = {"stress": run["cases"]["stress"]["monthly"]}
        simulation = replay(((contracts, [(YEAR, 1, 12)]),), full_months, frozen, input_rows, {"stress": STRESS},
                            stress_labels)
        for name, rows in simulation["stress"].items():
            comparisons[name].append({"seed": run["seed"], **summary(rows)})
        for limit in weighted_bear:
            weighted_bear[limit].append(diagnostics(reweight(simulation["stress"][PRIMARY_MODE], limit, False)))
    data["synthetic_bear"] = {name: {
        "median_pct": median(r["compounded_pct"] for r in results),
        "worst_pct": min(r["compounded_pct"] for r in results),
        "negative_years": sum(r["compounded_pct"] < 0 for r in results), "runs": results,
    } for name, results in comparisons.items()}
    for name, result in data["synthetic_bear"].items():
        print("bear", name, round(result["median_pct"], 2), round(result["worst_pct"], 2), result["negative_years"])
    data["strategy_status"] = {"primary_mode": PRIMARY_MODE, "cost_case": "stress",
                               "breakout_entry_cutoff_hours": BREAKOUT_ENTRY_CUTOFF_HOURS,
                               "coordinator_tilt_pct": 60}
    data["allocation_comparison"] = {}
    for limit, outcomes in weighted_bear.items():
        label = f"{limit:.0%}"
        bear_returns = [r["compounded_pct"] for r in outcomes]
        data["allocation_comparison"][label] = {
            "synthetic_bear": {"median_pct": median(bear_returns), "worst_pct": min(bear_returns),
                               "negative_years": sum(r < 0 for r in bear_returns)},
        }
        for case in CASES:
            rows = reweight(data[case][PRIMARY_MODE]["monthly"], limit, False)
            data["allocation_comparison"][label][case] = {
                "full": diagnostics(rows), "2022": diagnostics([r for r in rows if r["month"].startswith("2022-")]),
                "recent": diagnostics([r for r in rows if r["month"] >= "2025-01"]),
            }
    save_report(data, REPORT)


if __name__ == "__main__":
    main()
