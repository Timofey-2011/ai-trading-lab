"""Reprice the frozen coordinator's simultaneous virtual fills after netting."""

import json
from collections import defaultdict
from math import fsum, isclose
from pathlib import Path

from lab.intraday_evolution import replay_month
from scripts.audit_coordinator_losses import replay_archives
from scripts.evaluate_adaptive_entries import periods
from scripts.evaluate_channel_breakouts import study_data, targets as breakout_targets
from scripts.evaluate_coordinator_chop import diagnostics
from scripts.evaluate_failed_breakout_reentry import CHANNEL_RULE, MODES
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import STRESS
from scripts.evaluate_synthetic_year import PRIMARY
from scripts.evaluate_trend_exit_guard import ORIGINAL, REPORT as BASELINE, Rule, exit_masks, targets
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/coordinator-netting.json")


def execution_cost(quantity, price, costs):
    fee, edge = float(costs.fee_rate), float(costs.edge)
    return abs(quantity)*price*(edge+fee*(1+edge if quantity > 0 else 1-edge))


def settle_fills(legs, costs):
    """Aggregate signed changes at the same coin, timestamp, and opening quote."""
    at_open = defaultdict(list)
    forced = []
    reported_costs = []
    for share, replay in legs:
        for trade in replay["trade_log"]:
            signed = share*trade["quantity"]*trade["direction"]
            at_open[trade["pair_index"], trade["entry_utc"], trade["entry_reference"]].append(signed)
            exit_fill = -signed, trade["exit_reference"]
            if trade["forced_exit"]:
                forced.append(exit_fill)
            else:
                at_open[trade["pair_index"], trade["exit_utc"], trade["exit_reference"]].append(-signed)
            reported_costs.append(share*trade["cost_cents"])
    net = forced + [(fsum(qty), price) for (_, _, price), qty in at_open.items()]
    gross = forced + [(q, price) for (_, _, price), qty in at_open.items() for q in qty]
    original_cost = fsum(execution_cost(q, p, costs) for q, p in gross)
    net_cost = fsum(execution_cost(q, p, costs) for q, p in net)
    if not isclose(original_cost, fsum(reported_costs), abs_tol=1e-8) or net_cost > original_cost+1e-8:
        raise ValueError("Fill costs do not reconcile")
    return {
        "gross_turnover_cents": fsum(abs(q)*p for q, p in gross),
        "net_turnover_cents": fsum(abs(q)*p for q, p in net),
        "gross_cost_cents": original_cost, "net_cost_cents": net_cost,
        "offset_groups": sum(min(values) < 0 < max(values) for values in at_open.values()),
        "forced_exits": len(forced),
    }


def replay():
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))["primary"]["monthly"]["stress"][PRIMARY]
    baseline_by_month = {row["month"]: row for row in baseline}
    rows = []
    for contracts, years in replay_archives():
        market, closes, bands, btc_trend = study_data(contracts)
        guard, cadence = exit_masks(market, closes, bands, frozen)["shock_weak_fast_6h"]
        for year, first, last in years:
            for month, start, stop in periods(market, year, first, last):
                row = baseline_by_month[month]
                weight = row["trend_weight"]
                trend = targets(market.trends[frozen.fast_hours], market.trends[168], start, stop, frozen,
                                exit_guard=guard, exit_review_hours=cadence)
                breakout = breakout_targets(closes, bands, btc_trend, start, stop, CHANNEL_RULE,
                                            **MODES["short_fast_break_1pct"])
                legs = [(share, replay_month(market, signal, start, stop, 1, STRESS, BUDGET,
                                             forced_close=True, margin_share=1, vol_target=.025,
                                             fill_details=True))
                        for share, signal in ((weight, trend), (1-weight, breakout))]
                original_return = fsum(share*result["return_pct"] for share, result in legs)
                if not isclose(original_return, row["return_pct"], abs_tol=1e-10):
                    raise ValueError(f"Control differs at {month}")
                stats = settle_fills(legs, STRESS)
                savings = stats["gross_cost_cents"]-stats["net_cost_cents"]
                rows.append({**stats, "month": month, "baseline_pct": original_return,
                             "return_pct": original_return+100*savings/BUDGET, "trades": row["trades"]})
    if [r["month"] for r in rows] != [r["month"] for r in baseline]:
        raise ValueError("Calendar does not match the published run")
    return rows


def summary(rows):
    baseline = [{**r, "return_pct": r["baseline_pct"]} for r in rows]
    return {
        "netted": diagnostics(rows), "baseline": diagnostics(baseline),
        **{key: fsum(r[key] for r in rows) for key in ("gross_turnover_cents", "net_turnover_cents",
                                                      "gross_cost_cents", "net_cost_cents")},
        "offset_groups": sum(r["offset_groups"] for r in rows),
        "forced_exits": sum(r["forced_exits"] for r in rows),
    }


def main():
    rows = replay()
    annual = {str(year): summary([r for r in rows if r["month"].startswith(str(year))])
              for year in range(2020, 2027)}
    full = summary(rows)
    save_report({"strategy": PRIMARY, "costs_bps": vars(STRESS), "annual": annual, "full": full, "monthly": rows},
                REPORT)
    for name, result in (*annual.items(), ("full", full)):
        print(name, result["netted"]["months"], round(result["baseline"]["compounded_pct"], 6),
              round(result["netted"]["compounded_pct"], 6), result["offset_groups"], result["forced_exits"])


if __name__ == "__main__":
    main()
