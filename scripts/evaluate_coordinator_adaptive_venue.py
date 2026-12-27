"""Use causal funding and basis estimates to route virtual long entries."""

import json
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np

from lab.intraday_evolution import lag
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_spot_futures_route import COST_CASES, compact, load_spot, run, summarize
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ACTIVE_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-adaptive-venue.json")
SETTINGS = {f"{hours}h_{basis}": (hours, basis)
            for hours, basis in product((48, 96), ("funding", "basis_and_funding"))}


def decisions(data, spot, futures_costs, *, settings):
    hours, mode = settings
    market, closes = data[:2]
    trailing = market.funding_at_close-lag(market.funding_at_close, 72)
    forecast = trailing/closes*(hours/72)
    if mode == "basis_and_funding":
        forecast += .5*(closes/spot.marks-1)
    spot_bps = spot.costs.fee_rate+spot.costs.edge
    future_bps = futures_costs.fee_rate+futures_costs.edge
    return np.isfinite(spot.marks) & (forecast > 2*float(spot_bps-future_bps)+.0001)


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    allocations = json.loads(PRIMARY_REPORT.read_text(encoding="utf-8"))[ACTIVE_MODE]["monthly"]
    candles, windows = load_spot(), list(historical_windows())
    results = {}
    for case in ("normal_by_venue", "stress_by_venue", "wide_spot"):
        future, spot = COST_CASES[case]
        results[case] = {}
        for key, settings in SETTINGS.items():
            rows, skipped = run(windows, allocations, frozen, candles, futures_costs=future, spot_costs=spot,
                                reconcile=False, route_decisions=partial(decisions, settings=settings))
            summary = summarize(rows)
            results[case][key] = {"control": summary["futures_only"], "candidate": summary["spot_longs"],
                                  "monthly": compact({"control": rows["futures_only"], "candidate": rows["spot_longs"]}),
                                  "skipped": skipped}
            print(case, key, [(period, round(s["compounded_pct"], 2), round(s["hourly_drawdown_pct"], 2))
                              for period, s in summary["spot_longs"].items() if period != "recent"], flush=True)
    save_report({"strategy": ACTIVE_MODE, "settings": SETTINGS, "results": results}, REPORT)


if __name__ == "__main__":
    main()
