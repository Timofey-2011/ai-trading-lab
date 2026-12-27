"""Compare rapid reaction to a shock with the established virtual coordinator."""

import json
from itertools import product
from pathlib import Path

import numpy as np

from lab.intraday_evolution import replay_month
from lab.shock_replay import schedule_shock_trades, shocks_and_confirmation
from scripts.audit_adaptive_returns import load_baskets
from scripts.check_five_percent_history import DATA as EARLY
from scripts.evaluate_adaptive_entries import HOUR, PATH, digest, fetch, periods, timestamp
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_confirmation import REPORT as COORDINATOR
from scripts.evaluate_negative_months import span, summary
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import FUTURES, STRESS
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/shock-sleeve.json")
VALIDATION = ("2023-02", "2024-12")
TEST = ("2025-01", "2026-11")
WEAK_MONTHS = {"2026-01", "2026-02", "2026-07"}


def run(market, features, months, costs, *, threshold, holding_hours, follow):
    rows = []
    for label, start, stop in months:
        signals = schedule_shock_trades(*features, start, stop, threshold=threshold, holding_hours=holding_hours,
                                        follow=follow)
        pnl = replay_month(market, signals, start, stop, 1, costs, BUDGET, forced_close=True,
                           margin_share=.75, vol_target=.025)
        slow = market.trends[168][start-1]
        weak = slow[0] < 0 and np.count_nonzero(slow < 0) > len(slow)//2
        rows.append({"month": label, **pnl, "weak_at_start": bool(weak)})
    return rows


def allocate(base, sleeve, share, weak_only):
    rows = []
    for a, b in zip(base, sleeve, strict=True):
        if a["month"] != b["month"]:
            raise ValueError("Mismatched portfolio months")
        weight = share if not weak_only or b["weak_at_start"] else 0
        rows.append({"month": a["month"], "return_pct": (1-weight)*a["return_pct"]+weight*b["return_pct"],
                     "trades": a["trades"] + (b["trades"] if weight else 0), "sleeve_share": weight})
    return rows


def main():
    history = study_data(fetch(EARLY, first=timestamp("2023-01-01")-HOUR, end=timestamp("2025-01-01"),
                               allow_estimate=True)["pairs"])
    recent = study_data(load_baskets()[0])
    prior_market, prior_closes = history[:2]
    later_market, later_closes = recent[:2]
    prior_features = shocks_and_confirmation(prior_closes, prior_market.daily_vol)
    later_features = shocks_and_confirmation(later_closes, later_market.daily_vol)
    training = periods(prior_market, 2023, 2) + periods(prior_market, 2024)
    test = periods(later_market, 2025) + periods(later_market, 2026, last_month=11)
    control = json.loads(COORDINATOR.read_text(encoding="utf-8"))["results"]
    baseline = span(control["stress"]["selected"]["series"], *VALIDATION)
    reference = summary(baseline)
    candidates = []
    for threshold, hours, follow in product((1.5, 2.25), (12, 24, 48), (False, True)):
        rule = {"threshold": threshold, "holding_hours": hours, "follow": follow}
        sleeve = run(prior_market, prior_features, training, STRESS, **rule)
        for share, weak_only in product((.15, .30), (False, True)):
            result = summary(allocate(baseline, sleeve, share, weak_only))
            eligible = result["compounded_pct"] >= reference["compounded_pct"] and result["negative"] < reference["negative"]
            candidates.append({"rule": rule, "share": share, "weak_only": weak_only, "selection": result,
                               "score": (eligible, result["compounded_pct"], -result["negative"])})
    winners = {kind: max((row for row in candidates if row["rule"]["follow"] == follow), key=lambda row: row["score"])
               for kind, follow in (("reversal", False), ("continuation", True))}
    for kind, picked in winners.items():
        print("Frozen", kind, picked, flush=True)
    results = {}
    for case, costs in (("normal", FUTURES), ("stress", STRESS)):
        base = span(control[case]["selected"]["series"], *TEST)
        results[case] = {"baseline": {"summary": summary(base), "series": base}}
        for label, spec in winners.items():
            sleeve = run(later_market, later_features, test, costs, **spec["rule"])
            rows = allocate(base, sleeve, spec["share"], spec["weak_only"])
            results[case][label] = {
                "summary": summary(rows), "series": rows, "standalone": summary(sleeve),
                "active_months": sum(r["sleeve_share"] > 0 for r in rows),
                "weak_months": [{"month": a["month"], "baseline_pct": a["return_pct"], "total_pct": b["return_pct"],
                                  "sleeve_pct": h["return_pct"], "share": b["sleeve_share"]}
                                 for a, b, h in zip(base, rows, sleeve, strict=True) if a["month"] in WEAK_MONTHS],
            }
            if label == "continuation":
                results[case][label]["smaller_allocations_diagnostic"] = {
                    str(share): summary(allocate(base, sleeve, share, spec["weak_only"])) for share in (.05, .10)}
        print(case, [(key, round(result["summary"]["compounded_pct"], 2), result["summary"]["negative"])
                     for key, result in results[case].items()])
    save_report({"selection_utc": VALIDATION, "test_utc": TEST,
                 "snapshot_sha256": {p.name: digest(p) for p in (PATH, EARLY, COORDINATOR)},
                 "validation_control": reference, "winners": winners, "candidates": candidates, "results": results}, REPORT)


if __name__ == "__main__":
    main()
