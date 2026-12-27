"""Screen causal entry filters separately from increases in virtual exposure."""

import json
from itertools import product
from pathlib import Path

from scripts.audit_adaptive_returns import load_baskets
from scripts.check_five_percent_history import DATA as EARLY
from scripts.evaluate_adaptive_entries import HOUR, PATH, digest, fetch, periods, timestamp
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_channel_expansion import performance
from scripts.evaluate_spot_vs_futures import FUTURES, STRESS
from scripts.evaluate_trend_agreement import REPORT as ORIGINAL, Rule, attribution, replay
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/entry-quality.json")


def describe(rows):
    causes = attribution(rows)
    total = sum(row["trades"] for row in rows)
    return {"series": rows, "summary": performance(rows), "attribution": causes,
            "wrong_price_share": causes["price_wrong"]["number"] / total if total else None}


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    earlier = fetch(EARLY, first=timestamp("2023-01-01")-HOUR, end=timestamp("2025-01-01"),
                    allow_estimate=True)["pairs"]
    primary, _, _ = load_baskets()
    old, core = study_data(earlier)[0], study_data(primary)[0]
    train = periods(core, 2025)
    baseline = describe(replay(core, train, STRESS, frozen, details=True))
    candidates = []
    for confirm, extension in product((False, True), (None, .70, .85, .95)):
        settings = {"confirm_entry": confirm, "max_fast_score": extension}
        result = describe(replay(core, train, STRESS, frozen, details=True, **settings))
        summary = result["summary"]
        better_errors = (result["wrong_price_share"] is not None
                         and result["wrong_price_share"] < baseline["wrong_price_share"])
        improves = summary["compounded_pct"] > baseline["summary"]["compounded_pct"]
        candidates.append({"settings": settings, "summary": summary, "wrong_price_share": result["wrong_price_share"],
                           "score": (better_errors and improves, summary["compounded_pct"])})
    winner = max(candidates, key=lambda x: x["score"])
    print("Frozen:", winner, flush=True)
    variants = {"baseline": {}, "filtered": winner["settings"],
                "larger_positions_only": {"margin_share": .75},
                "filtered_larger_positions": {**winner["settings"], "margin_share": .75}}
    comparison = {}
    for name, options in variants.items():
        comparison[name] = {}
        for case, costs in (("normal", FUTURES), ("stress", STRESS)):
            yearly = {}
            for year, market, last in ((2024, old, 12), (2025, core, 12), (2026, core, 11)):
                rows = replay(market, periods(market, year, last_month=last), costs, frozen, details=True, **options)
                yearly[str(year)] = describe(rows)
            combined = describe([r for v in yearly.values() for r in v["series"]])
            comparison[name][case] = {"years": yearly, "combined": combined["summary"],
                                       "wrong_price_share": combined["wrong_price_share"]}
            print(name, case, round(combined["summary"]["annualized_pct"], 2),
                  {y: (round(r["summary"]["compounded_pct"], 2), r["attribution"]["price_wrong"]["number"],
                       r["summary"]["trades"]) for y, r in yearly.items()}, flush=True)
    save_report({"selection_year": 2025, "test_year": 2026, "source": "binance-usdm-perpetual",
                 "snapshots_sha256": {p.name: digest(p) for p in (EARLY, PATH, ORIGINAL)},
                 "winner": winner, "candidates": candidates, "comparison": comparison}, REPORT)


if __name__ == "__main__":
    main()
