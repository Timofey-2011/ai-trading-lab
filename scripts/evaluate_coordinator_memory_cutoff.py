"""Replay the latest three calendar years using a separately truncated analogue archive."""

import json
from datetime import UTC, datetime
from functools import partial
from math import prod
from pathlib import Path

import numpy as np

from scripts.audit_coordinator_joint_calibration import collect
from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_calibrated_forecast import Comparison
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_range_combination import Comparison as RangeComparison
from scripts.evaluate_coordinator_regime_defense import evaluate
from scripts.evaluate_coordinator_similar_trades import train_neighbors
from scripts.evaluate_defensive_90h_drawdown import summary
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, JOINT_TREND_MODE, REPORT as PRIMARY_REPORT


CUTOFF_MONTH = "2024-01"
CUTOFF = int(datetime(2024, 1, 1, tzinfo=UTC).timestamp())
REPORT = Path(".local/coordinator-memory-cutoff-2024.json")


def archive_before(model, cutoff):
    history = {leg: [row for row in rows if row[0] < cutoff] for leg, rows in model.history.items()}
    audit = [row for row in model.audit if row["exit_utc"] < cutoff and row["utc"] < cutoff]
    return history, audit


def grouped_results(rows):
    years = sorted({row["month"][:4] for row in rows})
    return {year: summary([row for row in rows if row["month"].startswith(year)], factor_field="hourly_factors")
            for year in years}


def main():
    published = json.loads(PRIMARY_REPORT.read_bytes())
    frozen_rule = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    trainer = partial(train_neighbors, neighbors=20, context=True)
    new_model = partial(Comparison, pooled=True, reliability_gate=True, trainer=trainer)
    evaluator = partial(evaluate, band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]))
    windows = list(historical_windows())
    allocations = published[ADAPTIVE_SHORT_MODE]["monthly"]
    split = next(i for i, window in enumerate(windows) if window[2] == CUTOFF_MONTH)
    prefix = new_model()
    evaluator(windows[:split], allocations[:split], frozen_rule, historical=True,
              exit_candidates=partial(collect, [], prefix, RangeComparison()))
    history, audit = archive_before(prefix, CUTOFF)
    online = new_model(history, initial_audit=audit)
    empty = new_model()
    ranges = {name: RangeComparison() for name in ("online", "frozen", "empty")}
    records = {name: [] for name in ranges}

    def replay(data, trend, breakout, first, last):
        # A fresh copy of the pre-cutoff archive for each month freezes learning.
        models = {"online": online, "frozen": new_model(history, initial_audit=audit), "empty": empty}
        return {name: collect(records[name], model, ranges[name], data, trend, breakout, first, last)["joint_trend"]
                for name, model in models.items()}

    results = evaluator(windows[split:], allocations[split:], frozen_rule, exit_candidates=replay)
    reference = published[JOINT_TREND_MODE]["monthly"][split:]
    if [row["month"] for row in reference] != [row["month"] for row in results["online"]]:
        raise ValueError("Published reference months differ from cutoff replay")
    by_month = [dict(month=published_row["month"], published_pct=published_row["return_pct"],
                    **{name+"_pct": rows[i]["return_pct"] for name, rows in results.items()})
                for i, published_row in enumerate(reference)]
    by_year = {name: grouped_results(rows) for name, rows in results.items()}
    by_year["published"] = {}
    for year in sorted({r["month"][:4] for r in reference}):
        year_rows = [r for r in reference if r["month"].startswith(year)]
        by_year["published"][year] = {"months": len(year_rows),
                                      "compounded_pct": 100*(prod(1+r["return_pct"]/100 for r in year_rows)-1)}
    full = {name: summary(rows, factor_field="hourly_factors") for name, rows in results.items()}
    full["published"] = {"months": len(reference), "compounded_pct": 100*(prod(1+r["return_pct"]/100 for r in reference)-1)}
    forecast_counts = {name: {year: {leg: sum(row["leg"] == leg and datetime.fromtimestamp(row["utc"], UTC).year == int(year)
                                              for row in log) for leg in ("trend", "breakout")}
                              for year in by_year["published"]} for name, log in records.items()}
    save_report({"strategy": JOINT_TREND_MODE, "cutoff_utc": CUTOFF, "cutoff_month": CUTOFF_MONTH,
                 "archive_counts": {leg: len(rows) for leg, rows in history.items()}, "archive_forecasts": len(audit),
                 "scope": "Fixed rules and causal price observations are shared; only the analogue archive is truncated.",
                 "published_months_match": bool(np.allclose([r["return_pct"] for r in reference],
                                                            [r["return_pct"] for r in results["online"]], atol=1e-9, rtol=0)),
                 "full": full, "years": by_year, "monthly": by_month, "forecast_counts": forecast_counts}, REPORT)
    print("Archive", {leg: len(rows) for leg, rows in history.items()}, "forecasts", len(audit), flush=True)
    print("Full", {name: round(values["compounded_pct"], 4) for name, values in full.items()}, flush=True)
    for row in by_month:
        print(row["month"], *(round(row[name], 4) for name in ("published_pct", "online_pct", "frozen_pct", "empty_pct")))


if __name__ == "__main__":
    main()
