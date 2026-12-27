"""Replay partial use of candidate signals with independent virtual subaccounts."""

import json
from math import isclose
from pathlib import Path

from scripts.evaluate_coordinator_chop import RANGES, diagnostics
from scripts.evaluate_failed_breakout_reentry import REPORT as REENTRY_SOURCE
from scripts.evaluate_monthly_rotation import intervals
from scripts.evaluate_negative_months import span
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_trend_exit_guard import REPORT as SOURCE
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/partial-guards.json")
CANDIDATE = "shock_weak_fast_6h_with_reentry"
SCOPED_CANDIDATE = "local_shock_2_5_core_only_with_reentry"
SPLITS = {
    "control": (0, 0),
    "candidate": (1, 1),
    "half_breakout": (1, .50),
    "quarter_breakout": (1, .25),
    "three_quarters_breakout": (1, .75),
    "half_trend": (.50, 1),
    "half_both": (.50, .50),
}
ALTERNATIVE_REENTRIES = ("short_fast_break_1pct", "expiry_24h")


def partial_month(control, candidate, trend_share, breakout_share):
    weight = control["trend_weight"]
    if control["month"] != candidate["month"] or not isclose(weight, candidate["trend_weight"], abs_tol=1e-10):
        raise ValueError("Unmatched candidate and control months")
    trend = (1-trend_share)*control["trend_result"]["return_pct"]+trend_share*candidate["trend_result"]["return_pct"]
    breakout = ((1-breakout_share)*control["breakout_result"]["return_pct"]
                +breakout_share*candidate["breakout_result"]["return_pct"])
    result = weight*trend+(1-weight)*breakout
    legs = ((control["trend_result"], 1-trend_share), (candidate["trend_result"], trend_share),
            (control["breakout_result"], 1-breakout_share), (candidate["breakout_result"], breakout_share))
    return {"month": control["month"], "return_pct": result, "net_cents": result*BUDGET/100,
            "trades": sum(leg["trades"] for leg, share in legs if share),
            "trend_weight": weight, "trend_pct": trend, "breakout_pct": breakout}


def substitute_breakout(control, candidate, original_reentry, alternative, breakout_share):
    month = control["month"]
    if {a["month"] for a in (candidate, original_reentry, alternative)} != {month}:
        raise ValueError(f"Unmatched reentry at {month}")
    weight = control["trend_weight"]
    if not all(isclose(r["trend_weight"], weight, abs_tol=1e-10) for r in (original_reentry, alternative)):
        raise ValueError(f"Reentry weights differ at {month}")
    base = partial_month(control, candidate, 1, 0)
    change = breakout_share*(alternative["return_pct"]-original_reentry["return_pct"])
    result = base["return_pct"]+change
    legs = control["breakout_result"]["trades"]
    breakout_trades = legs+alternative["trades"]-original_reentry["trades"]
    return {**base, "return_pct": result, "net_cents": result*BUDGET/100,
            "breakout_pct": base["breakout_pct"]+change/(1-weight),
            "trades": candidate["trend_result"]["trades"]+breakout_trades+(legs if breakout_share < 1 else 0)}


def summarize(series, ranges):
    reference = span(series["control"], *RANGES["recent"])
    comparisons = {}
    for mode, rows in series.items():
        recent = span(rows, *RANGES["recent"])
        biggest = max(zip(reference, recent, strict=True),
                      key=lambda pair: pair[1]["return_pct"]-pair[0]["return_pct"])[0]["month"]
        comparisons[mode] = {
            "intervals": intervals(recent, reference),
            "omitted_month": biggest,
            "control_without": diagnostics([r for r in reference if r["month"] != biggest]),
            "variant_without": diagnostics([r for r in recent if r["month"] != biggest]),
        }
    return {"monthly": series, "summary": {
        mode: {period: diagnostics(span(rows, *bounds)) for period, bounds in ranges.items()}
        for mode, rows in series.items()}, "paired_recent": comparisons}


def main():
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    reentries = json.loads(REENTRY_SOURCE.read_text(encoding="utf-8"))
    years = {f"year_{year}": (f"{year}-01", f"{year}-12") for year in range(2020, 2027)}
    ranges = {**RANGES, **years, "full": ("2020-10", "2026-11")}
    output = {"splits": SPLITS, "comparisons": {}}
    for basket, artifact in source.items():
        output["comparisons"][basket] = {}
        windows = ranges if basket == "primary" else {"recent": RANGES["recent"]}
        for case, modes in artifact["monthly"].items():
            candidate = modes[CANDIDATE]
            control = modes["control"]
            series = {mode: [partial_month(a, b, *shares) for a, b in zip(control, candidate, strict=True)]
                      for mode, shares in SPLITS.items()}
            if basket == "expanded":
                scoped = modes[SCOPED_CANDIDATE]
                series["scoped_half_breakout"] = [partial_month(a, b, 1, .50)
                                                 for a, b in zip(control, scoped, strict=True)]
            for name, reference in (("control", control), ("candidate", candidate)):
                if any(not isclose(a["return_pct"], b["return_pct"], abs_tol=1e-10)
                       for a, b in zip(series[name], reference, strict=True)):
                    raise ValueError(f"{basket} / {case} / {name} differs from source")
            variants = reentries[basket]["monthly"][case]
            verified = [substitute_breakout(a, b, old, updated, 1)
                        for a, b, old, updated in zip(control, candidate, variants["control"],
                                                     variants["fast_break_1pct"], strict=True)]
            if any(not isclose(a["return_pct"], b["return_pct"], abs_tol=1e-10)
                   for a, b in zip(verified, candidate, strict=True)):
                raise ValueError(f"{basket} / {case} reentry attribution does not reconcile")
            for name in ALTERNATIVE_REENTRIES:
                for share in (1, .50):
                    series[f"{name}_{share:.2f}"] = [
                        substitute_breakout(a, b, old, new, share)
                        for a, b, old, new in zip(control, candidate, variants["control"], variants[name], strict=True)
                    ]
            direct = modes["shock_weak_fast_6h_with_short_reentry"]
            if any(not isclose(a["return_pct"], b["return_pct"], abs_tol=1e-10)
                   for a, b in zip(series["short_fast_break_1pct_1.00"], direct, strict=True)):
                raise ValueError(f"{basket} / {case} short-only returns differ from direct replay")
            output["comparisons"][basket][case] = summarize(series, windows)
            for mode, metrics in output["comparisons"][basket][case]["summary"].items():
                print(basket, case, mode, [(name, round(metrics[name]["compounded_pct"], 2), metrics[name]["negative"])
                                           for name in ("recent", "2022", "year_2024", "full") if name in metrics])
    save_report(output, REPORT)


if __name__ == "__main__":
    main()
