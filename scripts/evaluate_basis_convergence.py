"""Screen virtual spot-perpetual convergence after venue-specific costs."""

import json
from itertools import product
from math import prod
from pathlib import Path

from lab.carry_research import BasisRule, simulate
from scripts.carry_market_data import PATH as FUTURES_ARCHIVE, fetch
from scripts.evaluate_carry import align
from scripts.evaluate_slow_trend import BUDGET, DATA as SPOT_ARCHIVE, market_data
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/basis-convergence.json")
WINDOWS = {"development": ("2025-01-01", "2026-01-01"), "holdout": ("2026-01-01", "2026-12-01")}
RULES = {f"{hours}h_{bps}bp": BasisRule(hours, bps) for hours, bps in product((48, 168, 336), (5, 15, 30, 50))}


def summary(result):
    return {**result, "return_pct": result["net_cents"]/BUDGET*100}


def main():
    if not SPOT_ARCHIVE.is_file() or not FUTURES_ARCHIVE.is_file():
        raise FileNotFoundError("The paired historical comparison requires both local candle archives")
    spot, future = market_data()["candles"], fetch()["pairs"]
    windows = {key: align(spot, future, span) for key, span in WINDOWS.items()}
    development = {key: summary(simulate(*windows["development"], None, BUDGET, stress=True, basis_rule=rule))
                   for key, rule in RULES.items()}
    development_normal = {key: summary(simulate(*windows["development"], None, BUDGET, basis_rule=rule))
                          for key, rule in RULES.items()}
    active = [key for key in RULES if development[key]["trades"] or development_normal[key]["trades"]]
    chosen = sorted(active, key=lambda key: (development[key]["return_pct"],
                                             development_normal[key]["return_pct"]), reverse=True)[:3]
    maximums = {label: {pair: 10_000*max(b["close"]/a["close"]-1
                                        for a, b in zip(candles, futures[pair]["trades"], strict=True))
                        for pair, candles in spot.items()} for label, (spot, futures) in windows.items()}
    holdout = {key: {case: summary(simulate(*windows["holdout"], None, BUDGET, stress=stress, basis_rule=RULES[key]))
                     for case, stress in (("normal", False), ("stress", True))}
               for key in chosen}
    fixed = {case: summary(simulate(*windows["holdout"], None, BUDGET, stress=stress))
             for case, stress in (("normal", False), ("stress", True))}
    report = json.loads(PRIMARY_REPORT.read_bytes())
    months = [r for r in report[ADAPTIVE_SHORT_MODE]["monthly"] if r["month"].startswith("2026")]
    control = 100*(prod(1+r["return_pct"]/100 for r in months)-1)
    for key, row in development.items():
        print(key, row["return_pct"], row["trades"], "normal", development_normal[key]["return_pct"],
              development_normal[key]["trades"], flush=True)
    print("Maximum observed premium in basis points:", maximums, flush=True)
    for key, cases in {"fixed": fixed, **holdout}.items():
        print(key, [(case, row["return_pct"], row["trades"], round(row["drawdown_pct"], 3),
                     row["basis_cents"], row["funding_cents"], row["fees_cents"]+row["friction_cents"])
                    for case, row in cases.items()], flush=True)
    save_report({"source": [str(SPOT_ARCHIVE), str(FUTURES_ARCHIVE)], "windows_utc": WINDOWS,
                 "rules": {key: vars(rule) for key, rule in RULES.items()}, "development": development,
                 "development_normal": development_normal, "max_premium_bps": maximums,
                 "shortlisted": chosen, "holdout": holdout, "static_hedge": fixed,
                 "coordinator_holdout_pct": control}, REPORT)


if __name__ == "__main__":
    main()
