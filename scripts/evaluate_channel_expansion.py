"""Compare expanded channel portfolios with a hypothetical 30% effective annual account."""

from dataclasses import asdict, dataclass
from itertools import product
from math import prod
from pathlib import Path
from statistics import mean

from scripts.audit_adaptive_returns import HISTORY, load_baskets
from scripts.check_five_percent_history import DATA as EARLY
from scripts.evaluate_adaptive_entries import CONFIRMATION, EXTRA_PAIRS, HOUR, OTHER, PAIRS, PATH, TRANSFER, digest, fetch, periods, timestamp
from scripts.evaluate_channel_breakouts import Breakout, run, study_data
from scripts.evaluate_spot_vs_futures import FUTURES, STRESS
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/channel-expansion.json")
EXTRA_2024 = Path(".local/full-2024-expanded-futures.json")
BASE = Breakout(336, 24, True, .025)
BANK_ANNUAL = .30
MONTHLY_HURDLE = 100 * ((1+BANK_ANNUAL)**(1/12)-1)


@dataclass(frozen=True)
class Allocation:
    basket: str
    hold_exit: int = 24
    vol_target: float = .025
    margin_share: float = .60
    side: int = 0


def build(contracts, first):
    sliced = {p: {k: [r for r in rows if r.get("time", r.get("time_ms", 0)//1000) >= first]
                  for k, rows in series.items()} for p, series in contracts.items()}
    return {"core": study_data({p: sliced[p] for p in PAIRS}), "wide": study_data(sliced)}


def evaluate(markets, year, policy, costs, *, details=False):
    use_wide = policy.basket != "core"
    data = markets["wide" if use_wide else "core"]
    months = periods(data[0], year, last_month=11 if year == 2026 else 12)
    weights = None
    if policy.basket == "weighted":
        weights = [.6/3]*3 + [.4/6]*6
    rule = Breakout(BASE.entry_hours, policy.hold_exit, BASE.market_filter, policy.vol_target)
    return run(data, months, rule, costs, weights=weights, margin_share=policy.margin_share,
               side=policy.side, details=details)


def performance(rows):
    factors = [1 + row["return_pct"]/100 for row in rows]
    ratio = prod(factors)
    equity, peak, drawdown = 1.0, 1.0, 0.0
    for factor in factors:
        equity *= factor
        peak = max(peak, equity)
        drawdown = max(drawdown, 1-equity/peak)
    return {"months": len(rows), "compounded_pct": 100*(ratio-1),
            "annualized_pct": 100*(ratio**(12/len(rows))-1),
            "bank_compounded_pct": 100*((1+BANK_ANNUAL)**(len(rows)/12)-1),
            "month_end_drawdown_pct": 100*drawdown, "worst_month_pct": min(r["return_pct"] for r in rows),
            "above_bank_months": sum(r["return_pct"] >= MONTHLY_HURDLE for r in rows),
            "at_least_five_months": sum(r["return_pct"] >= 5 for r in rows),
            "trades": sum(r["trades"] for r in rows)}


def main():
    core, wide, _ = load_baskets()
    extra = fetch(EXTRA_2024, first=timestamp("2023-12-15"), end=timestamp("2025-01-01"),
                  pairs=(*TRANSFER, *EXTRA_PAIRS), allow_estimate=True)["pairs"]
    older_core = fetch(EARLY, first=timestamp("2023-01-01")-HOUR, end=timestamp("2025-01-01"),
                       allow_estimate=True)["pairs"]
    older = build({**older_core, **extra}, timestamp("2023-12-15"))
    recent = build(wide, core[PAIRS[0]]["trades"][0]["time"])
    candidates = []
    for settings in product(("core", "wide", "weighted"), (24, 72), (.025, .04), (.60, .90)):
        policy = Allocation(*settings)
        rows = evaluate(recent, 2025, policy, STRESS)["series"]
        row = performance(rows)
        halves = [mean(m["return_pct"] for m in subset) for subset in (rows[:6], rows[6:])]
        candidates.append({"allocation": asdict(policy), "validation": row, "half_means_pct": halves,
                           "score": (min(halves) > 0, row["compounded_pct"], min(halves))})
    winner = max(candidates, key=lambda row: row["score"])
    print("Frozen:", winner, flush=True)
    controls = {"core": Allocation("core"), "wide": Allocation("wide"), "weighted": Allocation("weighted"),
                "selected": Allocation(**winner["allocation"]),
                "core_long": Allocation("core", side=1), "core_short": Allocation("core", side=-1)}
    comparison = {}
    for name, allocation in controls.items():
        comparison[name] = {}
        for case, costs in (("normal", FUTURES), ("stress", STRESS)):
            yearly = {}
            for year, markets in ((2024, older), (2025, recent), (2026, recent)):
                rows = evaluate(markets, year, allocation, costs, details=True)["series"]
                yearly[str(year)] = {"series": rows, **performance(rows)}
            combined = performance([r for year in yearly.values() for r in year["series"]])
            comparison[name][case] = {"years": yearly, "combined": combined}
            print(name, case, round(combined["annualized_pct"], 2), round(combined["compounded_pct"], 2),
                  {y: round(r["compounded_pct"], 2) for y, r in yearly.items()}, flush=True)
    save_report({"source": "binance-usdm-perpetual", "bank_effective_annual_pct": 100*BANK_ANNUAL,
                 "bank_monthly_pct": MONTHLY_HURDLE, "pairs": list(wide),
                 "snapshot_sha256": {p.name: digest(p) for p in (PATH, HISTORY, OTHER, CONFIRMATION, EARLY, EXTRA_2024)},
                 "selection_year": 2025, "winner": winner, "candidates": candidates, "comparison": comparison}, REPORT)


if __name__ == "__main__":
    main()
