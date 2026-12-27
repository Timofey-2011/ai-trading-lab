"""Reallocate virtual size after consecutive completed losses by coin and side."""

from math import isclose
from pathlib import Path
from statistics import median

from lab.intraday_evolution import replay_month
from scripts.audit_coordinator_losses import replay_archives
from scripts.evaluate_adaptive_entries import periods
from scripts.evaluate_channel_breakouts import study_data, targets
from scripts.evaluate_coordinator_chop import diagnostics
from scripts.evaluate_coordinator_risk_limits import BEAR_REPORT, HISTORICAL_REPORT, read
from scripts.evaluate_failed_breakout_reentry import CHANNEL_RULE, MODES
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import STRESS
from scripts.evaluate_synthetic_bear_year import REGIMES, bear_moves
from scripts.evaluate_synthetic_year import YEAR, PRIMARY, fictional_contracts, full_months
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/breakout-loss-streak.json")
SETTINGS = {
    "control": (2, 1.0, None, None),
    "half_after_two": (2, .5, None, None),
    "three_quarters_after_two": (2, .75, None, None),
    "half_after_two_quick": (2, .5, 48, None),
    "half_after_two_recent": (2, .5, None, 72),
    "half_after_one": (1, .5, None, None),
}


def resize(trades, count, losses_required, multiplier, max_hours, expires_hours):
    """Keep exits and modeled fills and replay compounding with smaller entries."""
    allocation = BUDGET/count
    old_balance = [allocation]*count
    new_balance = [allocation]*count
    streaks = {}
    last_exit = {}
    reduced = reduced_losses = 0
    for trade in trades:
        pair = trade["pair_index"]
        key = pair, trade["direction"]
        previous = streaks.get(key, 0)
        if expires_hours is not None and previous and trade["entry_utc"]-last_exit[key] > expires_hours*3600:
            previous = 0
        trim = previous >= losses_required and multiplier < 1
        pnl = trade["net_cents"]
        fraction = pnl/old_balance[pair]
        old_balance[pair] += pnl
        new_balance[pair] *= 1+fraction*(multiplier if trim else 1)
        reduced += trim
        reduced_losses += trim and pnl < 0
        # Consume the streak on the next entry, then count its eventual outcome.
        eligible = pnl < 0 and (max_hours is None or trade["exit_utc"]-trade["entry_utc"] <= max_hours*3600)
        streaks[key] = (0 if trim else previous)+1 if eligible else 0
        last_exit[key] = trade["exit_utc"]
    return 100*(sum(new_balance)/BUDGET-1), reduced, reduced_losses


def replay(archives, windows, baseline, *, synthetic=False):
    out = {name: [] for name in SETTINGS}
    for contracts, years in archives:
        market, closes, bands, btc_trend = study_data(contracts)
        for year, first, last in years:
            for month, start, stop in windows(market, year, first, last):
                row = baseline[month]
                weight = row["trend_weight"]
                contribution = (row["breakout_contribution_pp"] if synthetic else
                                (1-weight)*row["breakout_result"]["return_pct"])
                signals = targets(closes, bands, btc_trend, start, stop, CHANNEL_RULE,
                                  **MODES["short_fast_break_1pct"])
                original = replay_month(market, signals, start, stop, 1, STRESS, BUDGET, forced_close=True,
                                        margin_share=1, vol_target=.025, trade_details=True)
                if not isclose((1-weight)*original["return_pct"], contribution, abs_tol=1e-10):
                    raise ValueError(f"Unmatched breakout at {month}")
                for name, setting in SETTINGS.items():
                    revised, reduced, reduced_losses = resize(original["trade_log"], len(contracts), *setting)
                    result = row["return_pct"]-contribution+(1-weight)*revised
                    if name == "control" and not isclose(result, row["return_pct"], abs_tol=1e-10):
                        raise ValueError(f"Unmatched control at {month}")
                    out[name].append({**row, "return_pct": result, "reduced_entries": reduced,
                                      "reduced_losing_entries": reduced_losses, "filter_activated": reduced > 0})
    return out


def summary(rows):
    return {**diagnostics(rows), "reduced_entries": sum(r["reduced_entries"] for r in rows),
            "reduced_losing_entries": sum(r["reduced_losing_entries"] for r in rows)}


def main():
    history = read(HISTORICAL_REPORT)["primary"]["monthly"]["stress"][PRIMARY]
    historical = replay(replay_archives(), periods, {row["month"]: row for row in history})
    bear = []
    for run in read(BEAR_REPORT)["runs"]:
        contracts = fictional_contracts(seed=run["seed"], regimes=REGIMES, generate_moves=bear_moves)
        rows = run["cases"]["stress"]["monthly"]
        bear.append(replay(((contracts, [(YEAR, 1, 12)]),), full_months,
                           {row["month"]: row for row in rows}, synthetic=True))
    report = {}
    for mode, rows in historical.items():
        bear_results = [summary(run[mode]) for run in bear]
        returns = [row["compounded_pct"] for row in bear_results]
        report[mode] = {
            "historical_full": summary(rows),
            "historical_2022": summary([r for r in rows if r["month"].startswith("2022-")]),
            "historical_recent": summary([r for r in rows if r["month"] >= "2025-01"]),
            "bear_median_pct": median(returns), "bear_worst_pct": min(returns),
            "bear_negative_years": sum(r < 0 for r in returns), "bear_runs": bear_results,
            "historical_monthly": rows, "bear_example_monthly": bear[0][mode],
        }
    save_report(report, REPORT)
    for mode, stats in report.items():
        print(mode, *(round(stats[field]["compounded_pct"], 2) for field in
                      ("historical_full", "historical_2022", "historical_recent")),
              round(stats["bear_median_pct"], 2), round(stats["bear_worst_pct"], 2), stats["bear_negative_years"],
              stats["historical_full"]["reduced_entries"], stats["historical_full"]["reduced_losing_entries"])


if __name__ == "__main__":
    main()
