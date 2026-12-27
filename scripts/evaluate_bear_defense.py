"""Replay a fixed 90% trend sleeve with a monthly defensive regime."""

from pathlib import Path
import json

from scripts.audit_adaptive_returns import load_baskets
from scripts.carry_market_data import fetch
from scripts.check_five_percent_history import DATA as EARLY
from scripts.evaluate_adaptive_entries import HOUR, periods, timestamp
from scripts.evaluate_channel_breakouts import Breakout, run as breakout, study_data
from scripts.evaluate_channel_expansion import performance
from scripts.evaluate_risk_history import HISTORY
from scripts.evaluate_strategies_2023 import CORE as FULL_2023
from scripts.evaluate_spot_vs_futures import FUTURES, STRESS
from scripts.evaluate_trend_agreement import REPORT as ORIGINAL, Rule, replay
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/bear-defense.json")
PRIMARY_BREAKOUT_SHARE = .50
PRIMARY_MODE = f"breakout_share_{int(100*PRIMARY_BREAKOUT_SHARE)}"
FULL_TREND_WEIGHTS = (.40, .45, .50, .55, .60, .65)
LOOKBACK = 14 * 24
POLICIES = {"cash": ("cash", 0), "breakout": ("breakout", 0),
            "breakout_after_5pct_drop": ("breakout", -.05)}


def choose(closes, start, threshold, defense):
    """Choose using the last close before the month and its historical comparison."""
    move = closes[start-1, 0] / closes[start-1-LOOKBACK, 0] - 1
    return (defense if move < threshold else "trend90"), float(move)


def mix(trend, neutral, weight):
    return [{"month": a["month"], "trades": a["trades"]+b["trades"],
             **{key: a[key]*(1-weight)+b[key]*weight for key in ("return_pct", "net_cents")}}
            for a, b in zip(trend, neutral, strict=True)]


def defensive_cash(rows, *, drawdown=None, fraction=.5):
    equity = peak = 1.0
    previous_return = 0.0
    output = []
    for row in rows:
        reduce = previous_return < 0 if drawdown is None else 1-equity/peak >= drawdown
        invested = fraction if reduce else 1.0
        previous_return = row["return_pct"]
        adjusted = {key: row[key]*invested for key in ("return_pct", "net_cents")}
        output.append({**row, **adjusted, "invested_fraction": invested})
        equity *= 1 + adjusted["return_pct"]/100
        peak = max(peak, equity)
    return output


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    early = study_data(fetch(HISTORY, first=timestamp("2020-09-16"), end=timestamp("2023-01-01"),
                             allow_estimate=True)["pairs"])
    mid = study_data(fetch(EARLY, first=timestamp("2023-01-01")-HOUR, end=timestamp("2025-01-01"),
                            allow_estimate=True)["pairs"])
    full_2023 = study_data(fetch(FULL_2023, first=timestamp("2022-12-15"), end=timestamp("2024-01-01"),
                                 allow_estimate=True)["pairs"])
    recent = study_data(load_baskets()[0])
    report = {"source": "binance-usdm-perpetual", "lookback_hours": LOOKBACK, "policies": POLICIES,
              "year_is_diagnostic": 2022, "primary_mode": PRIMARY_MODE,
              "primary_allocation": {"trend": 1-PRIMARY_BREAKOUT_SHARE, "breakout": PRIMARY_BREAKOUT_SHARE,
                                     "margin_share_each": .90}, "years": {}}
    for data, year, first, last in ((early, 2020, 10, 12), (early, 2021, 1, 12), (early, 2022, 1, 12),
                                     (full_2023, 2023, 1, 12), (mid, 2024, 1, 12),
                                     (recent, 2025, 1, 12), (recent, 2026, 1, 11)):
        market, closes, _, _ = data
        months = periods(market, year, first_month=first, last_month=last)
        report["years"][str(year)] = {}
        for case, costs in (("normal", FUTURES), ("stress", STRESS)):
            trend = replay(market, months, costs, frozen, margin_share=.90)
            neutral = breakout(data, months, Breakout(336, 24, True, .025), costs, margin_share=.90)["series"]
            runs = {"trend90": trend, "always_breakout90": neutral}
            for weight in (.25, PRIMARY_BREAKOUT_SHARE, .75):
                runs[f"breakout_share_{int(100*weight)}"] = mix(trend, neutral, weight)
            trend_full = replay(market, months, costs, frozen, margin_share=1)
            breakout_full = breakout(data, months, Breakout(336, 24, True, .025), costs, margin_share=1)["series"]
            runs["trend100"] = trend_full
            runs["always_breakout100"] = breakout_full
            runs["trend100_breakout90"] = mix(trend_full, neutral, PRIMARY_BREAKOUT_SHARE)
            runs["trend90_breakout100"] = mix(trend, breakout_full, PRIMARY_BREAKOUT_SHARE)
            runs["trend100_breakout100"] = mix(trend_full, breakout_full, PRIMARY_BREAKOUT_SHARE)
            for weight in FULL_TREND_WEIGHTS:
                runs[f"full_trend_weight_{round(100*weight)}"] = mix(trend_full, breakout_full, 1-weight)
            for name, (defense, threshold) in POLICIES.items():
                rows = []
                for month, normal, breakout_row in zip(months, trend, neutral, strict=True):
                    label, start, _ = month
                    strategy, btc_move = choose(closes, start, threshold, defense)
                    alternatives = {"trend90": normal, "breakout": breakout_row,
                                    "cash": {"month": label, "return_pct": 0.0, "net_cents": 0.0, "trades": 0}}
                    rows.append({**alternatives[strategy], "regime": strategy, "prior_btc_return_pct": 100*btc_move})
                runs[name] = rows
            result = {name: {"series": rows, "summary": performance(rows)} for name, rows in runs.items()}
            report["years"][str(year)][case] = result
            print(year, case, {k: round(v["summary"]["compounded_pct"], 2) for k, v in result.items()}, flush=True)
    report["primary_all_years"] = {
        case: performance([row for yearly in report["years"].values() for row in yearly[case][PRIMARY_MODE]["series"]])
        for case in ("normal", "stress")}
    report["exposure_comparison_all_years"] = {
        case: {name: performance([r for year in report["years"].values() for r in year[case][name]["series"]])
               for name in (PRIMARY_MODE, "trend100_breakout90", "trend90_breakout100", "trend100_breakout100")}
        for case in ("normal", "stress")}
    report["improvement_comparison"] = {}
    for case in ("normal", "stress"):
        regimes = {name: [r for year in report["years"].values() for r in year[case][name]["series"]]
                   for name in (f"full_trend_weight_{round(weight*100)}" for weight in FULL_TREND_WEIGHTS)}
        baseline = regimes["full_trend_weight_50"]
        regimes.update(cash_after_loss=defensive_cash(baseline),
                       cash_after_drawdown5=defensive_cash(baseline, drawdown=.05),
                       partial_cash_after_drawdown5=defensive_cash(baseline, drawdown=.05, fraction=.75))
        report["improvement_comparison"][case] = {
            name: {"all": performance(rows), "recent": performance([r for r in rows if r["month"] >= "2024-01"]),
                   "2022": performance([r for r in rows if r["month"].startswith("2022-")])}
            for name, rows in regimes.items()}
    save_report(report, REPORT)


if __name__ == "__main__":
    main()
