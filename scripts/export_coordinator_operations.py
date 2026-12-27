"""Export the 2026 virtual portfolio and operations through December 14 UTC."""

import csv
import json
from datetime import UTC, datetime
from pathlib import Path

from scripts.carry_market_data import PATH, fetch
from scripts.evaluate_adaptive_entries import HOUR, PAIRS, digest, periods, timestamp
from scripts.evaluate_bounded_coordinator import BASE_REPORT, PRIMARY_LOOKBACK, PRIMARY_ORIENTATION, align, simulate
from scripts.evaluate_channel_breakouts import Breakout, run as breakout, study_data
from scripts.evaluate_channel_expansion import performance
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import FUTURES, STRESS
from scripts.evaluate_trend_agreement import REPORT as ORIGINAL, Rule, replay
from scripts.evaluate_walk_forward import save_report
from lab.intraday_evolution import replay_month
from scripts.evaluate_channel_breakouts import targets as channel_targets
from scripts.evaluate_trend_agreement import targets as trend_targets


ROOT = Path(".local")
EXTENSION = ROOT / "futures-december-2026-hourly.json"
REPORT = ROOT / "coordinator-operations-2026.json"
OPERATIONS = ROOT / "coordinator-operations-2026.csv"
START = timestamp("2026-12-01")
CUTOFF = timestamp("2026-12-15")


def load_market(*, cutoff=CUTOFF, extension_path=EXTENSION):
    base = fetch()["pairs"]
    extension = fetch(extension_path, first=START, end=cutoff)["pairs"]
    for pair, series in base.items():
        for key in series:
            series[key] += extension[pair][key]
        # A sentinel permits marking the last completed hour. Its fill is discarded from the live snapshot.
        for key in ("trades", "marks"):
            last = series[key][-1]
            row = {**last, "time": cutoff}
            if key == "trades":
                row.update(open=last["close"], high=last["close"], low=last["close"], volume=0,
                           close_time=cutoff+HOUR)
            series[key].append(row)
    return study_data(base)


def run_sleeves(data, rule, costs):
    market, closes, bands, trend = data
    months = periods(market, 2026, last_month=11)
    channel_rule = Breakout(336, 24, True, .025)
    agreement = replay(market, months, costs, rule, details=True, margin_share=1)
    channel = breakout(data, months, channel_rule, costs, details=True, margin_share=1, trade_details=True)["series"]
    first, last = market.times.searchsorted([START, CUTOFF])
    for rows, signal in ((agreement, trend_targets(market.trends[rule.fast_hours], market.trends[168], first, last, rule)),
                         (channel, channel_targets(closes, bands, trend, first, last, channel_rule))):
        marked = replay_month(market, signal, first, last, 1, costs, BUDGET, forced_close=True, margin_share=1,
                              vol_target=.025, include_equity=True, trade_details=True)
        equity = marked.pop("equity_cents")[-2]
        marked.update(month="2026-12", net_cents=equity-BUDGET, return_pct=100*(equity/BUDGET-1))
        rows.append(marked)
    return list(zip(agreement, channel, strict=True))


def operations(legs, decisions):
    capital = BUDGET
    ledger, monthly = [], []
    for (trend, channel), decision in zip(legs, decisions, strict=True):
        month = decision["month"]
        counts = {"opens": 0, "closes": 0, "open_positions": 0}
        for share, strategy, row in ((decision["trend_weight"], "trend", trend),
                                     (1-decision["trend_weight"], "breakout", channel)):
            scale = share*capital/BUDGET
            for trade in row["trade_log"]:
                is_long = trade["direction"] > 0
                common = {"month": month, "strategy": strategy, "pair": PAIRS[trade["pair_index"]],
                          "position": "long" if is_long else "short"}
                ledger.append({**common, "time_utc": trade["entry_utc"],
                               "operation": "buy_to_open" if is_long else "sell_to_open", "net_rub": ""})
                counts["opens"] += 1
                if trade["exit_utc"] >= CUTOFF:
                    counts["open_positions"] += 1
                    continue
                forced = any(e["pair_index"] == trade["pair_index"] and e["entry_utc"] == trade["entry_utc"]
                             for e in row["forced_closes"])
                ledger.append({**common, "time_utc": trade["exit_utc"],
                               "operation": "forced_close" if forced else "sell_to_close" if is_long else "buy_to_close",
                               "net_rub": round(trade["net_cents"]*scale/100, 2)})
                counts["closes"] += 1
        capital *= 1 + decision["return_pct"]/100
        monthly.append({**decision, **counts, "partial": month == "2026-12", "balance_rub": round(capital/100, 2)})
    return monthly, sorted(ledger, key=lambda x: (x["time_utc"], x["strategy"], x["pair"]))


def main():
    historical = json.loads(BASE_REPORT.read_text(encoding="utf-8"))
    rule = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    data = load_market()
    normal, stressed = (run_sleeves(data, rule, costs) for costs in (FUTURES, STRESS))
    past = [(a, b) for a, b in align(historical, "stress") if a["month"] < "2026-01"][-PRIMARY_LOOKBACK:]
    report = {"cutoff_exclusive_utc": CUTOFF, "pairs": PAIRS, "budget_cents": BUDGET,
              "snapshots_sha256": {p.name: digest(p) for p in (PATH, EXTENSION, BASE_REPORT, ORIGINAL)}, "variants": {}}
    for label, threshold in (("candidate", .5), ("primary", 1)):
        variants = {}
        for case, rows in (("normal", normal), ("stress", stressed)):
            decisions = simulate(past+rows, past+stressed, PRIMARY_LOOKBACK, PRIMARY_ORIENTATION,
                                 threshold=threshold)[len(past):]
            months, ledger = operations(rows, decisions)
            variants[case] = {"months": months, "operations": ledger,
                              "through_november": performance(months[:-1]),
                              "total_return_pct": 100*(months[-1]["balance_rub"]/(BUDGET/100)-1)}
        report["variants"][label] = variants
    save_report(report, REPORT)
    ledger = report["variants"]["candidate"]["normal"]["operations"]
    with OPERATIONS.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("month", "time_utc", "strategy", "pair", "position", "operation", "net_rub"), delimiter=";")
        writer.writeheader()
        for row in ledger:
            writer.writerow({**row, "time_utc": datetime.fromtimestamp(row["time_utc"], UTC).isoformat()})
    for label, variants in report["variants"].items():
        for case, result in variants.items():
            print(label, case, round(result["total_return_pct"], 2), len(result["operations"]))


if __name__ == "__main__":
    main()
