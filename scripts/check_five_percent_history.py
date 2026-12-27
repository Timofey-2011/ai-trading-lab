"""Replay the frozen five-percent study winner on earlier years and count rolling windows."""

import json
from hashlib import sha256
from pathlib import Path
from statistics import mean

from lab.trend_research import HOUR
from scripts.carry_market_data import fetch
from scripts.evaluate_daily_rotation import market_data, window
from scripts.evaluate_five_percent import REPORT as ORIGINAL, TARGET, ContractRule, contract_month, metrics
from scripts.evaluate_five_percent import main as original_study
from scripts.evaluate_monthly_rotation import Variant, full_months, run as spot_replay
from scripts.evaluate_slow_trend import BUDGET, COSTS, PAIRS, timestamp
from scripts.evaluate_spot_vs_futures import FUTURES, STRESS
from scripts.evaluate_walk_forward import save_report


DATA = Path(".local/five-percent-2023-24-futures.json")
REPORT = Path(".local/five-percent-history.json")


def rolling(rows, length):
    windows = []
    for i in range(len(rows) - length + 1):
        part = rows[i:i + length]
        windows.append({"start": part[0]["month"], "end": part[-1]["month"],
                        "mean_pct": mean(r["return_pct"] for r in part)})
    return {"count": len(windows), "at_target": sum(w["mean_pct"] >= TARGET for w in windows),
            "windows": windows}


def month_contracts(series, first, last):
    # Include the last hour preceding entry and the last day's open, just as in the original replay.
    contracts = {}
    for pair, data in series.items():
        origin = data["trades"][0]["time"]
        left, right = (first-origin)//HOUR - 1, (last-origin)//HOUR + 1
        if left < 0 or right > len(data["trades"]):
            raise ValueError(f"{pair}: incomplete month")
        contracts[pair] = {k: data[k][left:right] for k in ("trades", "marks")}
        contracts[pair]["funding"] = [r for r in data["funding"] if first * 1000 <= r["time_ms"] <= last * 1000]
    return contracts


def main():
    if not ORIGINAL.exists():
        original_study()
    original = json.loads(ORIGINAL.read_text(encoding="utf-8"))
    winner = original["winner"]
    if winner != "breadth_7_7":
        raise ValueError("This historical comparison is for the frozen breadth_7_7 portfolio")
    rule = ContractRule(**original["futures_rules"][winner])
    archive = fetch(DATA, first=timestamp("2023-01-01")-HOUR, end=timestamp("2025-01-01"), allow_estimate=True)
    daily = market_data()
    candles = daily["candles"]
    report = {"rule": original["futures_rules"][winner], "budget_cents": BUDGET, "target_mean_pct": TARGET,
              "sources": [daily["source"], archive["source"]], "spot_sha256": daily["sha256"],
              "futures_sha256": sha256(DATA.read_bytes()).hexdigest(), "original_sha256": sha256(ORIGINAL.read_bytes()).hexdigest(),
              "estimated_funding_marks": {p: sum(bool(r.get("mark_source")) for r in s["funding"])
                                          for p, s in archive["pairs"].items()}, "earlier_years": {}, "test_windows": {}}
    for year in (2023, 2024):
        months = []
        for label, left, right in full_months(candles[PAIRS[0]], *window(year)):
            contracts = month_contracts(archive["pairs"], candles[PAIRS[0]][left]["time"], candles[PAIRS[0]][right-1]["time"])
            spot = spot_replay(candles, left, right, Variant(42, 3, 2), COSTS)
            row = {"month": label, "previous_spot_pct": 100 * spot["net_cents"] / BUDGET}
            for case, costs in (("normal", FUTURES), ("stress", STRESS)):
                outcome = contract_month(candles, left, contracts, rule, costs)
                row[case] = {"month": label, "return_pct": 100 * outcome["net_cents"] / BUDGET, **outcome}
            months.append(row)
        report["earlier_years"][str(year)] = {"months": months, "normal": metrics([r["normal"] for r in months]),
                                              "stress": metrics([r["stress"] for r in months]),
                                              "previous_spot_mean_pct": mean(r["previous_spot_pct"] for r in months)}
    for case in ("normal", "stress"):
        series = original["test"][case]["portfolios"]["selected"]["series"]
        report["test_windows"][case] = {str(n): rolling(series, n) for n in (3, 6, len(series))}
    save_report(report, REPORT)
    for year, row in report["earlier_years"].items():
        print(year, row["normal"]["mean_pct"], row["stress"]["mean_pct"], row["previous_spot_mean_pct"])


if __name__ == "__main__":
    main()
