"""Fit a causal classifier for candidate entries in the virtual breakout sleeve."""

import json
from math import isclose, prod
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lab.intraday_evolution import replay_month
from scripts.audit_coordinator_losses import replay_archives
from scripts.evaluate_adaptive_entries import periods
from scripts.evaluate_channel_breakouts import study_data, targets
from scripts.evaluate_coordinator_chop import diagnostics
from scripts.evaluate_coordinator_costs import (
    BREAKOUT_ENTRY_CUTOFF_HOURS, CHANNEL_RULE, MODES, PRIMARY_MODE, REPORT as BASELINE, no_late_entries,
)
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import STRESS
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/breakout-ml-filter.json")
THRESHOLDS = (.40, .50)


def collect():
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))["stress"][PRIMARY_MODE]["monthly"]
    reference = {row["month"]: row for row in baseline}
    for contracts, years in replay_archives():
        market, closes, bands, btc_trend = study_data(contracts)
        coins = len(contracts)
        for year, first_month, last_month in years:
            for month, start, stop in periods(market, year, first_month, last_month):
                row = reference[month]
                signal = targets(closes, bands, btc_trend, start, stop, CHANNEL_RULE, **MODES["short_fast_break_1pct"])
                signal = no_late_entries(signal, start, stop, BREAKOUT_ENTRY_CUTOFF_HOURS)
                result = replay_month(market, signal, start, stop, 1, STRESS, BUDGET,
                                      forced_close=True, margin_share=1, vol_target=.025, trade_details=True)
                if not isclose(result["return_pct"]*(1-row["trend_weight"]), row["breakout_contribution_pp"],
                               abs_tol=1e-10):
                    raise ValueError(f"Unmatched breakout benchmark: {month}")
                balances = [BUDGET/coins]*coins
                trades = []
                for trade in result["trade_log"]:
                    coin = trade["pair_index"]
                    side = trade["direction"]
                    signal_hour = np.searchsorted(market.times, trade["entry_utc"])-1
                    pnl = trade["net_cents"]
                    features = [side, *[float(coin == j) for j in range(coins)],
                                *[float(side*market.trends[h][signal_hour, coin]) for h in (6, 24, 48, 168)],
                                float(side*market.trends[24][signal_hour, 0]),
                                float(side*btc_trend[signal_hour]), float(market.daily_vol[signal_hour, coin]),
                                float(market.daily_vol[signal_hour, 0])]
                    trades.append({"coin": coin, "features": features, "return_fraction": pnl/balances[coin],
                                   "profitable": int(pnl > 0), "exit_utc": trade["exit_utc"]})
                    balances[coin] += pnl
                yield row, trades, coins, int(market.times[start])


def main():
    months = list(collect())
    evaluation = {threshold: [] for threshold in THRESHOLDS}
    baseline = []
    model_scores = []
    for year in range(2023, 2027):
        test = [record for record in months if record[0]["month"].startswith(str(year))]
        cutoff = test[0][3]
        train = [trade for _, trades, _, start in months if start < cutoff for trade in trades if trade["exit_utc"] < cutoff]
        labels = [r["profitable"] for r in train]
        estimator = make_pipeline(StandardScaler(), LogisticRegression(C=.25))
        estimator.fit([t["features"] for t in train], labels)
        annual_predictions, outcomes = [], []
        for row, trades, coins, _ in test:
            predictions = estimator.predict_proba([t["features"] for t in trades])[:, 1] if trades else []
            annual_predictions.extend(predictions)
            outcomes.extend(t["profitable"] for t in trades)
            baseline.append(row)
            for threshold in THRESHOLDS:
                taken = [t for t, probability in zip(trades, predictions, strict=True) if probability >= threshold]
                factors = [prod(1+t["return_fraction"] for t in taken if t["coin"] == coin) for coin in range(coins)]
                revised = row["trend_contribution_pp"]+(1-row["trend_weight"])*100*(sum(factors)/coins-1)
                evaluation[threshold].append({
                    **row, "return_pct": revised, "trades": row["trend_trades"]+len(taken),
                    "breakout_trades": len(taken), "winning_breakouts": sum(t["profitable"] for t in taken),
                })
        prior = sum(labels)/len(labels)
        model_scores.append({"year": year, "train_trades": len(train), "test_trades": len(outcomes),
                             "actual_profitable": sum(outcomes),
                             "auc": roc_auc_score(outcomes, annual_predictions),
                             "brier": brier_score_loss(outcomes, annual_predictions),
                             "brier_base_rate": brier_score_loss(outcomes, [prior]*len(outcomes))})
    variants = {"control": baseline, **{str(threshold): rows for threshold, rows in evaluation.items()}}
    report = {"model_scores": model_scores, "variants": {}}
    for label, rows in variants.items():
        report["variants"][label] = {"overall": diagnostics(rows), "monthly": rows,
                                      "breakout_trades": sum(r["breakout_trades"] for r in rows),
                                      "by_year": {str(year): diagnostics([r for r in rows if r["month"].startswith(str(year))])
                                                  for year in range(2023, 2027)}}
        print(label, round(report["variants"][label]["overall"]["compounded_pct"], 2),
              report["variants"][label]["breakout_trades"])
    save_report(report, REPORT)
    print(json.dumps(model_scores))


if __name__ == "__main__":
    main()
