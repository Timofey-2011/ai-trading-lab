"""Walk forward over early exits in the paper portfolio's breakout sleeve."""

import json
from math import isclose, prod
from pathlib import Path
from statistics import median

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
from scripts.evaluate_coordinator_netting import execution_cost
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import STRESS
from scripts.evaluate_synthetic_bear_year import REGIMES, REPORT as BEAR_REPORT, bear_moves
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts, full_months
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/breakout-ml-exit.json")
PRIMARY_EXIT = "12h_price_stop_with_btc"
CHECK_HOURS = (6, 12)
THRESHOLDS = (.55, .65)
PRICE_STOP = -.015
YEARS = range(2023, 2027)


def btc_confirmed_stop(position_move, btc_move):
    return (position_move <= PRICE_STOP) & (btc_move < 0)


PRICE_RULES = {
    "12h_price_stop": lambda s: s["adverse"] <= PRICE_STOP,
    "12h_price_stop_no_recovery": lambda s: s["adverse"] <= PRICE_STOP and s["recent_move"] <= 0,
    PRIMARY_EXIT: lambda s: btc_confirmed_stop(s["adverse"], s["btc_move"]),
    "12h_price_stop_volatility": lambda s: s["adverse"] <= -max(.015, .70*s["daily_vol"]),
    "12h_price_stop_2pct": lambda s: s["adverse"] <= -.02,
    "12h_price_stop_longs": lambda s: s["adverse"] <= PRICE_STOP and s["direction"] > 0,
    "12h_price_stop_shorts": lambda s: s["adverse"] <= PRICE_STOP and s["direction"] < 0,
    "12h_price_stop_volatility_or_btc": lambda s: (
        s["adverse"] <= PRICE_STOP and (s["adverse"] <= -.70*s["daily_vol"] or s["btc_move"] < 0)
    ),
}


def primary_exit_signals(signals, market, closes, start, stop):
    """Close the real virtual position while the original breakout signal runs in shadow."""
    protected = signals.copy()
    previous = np.zeros(signals.shape[1], dtype=signals.dtype)
    entry_hours = np.full(signals.shape[1], start, dtype=int)
    stopped = np.zeros(signals.shape[1], dtype=bool)
    pairs = np.arange(signals.shape[1])
    for i in range(start-1, stop-1, 6):
        desired = signals[i]
        changed = desired != previous
        entry_hours[changed] = i+1
        stopped[changed] = False
        due = (desired != 0) & (i+1-entry_hours == 12)
        entry = entry_hours[due]
        position_move = desired[due]*(closes[i, due]/market.opens[entry, pairs[due]]-1)
        btc_move = desired[due]*(closes[i, 0]/market.opens[entry, 0]-1)
        stopped[due] = btc_confirmed_stop(position_move, btc_move)
        protected[i:min(i+6, stop-1)] = np.where(stopped, 0, desired)
        previous = desired
    return protected


def exit_sample(market, closes, trade, entry, decision, balance):
    pair, direction, size = trade["pair_index"], trade["direction"], trade["quantity"]
    signal = decision-1
    entry_price = trade["entry_reference"]
    adverse = float(direction*(closes[signal, pair]/entry_price-1))
    observed_btc = closes[signal, 0]/market.opens[entry, 0]-1
    features = [
        direction, adverse, direction*observed_btc,
        direction*market.trends[6][signal, pair], direction*market.trends[24][signal, pair],
        direction*market.trends[168][signal, pair], direction*market.trends[24][signal, 0],
        market.daily_vol[signal, pair],
    ]
    # The signal uses the last closed candle. The opening quote only settles the virtual exit.
    price = market.opens[decision, pair]
    funding = -direction*size*(market.funding[decision, pair]-market.funding[entry, pair])
    costs = execution_cost(direction*size, entry_price, STRESS)+execution_cost(-direction*size, price, STRESS)
    net = direction*size*(price-entry_price)+funding-costs
    last_six_hours = float(direction*(closes[signal, pair]/closes[signal-6, pair]-1))
    return {"features": features, "adverse": adverse, "early_fraction": float(net/balance),
            "recent_move": last_six_hours, "btc_move": float(direction*observed_btc), "direction": direction,
            "daily_vol": float(market.daily_vol[entry-1, pair]),
            "better_early": int(net > trade["net_cents"])}


def collect(baseline, archives, windows, *, verify_baseline=True):
    references = {row["month"]: row for row in baseline}
    for contracts, years in archives:
        market, closes, bands, btc_trend = study_data(contracts)
        coins = len(contracts)
        for year, first_month, last_month in years:
            for month, start, stop in windows(market, year, first_month, last_month):
                row = references[month]
                signals = targets(closes, bands, btc_trend, start, stop, CHANNEL_RULE,
                                  **MODES["short_fast_break_1pct"])
                signals = no_late_entries(signals, start, stop, BREAKOUT_ENTRY_CUTOFF_HOURS)
                result = replay_month(market, signals, start, stop, 1, STRESS, BUDGET, forced_close=True,
                                      margin_share=1, vol_target=.025, fill_details=True)
                if verify_baseline and not isclose(result["return_pct"]*(1-row["trend_weight"]),
                                                  row["breakout_contribution_pp"], abs_tol=1e-10):
                    raise ValueError(f"Unmatched breakout benchmark: {month}")
                balances = [BUDGET/coins]*coins
                trades = []
                for trade in result["trade_log"]:
                    coin = trade["pair_index"]
                    balance = balances[coin]
                    entry = int(np.searchsorted(market.times, trade["entry_utc"]))
                    exit_index = int(np.searchsorted(market.times, trade["exit_utc"]))
                    samples = {hours: exit_sample(market, closes, trade, entry, entry+hours, balance)
                               for hours in CHECK_HOURS if entry+hours < exit_index}
                    trades.append({"coin": coin, "original_fraction": trade["net_cents"]/balance,
                                   "exit_utc": trade["exit_utc"], "samples": samples})
                    balances[coin] += trade["net_cents"]
                protected_signals = primary_exit_signals(signals, market, closes, start, stop)
                protected = replay_month(market, protected_signals, start, stop, 1, STRESS, BUDGET,
                                         forced_close=True, margin_share=1, vol_target=.025)
                protected_return = row["trend_contribution_pp"]+(1-row["trend_weight"])*protected["return_pct"]
                yield {**row, "direct_primary_pct": protected_return}, trades, coins, int(market.times[start])


def replay(row, trades, coins, *, hour, should_exit):
    portfolio = [1.0]*coins
    exits = useful = 0
    for trade in trades:
        fraction = trade["original_fraction"]
        sample = trade["samples"].get(hour)
        if sample is not None and should_exit(sample):
            fraction = sample["early_fraction"]
            exits += 1
            useful += sample["better_early"]
        portfolio[trade["coin"]] *= 1+fraction
    return {**row, "return_pct": row["trend_contribution_pp"]+
            (1-row["trend_weight"])*100*(sum(portfolio)/coins-1), "early_exits": exits, "helpful_exits": useful}


def probe_bear(months):
    """Freeze the final model and compare it with the rule on all fictional years."""
    data = json.loads(BASELINE.read_text(encoding="utf-8"))
    original = json.loads(BEAR_REPORT.read_text(encoding="utf-8"))["runs"]
    expected = {r["seed"]: r["compounded_pct"] for r in data["synthetic_bear"][PRIMARY_MODE]["runs"]}
    train = [t["samples"][12] for _, trades, _, _ in months for t in trades if 12 in t["samples"]]
    estimator = make_pipeline(StandardScaler(), LogisticRegression())
    estimator.fit([r["features"] for r in train], [r["better_early"] for r in train])
    parameters = {name: [] for name in ("control", *PRICE_RULES, "12h_ml_0.65")}
    for run in original:
        seed = run["seed"]
        contracts = fictional_contracts(seed=seed, regimes=REGIMES, generate_moves=bear_moves)
        input_rows = run["cases"]["stress"]["monthly"]
        # The bear source predates the entry cutoff. Reproduce the cutoff baseline from its legs.
        bear_months = list(collect(input_rows, ((contracts, [(YEAR, 1, 12)]),), full_months,
                                   verify_baseline=False))
        eligible = [t["samples"][12] for _, trades, _, _ in bear_months for t in trades if 12 in t["samples"]]
        predicted = estimator.predict_proba([s["features"] for s in eligible])[:, 1]
        scores = {id(s): float(p) for s, p in zip(eligible, predicted, strict=True)}
        decisions = {"control": lambda _: False, **PRICE_RULES,
                     "12h_ml_0.65": lambda s: scores[id(s)] >= .65}
        for label, decision in decisions.items():
            rows = [replay(row, trades, coins, hour=12, should_exit=decision) for row, trades, coins, _ in bear_months]
            if label == PRIMARY_EXIT:
                verify_direct(rows)
            stats = diagnostics(rows)
            if label == "control" and not isclose(stats["compounded_pct"], expected[seed], abs_tol=1e-10):
                raise ValueError(f"Unmatched synthetic seed {seed}")
            parameters[label].append({"seed": seed, **stats, "monthly": rows})
    return {name: {"median_pct": median(r["compounded_pct"] for r in outcomes),
                   "worst_pct": min(r["compounded_pct"] for r in outcomes),
                   "negative_years": sum(r["compounded_pct"] < 0 for r in outcomes), "runs": outcomes}
            for name, outcomes in parameters.items()}


def verify_direct(rows):
    for row in rows:
        if not isclose(row["return_pct"], row["direct_primary_pct"], abs_tol=1e-10):
            raise ValueError(f"Unmatched direct run {row['month']}")


def main():
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))["stress"][PRIMARY_MODE]["monthly"]
    months = list(collect(baseline, replay_archives(), periods))
    evaluation = {"control": []}
    model_scores = []
    for year in YEARS:
        test = [record for record in months if record[0]["month"].startswith(str(year))]
        cutoff = test[0][3]
        for row, trades, coins, _ in test:
            control = replay(row, trades, coins, hour=6, should_exit=lambda _: False)
            if not isclose(control["return_pct"], row["return_pct"], abs_tol=1e-10):
                raise ValueError(f"Unmatched resettled control: {row['month']}")
            evaluation["control"].append(control)
        for hour in CHECK_HOURS:
            train = [trade["samples"][hour] for _, trades, _, start in months if start < cutoff
                     for trade in trades if trade["exit_utc"] < cutoff and hour in trade["samples"]]
            labels = [r["better_early"] for r in train]
            estimator = make_pipeline(StandardScaler(), LogisticRegression())
            estimator.fit([t["features"] for t in train], labels)
            eligible = [t["samples"][hour] for _, trades, _, _ in test for t in trades if hour in t["samples"]]
            predictions = estimator.predict_proba([t["features"] for t in eligible])[:, 1]
            probabilities = {id(sample): float(probability)
                             for sample, probability in zip(eligible, predictions, strict=True)}
            outcomes = [s["better_early"] for s in eligible]
            prior = sum(labels)/len(labels)
            model_scores.append({
                "year": year, "hour": hour, "train_trades": len(train), "test_trades": len(outcomes),
                "auc": roc_auc_score(outcomes, predictions), "brier": brier_score_loss(outcomes, predictions),
                "brier_base_rate": brier_score_loss(outcomes, [prior]*len(outcomes)),
            })
            decisions = {f"{hour}h_price_stop": lambda s: s["adverse"] <= PRICE_STOP}
            if hour == 12:
                decisions.update(PRICE_RULES)
            decisions.update({f"{hour}h_ml_{p:.2f}": lambda sample, p=p: probabilities[id(sample)] >= p for p in THRESHOLDS})
            for name, decision in decisions.items():
                evaluation.setdefault(name, []).extend(replay(row, trades, coins, hour=hour, should_exit=decision)
                                                       for row, trades, coins, _ in test)
    report = {"strategy_status": {"primary_mode": PRIMARY_EXIT, "cost_case": "stress",
                                  "check_after_hours": 12, "adverse_move_pct": 1.5,
                                  "require_btc_adverse": True, "breakout_entry_cutoff_hours": 24},
              "model_scores": model_scores, "variants": {}}
    for name, rows in evaluation.items():
        result = {**diagnostics(rows), "early_exits": sum(r["early_exits"] for r in rows),
                  "helpful_exits": sum(r["helpful_exits"] for r in rows)}
        report["variants"][name] = {
            "overall": result, "monthly": rows,
            "by_year": {str(year): diagnostics([r for r in rows if r["month"].startswith(str(year))]) for year in YEARS},
        }
        print(name, round(result["compounded_pct"], 2), result["early_exits"], result["helpful_exits"], result["negative"])
    report["synthetic_bear"] = probe_bear(months)
    report["price_rules_history"] = {}
    for name, decision in {"control": lambda _: False, **PRICE_RULES}.items():
        rows = [replay(row, trades, coins, hour=12, should_exit=decision) for row, trades, coins, _ in months]
        if name == PRIMARY_EXIT:
            verify_direct(rows)
        years = {str(year): diagnostics([r for r in rows if r["month"].startswith(str(year))])
                 for year in range(2020, 2027)}
        report["price_rules_history"][name] = {"overall": diagnostics(rows), "by_year": years, "monthly": rows}
        print("full", name, round(report["price_rules_history"][name]["overall"]["compounded_pct"], 2),
              round(years["2022"]["compounded_pct"], 2),
              round(report["synthetic_bear"][name]["median_pct"], 2),
              round(report["synthetic_bear"][name]["worst_pct"], 2))
    save_report(report, REPORT)
    print(json.dumps(model_scores))


if __name__ == "__main__":
    main()
