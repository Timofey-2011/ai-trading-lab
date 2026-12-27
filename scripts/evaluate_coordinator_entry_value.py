"""Screen low-value coordinator entries using only completed shadow trades."""

import json
from itertools import product
from math import isclose
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_failed_entries import WINDOWS
from scripts.evaluate_coordinator_forecast_execution import BASE, monthly_stats, summarize
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_defensive_90h_drawdown import keep_confirmed_entries
from scripts.evaluate_defensive_profit import build_bands
from scripts.evaluate_filtered_trend_forecast import forecast_features
from scripts.evaluate_walk_forward import save_report
from scripts.filtered_coordinator_signals import prepare_gates, settle, signals, weekly_reversal_gate
from scripts.publish_primary_coordinator import ACTIVE_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-entry-value.json")
RULES = {
    f"{leg}_{label}_{q}pct": (leg, label, q/100)
    for leg, label, q in product(("trend", "breakout", "both"), ("net_return", "downside"), (10, 20, 30))
}


def describe_entries(data, targets, other, trades, first, last):
    market = data[0]
    visible = targets[first-1:last-1]
    change = np.vstack((np.ones_like(visible[:1], dtype=bool), visible[1:] != visible[:-1]))
    offsets, pairs = np.nonzero(change & (visible != 0))
    at = first-1+offsets
    direction = targets[at, pairs]
    features = forecast_features(data, at, pairs)
    extra = np.column_stack((direction, direction*other[at, pairs], direction*market.pressure[at, pairs],
                             direction*market.pressure[at, 0], pairs == 1, pairs == 2))
    features = np.column_stack((features[:, :-4]*direction[:, None], features[:, -4:], extra))
    by_entry = {(trade["entry_utc"], trade["pair_index"]): trade for trade in trades}
    complete = []
    for index, (offset, pair) in enumerate(zip(offsets, pairs, strict=True)):
        trade = by_entry.get((market.times[first+offset], pair))
        if trade is None:
            continue
        notional = trade["quantity"]*trade["entry_reference"]
        if notional > 0:
            complete.append((trade["exit_utc"], features[index], 100*trade["net_cents"]/notional,
                             100*max(0., -trade["price_pnl_cents"])/notional))
    return offsets, pairs, features, complete


def score_entries(history, features, now):
    complete = [row for row in history if row[0] < now]
    if len(complete) < 70 or not len(features):
        return {}, len(complete)
    training = np.asarray([row[1] for row in complete])
    predictions = {}
    for label, column, sign in (("net_return", 2, 1), ("downside", 3, -1)):
        values = np.asarray([row[column] for row in complete])
        bounds = np.quantile(values, (.05, .95))
        model = make_pipeline(StandardScaler(), Ridge(alpha=40))
        model.fit(training, np.clip(values, *bounds)*sign)
        predictions[label] = model.predict(training), model.predict(features)
    return predictions, len(complete)


def evaluate(frozen, allocations):
    rows = {key: [] for key in (BASE, *RULES)}
    history = {"trend": [], "breakout": []}
    training_sizes = []
    previous_market = None
    for (data, _, month, first, last), allocation in zip(historical_windows(), allocations, strict=True):
        if month != allocation["month"]:
            raise ValueError(f"Allocation mismatch in {month}")
        market = data[0]
        if market is not previous_market:
            bands, gates = build_bands(data)["short_exit_90h"], prepare_gates(data)
            btc_gate = weekly_reversal_gate(market)
            previous_market = market
        trend, breakout = signals(data, frozen, bands, gates, first, last, allocation)
        plans = {"trend": keep_confirmed_entries(trend, btc_gate[first-1:last-1], first, last),
                 "breakout": breakout}
        cache = {}

        def replay(plan):
            key = plan[first-1:last-1].tobytes()
            if key not in cache:
                cache[key] = settle(market, plan, first, last, fill_details=True)
            return cache[key]

        inputs, fitted = {}, {"month": month}
        for leg, other in (("trend", "breakout"), ("breakout", "trend")):
            plan = plans[leg]
            offsets, pairs, features, complete = describe_entries(data, plan, plans[other], replay(plan)["trade_log"],
                                                                  first, last)
            predictions, fitted[leg] = score_entries(history[leg], features, market.times[first])
            inputs[leg] = offsets, pairs, predictions
            history[leg].extend(complete)
        training_sizes.append(fitted)

        weight, invested = allocation["trend_weight"], allocation["invested_share"]
        for key in rows:
            filtered = plans.copy()
            if key != BASE:
                sleeve, label, quantile = RULES[key]
                for leg in plans:
                    offsets, pairs, predictions = inputs[leg]
                    if sleeve not in (leg, "both") or label not in predictions:
                        continue
                    training, expected = predictions[label]
                    allowed = np.ones_like(plans[leg][first-1:last-1], dtype=bool)
                    allowed[offsets, pairs] = expected >= np.quantile(training, quantile)
                    filtered[leg] = keep_confirmed_entries(plans[leg], allowed, first, last)
            stats = monthly_stats(((invested*weight, replay(filtered["trend"])),
                                   (invested*(1-weight), replay(filtered["breakout"]))), month)
            if key == BASE and not isclose(stats["baseline_pct"], allocation["return_pct"], abs_tol=1e-9):
                raise ValueError(f"Published baseline does not reconcile in {month}")
            rows[key].append(stats)
    return rows, training_sizes


def improves(result, base):
    return (result["wrong_way_pct"] < base["wrong_way_pct"]
            and result["wrong_price_pnl_cents"] < base["wrong_price_pnl_cents"]
            and result["net_cost_cents"] < base["net_cost_cents"]
            and result["unnetted"]["annualized_pct"] >= base["unnetted"]["annualized_pct"])


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    published = json.loads(PRIMARY_REPORT.read_text(encoding="utf-8"))
    monthly, training_sizes = evaluate(frozen, published[ACTIVE_MODE]["monthly"])
    scores = {key: {period: summarize(rows, *bounds) for period, bounds in WINDOWS.items()}
              for key, rows in monthly.items()}
    base = scores[BASE]
    selected = [key for key, periods in scores.items() if key != BASE and improves(periods["development"], base["development"])]
    passed = [key for key in selected if improves(scores[key]["later"], base["later"])]
    save_report({"strategy": ACTIVE_MODE, "rules": RULES, "windows": WINDOWS, "scores": scores,
                 "development_pass": selected, "later_pass": passed, "training_sizes": training_sizes,
                 "monthly": monthly}, REPORT)
    print("Selected:", selected, "Confirmed:", passed)


if __name__ == "__main__":
    main()
