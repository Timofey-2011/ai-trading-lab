"""Fit direct net-return models and check the frozen choice on a separate month."""

import argparse
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from lab.execution import ExecutionCosts
from lab.main import create_app
from lab.research_archive import ROOT
from lab.research_data import FEATURES, forward_returns
from lab.walk_forward import SEED, bootstrap_days, labeled, legacy, matched_random, portfolio, score
from scripts.evaluate_walk_forward import load_snapshot, save_report


PAIRS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
TRAIN = tuple(date(2025, 9, day) for day in (2, 5, 8, 11, 15, 18, 22, 26))
VALIDATION = tuple(date(2025, 10, day) for day in (2, 6, 10, 14, 18, 22, 26, 30))
TEST = tuple(date(2025, 11, day) for day in (2, 5, 8, 11, 14, 17, 20, 23, 26, 29))
HORIZONS = (12, 24, 48, 96)
MARGINS_BPS = (0, 10, 25, 50)
COSTS = ExecutionCosts(10, 4, 3)
STRESS = ExecutionCosts(15, 6, 5)
REPEATS = 30


def reframe(day, horizon, costs):
    setup = {**day.setup, **asdict(costs), "horizon": horizon}
    opens = np.asarray([[bar["open"] for bar in bars[setup["warmup"]:]]
                        for bars in day.candles.values()]).T
    return replace(day, setup=setup, entry_returns=forward_returns(opens, horizon, costs))


def predict(model, kind, day):
    features = day.features.reshape(-1, len(FEATURES))
    predictions = model.booster_.predict(features, num_threads=1) if kind == "lightgbm" else model.predict(features)
    return predictions.reshape(day.entry_returns.shape)


def schedule_for(day, estimates, margin):
    gate = (estimates > margin) & np.isfinite(day.entry_returns)
    return {(int(cursor), pair) for column, pair in enumerate(day.candles) for cursor in np.flatnonzero(gate[:, column])}


def metrics(day, opportunities):
    budget = day.setup["budget"]
    row = score(portfolio(day, opportunities), budget, len(opportunities))
    return row | {"gross_before_costs_cents": row["net_cents"] + row["fees_cents"] + row["friction_cents"]}


def total(rows):
    return {key: sum(row[key] for row in rows) for key in
            ("net_cents", "trades", "fees_cents", "friction_cents", "gross_before_costs_cents", "profitable_trades")}


def select(train, validation):
    experiments = []
    for horizon in HORIZONS:
        train_days, val_days = ([reframe(day, horizon, COSTS) for day in group] for group in (train, validation))
        x, y = labeled(train_days, "entry_returns", list(range(len(FEATURES))))
        models = {
            "ridge": make_pipeline(StandardScaler(), Ridge(alpha=100)),
            "lightgbm": LGBMRegressor(n_estimators=64, num_leaves=7, max_depth=3, min_child_samples=120,
                                      learning_rate=.05, random_state=SEED, n_jobs=1, verbosity=-1,
                                      deterministic=True, force_col_wise=True),
        }
        for kind, model in models.items():
            model.fit(x, y * 10_000)
            forecasts = [predict(model, kind, day) for day in val_days]
            for margin in MARGINS_BPS:
                rows = [metrics(day, schedule_for(day, forecast, margin))
                        for day, forecast in zip(val_days, forecasts, strict=True)]
                outcome = total(rows)
                outcome["positive_days"] = sum(row["net_cents"] > 0 for row in rows)
                outcome["worst_drawdown_pct"] = max(row["drawdown_pct"] for row in rows)
                # Require activity across multiple days before considering an active policy.
                eligible = (outcome["trades"] >= 12 and outcome["positive_days"] >= 3
                            and outcome["worst_drawdown_pct"] <= 5)
                experiments.append(({"model": kind, "horizon": horizon, "margin_bps": margin, "eligible": eligible,
                                     "validation": outcome}, model))
    ranked = [item for item in experiments if item[0]["eligible"]]
    best = max(ranked, key=lambda item: item[0]["validation"]["net_cents"], default=None)
    return experiments, best


def evaluate(test, candidate, model):
    days, baselines = [], np.zeros(REPEATS, dtype=int)
    for original in test:
        day = reframe(original, candidate["horizon"], COSTS)
        opportunities = schedule_for(day, predict(model, candidate["model"], day), candidate["margin_bps"])
        trials = np.asarray([metrics(day, draw)["net_cents"] for draw in matched_random(day, opportunities, REPEATS)])
        baselines += trials
        days.append({
            "day": day.setup["day"], "net_model": metrics(day, opportunities),
            "legacy_60_minutes": metrics(original, legacy(original)),
            "stressed_costs": metrics(reframe(day, candidate["horizon"], STRESS), opportunities),
            "random_median_cents": float(np.median(trials)),
        })
    return {
        "days": days,
        "totals": {key: total([day[key] for day in days]) for key in ("net_model", "legacy_60_minutes", "stressed_costs")},
        "random_net_cents": {"runs": REPEATS, "median": float(np.median(baselines)),
                             "range_90": np.quantile(baselines, [.05, .95]).tolist()},
        "net_vs_cash_mean_day_ci95": bootstrap_days([day["net_model"]["net_cents"] for day in days]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".local/net-return.json"))
    args = parser.parse_args()
    report = {"version": 1, "pairs": PAIRS, "seed": SEED, "costs": asdict(COSTS), "stress_costs": asdict(STRESS),
              "snapshots": {}, "partitions": {name: [day.isoformat() for day in group] for name, group in
                                              (("train", TRAIN), ("validation", VALIDATION), ("test", TEST))}}
    with TestClient(create_app(ROOT / "market-cache.sqlite3", serve_ui=False)) as client, threadpool_limits(limits=1):
        def load_group(group):
            days = []
            for date_ in group:
                day, _ = load_snapshot(client.app.state.market, date_, PAIRS, COSTS)
                report["snapshots"][date_.isoformat()] = day.provenance
                print("snapshot", date_, day.provenance["minutes_sha256"], flush=True)
                days.append(day)
            return days

        assert TRAIN[-1] < VALIDATION[0] and VALIDATION[-1] < TEST[0]
        train, validation = load_group(TRAIN), load_group(VALIDATION)
        experiments, best = select(train, validation)
        report["validation"] = [row for row, _ in experiments]
        if best:
            candidate, model = best
            active = candidate["validation"]["net_cents"] > 0
            report["selected"] = candidate if active else {"model": "cash"}
            report["best_active_candidate"] = candidate
            print("frozen", report["selected"], "active_candidate", candidate, flush=True)
            save_report(report, args.output)
            report["holdout"] = evaluate(load_group(TEST), candidate, model)
        else:
            report["selected"] = {"model": "cash"}
            test = load_group(TEST)
            report["holdout"] = {"totals": {"legacy_60_minutes": total([metrics(day, legacy(day)) for day in test])}}
        report["holdout"]["cash_net_cents"] = 0
        save_report(report, args.output)
        print("holdout", report["holdout"]["totals"], flush=True)


if __name__ == "__main__":
    main()
