"""Fit signed agent weights and test their net returns on two later periods."""

from collections import Counter, defaultdict
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from lab.main import create_app
from lab.research_archive import ROOT
from lab.research_data import FEATURES, ROLES
from lab.walk_forward import bootstrap_days, legacy, portfolio, score
from scripts.evaluate_matched_entries import random_schedule
from scripts.evaluate_net_return import COSTS, PAIRS, STRESS, TRAIN, VALIDATION, reframe
from scripts.evaluate_walk_forward import load_snapshot, save_report


HORIZON = 6
TEST = (
    tuple(date(2026, 3, day) for day in (3, 6, 10, 13, 19, 26)),
    tuple(date(2026, 4, day) for day in (3, 7, 11, 16, 20, 24)),
)
VARIANTS = {
    "global": ROLES,
    "by_regime": ROLES,
    "without_chart": tuple(role for role in ROLES if role != "chart"),
    "without_candles": tuple(role for role in ROLES if role != "candles"),
    "without_patterns": tuple(role for role in ROLES if role not in ("chart", "candles")),
}
REGIME = FEATURES.index("regime")


def matrix(day, roles, by_regime):
    features = day.features
    columns = features[..., [FEATURES.index(role) for role in roles]]
    if not by_regime:
        return columns
    regime = features[..., REGIME, None]
    return np.concatenate([columns, columns * (regime == -1), columns * (regime == 1),
                           regime == -1, regime == 1], axis=-1)


def eligible(day):
    return np.isfinite(day.entry_returns) & (day.features[..., :len(ROLES)] > 0).any(axis=-1)


def fit(train, roles, by_regime):
    x = np.concatenate([matrix(day, roles, by_regime)[eligible(day)] for day in train])
    y = np.concatenate([day.entry_returns[eligible(day)] * 10_000 for day in train])
    model = Ridge(alpha=150).fit(x, y)
    return model, float(np.quantile(model.predict(x), .85)), len(y)


def entries(day, model, roles, by_regime, threshold, confirm):
    fields = matrix(day, roles, by_regime)
    predictions = model.predict(fields.reshape(-1, fields.shape[-1])).reshape(day.entry_returns.shape)
    allowed = eligible(day) & (predictions > threshold)
    if confirm:
        chart, candle = (day.features[..., FEATURES.index(role)] for role in ("chart", "candles"))
        allowed &= ((chart > 0) | (candle > 0)) & (chart >= 0) & (candle >= 0)
    return {(int(cursor), pair) for column, pair in enumerate(day.candles)
            for cursor in np.flatnonzero(allowed[:, column])}


def performance(days, schedules, costs=COSTS):
    rows = []
    for day, schedule in zip(days, schedules, strict=True):
        setup = {**day.setup, **asdict(costs)}
        rows.append(score(portfolio(replace(day, setup=setup), schedule), setup["budget"], len(schedule)))
    return {"net_cents": sum(row["net_cents"] for row in rows), "trades": sum(row["trades"] for row in rows),
            "signals": sum(row["signals"] for row in rows), "positive_days": sum(row["net_cents"] > 0 for row in rows),
            "max_drawdown_pct": max(row["drawdown_pct"] for row in rows),
            "mean_daily_net_ci95_cents": bootstrap_days([row["net_cents"] for row in rows])}


def matched_returns(days, schedules):
    rng = np.random.default_rng(42)
    controls = np.zeros(1000)
    actual = []
    for day, schedule in zip(days, schedules, strict=True):
        groups, counts = defaultdict(list), Counter()
        mask = eligible(day)
        for column, pair in enumerate(day.candles):
            for cursor in np.flatnonzero(mask[:, column]):
                point = (int(cursor), pair)
                key = (pair, (int(cursor) + 1) // 12, int(day.features[cursor, column, REGIME]))
                value = float(day.entry_returns[cursor, column] * 10_000)
                groups[key].append((point, value))
                if point in schedule:
                    actual.append(value)
                    counts[key] += 1
        controls += [sum(random_schedule(groups, counts, rng).values()) for _ in range(len(controls))]
    return {"entries": len(actual), "mean_bps": float(np.mean(actual)) if actual else None,
            "matched_median_bps": float(np.median(controls) / len(actual)) if actual else None}


def main():
    assert TRAIN[-1] < VALIDATION[0] and VALIDATION[-1] < TEST[0][0] and TEST[0][-1] < TEST[1][0]
    report = {"training": [day.isoformat() for day in TRAIN], "validation": [day.isoformat() for day in VALIDATION],
              "snapshots": {}, "weights": {}, "windows": [], "costs": asdict(COSTS), "stress_costs": asdict(STRESS)}
    with TestClient(create_app(ROOT / "market-cache.sqlite3", serve_ui=False)) as client, threadpool_limits(limits=1):
        def load(dates):
            days = []
            for date_ in dates:
                day, _ = load_snapshot(client.app.state.market, date_, PAIRS, COSTS)
                report["snapshots"][date_.isoformat()] = day.provenance["minutes_sha256"]
                days.append(reframe(day, HORIZON, COSTS))
                print("snapshot", date_, flush=True)
            return days

        train, validation = load(TRAIN), load(VALIDATION)
        validation_scores, settings = {}, {}
        for name, roles in VARIANTS.items():
            contextual = name == "by_regime"
            model, quantile, samples = fit(train, roles, contextual)
            labels = list(roles)
            if contextual:
                labels += [f"{role}_{regime}" for regime in ("down", "up") for role in roles] + ["down", "up"]
            report["weights"][name] = {"samples": samples, "intercept_bps": float(model.intercept_),
                                       "coefficients": dict(zip(labels, model.coef_.tolist(), strict=True))}
            for threshold_name, threshold in (("positive", 0.0), ("top_15pct", quantile)):
                for confirm in ((False, True) if name == "global" else (False,)):
                    key = f"{name}_{threshold_name}{'_patterns_confirmed' if confirm else ''}"
                    params = (model, roles, contextual, threshold, confirm)
                    settings[key] = params
                    validation_scores[key] = performance(validation, [entries(day, *params) for day in validation])
        report["validation_scores"] = validation_scores
        report["equal_validation"] = performance(validation, [legacy(day) for day in validation])
        eligible_models = [key for key, row in validation_scores.items() if row["trades"] >= 30]
        best = max(eligible_models, key=lambda key: validation_scores[key]["net_cents"], default=None)
        report["diagnostic_choice"] = best
        report["selected"] = best if best and validation_scores[best]["net_cents"] > 0 else "cash"
        print("selection", report["selected"], "active candidate", best, flush=True)
        del train, validation

        for dates in TEST:
            days = load(dates)
            variants = {"equal": performance(days, [legacy(day) for day in days])}
            for key, params in settings.items():
                schedules = [entries(day, *params) for day in days]
                variants[key] = performance(days, schedules)
                if key == best:
                    variants[key]["matched"] = matched_returns(days, schedules)
                    variants[key]["higher_costs"] = performance(days, schedules, STRESS)
            report["windows"].append({"dates": [day.isoformat() for day in dates], "variants": variants})
            save_report(report, Path(".local/agent-weights.json"))
            print("window", dates[0], dates[-1], "equal", variants["equal"], "active",
                  variants.get(best) if best else None, flush=True)


if __name__ == "__main__":
    main()
