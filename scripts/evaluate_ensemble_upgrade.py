"""Compare direct net-return models in chronological virtual-portfolio experiments."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from lab.ensemble_research import BASE_FEATURES, BOOK_FEATURES, FEATURE_NAMES, book_asof, market_context
from lab.ensemble_research import VOTE_NAMES, merge_votes, summarize_entries, vote_correlations
from lab.main import create_app
from lab.research_archive import ROOT, read_depth_rows
from lab.walk_forward import SEED, matched_random
from scripts.evaluate_ranked_entry_rl import COSTS, PAIRS, STRESS, dates, run, snapshot, training_targets
from scripts.evaluate_walk_forward import save_report


SPRING = dates(3, (3, 6, 10, 13, 19, 26)) + dates(4, (3, 7, 11, 16, 20, 24))
MAY = dates(5, (2, 5, 9, 13, 19, 25))
JUNE = dates(6, (2, 5, 9, 13, 19, 25))
JULY = dates(7, (2, 5, 9, 13, 19, 25))
AUGUST = dates(8, (3, 7, 11, 16, 22, 29))
SEPTEMBER = dates(9, (1, 4, 8, 12, 20, 26))
NOVEMBER = dates(11, (13, 14, 15, 19, 20, 22, 25, 26, 27, 30))
PRICE_FOLDS = ((SPRING, MAY, JUNE), (SPRING + MAY + JUNE, JULY, AUGUST),
               (SPRING + MAY + JUNE + JULY + AUGUST, SEPTEMBER, NOVEMBER))
BOOK_FOLDS = ((tuple(dates(month, (1,))[0] for month in (1, 2, 3, 4)),
               dates(5, (1,)) + dates(6, (1,)),
               tuple(dates(month, (1,))[0] for month in (7, 8, 9, 10, 11, 12))),)
MIN_VALIDATION_TRADES = 30
MIN_TEST_TRADES = 30
MIN_TEST_DAYS = 5
EDGE_BPS = 10
RANDOM_RUNS = 20
PORTIONS = {"top_5": .05, "top_10": .10, "top_20": .20}
FEATURE_BLOCKS = {
    "votes": tuple(range(6)),
    "context": tuple(range(len(BASE_FEATURES), len(FEATURE_NAMES) - len(BOOK_FEATURES))),
    "votes_context": tuple(index for index in range(len(FEATURE_NAMES) - len(BOOK_FEATURES)) if index != 6),
    "votes_context_flow": tuple(range(len(FEATURE_NAMES) - len(BOOK_FEATURES))),
    "without_patterns": tuple(range(2, len(FEATURE_NAMES) - len(BOOK_FEATURES))),
    "merged_votes": tuple(range(len(FEATURE_NAMES) - len(BOOK_FEATURES))),
    "lightgbm": tuple(range(len(FEATURE_NAMES) - len(BOOK_FEATURES))),
    "book": tuple(range(len(FEATURE_NAMES))),
}


@dataclass
class EntryDay:
    snapshot: object
    points: list
    features: np.ndarray
    targets: np.ndarray
    entry_returns: np.ndarray
    book_covered: int
    possible: int
    book_sources: list

    @property
    def setup(self):
        return self.snapshot.setup

    @property
    def candles(self):
        return self.snapshot.candles


def prepare(market, date, use_book):
    day = snapshot(market, date, include_all_entries=True)
    day.setup["entry_allocation_pct"] = 20
    first = day.setup["start"] * 1000
    books = {pair: read_depth_rows(ROOT, pair, first - 60_000, first + 86_400_000) for pair in PAIRS}
    times = {pair: [row["observed_ms"] for row in rows] for pair, rows in books.items()}
    sources = sorted({row["source"] for rows in books.values() for row in rows})
    points, features, targets = [], [], []
    returns = np.full((day.setup["count"], len(PAIRS)), np.nan)
    covered = 0
    for (cursor, pair), base, target in zip(day.candidates, day.features, training_targets(day), strict=True):
        index = cursor + day.setup["warmup"]
        book = book_asof(books[pair], times[pair], day.candles[pair][index]["close_time"] * 1000)
        covered += book is not None
        if use_book and book is None:
            continue
        points.append((cursor, pair))
        features.append([*base, *market_context(day.candles, index, pair), *(book if book else [0, 0])])
        targets.append(target)
        returns[cursor, PAIRS.index(pair)] = target
    if not points:
        raise RuntimeError(f"No usable observations for {date}. Import the required UTC book archives first.")
    return EntryDay(day, points, np.asarray(features), np.asarray(targets), returns,
                    covered, len(day.candidates), sources)


def model_for(name):
    if name == "lightgbm":
        return LGBMRegressor(n_estimators=64, num_leaves=7, max_depth=3, min_child_samples=120, learning_rate=.05,
                             random_state=SEED, n_jobs=1, verbosity=-1, deterministic=True, force_col_wise=True)
    return make_pipeline(StandardScaler(), Ridge(alpha=150))


def design(name, features, merge):
    x = features[:, FEATURE_BLOCKS[name]]
    return merge_votes(x, merge) if name == "merged_votes" else x


def forecast(model, name, features, merge):
    x = design(name, features, merge)
    return model.booster_.predict(x, num_threads=1) if name == "lightgbm" else model.predict(x)


def schedule(day, scores, threshold):
    return {point: float(value) for point, value in zip(day.points, scores, strict=True) if value >= threshold}


def portfolio_metrics(day, selected, costs=COSTS):
    votes = []
    for cursor, row in enumerate(day.snapshot.votes):
        entries = {}
        for pair, vote in row.items():
            point = (cursor, pair)
            entry = {**vote, "vote": "up" if point in selected else "skip"}
            if isinstance(selected, dict) and point in selected:
                entry["entry_score_bps"] = selected[point]
            entries[pair] = entry
        votes.append(entries)
    state, summary = run(day.snapshot, votes, "ensemble", costs=costs)
    sales = [fill["result"] for fill in state["fills"] if fill["side"] == "sell"]
    net, fees, friction = (summary[key] for key in ("net_cents", "fees_cents", "friction_cents"))
    return {"day": day.setup["day"], "signals": len(selected), **summary,
            "gross_cents": net + fees + friction, "losses": sum(value < 0 for value in sales),
            "loss_sum_cents": sum(value for value in sales if value < 0),
            "win_sum_cents": sum(value for value in sales if value > 0)}


def evaluate(days, selections, costs=COSTS):
    rows = [portfolio_metrics(day, orders, costs) for day, orders in zip(days, selections, strict=True)]
    return summarize_entries(rows)


def random_benchmark(days, selections):
    nets = np.zeros(RANDOM_RUNS, dtype=int)
    for day, orders in zip(days, selections, strict=True):
        nets += [portfolio_metrics(day, sample)["net_cents"]
                 for sample in matched_random(day, orders, RANDOM_RUNS)]
    return {"runs": RANDOM_RUNS, "net_median_cents": float(np.median(nets)),
            "net_range90_cents": np.quantile(nets, [.05, .95]).tolist()}


def evaluate_fold(train, validation, test, use_book, index, count):
    features = np.concatenate([day.features for day in train])
    targets = np.concatenate([day.targets for day in train])
    correlations = vote_correlations(features)
    merged = next((row for row in correlations if row["correlation"] >= .70), None)
    merge = tuple(VOTE_NAMES.index(name) for name in merged["agents"]) if merged else None
    names = ("votes_context_flow", "book") if use_book else tuple(name for name in FEATURE_BLOCKS if name != "book")
    models, thresholds, diagnostics = {}, {}, {}
    for name in names:
        model = model_for(name)
        model.fit(design(name, features, merge), targets)
        models[name] = model
        training_scores = forecast(model, name, features, merge)
        thresholds[name] = {"edge": EDGE_BPS, **{key: float(np.quantile(training_scores, 1 - portion))
                                                for key, portion in PORTIONS.items()}}
        forecasts = [forecast(model, name, day.features, merge) for day in validation]
        diagnostics[name] = {key: evaluate(validation, [schedule(day, values, threshold)
                                                        for day, values in zip(validation, forecasts, strict=True)])
                             for key, threshold in thresholds[name].items()}

    eligible = [name for name in names if diagnostics[name]["edge"]["trades"] >= MIN_VALIDATION_TRADES
                and diagnostics[name]["edge"]["net_cents"] > 0]
    choice = (max(eligible, key=lambda name: diagnostics[name]["edge"]["net_cents"]) if eligible
              else max(names, key=lambda name: diagnostics[name]["top_10"]["net_cents"]))
    baseline = [{(cursor, pair) for cursor, pair in day.points
                 if day.snapshot.votes[cursor][pair]["vote"] == "up"} for day in test]
    benchmarks = {"legacy": evaluate(test, baseline),
                  "cash": evaluate(test, [set() for _ in test]),
                  "legacy_random": random_benchmark(test, baseline)}
    for name in names:
        scores = [forecast(models[name], name, day.features, merge) for day in test]
        benchmarks[name] = {}
        for key, threshold in thresholds[name].items():
            orders = [schedule(day, values, threshold) for day, values in zip(test, scores, strict=True)]
            benchmarks[name][key] = evaluate(test, orders)
            if (name, key) == (choice, "edge"):
                benchmarks["candidate_random"] = random_benchmark(test, orders)
                benchmarks["candidate_stress"] = evaluate(test, orders, STRESS)
    # Keep a matched control for the diagnostic ranking even if the profitable-entry gate abstains.
    top = [schedule(day, forecast(models[choice], choice, day.features, merge), thresholds[choice]["top_10"])
           for day in test]
    benchmarks["top_10_random"] = random_benchmark(test, top)
    active, stress = benchmarks[choice]["edge"], benchmarks["candidate_stress"]
    interval = active["mean_day_ci95_cents"]
    passed = bool(eligible and active["days"] >= MIN_TEST_DAYS and active["trades"] >= MIN_TEST_TRADES
                  and stress["net_cents"] > 0 and interval and interval[0] > 0
                  and active["net_cents"] > benchmarks["candidate_random"]["net_median_cents"])
    book_spread = np.concatenate([day.features[:, -2] for day in test]) if use_book else None
    return {"phase": "holdout" if index == count - 1 else "walk_forward", "candidate": choice,
            "validation_passed": bool(eligible), "test_passed": passed,
            "train": [day.setup["day"] for day in train], "validation_dates": [day.setup["day"] for day in validation],
            "test_dates": [day.setup["day"] for day in test], "validation": diagnostics, "test": benchmarks,
            "thresholds": thresholds, "fit_rows": len(features), "agent_correlations": correlations, "merged_votes": merged,
            "observed_book_spread_bps": (np.quantile(book_spread, [.5, .9]).tolist()
                                         if book_spread is not None else None)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--book", action="store_true", help="Compare features with and without book data on common observations.")
    args = parser.parse_args()
    folds = BOOK_FOLDS if args.book else PRICE_FOLDS
    output = Path(".local/ensemble-book.json" if args.book else ".local/ensemble-upgrade.json")
    report = {"version": 1, "pairs": PAIRS, "costs": vars(COSTS), "stress_costs": vars(STRESS),
              "feature_names": FEATURE_NAMES, "edge_bps": EDGE_BPS, "book": args.book,
              "snapshots": {}, "windows": [], "approved": False, "status": "running"}
    cache = {}
    with TestClient(create_app(ROOT / "market-cache.sqlite3", serve_ui=False)) as client, threadpool_limits(limits=1):
        def load(dates_):
            for date in dates_:
                if date not in cache:
                    row = prepare(client.app.state.market, date, args.book)
                    cache[date] = row
                    report["snapshots"][str(date)] = {"candles_sha256": row.snapshot.digest,
                                                      "book_covered": row.book_covered, "possible": row.possible,
                                                      "book_sources": row.book_sources}
                    print("snapshot", date, row.book_covered, "/", row.possible, flush=True)
                yield cache[date]

        for index, (train, validation, test) in enumerate(folds):
            assert train[-1] < validation[0] and validation[-1] < test[0]
            window = evaluate_fold(list(load(train)), list(load(validation)), list(load(test)), args.book, index, len(folds))
            report["windows"].append(window)
            print("window", window["test_dates"], window["candidate"], window["validation_passed"], window["test_passed"],
                  json.dumps({key: window["test"][key] for key in ("legacy", window["candidate"])}), flush=True)
            save_report(report, output)
    passed = [window["test_passed"] for window in report["windows"]]
    report.update(status="completed", approved=len(passed) >= 2 and passed[-1] and any(passed[:-1]))
    save_report(report, output)


if __name__ == "__main__":
    main()
