"""Chronological, cost-aware comparison of a signal ensemble and its controls."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .execution import ExecutionCosts
from .market_day import step_day
from .research_data import FEATURES, HORIZON, ROLES


THRESHOLDS = (.50, .55, .60, .65)
SEED = 42


def folds(days, train_days, validation_days, test_days, holdout_days):
    if min(train_days, validation_days, test_days, holdout_days) < 1:
        raise ValueError("Размеры окон должны быть положительными.")
    if sorted(set(days)) != list(days):
        raise ValueError("Дни должны быть уникальными и отсортированными.")
    boundary = len(days) - holdout_days
    first_test = train_days + validation_days
    if first_test + test_days > boundary:
        raise ValueError("Недостаточно дней для walk-forward и независимой проверки.")
    for stop_train in range(first_test, boundary - test_days + 1, test_days):
        yield ("walk_forward", days[:stop_train - validation_days], days[stop_train - validation_days:stop_train],
               days[stop_train:stop_train + test_days])
    yield "holdout", days[:boundary - validation_days], days[boundary - validation_days:boundary], days[boundary:]


def labeled(days, target, columns):
    values = np.concatenate([getattr(day, target).ravel() for day in days])
    matrix = np.concatenate([day.features.reshape(-1, len(FEATURES))[:, columns] for day in days])
    valid = np.isfinite(values)
    return matrix[valid], values[valid]


@dataclass
class SignalModel:
    columns: list[int]
    estimator: object | None
    calibrator: object | None
    rate: float
    threshold: float
    backend: str

    def predict(self, features):
        shape = features.shape[:-1]
        if self.estimator is None:
            return np.full(shape, self.rate)
        matrix = features.reshape(-1, len(FEATURES))[:, self.columns]
        scores = raw_scores(self.estimator, matrix, self.backend)
        if self.calibrator is None:
            return expit(scores).reshape(shape)
        return self.calibrator.predict_proba(scores[:, None])[:, 1].reshape(shape)


def raw_scores(estimator, features, backend):
    if backend == "lightgbm":
        return estimator.booster_.predict(features, raw_score=True, num_threads=1)
    return estimator.decision_function(features)


def train_signal(train, validation, target, excluded=None, backend="logistic"):
    columns = [index for index, name in enumerate(FEATURES) if name != excluded]
    x_train, returns = labeled(train, target, columns)
    x_val, val_returns = labeled(validation, target, columns)
    active = np.flatnonzero(x_train.std(axis=0) > 1e-12)
    retained = []
    if len(active):
        correlations = np.atleast_2d(np.corrcoef(x_train[:, active], rowvar=False))
        keep = []
        for index in range(len(active)):
            if all(abs(correlations[index, other]) < .985 for other in keep):
                keep.append(index)
        retained = active[keep]
    columns = [columns[index] for index in retained]
    x_train, x_val = x_train[:, retained], x_val[:, retained]
    positive = returns > 0
    estimator = calibrator = None
    val_positive = val_returns > 0
    prior = float((val_positive.sum() + 1) / (len(val_positive) + 2))
    if columns and np.unique(positive).size == 2:
        if backend == "lightgbm":
            from lightgbm import LGBMClassifier

            estimator = LGBMClassifier(n_estimators=64, num_leaves=7, max_depth=3, min_child_samples=80,
                                       learning_rate=.05, random_state=SEED, n_jobs=1, verbosity=-1,
                                       deterministic=True, force_col_wise=True)
        else:
            estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
        estimator.fit(x_train, positive)
        if np.unique(val_positive).size == 2:
            scores = raw_scores(estimator, x_val, backend)[:, None]
            calibrator = LogisticRegression(max_iter=500).fit(scores, val_positive)
    return SignalModel(columns, estimator, calibrator, prior, .5, backend)


def explanations(model, days, target):
    if model.estimator is None:
        return {"method": "constant", "mean_absolute_logit_contribution": {}}
    matrix, _ = labeled(days, target, model.columns)
    if model.backend == "lightgbm":
        scores = model.estimator.booster_.predict(matrix, pred_contrib=True, num_threads=1)[:, :-1]
        method = "tree_shap"
    else:
        scaler, estimator = model.estimator.steps
        scores = scaler[1].transform(matrix) * estimator[1].coef_[0]
        method = "linear_logit"
    names = [FEATURES[column] for column in model.columns]
    return {"method": method, "mean_absolute_logit_contribution":
            dict(zip(names, np.abs(scores).mean(axis=0).tolist(), strict=True))}


def selected(day, model):
    accepted = (model.predict(day.features) >= model.threshold) & np.isfinite(day.entry_returns)
    return {(int(cursor), pair) for column, pair in enumerate(day.candles)
            for cursor in np.flatnonzero(accepted[:, column])}


def legacy(day, only=None):
    points = set()
    for cursor, votes in enumerate(day.votes):
        for column, (pair, vote) in enumerate(votes.items()):
            signal = vote["vote"] if only is None else vote["specialists"][ROLES.index(only)]["vote"]
            if signal == "up" and np.isfinite(day.entry_returns[cursor, column]):
                points.add((cursor, pair))
    return points


def portfolio(day, schedule, *, portfolio_exit=None):
    settings = day.setup
    budget = settings["budget"]
    state = {"cash": budget, "positions": {}, "orders": [], "fees": 0, "peak_equity": budget,
             "max_drawdown_pct": 0.0}
    for cursor in range(settings["count"]):
        votes = {pair: {"up": 3, "down": 0, "vote": "up" if (cursor, pair) in schedule else "skip",
                        "strength": 0, "specialists": []} for pair in day.candles}
        state, _ = step_day({"setup": settings, "candles": day.candles, "cursor": cursor, "state": state},
                            observed_votes=votes, portfolio_exit=portfolio_exit)
    return state


def score(state, budget, signals):
    deals = [fill["result"] for fill in state["fills"] if fill["side"] == "sell"]
    net = state["equity"] - budget
    return {"signals": signals, "trades": len(deals), "net_cents": net, "fees_cents": state["fees"],
            "friction_cents": state.get("friction", 0), "return_pct": 100 * net / budget,
            "drawdown_pct": state["max_drawdown_pct"], "profitable_trades": sum(result > 0 for result in deals)}


def choose_threshold(validation, model):
    best = None
    # Include the option to abstain after costs, selected on validation.
    for threshold in (*THRESHOLDS, 1.01):
        model.threshold = threshold
        outcome = sum(portfolio(day, selected(day, model))["equity"] - day.setup["budget"] for day in validation)
        candidate = (outcome, threshold)
        if best is None or candidate > best:
            best = candidate
    model.threshold = best[1]


def matched_random(day, schedule, repeats):
    def stratum(point):
        cursor, pair = point
        return pair, (cursor + 1) // 12

    groups, counts = defaultdict(list), defaultdict(int)
    for column, pair in enumerate(day.candles):
        for cursor in np.flatnonzero(np.isfinite(day.entry_returns[:, column])):
            point = int(cursor), pair
            groups[stratum(point)].append(point)
    for point in schedule:
        counts[stratum(point)] += 1
    rng = np.random.default_rng([SEED, day.setup["start"]])
    for _ in range(repeats):
        yield {groups[key][index] for key in sorted(counts)
               for index in rng.choice(len(groups[key]), size=counts[key], replace=False)}


def paired_exits(day, fills, model):
    """Reprice a separate exit model on the control's realized entry times."""
    probability = model.predict(day.features)
    factor = ExecutionCosts.from_setup(day.setup).return_factor()
    columns = {pair: index for index, pair in enumerate(day.candles)}
    returns = []
    for fill in fills:
        if fill["side"] != "buy":
            continue
        pair = fill["pair"]
        rows = day.candles[pair][day.setup["warmup"]:]
        entry = (fill["at"] - day.setup["start"]) // 300
        timed = min(entry + HORIZON, len(rows) - 1)
        alternative = timed
        for cursor in range(entry, timed - 1):
            if probability[cursor, columns[pair]] >= model.threshold:
                alternative = cursor + 1
                break
        entered = rows[entry]["open"]
        fixed, adaptive = (10_000 * (factor * rows[index]["open"] / entered - 1) for index in (timed, alternative))
        returns.append((fixed, adaptive))
    return returns


def random_score(day, schedule, repeats):
    results = [portfolio(day, control)["equity"] - day.setup["budget"]
               for control in matched_random(day, schedule, repeats)]
    return {"runs": repeats, "median_net_cents": float(np.median(results)),
            "range_90_net_cents": np.quantile(results, [.05, .95]).tolist()}


def diagnostics(days, model, target):
    daily = []
    for day in days:
        values = getattr(day, target)
        valid = np.isfinite(values)
        daily.append((model.predict(day.features)[valid], values[valid] > 0))
    predicted, actual = (np.concatenate(items) for items in zip(*daily, strict=True))
    bins = []
    for low, high in zip(np.arange(5) / 5, np.arange(1, 6) / 5, strict=True):
        def in_bin(probabilities):
            return (probabilities >= low) & ((probabilities < high) if high < 1 else (probabilities <= 1))

        mask = in_bin(predicted)
        if mask.any():
            by_day = [(int((in_bin(probabilities) & outcomes).sum()), int(in_bin(probabilities).sum()))
                      for probabilities, outcomes in daily]
            bins.append({"low": float(low), "high": float(high), "count": int(mask.sum()),
                         "predicted": float(predicted[mask].mean()), "observed": float(actual[mask].mean()),
                         "observed_ci95": calibration_interval(by_day)})
    return {"count": len(actual), "brier": float(brier_score_loss(actual, predicted)),
            "prevalence": float(actual.mean()), "calibration": bins}


def bootstrap_days(values):
    values = np.asarray(values)
    if len(values) < 2:
        return None
    samples = np.random.default_rng(SEED).choice(values, size=(2000, len(values)), replace=True)
    return np.quantile(samples.mean(axis=1), [.025, .975]).tolist()


def calibration_interval(by_day):
    if sum(count > 0 for _, count in by_day) < 2:
        return None
    counts = np.asarray(by_day)
    samples = np.random.default_rng(SEED).integers(len(counts), size=(2000, len(counts)))
    positives, observations = counts[samples].sum(axis=1).T
    valid = observations > 0
    return np.quantile(positives[valid] / observations[valid], [.025, .975]).tolist()


def feature_shift(validation, test):
    base, later = (np.concatenate([day.features.reshape(-1, len(FEATURES)) for day in days])
                   for days in (validation, test))
    scale = base.std(axis=0)
    shift = np.divide(later.mean(axis=0) - base.mean(axis=0), scale,
                      out=np.zeros_like(scale), where=scale > 1e-12)
    return dict(zip(FEATURES, shift.tolist(), strict=True))


def evaluate_window(train, validation, test, repeats, backend="logistic"):
    entry = train_signal(train, validation, "entry_returns", backend=backend)
    choose_threshold(validation, entry)
    exit_model = train_signal(train, validation, "exit_advantage", backend=backend)
    # Select exit confidence using fixed legacy entries on validation.
    validation_fills = [portfolio(day, legacy(day))["fills"] for day in validation]
    exit_scores = []
    for threshold in (*THRESHOLDS, 1.01):
        exit_model.threshold = threshold
        gain = sum(adaptive - fixed for day, fills in zip(validation, validation_fills, strict=True)
                   for fixed, adaptive in paired_exits(day, fills, exit_model))
        exit_scores.append((gain, threshold))
    exit_model.threshold = max(exit_scores)[1]
    ablations = {role: train_signal(train, validation, "entry_returns", excluded=role, backend=backend)
                 for role in ROLES}
    for model in ablations.values():
        choose_threshold(validation, model)
    days, paired, daily_differences = [], [], []
    for day in test:
        schedule = selected(day, entry)
        ensemble = portfolio(day, schedule)
        original = legacy(day)
        replay = portfolio(day, original)
        budget = day.setup["budget"]
        health = score(ensemble, budget, len(schedule))
        random = random_score(day, schedule, repeats)
        daily_differences.append(health["net_cents"] - random["median_net_cents"])
        paired.extend(paired_exits(day, replay["fills"], exit_model))
        agents = {}
        for role, model in ablations.items():
            solo, without = legacy(day, role), selected(day, model)
            agents[role] = {
                "alone": score(portfolio(day, solo), budget, len(solo)),
                "without": score(portfolio(day, without), budget, len(without)),
            }
        days.append({
            "day": day.setup["day"], "meta": health, "legacy": score(replay, budget, len(original)),
            "random": random, "legacy_random": random_score(day, original, repeats),
            "cash_net_cents": 0,
            "agents": agents,
        })
    entry_validation = diagnostics(validation, entry, "entry_returns")
    entry_test = diagnostics(test, entry, "entry_returns")
    _, test_returns = labeled(test, "entry_returns", [])
    prevalence_control = np.full(len(test_returns), entry_validation["prevalence"])
    return {
        "entry_threshold": entry.threshold, "exit_threshold": exit_model.threshold,
        "entry_validation": entry_validation, "entry_test": entry_test,
        "exit_test": diagnostics(test, exit_model, "exit_advantage"),
        "entry_explanations": explanations(entry, test, "entry_returns"),
        "exit_explanations": explanations(exit_model, test, "exit_advantage"),
        "brier_change": entry_test["brier"] - entry_validation["brier"],
        "entry_test_constant_brier": float(brier_score_loss(test_returns > 0, prevalence_control)),
        "feature_shift_in_validation_sd": feature_shift(validation, test),
        "paired_exits": {
            "entries": len(paired), "changed_outcomes": sum(fixed != adaptive for fixed, adaptive in paired),
            "mean_fixed_bps": float(np.mean([fixed for fixed, _ in paired])) if paired else None,
            "mean_adaptive_bps": float(np.mean([adaptive for _, adaptive in paired])) if paired else None,
            "mean_difference_bps": float(np.mean([adaptive - fixed for fixed, adaptive in paired])) if paired else None,
        },
        "meta_vs_random_mean_day_cents_ci95": bootstrap_days(daily_differences),
        "days": days,
    }
