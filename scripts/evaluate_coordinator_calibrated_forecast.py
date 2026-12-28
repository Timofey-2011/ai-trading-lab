"""Screen probabilistic entry forecasts with an explicit chronological training history."""

import json
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

from lab.intraday_evolution import lag
from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS as SHORT_SETTINGS, exit_bands
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_failed_entries import WINDOWS, score
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import BASE, aggregate, evaluate, simulated
from scripts.evaluate_defensive_90h_drawdown import keep_confirmed_entries
from scripts.evaluate_filtered_trend_forecast import forecast_features
from scripts.evaluate_walk_forward import save_report
from scripts.filtered_coordinator_signals import settle
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-calibrated-forecast.json")
RULES = {f"{leg}_{method}_{percent}pct": (leg, method, percent/100)
         for leg, method, percent in product(("trend", "breakout", "both"), ("return", "probability", "payoff"), (10, 20))}
SEEDS = tuple(range(1056901, 1056907))


def describe(data, plan, other, first, last):
    market, closes = data[:2]
    visible = plan[first-1:last-1]
    changed = np.vstack((np.ones_like(visible[:1], dtype=bool), visible[1:] != visible[:-1]))
    offsets, pairs = np.nonzero(changed & (visible != 0))
    at = first-1+offsets
    sign = plan[at, pairs]
    features = forecast_features(data, at, pairs)
    log_price = np.log(closes)
    distance = np.cumsum(abs(log_price-lag(log_price, 1)), axis=0)
    efficiency = abs(log_price-lag(log_price, 96))/np.maximum(distance-lag(distance, 96), 1e-10)
    funding = (market.funding_at_close-lag(market.funding_at_close, 72))/closes
    extra = np.column_stack((sign, sign*other[at, pairs], sign*market.pressure[at, pairs],
                             sign*market.pressure[at, 0], efficiency[at, pairs], efficiency[at, 0],
                             sign*funding[at, pairs], pairs == 1, pairs == 2))
    return offsets, pairs, np.column_stack((features[:, :-4]*sign[:, None], features[:, -4:], extra))


def train(history, now, examples, *, half_life_days=None, pooled=False):
    complete = [row for row in history if row[0] < now]
    if len(complete) < 70 or not len(examples):
        return {}, len(complete), None
    x = np.asarray([row[1] for row in complete])
    y = np.asarray([row[2] for row in complete])
    won = y > 0
    if won.all() or not won.any():
        return {}, len(complete), None
    clipped = np.clip(y, *np.quantile(y, (.05, .95)))
    regression = Ridge(alpha=80)
    logistic = LogisticRegression()
    if "alpha" in logistic.get_params():
        logistic.set_params(alpha=10.)
    else:
        logistic.set_params(C=.1)
    classifier = logistic
    weights = np.ones(len(complete))
    if half_life_days is not None:
        age = (now-np.array([row[0] for row in complete]))/86400
        weights = np.exp2(-age/half_life_days)
        weights /= weights.mean()
    cohort = np.ones(len(x), dtype=bool)
    if pooled:
        cohort = x[:, -1] == examples[0, -1]
    center = np.average(x, axis=0, weights=weights)
    scale = np.sqrt(np.average((x-center)**2, axis=0, weights=weights))
    scale[scale < 1e-10] = 1.
    x = (x-center)/scale
    queries = (examples-center)/scale
    regression.fit(x, clipped, sample_weight=weights)
    classifier.fit(x, won, sample_weight=weights)
    same_winners, same_losers = cohort & won, cohort & ~won
    positive = float(np.average(clipped[same_winners], weights=weights[same_winners])) if same_winners.any() else float(clipped[won].mean())
    negative = float(np.average(clipped[same_losers], weights=weights[same_losers])) if same_losers.any() else float(clipped[~won].mean())
    train_p = classifier.predict_proba(x)[:, 1]
    test_p = classifier.predict_proba(queries)[:, 1]
    forecasts = {
        "return": (regression.predict(x), regression.predict(queries)),
        "probability": (train_p, test_p),
        "payoff": (.5*regression.predict(x)+.5*(train_p*positive+(1-train_p)*negative),
                   .5*regression.predict(queries)+.5*(test_p*positive+(1-test_p)*negative)),
    }
    if pooled and cohort.any():
        forecasts = {label: (past[cohort], future) for label, (past, future) in forecasts.items()}
    return forecasts, len(complete), float(np.average(won[cohort], weights=weights[cohort])) if cohort.any() else float(won.mean())


def recent_completed_forecasts(audit, leg, now, limit=60):
    completed = (row for row in audit if row["leg"] == leg and row["exit_utc"] < now)
    return sorted(completed, key=lambda row: row["exit_utc"])[-limit:]


def causal_probability_offset(recent):
    if len(recent) < 30:
        return 0.0
    return sum(float(row["win"])-row.get("raw_probability", row["probability"])
               for row in recent)/(len(recent)+30)


class Comparison:
    def __init__(self, initial=None, extra_features=None, reliability_gate=False, initial_audit=None,
                 pooled=False, half_life_days=None, trainer=train, calibrate_probability=False):
        self.initial = {leg: list((initial or {}).get(leg, [])) for leg in ("trend", "breakout")}
        self.history = {leg: list(rows) for leg, rows in self.initial.items()}
        self.previous_time = None
        self.initial_audit = list(initial_audit or [])
        self.audit = self.initial_audit.copy()
        self.extra_features = extra_features
        self.reliability_gate = reliability_gate
        self.pooled = pooled
        self.half_life_days = half_life_days
        self.trainer = trainer
        self.calibrate_probability = calibrate_probability

    def replays(self, data, trend, breakout, first, last, *, selected=RULES, capture_plans=None):
        market = data[0]
        now = market.times[first]
        if self.previous_time is not None and now <= self.previous_time:
            self.history = {leg: list(rows) for leg, rows in self.initial.items()}
            self.audit = self.initial_audit.copy()
        self.previous_time = now
        plans = {"trend": trend, "breakout": breakout}
        active = slice(first-1, last-1)
        cache = {}

        def replay(plan):
            signature = plan[active].tobytes()
            if signature not in cache:
                cache[signature] = settle(market, plan, first, last, fill_details=True)
            return cache[signature]

        inputs = {}
        for leg, other in (("trend", "breakout"), ("breakout", "trend")):
            plan = plans[leg]
            offsets, pairs, examples = describe(data, plan, plans[other], first, last)
            valid = np.ones(len(examples), dtype=bool)
            if self.extra_features is not None:
                extra = self.extra_features(data, first-1+offsets, pairs, plan[first-1+offsets, pairs])
                valid &= np.isfinite(extra).all(axis=1)
                examples = np.column_stack((examples, extra))
            if self.pooled:
                examples = np.column_stack((examples, np.full(len(examples), int(leg == "breakout"))))
            history = [*self.history["trend"], *self.history["breakout"]] if self.pooled else self.history[leg]
            predictions, trained, base_rate = self.trainer(history, now, examples[valid],
                                                           pooled=self.pooled, half_life_days=self.half_life_days)
            reliable = True
            recent = recent_completed_forecasts(self.audit, leg, now)
            raw_probabilities = predictions.get("probability", (None, None))[1]
            if self.calibrate_probability and predictions:
                offset = causal_probability_offset(recent)
                past, future = predictions["probability"]
                predictions["probability"] = (np.clip(past+offset, .01, .99), np.clip(future+offset, .01, .99))
            if self.reliability_gate:
                reliable = len(recent) >= 30 and sum((row["probability"]-row["win"])**2 for row in recent) < (
                    sum((row["baseline_probability"]-row["win"])**2 for row in recent))
            if predictions and not valid.all():
                if self.calibrate_probability:
                    expanded_raw = np.full(len(valid), np.nan)
                    expanded_raw[valid] = raw_probabilities
                    raw_probabilities = expanded_raw
                for label, (past, values) in predictions.items():
                    expanded = np.full(len(valid), np.inf)
                    expanded[valid] = values
                    predictions[label] = past, expanded
            inputs[leg] = offsets, pairs, predictions if reliable else {}
            fills = {(row["entry_utc"], row["pair_index"]): row for row in replay(plan)["trade_log"]}
            # Outcome information is appended only after this month's forecasts are calculated.
            for idx, (offset, pair) in enumerate(zip(offsets, pairs, strict=True)):
                trade = fills.get((market.times[first+offset], pair))
                if trade is None or not valid[idx]:
                    continue
                notional = trade["quantity"]*trade["entry_reference"]
                if notional <= 0:
                    continue
                outcome = 100*trade["net_cents"]/notional
                self.history[leg].append((trade["exit_utc"], examples[idx], outcome))
                if predictions:
                    probability = float(predictions["probability"][1][idx])
                    audit = {"utc": int(market.times[first+offset]), "leg": leg, "pair_index": int(pair), "trained": trained,
                                       "exit_utc": int(trade["exit_utc"]), "filter_enabled": reliable,
                                       "probability": probability, "baseline_probability": base_rate,
                                       "win": bool(outcome > 0), "net_return_pct": outcome}
                    if self.calibrate_probability:
                        audit["raw_probability"] = float(raw_probabilities[idx])
                    if "baseline_return" in predictions:
                        audit.update(expected_return_pct=float(predictions["return"][1][idx]),
                                     baseline_expected_return_pct=float(predictions["baseline_return"][1][idx]))
                    self.audit.append(audit)
        result = {BASE: (replay(trend), replay(breakout))}
        if capture_plans is not None:
            capture_plans[BASE] = trend, breakout
        for key in selected:
            sleeve, method, quantile = RULES[key]
            filtered = plans.copy()
            for leg, plan in plans.items():
                offsets, pairs, predictions = inputs[leg]
                if sleeve not in (leg, "both") or method not in predictions:
                    continue
                past, expected = predictions[method]
                allowed = np.ones_like(plan[active], dtype=bool)
                allowed[offsets, pairs] = expected >= np.quantile(past, quantile)
                filtered[leg] = keep_confirmed_entries(plan, allowed, first, last)
            result[key] = (replay(filtered["trend"]), replay(filtered["breakout"]))
            if capture_plans is not None:
                capture_plans[key] = filtered["trend"], filtered["breakout"]
        return result


def calibration(audit, cutoff):
    rows = [row for row in audit if row["utc"] >= cutoff]
    return {"count": len(rows),
            "brier": float(np.mean([(r["probability"]-r["win"])**2 for r in rows])),
            "baseline_brier": float(np.mean([(r["baseline_probability"]-r["win"])**2 for r in rows]))}


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    allocations = json.loads(PRIMARY_REPORT.read_bytes())[ADAPTIVE_SHORT_MODE]["monthly"]
    evaluator = partial(evaluate, band_transform=partial(exit_bands, settings=SHORT_SETTINGS["adaptive_slow"]))
    model = Comparison()
    rows = evaluator(historical_windows(), allocations, frozen, historical=True, exit_candidates=model.replays)
    results = {key: {label: score(series, *span) for label, span in WINDOWS.items()} for key, series in rows.items()}
    shortlist = sorted(RULES, key=lambda rule: results[rule]["development"]["annualized_pct"], reverse=True)[:3]
    for key in (BASE, *shortlist):
        print(key, [(label, round(result["annualized_pct"], 2), round(result["hourly_drawdown_pct"], 2),
                     result["negative"]) for label, result in results[key].items()], flush=True)
    # Fictional years use the completed archive as a common initial training set.
    # Each new trajectory resets the learned history and then advances month by month independently.
    candidate = partial(Comparison(model.history).replays, selected=shortlist)
    fresh = simulated(frozen, SEEDS, evaluator=partial(evaluator, exit_candidates=candidate))
    quality = calibration(model.audit, 1735689600)
    print("Later calibration", quality, flush=True)
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "rules": RULES, "shortlisted": shortlist, "history": results,
                 "calibration_later": quality, "historical_predictions": model.audit, "synthetic": aggregate(fresh),
                 "synthetic_runs": fresh}, REPORT)


if __name__ == "__main__":
    main()
