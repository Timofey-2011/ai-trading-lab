"""Replay a forecast based on the outcomes of similar completed virtual trades."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_calibrated_forecast import BASE, RULES, Comparison, calibration
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_failed_entries import WINDOWS, score
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import aggregate, evaluate, simulated
from scripts.evaluate_defensive_90h_drawdown import summary
from scripts.evaluate_hybrid_synthetic_years import window_allocations
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_range_forecast_robustness import SCENARIOS, irregular_moves
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-similar-trades.json")
IRREGULAR_REPORT = Path(".local/coordinator-similar-trades-irregular.json")
NEIGHBORS = (20, 40, 60)


def train_neighbors(history, now, examples, *, neighbors, half_life_days=None, pooled=False, context=False):
    complete = sorted((row for row in history if row[0] < now), key=lambda row: row[0])[-400:]
    if len(complete) < max(70, neighbors+1) or not len(examples):
        return {}, len(complete), None
    inputs = np.asarray([row[1] for row in complete])
    scaler = StandardScaler().fit(inputs)
    x = scaler.transform(inputs)
    query = scaler.transform(examples)
    if context:
        if not pooled:
            raise ValueError("Context matching requires the agent-role feature")
        # The final columns are the entry context from describe(), followed by agent role.
        # Emphasize direction, market efficiency and role when comparing examples.
        weights = np.ones(x.shape[1])
        weights[[-10, -6, -5, -1]] = 2.0
        x *= weights
        query *= weights
    y = np.asarray([row[2] for row in complete])
    won = y > 0
    clipped = np.clip(y, *np.quantile(y, (.05, .95)))
    cohort = np.ones(len(x), dtype=bool)
    if pooled:
        cohort = inputs[:, -1] == examples[0, -1]
    win_rate = float(won[cohort].mean()) if cohort.any() else float(won.mean())
    mean = float(clipped[cohort].mean()) if cohort.any() else float(clipped.mean())

    def predictions(distance):
        indices = np.argpartition(distance, neighbors-1, axis=1)[:, :neighbors]
        returns = (clipped[indices].sum(axis=1)+15*mean)/(neighbors+15)
        probabilities = (won[indices].sum(axis=1)+15*win_rate)/(neighbors+15)
        return returns, probabilities

    distance = pairwise_distances(x)
    np.fill_diagonal(distance, np.inf)
    past, past_prob = predictions(distance)
    future, future_prob = predictions(pairwise_distances(query, x))
    use = cohort if cohort.any() else np.ones(len(x), dtype=bool)
    return {"return": (past[use], future), "probability": (past_prob[use], future_prob),
            "payoff": (past[use], future),
            "baseline_return": (np.full(int(use.sum()), mean), np.full(len(examples), mean))}, len(complete), win_rate


def irregular(frozen, evaluator, windows, allocations):
    previous = json.loads(REPORT.read_bytes())
    neighbors = int(previous["chosen"])
    rule = previous["results"][str(neighbors)]["selected"]
    model = Comparison(pooled=True, reliability_gate=True, trainer=partial(train_neighbors, neighbors=neighbors))
    evaluator(windows, allocations, frozen, historical=True, exit_candidates=partial(model.replays, selected=(rule,)))
    output = {}
    for index, scenario in enumerate(SCENARIOS):
        output[scenario] = []
        for seed in range(1072401+100*index, 1072407+100*index):
            generator = partial(irregular_moves, scenario=scenario)
            contracts = fictional_contracts(seed=seed, regimes=[(scenario, 0., .0022, 0.)]*12,
                                           generate_moves=generator, warmup_days=45)
            data = study_data(contracts)
            replay_windows = [(data, None, *month) for month in periods(data[0], YEAR)]
            candidate = Comparison(model.history, initial_audit=model.audit, reliability_gate=True,
                                   pooled=True, trainer=model.trainer)
            rows = evaluator(replay_windows, window_allocations(replay_windows, frozen), frozen,
                             exit_candidates=partial(candidate.replays, selected=(rule,)))
            output[scenario].append({"seed": seed, "scores": {key: summary(series, factor_field="hourly_factors")
                                                            for key, series in rows.items()}})
        print(scenario, {key: round(float(np.median([r["scores"][key]["compounded_pct"] for r in output[scenario]])), 2)
                         for key in (BASE, rule)}, flush=True)
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "rule": rule, "neighbors": neighbors,
                 "source": "synthetic irregular ranges", "results": output}, IRREGULAR_REPORT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--irregular", action="store_true", help="Repeat the selected model on irregular ranges.")
    args = parser.parse_args()
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    allocations = json.loads(PRIMARY_REPORT.read_bytes())[ADAPTIVE_SHORT_MODE]["monthly"]
    evaluator = partial(evaluate, band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]))
    windows = list(historical_windows())
    if args.irregular:
        irregular(frozen, evaluator, windows, allocations)
        return
    results, models = {}, {}
    selected_rules = {key: rule for key, rule in RULES.items() if rule[1] != "payoff"}
    for neighbors in NEIGHBORS:
        trainer = partial(train_neighbors, neighbors=neighbors)
        model = Comparison(pooled=True, reliability_gate=True, trainer=trainer)
        rows = evaluator(windows, allocations, frozen, historical=True,
                         exit_candidates=partial(model.replays, selected=selected_rules))
        history = {key: {period: score(series, *span) for period, span in WINDOWS.items()} for key, series in rows.items()}
        selected = max(selected_rules, key=lambda rule: history[rule]["development"]["annualized_pct"])
        results[str(neighbors)] = {"selected": selected, "history": history, "calibration": calibration(model.audit, 1735689600)}
        models[str(neighbors)] = model
        print(neighbors, selected, [(period, round(s["annualized_pct"], 2), round(s["hourly_drawdown_pct"], 2))
                                   for period, s in history[selected].items()], flush=True)
    chosen = max(results, key=lambda key: results[key]["history"][results[key]["selected"]]["development"]["annualized_pct"])
    model = models[chosen]
    candidate = Comparison(model.history, initial_audit=model.audit, reliability_gate=True, pooled=True, trainer=model.trainer)
    runs = simulated(frozen, tuple(range(1070101, 1070107)),
                     evaluator=partial(evaluator, exit_candidates=partial(candidate.replays, selected=(results[chosen]["selected"],))))
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "chosen": chosen, "results": results, "synthetic": aggregate(runs),
                 "synthetic_runs": runs}, REPORT)


if __name__ == "__main__":
    main()
