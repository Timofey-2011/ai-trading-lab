"""Compare causal probabilistic models on independent artificial binary sequences."""

from pathlib import Path

import numpy as np

from scripts.evaluate_virtual_regime_detection import CHANGE, LENGTH, TRIALS, paths
from scripts.evaluate_walk_forward import save_report


MODELS = ("stationary", "adaptive_frequency", "conditional", "adaptive_mixture")


def forecasts(outcomes, *, delay=1):
    if delay < 1:
        raise ValueError("An observation must become available only after its forecast")
    outcomes = np.asarray(outcomes, dtype=bool)
    rows, length = outcomes.shape
    result = np.empty((rows, length, len(MODELS)))
    stationary_wins = np.ones(rows)
    stationary_count = np.full(rows, 2.)
    recent_wins = np.zeros(rows)
    recent_count = np.zeros(rows)
    conditional_wins = np.zeros((rows, 2))
    conditional_count = np.zeros((rows, 2))
    relative_loss = np.zeros(rows)
    indices = np.arange(rows)
    decay = np.exp2(-1/30)
    for at in range(length):
        revealed = at-delay
        if revealed >= 0:
            actual = outcomes[:, revealed]
            stationary_wins += actual
            stationary_count += 1
            recent_wins = decay*recent_wins+actual
            recent_count = decay*recent_count+1
            conditional_wins *= decay
            conditional_count *= decay
            if revealed >= delay:
                previous = outcomes[:, revealed-delay].astype(int)
                conditional_wins[indices, previous] += actual
                conditional_count[indices, previous] += 1
            marginal, context = result[:, revealed, 1], result[:, revealed, 2]
            marginal_likelihood = np.where(actual, marginal, 1-marginal)
            context_likelihood = np.where(actual, context, 1-context)
            relative_loss = decay*relative_loss+np.log(marginal_likelihood/context_likelihood)
        marginal = (recent_wins+2)/(recent_count+4)
        context = marginal
        if revealed >= 0:
            previous = outcomes[:, revealed].astype(int)
            context = (conditional_wins[indices, previous]+8*marginal)/(conditional_count[indices, previous]+8)
        weight = 1/(1+np.exp(np.clip(relative_loss, -30, 30)))
        result[:, at] = np.column_stack((stationary_wins/stationary_count, marginal, context,
                                         weight*context+(1-weight)*marginal))
    return result


def changed_dependence(seed, before, after):
    rng = np.random.default_rng(seed)
    output = rng.random((TRIALS, LENGTH)) < .4
    persist = np.r_[np.full(CHANGE, before), np.full(LENGTH-CHANGE, after)]
    copies = rng.random(output.shape) < persist
    for at in range(1, LENGTH):
        output[:, at] = np.where(copies[:, at], output[:, at-1], output[:, at])
    return output


def summarize(outcomes, predictions, *, models=MODELS, reference="adaptive_frequency"):
    metrics = {}
    rng = np.random.default_rng(1200011)
    reference_index = models.index(reference)
    for phase, selection in (("baseline", slice(80, CHANGE)), ("early_after", slice(CHANGE, CHANGE+30)),
                             ("late_after", slice(CHANGE+30, LENGTH))):
        actual = outcomes[:, selection, None]
        predicted = predictions[:, selection]
        brier = ((predicted-actual)**2).mean(axis=1)
        likelihood = np.where(actual, predicted, 1-predicted)
        log_loss = -np.log(likelihood).mean(axis=1)
        resamples = rng.integers(len(outcomes), size=(2000, len(outcomes)))
        metrics[phase] = {}
        for index, name in enumerate(models):
            difference = brier[:, index]-brier[:, reference_index]
            interval = np.quantile(difference[resamples].mean(axis=1), [.025, .975])
            metrics[phase][name] = {"brier": float(brier[:, index].mean()), "log_loss": float(log_loss[:, index].mean()),
                                    "paired_brier_difference_95": interval.tolist()}
    return metrics


def main():
    cases = {"independent_stable": (.4, .4, 0., 0), "dependent_stable": (.4, .4, .35, 0),
             "strong_dependence": (.4, .4, .55, 0), "frequency_rise": (.2, .5, 0., 0),
             "dependent_rise": (.2, .5, .35, 0), "dependent_fall": (.5, .2, .35, 0),
             "gradual_rise": (.2, .5, .35, 60)}
    results = {}
    delayed = {}
    for group, start in (("first", 1201001), ("independent", 1203001)):
        results[group] = {}
        delayed[group] = {}
        datasets = {name: paths(start+index, before, after, transition=transition, persistence=persistence)
                    for index, (name, (before, after, persistence, transition)) in enumerate(cases.items())}
        datasets["dependence_appears"] = changed_dependence(start+100, 0., .45)
        datasets["dependence_disappears"] = changed_dependence(start+101, .45, 0.)
        for name, outcomes in datasets.items():
            results[group][name] = summarize(outcomes, forecasts(outcomes))
            delayed[group][name] = {str(delay): summarize(outcomes, forecasts(outcomes, delay=delay))
                                    for delay in (5, 20)}
            print(group, name, {model: round(scores["brier"], 5)
                                for model, scores in results[group][name]["late_after"].items()}, flush=True)
    save_report({"source": "artificial binary observations only", "series_per_case": TRIALS,
                 "length": LENGTH, "change": CHANGE, "results": results, "delayed_results": delayed},
                Path(".local/virtual-sequence-forecasts.json"))


if __name__ == "__main__":
    main()
