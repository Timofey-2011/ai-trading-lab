"""Evaluate latent probability states under delayed artificial observations."""

from pathlib import Path

import numpy as np

from scripts.evaluate_virtual_regime_detection import LENGTH, TRIALS, paths
from scripts.evaluate_virtual_sequence_forecasts import MODELS, forecasts, summarize
from scripts.evaluate_walk_forward import save_report


RATES = np.linspace(.1, .9, 9)
SWITCHES = (.01, .05)
NAMES = (*MODELS, "latent_slow", "latent_fast", "latent_blend")


def latent_forecasts(outcomes, *, delay=1):
    if delay < 1:
        raise ValueError("Observations must be delayed")
    outcomes = np.asarray(outcomes, dtype=bool)
    rows, steps = outcomes.shape
    result = np.empty((rows, steps, len(SWITCHES)))
    switches = np.asarray(SWITCHES)[None, :, None]
    prior = np.full((rows, len(SWITCHES), len(RATES)), 1/len(RATES))
    retention = (1-switches)**delay
    for now in range(steps):
        revealed = now-delay
        if revealed >= 0:
            likelihood = np.where(outcomes[:, revealed, None, None], RATES, 1-RATES)
            prior *= likelihood
            prior /= prior.sum(axis=-1, keepdims=True)
            predictive = retention*prior+(1-retention)/len(RATES)
            prior = (1-switches)*prior+switches/len(RATES)
        else:
            predictive = prior
        result[:, now] = predictive @ RATES
    return result


def combined_forecasts(outcomes, *, delay):
    base = forecasts(outcomes, delay=delay)
    latent = latent_forecasts(outcomes, delay=delay)
    experts = np.concatenate((base[..., 1:2], latent), axis=-1)
    scores = np.zeros((len(outcomes), experts.shape[-1]))
    combined = np.empty(outcomes.shape)
    for now in range(outcomes.shape[1]):
        revealed = now-delay
        if revealed >= 0:
            likelihood = np.where(outcomes[:, revealed, None], experts[:, revealed], 1-experts[:, revealed])
            scores = .98*scores+np.log(likelihood)
        weights = np.exp(scores-scores.max(axis=1, keepdims=True))
        weights /= weights.sum(axis=1, keepdims=True)
        combined[:, now] = np.sum(weights*experts[:, now], axis=-1)
    return np.concatenate((base, latent, combined[..., None]), axis=-1)


def variable_states(seed, *, duration, levels):
    """Independent artificial regimes with random duration and levels outside the model grid."""
    rng = np.random.default_rng(seed)
    state = rng.integers(len(levels), size=TRIALS)
    result = np.empty((TRIALS, LENGTH), dtype=bool)
    levels = np.asarray(levels)
    for now in range(LENGTH):
        change = rng.random(TRIALS) < 1/duration
        proposed = (state+rng.integers(1, len(levels), size=TRIALS)) % len(levels)
        state = np.where(change, proposed, state)
        result[:, now] = rng.random(TRIALS) < levels[state]
    return result


def main():
    results = {}
    for group, start in (("first", 1207001), ("independent", 1209001)):
        datasets = {
            "stationary": paths(start, .37, .37),
            "persistent": paths(start+1, .37, .37, persistence=.45),
            "abrupt": paths(start+2, .23, .57),
            "gradual": paths(start+3, .23, .57, transition=60),
            "long_regimes": variable_states(start+4, duration=100, levels=(.17, .46, .74)),
            "short_regimes": variable_states(start+5, duration=25, levels=(.17, .46, .74)),
            "subtle_regimes": variable_states(start+6, duration=100, levels=(.31, .49, .63)),
        }
        results[group] = {}
        for name, outcomes in datasets.items():
            results[group][name] = {str(delay): summarize(outcomes, combined_forecasts(outcomes, delay=delay), models=NAMES)
                                    for delay in (1, 5, 20)}
            print(group, name, {delay: {model: round(scores["brier"], 5) for model, scores in phases["late_after"].items()
                                       if model in ("adaptive_frequency", "latent_blend")}
                                for delay, phases in results[group][name].items()}, flush=True)
    save_report({"source": "artificial binary observations only", "series_per_case": TRIALS, "length": LENGTH,
                 "results": results}, Path(".local/virtual-latent-state.json"))


if __name__ == "__main__":
    main()
