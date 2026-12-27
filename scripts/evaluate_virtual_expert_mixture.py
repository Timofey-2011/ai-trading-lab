"""Evaluate online expert combinations under delayed artificial observations."""

from pathlib import Path

import numpy as np

from scripts.evaluate_virtual_latent_state import NAMES, combined_forecasts, variable_states
from scripts.evaluate_virtual_regime_detection import LENGTH, TRIALS, paths
from scripts.evaluate_virtual_sequence_forecasts import changed_dependence, summarize
from scripts.evaluate_walk_forward import save_report


MODELS = (*NAMES, "all_discounted", "fixed_share")


def mix_experts(outcomes, experts, *, delay):
    if delay < 1:
        raise ValueError("Observations must be delayed")
    rows, steps, count = experts.shape
    scores = np.zeros((rows, count))
    share_weights = np.full((rows, count), 1/count)
    result = np.empty((rows, steps, 2))
    for now in range(steps):
        revealed = now-delay
        if revealed >= 0:
            likelihood = np.where(outcomes[:, revealed, None], experts[:, revealed], 1-experts[:, revealed])
            scores = .98*scores+np.log(likelihood)
            share_weights *= likelihood
            share_weights /= share_weights.sum(axis=1, keepdims=True)
            share_weights = .98*share_weights+.02/count
        discounted = np.exp(scores-scores.max(axis=1, keepdims=True))
        discounted /= discounted.sum(axis=1, keepdims=True)
        result[:, now, 0] = np.sum(discounted*experts[:, now], axis=-1)
        result[:, now, 1] = np.sum(share_weights*experts[:, now], axis=-1)
    return result


def forecasts(outcomes, *, delay):
    previous = combined_forecasts(outcomes, delay=delay)
    # Include stationary, adaptive, conditional and latent forecasts once each.
    experts = previous[..., [0, 1, 2, 4, 5]]
    return np.concatenate((previous, mix_experts(outcomes, experts, delay=delay)), axis=-1)


def main():
    results = {}
    for group, start in (("first", 1211001), ("independent", 1213001)):
        cases = {
            "stationary": paths(start, .32, .32),
            "persistent": paths(start+1, .32, .32, persistence=.45),
            "abrupt": paths(start+2, .28, .62),
            "gradual": paths(start+3, .28, .62, transition=60),
            "long_regimes": variable_states(start+4, duration=120, levels=(.21, .47, .77)),
            "short_regimes": variable_states(start+5, duration=30, levels=(.21, .47, .77)),
            "subtle_regimes": variable_states(start+6, duration=100, levels=(.33, .48, .64)),
            "dependence_appears": changed_dependence(start+7, 0., .45),
            "dependence_disappears": changed_dependence(start+8, .45, 0.),
        }
        results[group] = {}
        for name, outcomes in cases.items():
            results[group][name] = {str(delay): summarize(outcomes, forecasts(outcomes, delay=delay),
                                                        models=MODELS, reference="latent_blend")
                                    for delay in (1, 5, 20)}
            print(group, name, {delay: {model: round(scores["brier"], 5) for model, scores in phases["late_after"].items()
                                       if model in ("latent_blend", "all_discounted", "fixed_share")}
                                for delay, phases in results[group][name].items()}, flush=True)
    save_report({"source": "artificial binary observations only", "series_per_case": TRIALS, "length": LENGTH,
                 "paired_reference": "latent_blend", "results": results}, Path(".local/virtual-expert-mixture.json"))


if __name__ == "__main__":
    main()
