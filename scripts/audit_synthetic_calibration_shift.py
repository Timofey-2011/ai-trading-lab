"""Controlled educational calibration experiment with delayed artificial labels.

Fixed design: 30 repetitions, three phases of 1,000 artificial observations,
20-step label delay and 200-label rolling history. A Gaussian class-conditional
baseline has training prevalence 0.5 and mean separation 2. Compare frozen
probabilities, prior-only adjustment from completed historical labels, and a
simulation oracle. Test prevalence changes, conditional separation changes,
and the combination separately. No historical market or execution data.
"""

from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from scripts.evaluate_walk_forward import save_report


REPETITIONS = 30
PHASE_ROWS = 1000
DELAY = 20
WINDOW = 200
SCENARIOS = {"stable": ((.5, 1.), (.5, 1.), (.5, 1.)),
             "prior_shift": ((.5, 1.), (.2, 1.), (.8, 1.)),
             "conditional_shift": ((.5, 1.), (.5, .3), (.5, .3)),
             "combined_shift": ((.5, 1.), (.2, .3), (.8, .3))}


def previous_prevalence(y):
    # At index i only outcomes with index strictly below i - DELAY are available.
    prefix = np.r_[0, np.cumsum(y)]
    available = np.maximum(0, np.arange(len(y)) - DELAY)
    start = np.maximum(0, available - WINDOW)
    return (prefix[available] - prefix[start] + 1.) / (available - start + 2.)


def metrics(y, probability):
    probability = np.clip(probability, 1e-12, 1 - 1e-12)
    return {"brier": float(np.mean((probability-y)**2)),
            "logloss": float(-np.mean(y*np.log(probability)+(~y)*np.log1p(-probability))),
            "auc": float(roc_auc_score(y, probability)),
            "mean_probability": float(probability.mean()), "observed_rate": float(y.mean())}


def run(rng, phases):
    true_prior = np.repeat([p for p, _ in phases], PHASE_ROWS)
    separation = np.repeat([s for _, s in phases], PHASE_ROWS)
    y = rng.random(len(true_prior)) < true_prior
    x = rng.normal((2*y.astype(float)-1)*separation, 1.)
    frozen = expit(2*x)
    adjusted = expit(2*x + logit(previous_prevalence(y)))
    oracle = expit(2*separation*x + logit(true_prior))
    return {str(phase+1): {name: metrics(y[phase*PHASE_ROWS:(phase+1)*PHASE_ROWS],
                                         values[phase*PHASE_ROWS:(phase+1)*PHASE_ROWS])
                           for name, values in (("frozen", frozen), ("prior_adjusted", adjusted), ("oracle", oracle))}
            for phase in range(len(phases))}


def main():
    rng = np.random.default_rng(20261230)
    results = {}
    for name, phases in SCENARIOS.items():
        trials = [run(rng, phases) for _ in range(REPETITIONS)]
        results[name] = {phase: {model: {key: float(np.mean([row[phase][model][key] for row in trials]))
                                            for key in values} for model, values in models.items()}
                         for phase, models in trials[0].items()}
    save_report({"design": __doc__, "scenarios": SCENARIOS, "results": results,
                 "scope": "Artificial data with known class-conditionals and label arrival. Oracle uses simulation truth and is not an available forecast."},
                Path(".local/synthetic-calibration-shift-audit.json"))
    for scenario, phases in results.items():
        for phase, row in phases.items():
            print(scenario, phase, {model: round(values["brier"], 4) for model, values in row.items()})


if __name__ == "__main__":
    main()
