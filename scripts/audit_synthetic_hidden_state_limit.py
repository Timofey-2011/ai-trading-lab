"""Educational information limit for a delayed hidden binary state.

Fixed Markov generator with probability q of switching per block. The ordinary
observation is independent of the hidden state. An optimistic observer receives
the exact state with a fixed delay, and an optional artificial independent noisy
instrument observes the current state. Exact conditional probabilities are
known from the simulation. Two independent cohorts, 500 trajectories per q,
80 evaluated blocks. Primary criterion at q=.3 and lag 3: delayed exact-state
accuracy <=.60, and a synthetic .70-reliable instrument improves accuracy by
>=.10 with positive lower 95% trajectory-bootstrap bound in both cohorts.
No prices, historical market features, or transaction decisions.
"""

from pathlib import Path

import numpy as np
from scipy.special import expit, logit

from scripts.evaluate_walk_forward import save_report


REPEATS = 500
BLOCKS = 80
LAGS = (1, 3, 5, 9)
HAZARDS = (.1, .3, .5)
INSTRUMENTS = (.7, .9)


def metrics(actual, probability):
    # When a posterior is exactly 0.5, classify deterministically as positive.
    return {'accuracy': float(np.mean((probability >= .5) == actual)),
            'brier': float(np.mean((probability - actual)**2))}


def simulate(rng, hazard):
    initial = rng.choice((-1, 1), size=(REPEATS, 1))
    reverse = rng.random((REPEATS, BLOCKS + max(LAGS))) < hazard
    states = initial * np.cumprod(np.where(reverse, -1, 1), axis=1)
    actual = states[:, max(LAGS):] > 0
    markers = {reliability: np.where(rng.random(actual.shape) < reliability, 2 * actual.astype(int) - 1,
                                      1 - 2 * actual.astype(int)) for reliability in INSTRUMENTS}
    return states, actual, markers


def main():
    results = {}
    for seed in (20270207, 20270208):
        rng = np.random.default_rng(seed)
        cohort = {}
        for hazard in HAZARDS:
            states, actual, markers = simulate(rng, hazard)
            case = {}
            for lag in LAGS:
                previous = states[:, max(LAGS) - lag:states.shape[1] - lag]
                reliability = (1 + (1 - 2 * hazard)**lag) / 2
                delayed = .5 + (reliability - .5) * previous
                measures = {'exact_delayed': metrics(actual, delayed), 'theoretical_delayed_accuracy': reliability,
                            'constant': metrics(actual, np.full(actual.shape, .5))}
                for quality, marker in markers.items():
                    combined = expit(logit(delayed) + marker * logit(quality))
                    gain = (((combined >= .5) == actual).astype(float) - ((delayed >= .5) == actual).astype(float)).mean(axis=1)
                    interval = np.quantile(gain[rng.integers(len(gain), size=(4999, len(gain)))].mean(axis=1), [.025, .975]).tolist()
                    measures[str(quality)] = {**metrics(actual, combined), 'accuracy_gain': float(gain.mean()), 'interval_95': interval}
                case[str(lag)] = measures
                print(seed, hazard, lag, round(measures['exact_delayed']['accuracy'], 4), round(measures['0.7']['accuracy'], 4), flush=True)
            cohort[str(hazard)] = case
        results[str(seed)] = cohort
    criteria = [cohort['0.3']['3']['exact_delayed']['accuracy'] <= .6 and cohort['0.3']['3']['0.7']['accuracy_gain'] >= .1 and cohort['0.3']['3']['0.7']['interval_95'][0] > 0 for cohort in results.values()]
    save_report({'design': __doc__, 'results': results, 'criterion_met': bool(all(criteria)),
                 'scope': 'Exact benchmark conditional on the specified artificial Markov process and exact delayed state. The independent current instrument is a deliberately supplied additional synthetic observation. Results do not establish an information limit in real markets.'},
                Path('.local/synthetic-hidden-state-limit.json'))
    print('criterion_met', all(criteria), flush=True)


if __name__ == '__main__':
    main()
