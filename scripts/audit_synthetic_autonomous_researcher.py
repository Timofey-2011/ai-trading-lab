"""Educational benchmark of an autonomous hypothesis-testing researcher.

Four binary switches in a virtual laboratory determine a binary observation
through an unknown threshold rule. A finite library contains unique response
tables. Initial observations have correlated switches. Compare active
hypothesis splitting, random interventions, and fixed intervention order,
using the same elimination and two additional acceptance checks.

Predefined budget: ten new queries, 500 in-library and 200 out-of-library
worlds per independent cohort. Primary criterion: >=20% reduction in mean
capped query cost against both controls, positive lower 95% paired bootstrap
gain, and no greater than two percentage points loss of correct identification
in either cohort. Outside-library rejection and false acceptance are separate
stress metrics. No market data or financial application.
"""

from itertools import product
from pathlib import Path

import numpy as np

from scripts.evaluate_walk_forward import save_report


ACTIONS = np.asarray(list(product((0, 1), repeat=4)), dtype=int)
INITIAL = np.flatnonzero((ACTIONS[:, 0] == ACTIONS[:, 1]) & (ACTIONS[:, 2] == ACTIONS[:, 3])).tolist()
BUDGET = 10
CONFIRMATIONS = 2
METHODS = ('active', 'random', 'fixed')
IN_WORLDS = 500
OUT_WORLDS = 200


def library():
    weights = np.asarray(list(product(range(-2, 3), repeat=4)))
    score = weights @ ACTIONS.T
    responses = np.concatenate([(score >= threshold).astype(np.int8) for threshold in range(-2, 3)])
    return np.unique(responses, axis=0)


def choose(candidates, available, tables, method, rng):
    if method == 'random':
        return int(rng.choice(available))
    if method == 'fixed' or len(candidates) <= 1:
        return available[0]
    positives = tables[candidates][:, available].sum(axis=0)
    separation = np.minimum(positives, len(candidates) - positives)
    return available[int(np.argmax(separation))]


def investigate(tables, actual, method, rng):
    observed = list(INITIAL)
    candidates = np.flatnonzero(np.all(tables[:, observed] == actual[observed], axis=1))
    history = []
    verified = 0
    for _ in range(BUDGET):
        if not len(candidates):
            break
        if len(candidates) == 1 and verified >= CONFIRMATIONS:
            break
        available = sorted(set(range(len(ACTIONS))) - set(observed))
        if not available:
            break
        before = len(candidates)
        # When one hypothesis remains, new observations challenge it explicitly.
        action = choose(candidates, available, tables, method if before > 1 else 'fixed', rng)
        observed.append(action)
        candidates = candidates[tables[candidates, action] == actual[action]]
        history.append({'action': action, 'before': before, 'after': len(candidates)})
        if before == 1 and len(candidates) == 1:
            verified += 1
        else:
            verified = 0
    if not len(candidates):
        status = 'outside_library'
    elif len(candidates) == 1 and verified >= CONFIRMATIONS:
        status = 'accepted'
    else:
        status = 'unresolved'
    exact = status == 'accepted' and bool(np.array_equal(tables[candidates[0]], actual))
    return {'status': status, 'exact': exact, 'queries': len(history),
            'capped_cost': len(history) if exact else BUDGET + 1,
            'remaining': len(candidates), 'history': history}


def summary(rows):
    return {'exact_rate': float(np.mean([row['exact'] for row in rows])),
            'mean_queries': float(np.mean([row['queries'] for row in rows])),
            'mean_capped_cost': float(np.mean([row['capped_cost'] for row in rows])),
            'rejected_rate': float(np.mean([row['status'] == 'outside_library' for row in rows])),
            'accepted_rate': float(np.mean([row['status'] == 'accepted' for row in rows])),
            'unresolved_rate': float(np.mean([row['status'] == 'unresolved' for row in rows]))}


def main():
    tables = library()
    known = {tuple(row) for row in tables}
    output = {}
    for seed in (20270211, 20270212):
        worlds_rng = np.random.default_rng(seed)
        policy_rng = {name: np.random.default_rng(seed+1000+i) for i, name in enumerate(METHODS)}
        worlds = [tables[index] for index in worlds_rng.integers(len(tables), size=IN_WORLDS)]
        outsiders = []
        while len(outsiders) < OUT_WORLDS:
            candidate = worlds_rng.integers(0, 2, size=len(ACTIONS), dtype=np.int8)
            if tuple(candidate) not in known:
                outsiders.append(candidate)
        inside = {name: [investigate(tables, world, name, policy_rng[name]) for world in worlds] for name in METHODS}
        outside = {name: [investigate(tables, world, name, policy_rng[name]) for world in outsiders] for name in METHODS}
        scores = {name: summary(rows) for name, rows in inside.items()}
        outside_scores = {name: summary(rows) for name, rows in outside.items()}
        comparisons = {}
        rng = np.random.default_rng(seed+2000)
        active = np.array([row['capped_cost'] for row in inside['active']])
        for name in ('random', 'fixed'):
            baseline = np.array([row['capped_cost'] for row in inside[name]])
            gains = baseline - active
            draws = gains[rng.integers(len(gains), size=(4999, len(gains)))].mean(axis=1)
            interval = np.quantile(draws, [.025, .975]).tolist()
            reduction = float(gains.mean() / baseline.mean())
            comparisons[name] = {'relative_cost_reduction': reduction, 'paired_gain_interval_95': interval,
                                 'criterion_met': bool(reduction >= .2 and interval[0] > 0 and
                                                       scores['active']['exact_rate'] >= scores[name]['exact_rate'] - .02)}
        output[str(seed)] = {'inside': scores, 'outside': outside_scores, 'comparisons': comparisons}
        print(seed, output[str(seed)], flush=True)
    success = all(value['criterion_met'] for cohort in output.values() for value in cohort['comparisons'].values())
    save_report({'design': __doc__, 'library_size': len(tables), 'actions': ACTIONS.tolist(), 'initial_actions': INITIAL,
                 'results': output, 'criterion_met': bool(success),
                 'scope': 'Finite deterministic artificial hypothesis library; acceptance is conditional on that library. Hidden outside-library mechanisms may remain indistinguishable after finite queries. Classical active testing demonstration, not a claim of novel algorithm or market information.'},
                Path('.local/synthetic-autonomous-researcher.json'))
    print('criterion_met', success, flush=True)


if __name__ == '__main__':
    main()
