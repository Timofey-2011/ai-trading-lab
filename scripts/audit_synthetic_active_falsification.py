"""Educational active falsification benchmark on a larger finite laboratory.

Five binary controls, eight correlated initial queries, fourteen new queries,
two confirmation queries. Initial selection always actively separates known
threshold-rule hypotheses. Only confirmation selection differs: fixed,
random or active testing against consistent single-input and pair-condition
fault masks. Two disjoint cohorts of 400 known and 200 each novel pair,
single-input and unseen triple-condition perturbations. Primary criterion:
40% relative reduction in false conditional acceptances for pair perturbations
against both controls, positive paired 95% lower bound, and known-world
recovery loss <=3 percentage points in each cohort. No financial inputs.
"""

from itertools import combinations, product
from pathlib import Path

import numpy as np

from scripts.evaluate_walk_forward import save_report


ACTIONS = np.asarray(list(product((0, 1), repeat=5)), dtype=int)
INITIAL = np.flatnonzero((ACTIONS[:, 0] == ACTIONS[:, 1]) & (ACTIONS[:, 2] == ACTIONS[:, 3])).tolist()
BUDGET = 14
CONFIRMATIONS = 2
METHODS = ('fixed', 'random', 'falsification')
COUNTS = {'known': 400, 'pair': 200, 'single': 200, 'triple': 200}


def encode(row):
    return sum(int(value) << index for index, value in enumerate(row))


def library():
    weights = np.asarray(list(product(range(-2, 3), repeat=5)))
    scores = weights @ ACTIONS.T
    return np.asarray(sorted({encode(row) for threshold in range(-2, 3) for row in scores >= threshold}), dtype=np.int64)


def condition_masks(size):
    return sorted({encode(np.all(ACTIONS[:, columns] == pattern, axis=1))
                   for columns in combinations(range(ACTIONS.shape[1]), size)
                   for pattern in product((0, 1), repeat=size)})


def compatible(tables, observed):
    mask = sum(1 << key for key in observed)
    value = sum(answer << key for key, answer in observed.items())
    return tables[(tables & mask) == value]


def challenge(available, observed, method, rng, masks):
    if method == 'fixed':
        return available[0]
    if method == 'random':
        return int(rng.choice(available))
    observed_mask = sum(1 << action for action in observed)
    # A proposed fault must leave all previously observed answers intact.
    single = masks['single'][(masks['single'] & observed_mask) == 0]
    pair = masks['pair'][(masks['pair'] & observed_mask) == 0]
    points = np.zeros(len(available))
    for family in (single, pair):
        if len(family):
            points += ((family[:, None] >> np.asarray(available)) & 1).mean(axis=0)
    return available[int(np.argmax(points))]


def investigate(tables, oracle, initial, method, rng, masks):
    observed = dict(initial)
    verified = 0
    queries = []
    remaining = compatible(tables, observed)
    for _ in range(BUDGET):
        if not len(remaining) or (len(remaining) == 1 and verified >= CONFIRMATIONS):
            break
        available = sorted(set(range(len(ACTIONS))) - observed.keys())
        before = len(remaining)
        if before == 1:
            action = challenge(available, observed, method, rng, masks)
        else:
            yes = ((remaining[:, None] >> np.asarray(available)) & 1).sum(axis=0)
            action = available[int(np.argmax(np.minimum(yes, len(remaining)-yes)))]
        observed[action] = int(oracle(action))
        queries.append(action)
        remaining = compatible(tables, observed)
        verified = verified + 1 if before == 1 and len(remaining) == 1 else 0
    status = 'outside_class' if not len(remaining) else ('conditional_acceptance' if len(remaining) == 1 and verified >= CONFIRMATIONS else 'unresolved')
    return {'status': status, 'table': int(remaining[0]) if status == 'conditional_acceptance' else None, 'queries': len(queries)}


def draw_worlds(tables, masks):
    rng = np.random.default_rng(20270216)
    known = set(tables.tolist())
    selected = set()
    cohorts = []
    for _ in range(2):
        groups = {}
        available = np.asarray(sorted(known - selected))
        groups['known'] = rng.choice(available, size=COUNTS['known'], replace=False).tolist()
        selected.update(groups['known'])
        for group in ('pair', 'single', 'triple'):
            worlds = []
            while len(worlds) < COUNTS[group]:
                candidate = int(rng.choice(tables)) ^ int(rng.choice(masks[group]))
                if candidate not in known and candidate not in selected:
                    worlds.append(candidate)
                    selected.add(candidate)
            groups[group] = worlds
        cohorts.append(groups)
    return cohorts


def main():
    tables = library()
    masks = {'single': np.asarray([1 << i for i in range(len(ACTIONS))], dtype=np.int64),
             'pair': np.asarray(condition_masks(2), dtype=np.int64),
             'triple': np.asarray(condition_masks(3), dtype=np.int64)}
    cohorts = draw_worlds(tables, masks)
    output = {}
    for seed, groups in zip((20270217, 20270218), cohorts):
        rng = np.random.default_rng(seed)
        results = {}
        outcomes = {}
        for group, worlds in groups.items():
            runs = {name: [] for name in METHODS}
            for truth in worlds:
                initial = {key: (truth >> key) & 1 for key in INITIAL}
                for method in METHODS:
                    row = investigate(tables, lambda action: (truth >> action) & 1, initial, method, rng, masks)
                    row['exact'] = row['table'] == truth
                    runs[method].append(row)
            scores = {name: {'exact': float(np.mean([r['exact'] for r in rows])),
                             'accepted': float(np.mean([r['status'] == 'conditional_acceptance' for r in rows])),
                             'rejected': float(np.mean([r['status'] == 'outside_class' for r in rows])),
                             'unresolved': float(np.mean([r['status'] == 'unresolved' for r in rows])),
                             'queries': float(np.mean([r['queries'] for r in rows]))} for name, rows in runs.items()}
            results[group] = scores
            outcomes[group] = runs
            print(seed, group, scores, flush=True)
        comparisons = {}
        active = np.array([r['status'] == 'conditional_acceptance' for r in outcomes['pair']['falsification']], dtype=float)
        for name in ('fixed', 'random'):
            baseline = np.array([r['status'] == 'conditional_acceptance' for r in outcomes['pair'][name]], dtype=float)
            gain = baseline - active
            relative = float(gain.mean() / baseline.mean()) if baseline.mean() > 0 else None
            interval = np.quantile(gain[rng.integers(len(gain), size=(4999, len(gain)))].mean(axis=1), [.025, .975]).tolist()
            comparisons[name] = {'relative_false_acceptance_reduction': relative, 'paired_gain_interval_95': interval,
                                 'criterion_met': bool(relative is not None and relative >= .4 and interval[0] > 0
                                                       and results['known']['falsification']['exact'] >= results['known'][name]['exact'] - .03)}
        output[str(seed)] = {'results': results, 'comparisons': comparisons}
    success = all(row['criterion_met'] for cohort in output.values() for row in cohort['comparisons'].values())
    save_report({'design': __doc__, 'library_size': len(tables), 'actions': ACTIONS.tolist(), 'initial': INITIAL,
                 'world_counts_per_cohort': COUNTS, 'results': output, 'criterion_met': bool(success),
                 'scope': 'Artificial deterministic mechanisms. All methods use identical identification until one known hypothesis remains. Conditional acceptance does not prove unrestricted truth. Triple perturbations are outside challenge mask families. No market application.'},
                Path('.local/synthetic-active-falsification.json'))
    print('criterion_met', success, flush=True)


if __name__ == '__main__':
    main()
