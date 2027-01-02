"""Educational synthesis test with counterexamples and a finite logical grammar.

Freeze four binary inputs, the original four observations, ten new queries
and two challenge queries before conditional acceptance. Grammar: constants
and input bits, NOT/AND/OR/XOR, at most four operations. Deduplicate truth tables
and expand by increasing expression cost after contradiction. Compare the
original library, full expanded library, adaptive random and adaptive active
selection. Two disjoint cohorts, each 100 unseen original-class, 500 new
grammar-class and 200 outside-grammar tables; exclude previous benchmark
worlds. Primary: adaptive-active exact recovery of new grammar tables at
least 10 pp above each control with positive paired 95% lower bounds in both
cohorts. Exactness scored by independent oracle; never claim full verification
with unqueried inputs. No historical or financial data.
"""

from itertools import combinations
from pathlib import Path

import numpy as np

from scripts.audit_synthetic_autonomous_researcher import ACTIONS, INITIAL, BUDGET, CONFIRMATIONS, library
from scripts.evaluate_walk_forward import save_report


MASK = (1 << len(ACTIONS)) - 1
MAX_COST = 4
METHODS = ('original', 'expanded', 'adaptive_random', 'adaptive_active')
COUNTS = {'original': 100, 'new_grammar': 500, 'outside_grammar': 200}


def encode(row):
    return sum(int(value) << index for index, value in enumerate(row))


def decode(value):
    return np.asarray([(value >> index) & 1 for index in range(len(ACTIONS))], dtype=np.int8)


def grammar():
    levels = [{0, MASK, *(encode(ACTIONS[:, j]) for j in range(ACTIONS.shape[1]))}]
    known = set(levels[0])
    for cost in range(1, MAX_COST + 1):
        candidates = {MASK ^ value for value in levels[cost - 1]}
        for left in range(cost):
            for a in levels[left]:
                for b in levels[cost - 1 - left]:
                    candidates.update((a & b, a | b, a ^ b))
        levels.append(candidates - known)
        known.update(candidates)
    return levels


def previous_worlds(original):
    excluded = set()
    for seed in (20270211, 20270212):
        rng = np.random.default_rng(seed)
        excluded.update(original[i] for i in rng.integers(len(original), size=500))
        outsiders = 0
        while outsiders < 200:
            table = encode(rng.integers(0, 2, size=len(ACTIONS), dtype=np.int8))
            if table not in original:
                excluded.add(table)
                outsiders += 1
    return excluded


def candidates(tables, observed):
    mask = sum(1 << key for key in observed)
    value = sum(answer << key for key, answer in observed.items())
    return tables[(tables & mask) == value]


def contradiction(tables, observed):
    """Inclusion-minimal observed subset excluding every table in the class."""
    witness = dict(observed)
    for action in list(witness):
        reduced = {key: value for key, value in witness.items() if key != action}
        if not len(candidates(tables, reduced)):
            witness = reduced
    assert not len(candidates(tables, witness))
    assert all(len(candidates(tables, {key: value for key, value in witness.items() if key != action})) for action in witness)
    return witness


def investigate(initial, stages, oracle, method, rng):
    observed = dict(initial)
    stage = len(stages) - 1 if method == 'expanded' else 0
    maximum = 0 if method == 'original' else len(stages) - 1
    verified = 0
    expansions = []
    queries = []
    while True:
        remaining = candidates(stages[stage], observed)
        if not len(remaining) and stage < maximum:
            witness = contradiction(stages[stage], observed)
            expansions.append({'stage': stage, 'witness': witness})
            stage += 1
            verified = 0
            continue
        if not len(remaining) or len(queries) >= BUDGET or (len(remaining) == 1 and verified >= CONFIRMATIONS):
            break
        available = sorted(set(range(len(ACTIONS))) - observed.keys())
        if not available:
            break
        if len(remaining) == 1:
            action = available[0]
        elif method == 'adaptive_random' and stage > 0:
            action = int(rng.choice(available))
        else:
            yes = ((remaining[:, None] >> np.asarray(available)) & 1).sum(axis=0)
            action = available[int(np.argmax(np.minimum(yes, len(remaining)-yes)))]
        before = len(remaining)
        observed[action] = int(oracle(action))
        queries.append(action)
        after = candidates(stages[stage], observed)
        verified = verified + 1 if before == 1 and len(after) == 1 else 0
    remaining = candidates(stages[stage], observed)
    status = 'outside_class' if not len(remaining) else ('conditional_acceptance' if len(remaining) == 1 and verified >= CONFIRMATIONS else 'unresolved')
    prediction = int(remaining[0]) if status == 'conditional_acceptance' else None
    unobserved = sorted(set(range(len(ACTIONS))) - observed.keys())
    ambiguity = None
    if unobserved:
        base = sum(answer << key for key, answer in observed.items())
        ambiguity = [base, base ^ (1 << unobserved[0])]
        assert all(all((table >> action) & 1 == answer for action, answer in observed.items()) for table in ambiguity)
    return {'status': status, 'table': prediction, 'queries': len(queries), 'expansions': len(expansions),
            'last_stage': stage, 'observed': observed, 'ambiguity_certificate': ambiguity,
            'contradiction_example': expansions[0] if expansions else None}


def main():
    original = [encode(row) for row in library()]
    levels = grammar()
    expanded = set(original)
    stages = [np.asarray(sorted(expanded), dtype=np.int64)]
    for level in levels:
        expanded.update(level)
        stages.append(np.asarray(sorted(expanded), dtype=np.int64))
    excluded = previous_worlds(original)
    pools = {'original': sorted(set(original) - excluded), 'new_grammar': sorted(expanded - set(original) - excluded),
             'outside_grammar': sorted(set(range(MASK + 1)) - expanded - excluded)}
    for group, n in COUNTS.items():
        if len(pools[group]) < 2*n:
            raise ValueError(f'Insufficient disjoint tables for {group}: {len(pools[group])}')
    sampling = np.random.default_rng(20270213)
    draws = {group: sampling.choice(pool, size=2*COUNTS[group], replace=False) for group, pool in pools.items()}
    output = {}
    example_certificates = {}
    for cohort_index, seed in enumerate((20270214, 20270215)):
        rng = np.random.default_rng(seed)
        cohort = {}
        for group, size in COUNTS.items():
            outcomes = {method: [] for method in METHODS}
            for truth in draws[group][cohort_index*size:(cohort_index+1)*size]:
                truth = int(truth)
                initial = {key: (truth >> key) & 1 for key in INITIAL}
                for method in METHODS:
                    row = investigate(initial, stages, lambda action: (truth >> action) & 1, method, rng)
                    row['exact'] = row['table'] == truth
                    outcomes[method].append(row)
                    if method == 'adaptive_active' and row['contradiction_example'] and group not in example_certificates:
                        example_certificates[group] = row
            scores = {name: {'exact_rate': float(np.mean([r['exact'] for r in rows])),
                             'conditional_acceptance': float(np.mean([r['status'] == 'conditional_acceptance' for r in rows])),
                             'outside_rejection': float(np.mean([r['status'] == 'outside_class' for r in rows])),
                             'unresolved': float(np.mean([r['status'] == 'unresolved' for r in rows])),
                             'mean_queries': float(np.mean([r['queries'] for r in rows])),
                             'expanded_rate': float(np.mean([r['expansions'] > 0 for r in rows]))}
                      for name, rows in outcomes.items()}
            comparisons = {}
            active = np.array([r['exact'] for r in outcomes['adaptive_active']], dtype=float)
            for name in ('original', 'expanded', 'adaptive_random'):
                gain = active - np.array([r['exact'] for r in outcomes[name]], dtype=float)
                interval = np.quantile(gain[rng.integers(size, size=(4999, size))].mean(axis=1), [.025, .975]).tolist()
                comparisons[name] = {'gain': float(gain.mean()), 'paired_interval_95': interval,
                                     'criterion_met': bool(gain.mean() >= .1 and interval[0] > 0)}
            cohort[group] = {'scores': scores, 'comparisons': comparisons}
            print(seed, group, {name: round(row['exact_rate'], 3) for name, row in scores.items()}, scores['adaptive_active'], flush=True)
        output[str(seed)] = cohort
    success = all(row['criterion_met'] for cohort in output.values() for row in cohort['new_grammar']['comparisons'].values())
    save_report({'design': __doc__, 'original_library': len(original), 'expanded_library': len(expanded), 'grammar_max_operations': MAX_COST,
                 'excluded_previous_worlds': len(excluded), 'pool_sizes': {key: len(value) for key, value in pools.items()},
                 'results': output, 'example_certificates': example_certificates, 'criterion_met': bool(success),
                 'scope': 'Finite synthetic truth tables. Exact evaluation uses hidden tables independently of the investigator. Conditional acceptance is limited to the currently searched class; ambiguity certificates demonstrate unresolved behavior in unrestricted class. No market application.'},
                Path('.local/synthetic-counterexample-researcher.json'))
    print('criterion_met', success, flush=True)


if __name__ == '__main__':
    main()
