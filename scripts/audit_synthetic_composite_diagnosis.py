"""Preregistered educational composite document-diagnosis benchmark.

Six hidden binary faults, all 64 combinations supported including zero and six.
Twelve count queries (six singleton and six overlapping triples), budget four.
Three declared observation contracts: exact, one erasure, at most one wrong
reading across the entire document. Fault masks uniform; the hidden faulty
sensor is uniform. 20 independent groups of 240 episodes (80 per contract).
Compare random, optimized fixed plan and adaptive version-space acquisition.
Primary endpoint: exact independently verified singleton diagnosis, including
all unresolved episodes in denominator. Success needs >5 pp gain versus the
optimized fixed control in >=15/20 groups, zero incorrect certificates and
zero budget violations. One confirmation run, no model tuning on those groups.
Only combinations of known primitive defects are covered, not arbitrary new
mechanisms. No market data or financial application.
"""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from math import comb
from pathlib import Path
import random

from scripts.evaluate_walk_forward import save_report

QUERIES = tuple((i,) for i in range(6)) + tuple(tuple(sorted((i, (i+1)%6, (i+3)%6))) for i in range(6))
MASKS = tuple(range(64))
BUDGET = 4
MODES = ('exact', 'erasure', 'wrong_reading')
METHODS = ('random', 'optimized_static', 'adaptive')
SEEDS = tuple(range(72300, 72320))
VALUES = tuple(tuple(sum((mask >> index) & 1 for index in q) for q in QUERIES) for mask in MASKS)


@lru_cache(maxsize=100000)
def candidates(history, mode):
    allowance = int(mode == 'wrong_reading')
    return tuple(mask for mask in MASKS if sum(value is not None and VALUES[mask][q] != value for q, value in history) <= allowance)


def verify_certificate(history, mode, diagnosis):
    """Independent enumeration using direct set intersections, no planner cache."""
    if len(history) > BUDGET or len({q for q, _ in history}) != len(history):
        return False
    if any(q not in range(len(QUERIES)) or (v is not None and not 0 <= v <= len(QUERIES[q])) for q, v in history):
        return False
    erasures = sum(v is None for _, v in history)
    if erasures > int(mode == 'erasure'):
        return False
    feasible = []
    for mask in MASKS:
        faults = {index for index in range(6) if mask & (1 << index)}
        differences = sum(v is not None and len(faults.intersection(QUERIES[q])) != v for q, v in history)
        if differences <= int(mode == 'wrong_reading'):
            feasible.append(mask)
    return feasible == [diagnosis]


def possible_readings(mask, plan, mode):
    base = tuple(VALUES[mask][q] for q in plan)
    if mode == 'exact':
        yield base, 1
    else:
        yield base, len(QUERIES) - len(plan)
        for i, q in enumerate(plan):
            value = None if mode == 'erasure' else (base[i]+1) % (len(QUERIES[q])+1)
            yield base[:i] + (value,) + base[i+1:], 1


def optimal_fixed(mode):
    """Exhaustive selection of the best four-query subset under the known simulator."""
    best_score, best_plan = -1, None
    for plan in combinations(range(len(QUERIES)), BUDGET):
        compatible = defaultdict(set)
        for mask in MASKS:
            base = tuple(VALUES[mask][q] for q in plan)
            compatible[base].add(mask)
            if mode != 'exact':
                for i, q in enumerate(plan):
                    values = (None,) if mode == 'erasure' else tuple(v for v in range(len(QUERIES[q])+1) if v != base[i])
                    for v in values:
                        compatible[base[:i]+(v,)+base[i+1:]].add(mask)
        score = sum(weight for mask in MASKS for observed, weight in possible_readings(mask, plan, mode) if compatible[observed] == {mask})
        if score > best_score:
            best_score, best_plan = score, plan
    return best_plan, best_score


@lru_cache(maxsize=100000)
def adaptive_query(history, mode):
    feasible = candidates(history, mode)
    remaining = tuple(q for q in range(len(QUERIES)) if q not in {index for index, _ in history})
    def score(query):
        buckets = [0] * (len(QUERIES[query])+1)
        for mask in feasible:
            buckets[VALUES[mask][query]] += 1
        return sum(n*n for n in buckets), query
    return min(remaining, key=score)


def diagnose(read, mode, method, fixed_plan):
    evidence = []
    for step in range(BUDGET):
        if method == 'adaptive':
            query = adaptive_query(tuple(sorted(evidence)), mode)
        else:
            query = fixed_plan[step]
        evidence.append((query, read(query)))
        feasible = candidates(tuple(sorted(evidence)), mode)
        if len(feasible) == 1:
            return feasible[0], tuple(evidence)
        if not feasible:
            break
    return None, tuple(evidence)


def evaluate_group(seed, plans):
    rng = random.Random(seed)
    results = {m: {mode: {'correct': 0, 'unresolved': 0, 'false_proofs': 0, 'checks': 0} for mode in MODES} for m in METHODS}
    for mode in MODES:
        for _ in range(80):
            mask = rng.choice(MASKS)
            bad_query = rng.randrange(len(QUERIES))
            plan = tuple(rng.sample(range(len(QUERIES)), BUDGET))
            def read(query):
                value = VALUES[mask][query]
                if query == bad_query and mode == 'erasure':
                    return None
                if query == bad_query and mode == 'wrong_reading':
                    return (value+1) % (len(QUERIES[query])+1)
                return value
            for method in METHODS:
                diagnosis, evidence = diagnose(read, mode, method, plan if method == 'random' else plans[mode])
                row = results[method][mode]
                row['checks'] += len(evidence)
                if diagnosis is None:
                    row['unresolved'] += 1
                    continue
                accepted = verify_certificate(evidence, mode, diagnosis)
                row['correct'] += int(accepted and diagnosis == mask)
                row['false_proofs'] += int(accepted and diagnosis != mask)
                if not accepted or diagnosis != mask:
                    raise RuntimeError('Invalid or false certificate')
    return {'seed': seed, 'results': results}


def main():
    optimized = {mode: optimal_fixed(mode) for mode in MODES}
    plans = {mode: result[0] for mode, result in optimized.items()}
    groups = [evaluate_group(seed, plans) for seed in SEEDS]
    totals = {m: {mode: {key: sum(g['results'][m][mode][key] for g in groups) for key in ('correct','unresolved','false_proofs','checks')} for mode in MODES} for m in METHODS}
    differences = [sum(g['results']['adaptive'][mode]['correct']-g['results']['optimized_static'][mode]['correct'] for mode in MODES)/240 for g in groups]
    wins = sum(d > .05 for d in differences)
    success = wins >= 15 and all(row['false_proofs'] == 0 and row['checks'] <= 6400 for modes in totals.values() for row in modes.values())
    ordered = sorted(differences)
    report = {'design': __doc__, 'queries': QUERIES, 'optimized': optimized, 'groups': groups, 'totals': totals,
              'group_gains': differences, 'median_gain_interval_95_9': [ordered[5], ordered[14]], 'wins_over_5pp': wins,
              'sign_test_p': sum(comb(20,k) for k in range(wins,21))/2**20, 'criterion_met': success,
              'scope': 'Uniform finite six-fault document model; noise guarantee supplied by benchmark. Unknown mechanisms outside this class cannot be certified.'}
    save_report(report, Path('.local/synthetic-composite-diagnosis.json'))
    print(totals, wins, report['median_gain_interval_95_9'], success)


if __name__ == '__main__':
    main()
