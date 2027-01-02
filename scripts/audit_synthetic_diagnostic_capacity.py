"""AEAB-3: preregistered exact diagnostic-capacity calculation.

Use the unchanged six-fault, 12 distinct queries and four-read budget from
composite diagnosis. Uniform masks and, for noise contracts, uniform index of
the one faulty/erased sensor (may be unqueried). Wrong value is cyclic +1 in
the generator; certification conservatively permits any one in-range error.
Primary endpoint exact fraction of finite worlds certified by optimal adaptive
policy vs frozen greedy policy, and exhaustive optimal fixed plan. Stop greedy
optimization if exact regret <=2 pp; full certification practically limited if
optimum <5%. Exact and erasure controls; independent replay in every world,
small-problem brute-force cross-check, monotonic capacity for budgets 1..4.
30 independent groups of 1000 wrong-reading worlds check exact probabilities.
No financial or market data.
"""

from functools import lru_cache
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter
import random

from scripts.audit_synthetic_composite_diagnosis import (
    QUERIES, MASKS, VALUES, MODES, BUDGET, adaptive_query, diagnose,
    optimal_fixed, verify_certificate,
)
from scripts.evaluate_walk_forward import save_report

SEEDS = tuple(range(83700, 83730))


class Capacity:
    def __init__(self, mode, queries=QUERIES, masks=MASKS):
        self.mode = mode
        self.queries = queries
        self.masks = masks
        self.worlds = tuple((mask, bad) for mask in masks for bad in (range(len(queries)) if mode != 'exact' else (-1,)))
        self.answers = tuple(tuple(sum((mask >> i) & 1 for i in query) for query in queries) for mask in masks)
        self.mask_parts = []
        self.world_parts = []
        for q, query in enumerate(queries):
            symbols = len(query)+1+int(mode == 'erasure')
            mask_parts = [0]*symbols
            world_parts = [0]*symbols
            for i, mask in enumerate(masks):
                mask_parts[self.answers[i][q]] |= 1 << i
            if mode == 'erasure':
                mask_parts[-1] = (1 << len(masks))-1
            for i, (mask, bad) in enumerate(self.worlds):
                true = self.answers[masks.index(mask)][q]
                observed = true
                if bad == q and mode == 'erasure':
                    observed = symbols-1
                elif bad == q and mode == 'wrong_reading':
                    observed = (true+1) % (len(query)+1)
                world_parts[observed] |= 1 << i
            self.mask_parts.append(tuple(mask_parts))
            self.world_parts.append(tuple(world_parts))
        self.start = ((1 << len(queries))-1, (1 << len(masks))-1, 0, (1 << len(self.worlds))-1)
        self._solve = lru_cache(maxsize=400000)(self._solve_uncached)

    def transition(self, state, query, answer):
        remaining, exact, one, worlds = state
        matching = self.mask_parts[query][answer]
        if self.mode == 'wrong_reading':
            next_one = (one & matching) | (exact & ~matching)
        else:
            next_one = 0
        return (remaining & ~(1 << query), exact & matching, next_one, worlds & self.world_parts[query][answer])

    def _solve_uncached(self, state, budget):
        remaining, exact, one, worlds = state
        if not worlds:
            return 0, None
        if (exact | one).bit_count() == 1:
            return worlds.bit_count(), None
        if budget == 0 or not remaining:
            return 0, None
        best = (-1, None)
        for query in range(len(self.queries)):
            if not (remaining & (1 << query)):
                continue
            total = 0
            for answer, part in enumerate(self.world_parts[query]):
                if worlds & part:
                    total += self._solve(self.transition(state, query, answer), budget-1)[0]
            if total > best[0]:
                best = total, query
        return best

    def optimal(self, budget):
        return self._solve(self.start, budget)[0]

    def replay(self, world_index, budget=BUDGET):
        state = self.start
        history = []
        for remaining_budget in range(budget, 0, -1):
            _, query = self._solve(state, remaining_budget)
            if query is None:
                break
            answer = next(i for i, part in enumerate(self.world_parts[query]) if part & (1 << world_index))
            value = None if self.mode == 'erasure' and answer == len(self.queries[query])+1 else answer
            history.append((query, value))
            state = self.transition(state, query, answer)
        survivors = state[1] | state[2]
        diagnosis = self.masks[survivors.bit_length()-1] if survivors.bit_count() == 1 else None
        return diagnosis, tuple(history)


def direct_small_brute(mode, queries, masks, budget):
    """Independent recursion over explicit worlds and direct compatible masks."""
    worlds = tuple((mask, bad) for mask in masks for bad in (range(len(queries)) if mode != 'exact' else (-1,)))
    def exact(mask, q):
        return sum(bool(mask & (1 << i)) for i in queries[q])
    def read(world, q):
        mask, bad = world
        value = exact(mask, q)
        if bad == q and mode == 'erasure':
            return None
        if bad == q and mode == 'wrong_reading':
            return (value+1) % (len(queries[q])+1)
        return value
    def visit(history, remaining, possible, left):
        compatible = [mask for mask in masks if sum(v is not None and exact(mask,q) != v for q,v in history) <= int(mode == 'wrong_reading')]
        if len(compatible) == 1:
            return len(possible)
        if not possible or not left or not remaining:
            return 0
        best = 0
        for q in remaining:
            branches = {}
            for world in possible:
                branches.setdefault(read(world,q), []).append(world)
            best = max(best, sum(visit(history+((q,v),), tuple(j for j in remaining if j != q), branch, left-1) for v,branch in branches.items()))
        return best
    return visit((), tuple(range(len(queries))), worlds, budget)


def checked(diagnosis, evidence, mode, mask):
    if diagnosis is None:
        return False
    if diagnosis != mask or not verify_certificate(evidence, mode, diagnosis):
        raise RuntimeError('False or invalid certificate')
    return True


def adversarial_check(model):
    """Construct an ambiguous allowed transcript for every true mask."""
    checked_count = 0
    for mask in MASKS:
        state = model.start
        history = []
        for step in range(3):
            _, query = model._solve(state, BUDGET-step)
            assert query is not None
            answer = VALUES[mask][query]
            history.append((query,answer))
            state = model.transition(state,query,answer)
        component = next(i for i in range(6) if sum(i in QUERIES[q] for q,_ in history) <= 1)
        alternate = mask ^ (1 << component)
        _, query = model._solve(state, 1)
        assert query is not None
        history.append((query,VALUES[alternate][query]))
        for candidate in (mask, alternate):
            assert sum(VALUES[candidate][q] != answer for q,answer in history) <= 1
            assert not verify_certificate(tuple(history),'wrong_reading',candidate)
        checked_count += 1
    return checked_count


def main():
    start = perf_counter()
    small = []
    for mode in MODES:
        for queries, masks in [(((0,), (1,), (0,1)), tuple(range(4))), (((0,), (1,), (2,), (0,1,2)), tuple(range(8)))]:
            model = Capacity(mode, queries, masks)
            for budget in range(1, min(3,len(queries))+1):
                optimal = model.optimal(budget)
                brute = direct_small_brute(mode, queries, masks, budget)
                assert optimal == brute
                small.append({'mode': mode, 'variables': len(masks).bit_length()-1, 'budget':budget, 'score':optimal})
    results = {}
    wrong_success = None
    worst_case_count = 0
    for mode in MODES:
        model = Capacity(mode)
        limits = [model.optimal(budget) for budget in range(1,BUDGET+1)]
        assert limits == sorted(limits)
        plan, fixed_expected = optimal_fixed(mode)
        successes = {method: [] for method in ('fixed','greedy','optimal')}
        for index, (mask,bad) in enumerate(model.worlds):
            def read(q):
                value = VALUES[mask][q]
                if bad == q and mode == 'erasure':
                    return None
                if bad == q and mode == 'wrong_reading':
                    return (value+1) % (len(QUERIES[q])+1)
                return value
            for method in successes:
                if method == 'optimal':
                    diagnosis, evidence = model.replay(index)
                else:
                    diagnosis, evidence = diagnose(read, mode, 'adaptive' if method == 'greedy' else 'fixed', plan)
                assert len(evidence) <= BUDGET
                assert all(read(q) == v for q,v in evidence)
                successes[method].append(checked(diagnosis,evidence,mode,mask))
        totals = {method:sum(values) for method,values in successes.items()}
        assert totals['optimal'] == limits[-1]
        assert totals['fixed'] == fixed_expected
        assert totals['optimal'] >= max(totals['fixed'],totals['greedy'])
        results[mode] = {'worlds':len(model.worlds), 'optimal_counts_by_budget':limits, 'totals':totals,
                         'rates':{m:n/len(model.worlds) for m,n in totals.items()}, 'fixed_plan':plan,
                         'regret_pp':100*(totals['optimal']-totals['greedy'])/len(model.worlds),
                         'cache':model._solve.cache_info()._asdict()}
        print(mode, results[mode], flush=True)
        if mode == 'wrong_reading':
            wrong_success = successes
            worst_case_count = adversarial_check(model)
        model._solve.cache_clear()
    assert wrong_success is not None
    groups = []
    for seed in SEEDS:
        rng = random.Random(seed)
        sampled = [rng.randrange(len(wrong_success['optimal'])) for _ in range(1000)]
        groups.append({'seed':seed, **{m:mean(values[i] for i in sampled) for m,values in wrong_success.items()}})
    simulation = {}
    for method in wrong_success:
        rates = [group[method] for group in groups]
        center = mean(rates)
        margin = 2.045*stdev(rates)/len(rates)**.5
        exact = results['wrong_reading']['rates'][method]
        simulation[method] = {'mean':center, 'group_interval_95':[center-margin,center+margin], 'exact':exact,
                              'consistent': bool(abs(center-exact) <= max(3*stdev(rates)/len(rates)**.5, 1/30000))}
    result = results['wrong_reading']
    report = {'design':__doc__, 'small_checks':small, 'results':results,'simulation_groups':groups,'simulation':simulation,
              'close_greedy_work':result['regret_pp'] <= 2,'capacity_below_5_percent':result['rates']['optimal'] < .05,
              'adversarial_ambiguous_masks':worst_case_count,'false_certificates':0,'seconds':perf_counter()-start}
    save_report(report, Path('.local/synthetic-diagnostic-capacity.json'))
    print('decision', report['close_greedy_work'], report['capacity_below_5_percent'], simulation, flush=True)


if __name__ == '__main__':
    main()
