"""Exact educational benchmark for the original finite hypothesis library.

Uniform prior on all 855 distinct response tables, same four initial
observations, budgets 2/4/6/8/10 new queries. Success means unique identification
inside this fixed class, without extra confirmation queries. Evaluate fixed
and random non-adaptive plans, greedy balanced splits and optimal adaptive
decision trees. Primary criterion: optimal-minus-greedy recovery <= .05 at
budget 10. Exhaustive finite evaluation, no market data or financial outcome.
"""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

from scripts.audit_synthetic_autonomous_researcher import ACTIONS, INITIAL, library
from scripts.evaluate_walk_forward import save_report


BUDGETS = (2, 4, 6, 8, 10)


def partitions(tables, indices):
    groups = defaultdict(list)
    for index, row in enumerate(tables):
        groups[tuple(int(row[i]) for i in indices)].append(index)
    return list(groups.values())


class ExactResearcher:
    def __init__(self, tables):
        self.tables = tables
        self.actions = [i for i in range(len(ACTIONS)) if i not in INITIAL]
        self.ones = {action: sum(1 << i for i in np.flatnonzero(tables[:, action]).tolist())
                     for action in self.actions}

    def split(self, state, action):
        yes = state & self.ones[action]
        return state ^ yes, yes

    def choices(self, state):
        result = []
        seen = set()
        for action in self.actions:
            left, right = self.split(state, action)
            if not left or not right:
                continue
            key = min(left, right)
            if key not in seen:
                seen.add(key)
                result.append((action, left, right))
        return sorted(result, key=lambda row: (-min(row[1].bit_count(), row[2].bit_count()), row[0]))

    @lru_cache(maxsize=None)
    def optimal(self, state, budget):
        size = state.bit_count()
        if size <= 1:
            return size
        if budget == 0:
            return 0
        upper = min(size, 1 << budget)
        best = 0
        for action, left, right in self.choices(state):
            branch_upper = min(left.bit_count(), 1 << (budget-1)) + min(right.bit_count(), 1 << (budget-1))
            if branch_upper <= best:
                continue
            value = self.optimal(left, budget-1) + self.optimal(right, budget-1)
            best = max(best, value)
            if best == upper:
                break
        return best

    @lru_cache(maxsize=None)
    def greedy(self, state, budget):
        size = state.bit_count()
        if size <= 1:
            return size
        if budget == 0:
            return 0
        _, left, right = self.choices(state)[0]
        return self.greedy(left, budget-1) + self.greedy(right, budget-1)

    def tree(self, state, budget):
        if state.bit_count() <= 1 or budget == 0:
            return None
        optimum = self.optimal(state, budget)
        for action, left, right in self.choices(state):
            if self.optimal(left, budget-1) + self.optimal(right, budget-1) == optimum:
                return {'action': action, 'zero': self.tree(left, budget-1), 'one': self.tree(right, budget-1)}
        raise RuntimeError('No optimal decision found')


def verify_tree(tables, indices, tree, budget):
    # Independent verifier operates directly on the original rows, not masks.
    if tree is None:
        return int(len(indices) == 1)
    if budget <= 0 or tree['action'] in INITIAL:
        raise ValueError('Invalid decision tree')
    action = tree['action']
    left = [i for i in indices if tables[i, action] == 0]
    right = [i for i in indices if tables[i, action] == 1]
    if not left or not right:
        raise ValueError('Nonseparating decision')
    return verify_tree(tables, left, tree['zero'], budget-1) + verify_tree(tables, right, tree['one'], budget-1)


def nonadaptive(tables, actions):
    _, counts = np.unique(tables[:, [*INITIAL, *actions]], axis=0, return_counts=True)
    return int(np.sum(counts == 1))


def main():
    tables = library()
    researcher = ExactResearcher(tables)
    groups = partitions(tables, INITIAL)
    states = [sum(1 << i for i in group) for group in groups]
    size = len(tables)
    results = {}
    trees = {}
    witness = None
    for budget in BUDGETS:
        optimal = sum(researcher.optimal(state, budget) for state in states)
        greedy = sum(researcher.greedy(state, budget) for state in states)
        policy = [researcher.tree(state, budget) for state in states]
        verified = sum(verify_tree(tables, group, tree, budget) for group, tree in zip(groups, policy))
        if verified != optimal:
            raise RuntimeError('Decision tree verification disagrees with optimal count')
        fixed = nonadaptive(tables, researcher.actions[:budget])
        random = float(np.mean([nonadaptive(tables, subset) for subset in combinations(researcher.actions, budget)]))
        result = {'optimal': optimal/size, 'greedy': greedy/size, 'fixed': fixed/size, 'random_exact_expectation': random/size,
                  'optimal_identified': optimal, 'greedy_identified': greedy, 'verified_identified': verified,
                  'gap': (optimal-greedy)/size}
        results[str(budget)] = result
        trees[str(budget)] = policy
        print(budget, result, flush=True)
        for state, group, tree in zip(states, groups, policy):
            if (witness is None and researcher.optimal(state, budget) > researcher.greedy(state, budget)
                    and researcher.choices(state)[0][0] != tree["action"]):
                witness = {'budget': budget, 'initial_pattern': tables[group[0], INITIAL].tolist(), 'candidate_count': len(group),
                           'optimal_count': researcher.optimal(state, budget), 'greedy_count': researcher.greedy(state, budget),
                           'greedy_first': researcher.choices(state)[0][0], 'optimal_first': tree['action']}
    save_report({'design': __doc__, 'library_size': size, 'initial_groups': groups, 'results': results, 'trees': trees,
                 'example_gap': witness, 'optimal_cache_states': researcher.optimal.cache_info().currsize,
                 'criterion_met': bool(results['10']['gap'] <= .05),
                 'scope': 'Exact known-class finite proof benchmark. Uniform distribution over distinct tables, no assumptions about external mechanisms. A singleton certifies identity only within the given class. No market application.'},
                Path('.local/synthetic-optimal-researcher.json'))


if __name__ == '__main__':
    main()
