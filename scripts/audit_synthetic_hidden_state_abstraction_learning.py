"""Educational recovery of a hidden minimal causal state machine.

Two independent sets of 150 artificial deterministic Moore machines, 4–12
hidden states, three control symbols and binary output. Both active learners
use fixed observation-table closure/consistency and counterexamples. One has
an ideal exact equivalence oracle (reference); the feasible learner tests
20 randomly sampled words per equivalence attempt using membership queries.
Passive control uses all prefixes/suffixes of length <=2 with a fixed table.
Budget 600 unique membership queries and 20 equivalence attempts. Primary
criterion: feasible active learner exactly recovers the minimal behavior in
>=90% of machines and by >=10 p.p. over passive in both cohorts. Final exact
evaluation is independent; hidden rules are unavailable to learners.
No finance inputs or market predictions.
"""

from collections import deque
from itertools import product
from pathlib import Path

import numpy as np

from scripts.evaluate_walk_forward import save_report


ALPHABET = (0, 1, 2)
REPEATS = 150
BUDGET = 600
ATTEMPTS = 20
SCREEN_WORDS = 20


class BudgetExhausted(Exception):
    pass


def output(machine, word):
    state = 0
    transition, values = machine
    for symbol in word:
        state = transition[state, symbol]
    return int(values[state])


def distinguish(first, second):
    """Shortest separating input, or None if both machines are equivalent."""
    queue = deque([(0, 0, ())])
    visited = {(0, 0)}
    while queue:
        a, b, word = queue.popleft()
        if first[1][a] != second[1][b]:
            return word, len(visited)
        for symbol in ALPHABET:
            pair = (int(first[0][a, symbol]), int(second[0][b, symbol]))
            if pair not in visited:
                visited.add(pair)
                queue.append((*pair, word + (symbol,)))
    return None, len(visited)


def minimal_states(machine):
    transition, output_values = machine
    reachable = {0}
    queue = deque([0])
    while queue:
        state = queue.popleft()
        for other in transition[state]:
            if int(other) not in reachable:
                reachable.add(int(other))
                queue.append(int(other))
    labels = output_values.copy()
    while True:
        _, refined = np.unique(np.column_stack((labels, labels[transition])), axis=0, return_inverse=True)
        if len(set(refined)) == len(set(labels)):
            return len({int(refined[state]) for state in reachable})
        labels = refined


class Membership:
    def __init__(self, machine):
        self.machine = machine
        self.cache = {}

    def ask(self, word):
        if word not in self.cache:
            if len(self.cache) >= BUDGET:
                raise BudgetExhausted
            self.cache[word] = output(self.machine, word)
        return self.cache[word]


def row(word, suffixes, query):
    return tuple(query.ask(word + suffix) for suffix in suffixes)


def repair(prefixes, suffixes, query, adaptive):
    while True:
        entries = {prefix: row(prefix, suffixes, query) for prefix in prefixes}
        represented = set(entries.values())
        extension = next((p+(a,) for p in prefixes for a in ALPHABET
                          if row(p+(a,), suffixes, query) not in represented), None)
        if extension is not None:
            if not adaptive:
                return False
            prefixes.append(extension)
            continue
        new_suffix = None
        for i, first in enumerate(prefixes):
            for second in prefixes[i+1:]:
                if entries[first] != entries[second]:
                    continue
                for a in ALPHABET:
                    left = row(first+(a,), suffixes, query)
                    right = row(second+(a,), suffixes, query)
                    if left != right:
                        position = next(j for j, (u, v) in enumerate(zip(left, right)) if u != v)
                        new_suffix = (a,) + suffixes[position]
                        break
                if new_suffix is not None:
                    break
            if new_suffix is not None:
                break
        if new_suffix is None:
            return True
        if not adaptive:
            return False
        suffixes.append(new_suffix)


def hypothesis(prefixes, suffixes, query):
    representatives = {}
    for prefix in prefixes:
        representatives.setdefault(row(prefix, suffixes, query), prefix)
    signatures = list(representatives)
    lookup = {value: index for index, value in enumerate(signatures)}
    transitions = [[lookup[row(representatives[signature]+(a,), suffixes, query)] for a in ALPHABET] for signature in signatures]
    return np.asarray(transitions), np.asarray([signature[0] for signature in signatures])


def all_words(maximum):
    return [word for length in range(maximum+1) for word in product(ALPHABET, repeat=length)]


def learn(machine, mode, rng):
    query = Membership(machine)
    attempts = 0
    oracle_states = 0
    learned = None
    status = 'unresolved'
    try:
        if mode == 'passive':
            prefixes = all_words(2)
            suffixes = all_words(2)
            if repair(prefixes, suffixes, query, False):
                learned = hypothesis(prefixes, suffixes, query)
                status = 'conditional'
        else:
            prefixes, suffixes = [()], [()]
            for _ in range(ATTEMPTS):
                repair(prefixes, suffixes, query, True)
                candidate = hypothesis(prefixes, suffixes, query)
                attempts += 1
                if mode == 'ideal_oracle':
                    counterexample, examined = distinguish(machine, candidate)
                    oracle_states += examined
                else:
                    counterexample = None
                    for _ in range(SCREEN_WORDS):
                        word = tuple(int(a) for a in rng.integers(len(ALPHABET), size=int(rng.integers(1, 13))))
                        if query.ask(word) != output(candidate, word):
                            counterexample = word
                            break
                if counterexample is None:
                    learned = candidate
                    status = 'verified' if mode == 'ideal_oracle' else 'conditional'
                    break
                for length in range(len(counterexample)+1):
                    prefix = counterexample[:length]
                    if prefix not in prefixes:
                        prefixes.append(prefix)
    except BudgetExhausted:
        pass
    exact = learned is not None and distinguish(machine, learned)[0] is None
    minimal = exact and len(learned[1]) == minimal_states(machine)
    return {'status': status, 'exact_minimal': bool(minimal), 'queries': len(query.cache),
            'attempts': attempts, 'oracle_states': oracle_states, 'states': len(learned[1]) if learned is not None else None}


def make_machine(rng):
    size = int(rng.integers(4, 13))
    return rng.integers(size, size=(size, len(ALPHABET))), rng.integers(2, size=size)


def main():
    output_report = {}
    modes = ('passive', 'random_screen', 'ideal_oracle')
    for seed in (20270219, 20270220):
        generator = np.random.default_rng(seed)
        machines = [make_machine(generator) for _ in range(REPEATS)]
        results = {mode: [learn(machine, mode, np.random.default_rng(seed*1000+i)) for i, machine in enumerate(machines)] for mode in modes}
        summary = {mode: {'exact_minimal_rate': float(np.mean([row['exact_minimal'] for row in rows])),
                          'mean_queries': float(np.mean([row['queries'] for row in rows])),
                          'mean_equivalence_attempts': float(np.mean([row['attempts'] for row in rows])),
                          'mean_ideal_oracle_states': float(np.mean([row['oracle_states'] for row in rows])),
                          'false_conditional_rate': float(np.mean([row['status'] == 'conditional' and not row['exact_minimal'] for row in rows]))}
                   for mode, rows in results.items()}
        gain = np.asarray([int(a['exact_minimal'])-int(b['exact_minimal']) for a,b in zip(results['random_screen'],results['passive'])])
        rng = np.random.default_rng(seed+100)
        ci = np.quantile(gain[rng.integers(len(gain), size=(4999, len(gain)))].mean(axis=1), [.025, .975]).tolist()
        success = summary['random_screen']['exact_minimal_rate'] >= .9 and gain.mean() >= .1
        output_report[str(seed)] = {'summary': summary, 'gain': float(gain.mean()), 'paired_interval_95': ci, 'criterion_met': bool(success)}
        print(seed, output_report[str(seed)], flush=True)
    save_report({'design': __doc__, 'results': output_report, 'criterion_met': all(row['criterion_met'] for row in output_report.values()),
                 'scope': 'Exact final equivalence and minimum reachable state count are evaluation-only. Ideal equivalence oracle supplies stronger information than sampled verification; costs are reported separately. Finite deterministic artificial machines only.'},
                Path('.local/synthetic-hidden-state-abstraction-learning.json'))


if __name__ == '__main__':
    main()
