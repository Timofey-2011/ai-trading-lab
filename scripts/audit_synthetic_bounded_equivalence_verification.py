"""Complete finite-machine verification with a known state bound.

Fixed educational benchmark: two fresh cohorts of 60 hidden deterministic
Moore machines, 4–12 states, same learner as earlier. Compare 20 random
word tests with complete W-style tests at total unique membership budgets
600 and 10000. Candidate states must be reachable and pairwise distinguishable;
reset and deterministic full transitions are given. State-access words P,
all middle words of length <= 12-n+1 and distinguishing suffixes W (including
epsilon) form the test. A completed suite certifies equivalence in the
bounded class; budget exhaustion remains unresolved. Independently validate
every result against the hidden machine; required false certificates = 0.
Also verify a constructed family of 2187 isolated seven-symbol exceptions.
No financial inputs.
"""

from collections import deque
from itertools import product
from pathlib import Path

import numpy as np

from scripts.audit_synthetic_hidden_state_abstraction_learning import (
    ALPHABET, ATTEMPTS, BudgetExhausted, Membership, distinguish, hypothesis,
    learn, make_machine, minimal_states, output, repair,
)
from scripts.evaluate_walk_forward import save_report


MAX_STATES = 12
REPEATS = 60
BUDGETS = (600, 10000)


class BudgetMembership(Membership):
    def __init__(self, machine, budget):
        super().__init__(machine)
        self.budget = budget
        self.symbols = 0

    def ask(self, word):
        if word not in self.cache:
            if len(self.cache) >= self.budget:
                raise BudgetExhausted
            self.cache[word] = output(self.machine, word)
            self.symbols += len(word)
        return self.cache[word]


def state_cover(machine):
    transition, _ = machine
    paths = {0: ()}
    queue = deque([0])
    while queue:
        current = queue.popleft()
        for symbol in ALPHABET:
            target = int(transition[current, symbol])
            if target not in paths:
                paths[target] = paths[current] + (symbol,)
                queue.append(target)
    return list(paths.values())


def separation(machine, a, b):
    transitions, values = machine
    queue = deque([(a, b, ())])
    visited = {(a, b)}
    while queue:
        left, right, word = queue.popleft()
        if values[left] != values[right]:
            return word
        for symbol in ALPHABET:
            target = (int(transitions[left, symbol]), int(transitions[right, symbol]))
            if target not in visited:
                visited.add(target)
                queue.append((*target, word + (symbol,)))
    return None


def complete_suite(machine):
    n = len(machine[1])
    paths = state_cover(machine)
    if n > MAX_STATES or len(paths) != n:
        raise ValueError('Candidate must be reachable and fit the stated bound')
    suffixes = {()}
    for a in range(n):
        for b in range(a+1, n):
            word = separation(machine, a, b)
            if word is None:
                raise ValueError('Candidate must be minimal')
            suffixes.add(word)
    suffixes = sorted(suffixes, key=lambda word: (len(word), word))
    for length in range(MAX_STATES-n+2):
        for middle in product(ALPHABET, repeat=length):
            for prefix in paths:
                for suffix in suffixes:
                    yield prefix + middle + suffix


def check(machine, query):
    seen = set()
    for word in complete_suite(machine):
        if word in seen:
            continue
        seen.add(word)
        if query.ask(word) != output(machine, word):
            return word
    return None


def certified_learn(machine, budget):
    query = BudgetMembership(machine, budget)
    prefixes, suffixes = [()], [()]
    status = 'unresolved'
    attempts = 0
    candidate = None
    counterexamples = []
    try:
        for _ in range(ATTEMPTS):
            repair(prefixes, suffixes, query, True)
            candidate = hypothesis(prefixes, suffixes, query)
            attempts += 1
            counterexample = check(candidate, query)
            if counterexample is None:
                status = 'certified'
                break
            counterexamples.append(counterexample)
            for length in range(len(counterexample) + 1):
                prefix = counterexample[:length]
                if prefix not in prefixes:
                    prefixes.append(prefix)
    except BudgetExhausted:
        status = 'budget_exhausted'
    exact = candidate is not None and distinguish(machine, candidate)[0] is None
    correct_certificate = status == 'certified' and exact
    wrong_certificate = status == 'certified' and not exact
    return {'status': status, 'exact': bool(exact), 'correct_certificate': bool(correct_certificate),
            'wrong_certificate': bool(wrong_certificate), 'queries': len(query.cache),
            'input_symbols': query.symbols, 'attempts': attempts, 'counterexamples': len(counterexamples)}


def rare_machine(word):
    # States 0..7 track the matching prefix; states 8..11 are ordinary
    # modulo-four counter states. The length-seven match changes one output.
    transition = np.empty((12, len(ALPHABET)), dtype=int)
    values = np.asarray([int(i % 4 == 0) for i in range(8)] + [1, 0, 0, 0])
    values[7] = 1 - values[7]
    for i in range(8):
        for symbol in ALPHABET:
            transition[i, symbol] = i+1 if i < 7 and symbol == word[i] else 8 + ((i+1) % 4)
    for i in range(4):
        transition[8+i] = 8 + ((i+1) % 4)
    return transition, values


def exception_proof():
    baseline = np.array([[(i+1) % 4]*len(ALPHABET) for i in range(4)]), np.array([1, 0, 0, 0])
    words = list(product(ALPHABET, repeat=7))
    for word in words:
        machine = rare_machine(word)
        witness, _ = distinguish(baseline, machine)
        if witness != word:
            raise RuntimeError('Constructed exception failed independent verification')
        # After the exception and after every nonmatching prefix, the machine
        # follows the ordinary counter. Hence the only differing full word is w.
        for i in range(8):
            for symbol in ALPHABET:
                expected = i+1 if i < 7 and symbol == word[i] else 8 + ((i+1) % 4)
                assert machine[0][i, symbol] == expected
        assert np.array_equal(machine[0][8:], baseline[0]+8)
        assert np.array_equal(machine[1][8:], baseline[1])
        assert all(machine[1][i] == baseline[1][i % 4] for i in range(7))
    return {'distinct_exception_words': len(words), 'verified_shortest_exceptions': len(words),
            'unexcluded_at_600': len(words)-600, 'lower_bound_queries_worst_case': len(words),
            'scope': 'Constructed family; exact final-output queries, no general average-accuracy bound.'}


def main():
    report = {}
    for seed in (20270221, 20270222):
        rng = np.random.default_rng(seed)
        machines = [make_machine(rng) for _ in range(REPEATS)]
        baseline = [learn(machine, 'random_screen', np.random.default_rng(seed*1000+i)) for i, machine in enumerate(machines)]
        cohort = {'random_screen': {'exact_minimal_rate': float(np.mean([r['exact_minimal'] for r in baseline])),
                                   'false_conditional_rate': float(np.mean([r['status'] == 'conditional' and not r['exact_minimal'] for r in baseline])),
                                   'mean_queries': float(np.mean([r['queries'] for r in baseline]))}}
        for budget in BUDGETS:
            rows = [certified_learn(machine, budget) for machine in machines]
            cohort[str(budget)] = {'certified_rate': float(np.mean([row['correct_certificate'] for row in rows])),
                                   'wrong_certificates': sum(row['wrong_certificate'] for row in rows),
                                   'budget_exhausted_rate': float(np.mean([row['status'] == 'budget_exhausted' for row in rows])),
                                   'exact_last_candidate_rate': float(np.mean([row['exact'] for row in rows])),
                                   'mean_queries': float(np.mean([row['queries'] for row in rows])),
                                   'mean_input_symbols': float(np.mean([row['input_symbols'] for row in rows])),
                                   'mean_counterexamples': float(np.mean([row['counterexamples'] for row in rows]))}
            print(seed, budget, cohort[str(budget)], flush=True)
        print(seed, 'random', cohort['random_screen'], flush=True)
        report[str(seed)] = cohort
    proof = exception_proof()
    success = all(cohort[str(budget)]['wrong_certificates'] == 0 for cohort in report.values() for budget in BUDGETS)
    save_report({'design': __doc__, 'results': report, 'rare_exception_proof': proof, 'criterion_met': bool(success),
                 'method_reference': 'https://archiv.infsec.ethz.ch/intranet_secured/r/1/chow-testingFSMs.pdf',
                 'scope': 'Complete deterministic resettable Moore machines with a known upper bound of 12 states. Certification is within that class. No claim about unconstrained systems or financial forecasting.'},
                Path('.local/synthetic-bounded-equivalence-verification.json'))
    print('criterion_met', success, proof, flush=True)


if __name__ == '__main__':
    main()
