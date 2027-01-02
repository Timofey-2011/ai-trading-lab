"""Exact educational causal-abstraction benchmark for finite reservoirs.

Four reservoirs, levels 0..4, deterministic bounded fill/drain commands.
Observable output is count of empty and full reservoirs. Three predeclared
intervention sets: global commands, global plus one addressed reservoir, and
global plus all individually addressed reservoirs. Infer the coarsest stable
partition by refinement. Independently verify it with exhaustive pairwise
distinguishability. Primary criterion: at least fourfold reduction in the
global system, zero output/transition violations, and agreement of both
algorithms. Fixed simple summaries are tested for counterexamples. No market
inputs or financial predictions.
"""

from itertools import product
from pathlib import Path

import numpy as np

from scripts.evaluate_walk_forward import save_report


STATES = np.asarray(list(product(range(5), repeat=4)), dtype=int)
LOOKUP = {tuple(row): i for i, row in enumerate(STATES)}
OUTPUT = np.column_stack(((STATES == 0).sum(axis=1), (STATES == 4).sum(axis=1)))


def transitions(addressed):
    commands = [('fill_all', np.ones(4, dtype=int)), ('drain_all', -np.ones(4, dtype=int))]
    for index in range(addressed):
        delta = np.eye(4, dtype=int)[index]
        commands.extend(((f'fill_{index}', delta), (f'drain_{index}', -delta)))
    matrix = np.asarray([[LOOKUP[tuple(next_state)] for next_state in np.clip(STATES + delta, 0, 4)]
                         for _, delta in commands]).T
    return [name for name, _ in commands], matrix


def labels(keys):
    return np.unique(np.asarray(keys), axis=0, return_inverse=True)[1]


def refine(output, transition):
    partition = labels(output)
    counts = [len(set(partition))]
    while True:
        updated = labels(np.column_stack((partition, partition[transition])))
        counts.append(len(set(updated)))
        if counts[-1] == counts[-2]:
            return updated, counts
        partition = updated


def verify_pairs(output, transition, partition):
    # Independent equivalence check by propagating distinguishable state pairs.
    distinguishable = np.any(output[:, None, :] != output[None, :, :], axis=2)
    rounds = 0
    while True:
        updated = distinguishable.copy()
        for targets in transition.T:
            updated |= distinguishable[targets[:, None], targets[None, :]]
        rounds += 1
        if np.array_equal(updated, distinguishable):
            return bool(np.array_equal(~updated, partition[:, None] == partition[None, :])), rounds
        distinguishable = updated


def counterexample(partition, output, transition, commands):
    for group in np.unique(partition):
        members = np.flatnonzero(partition == group)
        first = members[0]
        for other in members[1:]:
            if np.any(output[first] != output[other]):
                return {'first': STATES[first].tolist(), 'second': STATES[other].tolist(),
                        'kind': 'different_observation', 'outputs': [output[first].tolist(), output[other].tolist()]}
            for action, command in enumerate(commands):
                next_first, next_other = transition[[first, other], action]
                if partition[next_first] != partition[next_other]:
                    return {'first': STATES[first].tolist(), 'second': STATES[other].tolist(), 'kind': 'different_transition',
                            'action': command, 'next_states': [STATES[next_first].tolist(), STATES[next_other].tolist()],
                            'next_outputs': [output[next_first].tolist(), output[next_other].tolist()]}
    return None


def main():
    results = {}
    basic = labels(np.column_stack((STATES.sum(axis=1), OUTPUT)))
    sorted_levels = labels(np.sort(STATES, axis=1))
    for name, addressed in (('global', 0), ('one_addressed', 1), ('all_addressed', 4)):
        commands, transition = transitions(addressed)
        partition, rounds = refine(OUTPUT, transition)
        agreement, pair_rounds = verify_pairs(OUTPUT, transition, partition)
        violation = counterexample(partition, OUTPUT, transition, commands)
        count = len(np.unique(partition))
        results[name] = {'states': len(STATES), 'commands': commands, 'classes': count,
                         'compression_ratio': len(STATES) / count, 'refinement_class_counts': rounds,
                         'independent_pair_agreement': agreement, 'pair_rounds': pair_rounds,
                         'checked_state_action_transitions': int(transition.size), 'exact_partition_violation': violation,
                         'simple_summary_counterexample': counterexample(basic, OUTPUT, transition, commands),
                         'sorted_levels_counterexample': counterexample(sorted_levels, OUTPUT, transition, commands),
                         'partition': partition.tolist()}
        print(name, {k: v for k, v in results[name].items() if k != 'partition'}, flush=True)
    primary = results['global']
    success = primary['compression_ratio'] >= 4 and primary['independent_pair_agreement'] and primary['exact_partition_violation'] is None
    save_report({'design': __doc__, 'states': STATES.tolist(), 'results': results, 'criterion_met': bool(success),
                 'scope': 'Exact finite deterministic system with stipulated observations and interventions. Minimality holds for this system and its specified command set; no inference about financial prediction.'},
                Path('.local/synthetic-causal-abstraction.json'))
    print('criterion_met', success, flush=True)


if __name__ == '__main__':
    main()
