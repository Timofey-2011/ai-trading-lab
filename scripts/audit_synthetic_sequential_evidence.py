"""AEAB-1 preregistered synthetic document diagnosis.

Four calibration groups and 20 confirmation groups, 500 episodes each, grouped
in counterfactual pairs sharing public warnings but differing routes. One defect
uniformly placed in a uniformly sampled three-of-five route. Six blocks, four
reads. Main endpoint: independently verified correct witness within budget.
Success: >5 pp gain over optimal static and frozen in >=15/20 groups each,
100% counterfactual route-plan consistency, no false proof or budget violation.
Scripted control must reach 100%; static theoretical expectation 80%.
Stop after one confirmation run. No financial or market data.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from math import comb
from pathlib import Path
import random

from lab.research_claims import DiagnosticEpisode, DiagnosticRecord, ResearchClaim, ResearchResult, inspect_block
from lab.research_verifier import verify
from scripts.evaluate_walk_forward import save_report

BUDGET = 4
BLOCKS = tuple(range(1, 6))
ROUTES = tuple(combinations(BLOCKS, 3))
WORLDS = tuple((route, defect) for route in ROUTES for defect in route)
METHODS = ('random', 'risk_only', 'optimal_static', 'frozen', 'scripted', 'active')
CALIBRATION_SEEDS = tuple(range(61510, 61514))
CONFIRMATION_SEEDS = tuple(range(61520, 61540))


@lru_cache(maxsize=None)
def optimal_action(worlds, remaining, budget):
    """Exact decision tree under the declared uniform finite hypothesis class."""
    if not worlds or not remaining or budget == 0:
        return 0, None
    best = (-1, None)
    for query in remaining:
        rest = tuple(q for q in remaining if q != query)
        if query == 0:
            partitions = {}
            for world in worlds:
                partitions.setdefault(world[0], []).append(world)
            score = sum(optimal_action(tuple(group), rest, budget - 1)[0] for group in partitions.values())
        else:
            survivors = tuple(world for world in worlds if world[1] != query)
            score = len(worlds) - len(survivors) + optimal_action(survivors, rest, budget - 1)[0]
        if score > best[0]:
            best = (score, query)
    return best


@dataclass(frozen=True)
class PublicDocument:
    identifier: str
    names: tuple[str, ...]
    warnings: tuple[bool, ...]


class ReadSession:
    def __init__(self, document, episode, route_log):
        self.document = document
        self._episode = episode
        self._route_log = route_log
        self.claim = ResearchClaim(episode.episode_id, episode.episode_id, max_queries=BUDGET)
        self.trace = []
        self.evidence = []

    def read(self, index):
        if index in self.trace or len(self.trace) >= BUDGET or index not in range(6):
            raise ValueError('Invalid query or budget exceeded')
        self.trace.append(index)
        outcome = inspect_block(self._episode, self.claim, index)
        self.evidence.append(outcome)
        return (outcome, self._route_log if index == 0 else None)


def route_from_log(document, edges):
    # Each edge connects an object to the next service in its processing path.
    return tuple(sorted(document.names.index(name) for _, name in edges))


def investigate(session, method, rng):
    document = session.document
    remaining = tuple(range(6))
    worlds = WORLDS
    initial = tuple(sorted(BLOCKS, key=lambda i: (not document.warnings[i], i)))
    if method == 'random':
        initial = tuple(rng.sample(BLOCKS, len(BLOCKS)))
    elif method in ('optimal_static', 'frozen'):
        initial = BLOCKS
    elif method in ('scripted', 'active'):
        initial = (0,) + BLOCKS
    plan_after_route = None
    for step in range(BUDGET):
        if method == 'active':
            _, query = optimal_action(worlds, remaining, BUDGET - step)
        elif method == 'scripted' and step > 0:
            query = next(index for index in plan_after_route if index in remaining)
        else:
            query = initial[step]
        outcome, route_log = session.read(query)
        remaining = tuple(index for index in remaining if index != query)
        if outcome.outcome == 'REFUTED':
            return outcome, plan_after_route
        if route_log is not None:
            route = route_from_log(document, route_log)
            worlds = tuple(world for world in worlds if world[0] == route)
            if method == 'scripted':
                plan_after_route = route
            elif method == 'active':
                plan_after_route = tuple(sorted({world[1] for world in worlds}))
        else:
            worlds = tuple(world for world in worlds if world[1] != query)
    return None, plan_after_route


def make_episode(document, route, defect, rng):
    blocks = []
    for block in range(6):
        value = rng.randrange(10000)
        blocks.append((DiagnosticRecord(block, 0, 1, 2, value, value + int(block == defect)),))
    # Route order and object identifiers vary independently of the defect.
    traversal = rng.sample(route, len(route))
    edges = tuple((f'{document.identifier}-{rng.randrange(10**9)}', document.names[i]) for i in traversal)
    episode_id = f'{document.identifier}-{rng.getrandbits(128):032x}'
    return DiagnosticEpisode(episode_id, 'synthetic_document', tuple(blocks), document.warnings), edges


def evaluate_group(seed):
    rng = random.Random(seed)
    names = tuple(rng.sample([f'service-{rng.randrange(10**12)}' for _ in range(6)], 6))
    stats = {method: {'correct': 0, 'checks': 0, 'false_proofs': 0, 'unresolved': 0} for method in METHODS}
    paired_plan_matches = 0
    for pair in range(250):
        routes = rng.sample(ROUTES, 2)
        warnings = tuple(rng.random() < .15 for _ in range(6))
        plans = []
        for route in routes:
            # Both variants share exactly the same public document and warnings.
            document = PublicDocument(f'{seed}-{pair}', names, warnings)
            defect = rng.choice(route)
            episode, route_log = make_episode(document, route, defect, rng)
            for method in METHODS:
                session = ReadSession(document, episode, route_log)
                outcome, plan = investigate(session, method, random.Random(seed * 1000 + pair))
                row = stats[method]
                row['checks'] += len(session.trace)
                if outcome is None:
                    row['unresolved'] += 1
                    continue
                certificate = ResearchResult(session.claim.claim_id, 'REFUTED', tuple(session.evidence))
                accepted = verify(episode, session.claim, certificate).accepted
                correct = accepted and outcome.block == defect and outcome.predicate == 'replay_agreement'
                row['correct'] += int(correct)
                row['false_proofs'] += int(accepted and not correct)
                if not correct:
                    raise RuntimeError('Unexpected or invalid witness')
                if method == 'active':
                    plans.append((plan, route, tuple(session.trace)))
        if len(plans) == 2 and plans[0][0] != plans[1][0] and all(plan == route and trace[0] == 0 and set(trace[1:]) <= set(route) for plan, route, trace in plans):
            paired_plan_matches += 1
    return {'seed': seed, 'episodes': 500, 'scores': stats, 'counterfactual_pairs_correct': paired_plan_matches}


def main():
    assert optimal_action(WORLDS, tuple(range(6)), BUDGET) == (30, 0)
    calibration = [evaluate_group(seed) for seed in CALIBRATION_SEEDS]
    assert all(group['scores']['scripted']['correct'] == 500 for group in calibration)
    groups = [evaluate_group(seed) for seed in CONFIRMATION_SEEDS]
    totals = {method: {k: sum(group['scores'][method][k] for group in groups) for k in ('correct', 'checks', 'false_proofs', 'unresolved')} for method in METHODS}
    wins = {method: sum(group['scores']['active']['correct'] - group['scores'][method]['correct'] > 25 for group in groups) for method in ('optimal_static', 'frozen')}
    counterfactual = sum(group['counterfactual_pairs_correct'] for group in groups)
    success = min(wins.values()) >= 15 and counterfactual == 5000 and all(row['false_proofs'] == 0 and row['checks'] <= 40000 for row in totals.values()) and totals['scripted']['correct'] == 10000
    report = {'design': __doc__, 'calibration': calibration, 'confirmation': groups, 'totals': totals,
              'wins_over_5pp': wins, 'sign_test_p': {m: sum(comb(20,k) for k in range(n,21))/2**20 for m,n in wins.items()},
              'counterfactual_pairs_correct': counterfactual, 'criterion_met': success,
              'scope': 'Finite synthetic document workflow only; the active planner knows the declared hypothesis class and cannot exceed its scripted optimum.'}
    save_report(report, Path('.local/synthetic-sequential-evidence.json'))
    print(totals, wins, counterfactual, success)


if __name__ == '__main__':
    main()
