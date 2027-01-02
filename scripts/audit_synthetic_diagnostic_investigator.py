"""Educational diagnostic investigator and independent replay benchmark.

Two disjoint groups of 1200 synthetic transport episodes, 200 for each of
six families: clean, chronology, duplicate, unavailable input, transform
disagreement, missing availability. Six blocks of eight records, four scans
per episode. Public block alerts are noisy (90% at injected fault, 15% otherwise).
Compare fixed, random, fixed alert-ranked and adaptive selection; identical
read-only records, equal scans. Primary criterion: active correctly resolves
>=10 pp more than every control with positive paired 95% lower bounds in both
groups; at least 95% missing-availability detection and zero false proof.
No market data or financial application.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np

from lab.research_claims import DiagnosticEpisode, DiagnosticRecord, ResearchClaim, investigate
from lab.research_verifier import verify
from scripts.evaluate_walk_forward import save_report


FAMILIES = ('clean', 'chronology', 'duplicate', 'availability', 'replay_agreement', 'missing_availability')
METHODS = ('fixed', 'random', 'risk_ranked', 'active')
REPEATS = 200
BLOCKS = 6
SIZE = 8
BUDGET = 4


def make_episode(rng, family, identifier):
    blocks = []
    for block in range(BLOCKS):
        start = block * 120
        block_records = [DiagnosticRecord(block*SIZE+i, start+10*i, start+10*i+1, start+10*i+3,
                                          int(value), int(value))
                         for i, value in enumerate(rng.integers(0, 100, SIZE))]
        blocks.append(block_records)
    fault = None
    if family != 'clean':
        fault = int(rng.integers(BLOCKS))
        records = blocks[fault]
        at = int(rng.integers(1, SIZE))
        record = records[at]
        if family == 'chronology':
            records[at] = replace(record, event_utc=records[at-1].event_utc-1)
        elif family == 'duplicate':
            records[at] = replace(record, source_id=records[at-1].source_id)
        elif family == 'availability':
            records[at] = replace(record, available_utc=record.evaluation_utc+1)
        elif family == 'replay_agreement':
            records[at] = replace(record, transform_right=record.transform_left+1)
        elif family == 'missing_availability':
            records[at] = replace(record, available_utc=None)
    hints = rng.random(BLOCKS) < np.asarray([.9 if block == fault else .15 for block in range(BLOCKS)])
    episode = DiagnosticEpisode(identifier, 'synthetic_transport', tuple(tuple(block) for block in blocks), tuple(bool(h) for h in hints))
    return episode


def main():
    results = {}
    for seed in (20270223, 20270224):
        rng = np.random.default_rng(seed)
        policy = {method: np.random.default_rng(seed+i+1000) for i, method in enumerate(METHODS)}
        outcomes = {method: [] for method in METHODS}
        for family in FAMILIES:
            expected = 'PROVED_WITHIN_SCOPE' if family == 'clean' else ('UNIDENTIFIABLE' if family == 'missing_availability' else 'REFUTED')
            for i in range(REPEATS):
                episode = make_episode(rng, family, f'{seed}-{family}-{i}')
                claim = ResearchClaim(episode.episode_id+'-claim', episode.episode_id)
                for method in METHODS:
                    result = investigate(episode, claim, BUDGET, method, policy[method])
                    certificate = verify(episode, claim, result)
                    correct = result.verdict == expected and certificate.accepted
                    if correct and expected == 'REFUTED':
                        correct = result.evidence[-1].predicate == family
                    outcomes[method].append({'family': family, 'correct': correct, 'verdict': result.verdict,
                                             'verified': certificate.accepted, 'scans': len(result.evidence),
                                             'false_proof': result.verdict == 'PROVED_WITHIN_SCOPE' and family != 'clean'})
        scores = {name: {'correct': float(np.mean([row['correct'] for row in rows])),
                         'ambiguous_detected': float(np.mean([row['correct'] for row in rows if row['family'] == 'missing_availability'])),
                         'verified_rate': float(np.mean([row['verified'] for row in rows])),
                         'false_proofs': sum(row['false_proof'] for row in rows),
                         'mean_scans': float(np.mean([row['scans'] for row in rows])),
                         'unresolved': float(np.mean([row['verdict'] == 'BUDGET_EXHAUSTED' for row in rows]))}
                  for name, rows in outcomes.items()}
        active = np.array([row['correct'] for row in outcomes['active']], dtype=float)
        comparisons = {}
        for name in ('fixed', 'random', 'risk_ranked'):
            gain = active - np.array([row['correct'] for row in outcomes[name]], dtype=float)
            interval = np.quantile(gain[rng.integers(len(gain), size=(4999, len(gain)))].mean(axis=1), [.025, .975]).tolist()
            comparisons[name] = {'gain': float(gain.mean()), 'paired_interval_95': interval,
                                 'criterion_met': bool(gain.mean() >= .1 and interval[0] > 0)}
        results[str(seed)] = {'scores': scores, 'comparisons': comparisons}
        print(seed, results[str(seed)], flush=True)
    success = all(cohort['scores']['active']['ambiguous_detected'] >= .95 and cohort['scores']['active']['false_proofs'] == 0 and
                  cohort['scores']['active']['verified_rate'] == 1 and all(row['criterion_met'] for row in cohort['comparisons'].values())
                  for cohort in results.values())
    save_report({'design': __doc__, 'episodes': 2*REPEATS*len(FAMILIES), 'results': results, 'criterion_met': bool(success),
                 'scope': 'Synthetic nonfinancial transport integrity only. Public alerts are generated by the simulator. The scope of proof covers only enumerated per-block checks. Budget exhaustion for a clean episode is not counted as resolved.'},
                Path('.local/synthetic-diagnostic-investigator.json'))
    print('criterion_met', success, flush=True)


if __name__ == '__main__':
    main()
