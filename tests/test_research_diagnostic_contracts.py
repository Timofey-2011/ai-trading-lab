from dataclasses import replace

import numpy as np
import pytest

from lab.research_claims import DiagnosticEpisode, DiagnosticRecord, EvidenceRecord, ResearchClaim, ResearchResult, investigate
from lab.research_verifier import verify


def episode_with(*blocks):
    return DiagnosticEpisode('ep', 'synthetic_transport', blocks, (False,) * len(blocks))


def run(episode, claim, budget=1):
    return investigate(episode, claim, budget, 'fixed', np.random.default_rng(42))


def test_proof_and_forged_certificate():
    record = DiagnosticRecord(1, 0, 1, 2, 7, 7)
    episode = episode_with((record,))
    claim = ResearchClaim('claim', 'ep', max_queries=1)
    result = run(episode, claim)
    assert result.verdict == 'PROVED_WITHIN_SCOPE'
    assert verify(episode, claim, result).accepted
    assert not verify(episode, claim, replace(result, evidence=())).accepted
    forged = ResearchResult('claim', 'REFUTED', (EvidenceRecord('claim', 0, 'REFUTED', 'availability', (0,)),))
    assert not verify(episode, claim, forged).accepted


@pytest.mark.parametrize('change,verdict,predicate', [
    ({'available_utc': 5}, 'REFUTED', 'availability'),
    ({'available_utc': None}, 'UNIDENTIFIABLE', 'missing_availability'),
    ({'transform_right': 8}, 'REFUTED', 'replay_agreement'),
])
def test_independent_witness(change, verdict, predicate):
    episode = episode_with((replace(DiagnosticRecord(1, 0, 1, 2, 7, 7), **change),))
    claim = ResearchClaim('claim', 'ep', max_queries=1)
    result = run(episode, claim)
    assert result.verdict == verdict
    assert result.evidence[-1].predicate == predicate
    assert verify(episode, claim, result).accepted


def test_budget_and_scope():
    record = DiagnosticRecord(1, 0, 1, 2, 7, 7)
    episode = episode_with((record,), (record,))
    claim = ResearchClaim('claim', 'ep', max_queries=1)
    result = run(episode, claim)
    assert result.verdict == 'BUDGET_EXHAUSTED'
    assert verify(episode, claim, result).accepted
    with pytest.raises(ValueError):
        run(episode, claim, 2)
    unsupported = replace(claim, predicate='unsupported')
    with pytest.raises(ValueError):
        run(episode, unsupported)
    assert not verify(episode, unsupported, result).accepted
    assert not verify(episode, replace(claim, max_queries=0), result).accepted
