"""Read-only diagnostic episode contracts for the educational researcher."""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class DiagnosticRecord:
    source_id: int
    event_utc: int
    available_utc: Optional[int]
    evaluation_utc: int
    transform_left: int
    transform_right: int


@dataclass(frozen=True)
class DiagnosticEpisode:
    episode_id: str
    domain: str
    blocks: tuple[tuple[DiagnosticRecord, ...], ...]
    public_hints: tuple[bool, ...]


@dataclass(frozen=True)
class ResearchClaim:
    claim_id: str
    episode_id: str
    predicate: str = 'record_integrity_within_blocks'
    max_queries: int = 4


@dataclass(frozen=True)
class EvidenceRecord:
    claim_id: str
    block: int
    outcome: str
    predicate: str
    record_indices: tuple[int, ...] = ()


@dataclass(frozen=True)
class ResearchResult:
    claim_id: str
    verdict: str
    evidence: tuple[EvidenceRecord, ...]


def inspect_block(episode, claim, index):
    records = episode.blocks[index]
    for i, record in enumerate(records):
        if i and record.event_utc < records[i-1].event_utc:
            return EvidenceRecord(claim.claim_id, index, 'REFUTED', 'chronology', (i-1, i))
        if any(previous.source_id == record.source_id for previous in records[:i]):
            duplicate = next(j for j, previous in enumerate(records[:i]) if previous.source_id == record.source_id)
            return EvidenceRecord(claim.claim_id, index, 'REFUTED', 'duplicate', (duplicate, i))
        if record.available_utc is not None and record.available_utc > record.evaluation_utc:
            return EvidenceRecord(claim.claim_id, index, 'REFUTED', 'availability', (i,))
        if record.transform_left != record.transform_right:
            return EvidenceRecord(claim.claim_id, index, 'REFUTED', 'replay_agreement', (i,))
    missing = tuple(i for i, record in enumerate(records) if record.available_utc is None)
    if missing:
        return EvidenceRecord(claim.claim_id, index, 'UNIDENTIFIABLE', 'missing_availability', missing)
    return EvidenceRecord(claim.claim_id, index, 'CLEAR', 'all_block_checks')


def investigate(episode, claim, budget, strategy, rng):
    if claim.episode_id != episode.episode_id:
        raise ValueError('Claim and episode identifiers differ')
    if claim.predicate != 'record_integrity_within_blocks':
        raise ValueError('Unsupported claim')
    if not 0 <= budget <= claim.max_queries:
        raise ValueError('Invalid query budget')
    if len(episode.public_hints) != len(episode.blocks):
        raise ValueError('Each block requires a public alert')
    if strategy not in ('fixed', 'random', 'risk_ranked', 'active'):
        raise ValueError(strategy)
    remaining = list(range(len(episode.blocks)))
    evidence = []
    # Public alerts are noisy observations. The active policy removes tested
    # blocks and reorders the remaining hypotheses by the same frozen weights.
    if strategy == 'risk_ranked':
        remaining.sort(key=lambda i: (not episode.public_hints[i], i))
    for _ in range(min(budget, len(remaining))):
        if strategy == 'random':
            index = int(rng.choice(remaining))
        elif strategy == 'active':
            index = min(remaining, key=lambda i: (not episode.public_hints[i], i))
        elif strategy in ('fixed', 'risk_ranked'):
            index = remaining[0]
        else:
            raise ValueError(strategy)
        remaining.remove(index)
        outcome = inspect_block(episode, claim, index)
        evidence.append(outcome)
        if outcome.outcome != 'CLEAR':
            return ResearchResult(claim.claim_id, outcome.outcome, tuple(evidence))
    verdict = 'PROVED_WITHIN_SCOPE' if not remaining else 'BUDGET_EXHAUSTED'
    return ResearchResult(claim.claim_id, verdict, tuple(evidence))
