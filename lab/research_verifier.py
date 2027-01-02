"""Independent replay of educational diagnostic certificates."""

from dataclasses import dataclass


@dataclass(frozen=True)
class VerificationResult:
    claim_id: str
    accepted: bool
    verified_scope: str


def verify(episode, claim, result):
    if claim.episode_id != episode.episode_id or result.claim_id != claim.claim_id:
        return VerificationResult(claim.claim_id, False, 'identity_mismatch')
    if claim.predicate != 'record_integrity_within_blocks' or not 0 <= len(result.evidence) <= claim.max_queries:
        return VerificationResult(claim.claim_id, False, 'invalid_claim_or_budget')
    if any(item.claim_id != claim.claim_id or not 0 <= item.block < len(episode.blocks) for item in result.evidence):
        return VerificationResult(claim.claim_id, False, 'invalid_evidence')
    checked = set()
    for item in result.evidence:
        if item.block in checked:
            return VerificationResult(claim.claim_id, False, 'duplicate_check')
        checked.add(item.block)
        records = episode.blocks[item.block]
        if any(not 0 <= index < len(records) for index in item.record_indices):
            return VerificationResult(claim.claim_id, False, 'invalid_witness')
        selected = [records[i] for i in item.record_indices]
        clear = (all(a.event_utc <= b.event_utc for a, b in zip(records, records[1:]))
                 and len({r.source_id for r in records}) == len(records)
                 and all(r.available_utc is not None and r.available_utc <= r.evaluation_utc for r in records)
                 and all(r.transform_left == r.transform_right for r in records))
        if item.outcome == 'CLEAR':
            valid = clear and item.predicate == 'all_block_checks'
        elif item.outcome == 'REFUTED':
            if item.predicate == 'chronology':
                valid = len(selected) == 2 and item.record_indices[1] == item.record_indices[0] + 1 and selected[0].event_utc > selected[1].event_utc
            elif item.predicate == 'duplicate':
                valid = len(selected) == 2 and item.record_indices[0] != item.record_indices[1] and selected[0].source_id == selected[1].source_id
            elif item.predicate == 'availability':
                valid = len(selected) == 1 and selected[0].available_utc is not None and selected[0].available_utc > selected[0].evaluation_utc
            elif item.predicate == 'replay_agreement':
                valid = len(selected) == 1 and selected[0].transform_left != selected[0].transform_right
            else:
                valid = False
        elif item.outcome == 'UNIDENTIFIABLE':
            valid = item.predicate == 'missing_availability' and bool(selected) and all(r.available_utc is None for r in selected)
        else:
            valid = False
        if not valid:
            return VerificationResult(claim.claim_id, False, 'invalid_witness')
    if result.verdict == 'PROVED_WITHIN_SCOPE':
        accepted = len(checked) == len(episode.blocks) and all(item.outcome == 'CLEAR' for item in result.evidence)
    elif result.verdict in ('REFUTED', 'UNIDENTIFIABLE'):
        accepted = bool(result.evidence) and result.evidence[-1].outcome == result.verdict and all(item.outcome == 'CLEAR' for item in result.evidence[:-1])
    elif result.verdict == 'BUDGET_EXHAUSTED':
        accepted = len(checked) < len(episode.blocks) and all(item.outcome == 'CLEAR' for item in result.evidence)
    else:
        accepted = False
    return VerificationResult(claim.claim_id, bool(accepted), claim.predicate)
