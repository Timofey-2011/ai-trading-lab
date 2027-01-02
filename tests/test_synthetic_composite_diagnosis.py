import pytest
from scripts.audit_synthetic_composite_diagnosis import (
    candidates, verify_certificate, diagnose, VALUES, optimal_fixed,
)


def test_ambiguous_evidence_cannot_certify():
    evidence = ((0, 0), (1, 0), (2, 0), (3, 0))
    assert len(candidates(evidence, 'exact')) == 4
    assert not verify_certificate(evidence, 'exact', 0)


def test_all_zero_triple_counts_certify_clean_document():
    evidence = ((6, 0), (7, 0), (8, 0), (9, 0))
    assert candidates(evidence, 'exact') == (0,)
    assert verify_certificate(evidence, 'exact', 0)
    assert not verify_certificate(evidence, 'wrong_reading', 0)
    assert not verify_certificate(evidence, 'exact', 1)
    assert not verify_certificate(((6, 0), (6, 0)), 'exact', 0)


@pytest.mark.parametrize('mask', [0, 1, 15, 63])
def test_adaptive_diagnosis_stays_in_scope(mask):
    diagnosis, evidence = diagnose(lambda q: VALUES[mask][q], 'exact', 'adaptive', ())
    assert len(evidence) <= 4
    if diagnosis is not None:
        assert diagnosis == mask
        assert verify_certificate(evidence, 'exact', diagnosis)
