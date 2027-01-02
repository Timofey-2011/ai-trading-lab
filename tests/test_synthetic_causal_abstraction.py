import numpy as np
from scripts.audit_synthetic_causal_abstraction import OUTPUT, STATES, transitions, refine, verify_pairs, counterexample


def test_global_abstraction_and_individual_counterexample():
    global_commands, global_transition = transitions(0)
    partition, _ = refine(OUTPUT, global_transition)
    assert len(np.unique(partition)) == 70
    assert verify_pairs(OUTPUT, global_transition, partition)[0]
    assert counterexample(partition, OUTPUT, global_transition, global_commands) is None
    addressed_commands, addressed_transition = transitions(4)
    addressed, _ = refine(OUTPUT, addressed_transition)
    assert len(np.unique(addressed)) == len(STATES)
    assert counterexample(partition, OUTPUT, addressed_transition, addressed_commands) is not None
