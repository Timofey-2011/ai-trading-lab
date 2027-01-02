import numpy as np
from scripts.audit_synthetic_hidden_state_abstraction_learning import distinguish, learn, minimal_states


def test_hidden_machine_equivalence_and_minimal_state_count():
    # State 2 is unreachable, state 3 is equivalent to state 1.
    transition = np.array([[1, 0, 0], [1, 3, 0], [2, 2, 2], [3, 1, 0]])
    machine = transition, np.array([0, 1, 0, 1])
    assert minimal_states(machine) == 2
    shorter = np.array([[1, 0, 0], [1, 1, 0]]), np.array([0, 1])
    assert distinguish(machine, shorter)[0] is None
    changed = shorter[0], np.array([0, 0])
    assert distinguish(machine, changed)[0] == (0,)
    result = learn(machine, 'ideal_oracle', np.random.default_rng(1))
    assert result['exact_minimal']
    assert result['states'] == 2
