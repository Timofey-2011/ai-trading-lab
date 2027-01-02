import numpy as np

from scripts.audit_nonfinancial_transition_distribution import (
    TRAIN_END, collect_examples, probability_scores, valid_segments,
)


def test_probability_scores_perfect_and_wrong_distributions():
    target = np.arange(5)
    perfect = np.eye(5)
    assert probability_scores(target,perfect)['rps'] == 0
    assert probability_scores(target,np.roll(perfect,1,axis=1))['rps'] > 0


def test_no_cross_gap_or_split_and_only_observed_age():
    start = TRAIN_END-600
    timestamp = start+np.arange(100)*10
    state = np.r_[np.zeros(10),np.ones(25),np.zeros(65)]
    values = np.column_stack([np.arange(100)]*5).astype(float)
    timestamp[45:] += 100
    runs,cadence = valid_segments(timestamp,state,values)
    assert cadence == 10
    assert any(b==45 for _,b in runs)
    dates,labels,features = collect_examples(timestamp,state,values,runs)
    assert (dates<timestamp[35]).all()
    assert (features['age'][:,0]>=0).all()
    np.testing.assert_array_equal(features['static'],features['temporal'][:,:features['static'].shape[1]])
    assert ((labels>=0)&(labels<5)).all()
