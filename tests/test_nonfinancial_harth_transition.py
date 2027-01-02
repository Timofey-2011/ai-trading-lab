import numpy as np

from scripts.audit_nonfinancial_harth_transition import (
    segments, select_anchors, event_scores, RATE, HISTORY,
)


def test_standing_event_and_guard_are_causal():
    labels = np.r_[np.full(800,6),np.full(500,1)]
    records, events, _ = select_anchors(labels,[(0,len(labels))],2)
    assert events.tolist() == [800]
    assert (records[:,0] >= HISTORY-1).all()
    assert (records[:,0] < 800).all()
    assert (records[:,1] == (records[:,0]+1)/RATE).all()


def test_timestamp_gap_does_not_create_transition():
    timestamps = np.arange(1000,dtype=np.int64)*20_000_000
    timestamps[500:] += 1_000_000_000
    runs = segments(timestamps)
    assert runs == [(0,500),(500,1000)]
    labels = np.r_[np.full(500,6),np.full(500,1)]
    _,events,_ = select_anchors(labels,runs,2)
    assert len(events) == 0


def test_alert_cooldown_and_one_to_one_matching():
    anchors = np.array([100,125,350,375,600])
    result = event_scores(anchors,np.array([250,750]),np.ones(5),.5,2)
    assert result['matched'] == 2
    assert result['false'] == 1
    assert result['alarms'] == 3
    assert result['leads'] == [3.,3.]
