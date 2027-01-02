import numpy as np

from scripts.audit_nonfinancial_minimal_information import collect_examples, relative_interval, TRAIN_END


def test_latest_and_history_exclude_current_and_future_sensor_rows():
    n = 50
    timestamps = TRAIN_END-100*600+np.arange(n)*600
    lights = np.zeros(n)
    lights[0] = 10
    readings = np.arange(n,dtype=float)[:,None]
    times,targets,features,indices = collect_examples(timestamps,lights,readings,TRAIN_END,TRAIN_END+86400)
    assert len(indices) > 0
    np.testing.assert_array_equal(features['B_latest'][:,-1],indices-1)
    # Last feature of raw older history precedes the latest safe sample.
    np.testing.assert_array_equal(features['E_ordered'][:,-1],indices-2)
    assert (np.diff(indices)>=6).all()
    assert (targets==4).all()


def test_relative_interval_uses_paired_weeks():
    groups = {str(i):{'base':{'rps':.2},'candidate':{'rps':.1}} for i in range(8)}
    result = relative_interval(groups,'base','candidate')
    assert result['relative_macro_gain'] == .5
    np.testing.assert_allclose(result['interval_95'],[.5,.5])
