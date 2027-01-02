import numpy as np

from scripts.audit_nonfinancial_sensor_robustness import (
    HISTORY, DELAY, SENSORS, POLLUTANTS, TRAIN_END,
    collect_site, transform, paired_relative_interval,
)


def test_sensor_delay_never_uses_newer_sample():
    rows = HISTORY+DELAY
    cube = np.broadcast_to(np.arange(rows)[None,:,None],(2,rows,len(SENSORS))).astype(float)
    base = np.zeros((2,1))
    latest = transform(base,cube,'clean',np.ones(len(SENSORS)),1)
    delayed = transform(base,cube,'delay',np.ones(len(SENSORS)),1)
    assert (latest[:,1:1+len(SENSORS)]==rows-1).all()
    assert (delayed[:,1:1+len(SENSORS)]==HISTORY-1).all()
    dropped = transform(base,cube,'drop_pollutants',np.ones(len(SENSORS)),1)
    assert np.isnan(dropped[:,1:1+len(POLLUTANTS)]).all()
    assert np.isfinite(dropped[:,1+len(POLLUTANTS):1+len(SENSORS)]).all()


def test_missing_target_breaks_state_age():
    dates = TRAIN_END-200*3600+np.arange(100)*3600
    target = np.zeros(100)
    target[0]=10
    target[35]=np.nan
    values = np.broadcast_to(np.arange(100)[:,None],(100,len(SENSORS))).astype(float)
    rows = collect_site(dates,target,values,0,1,5)
    assert rows
    for date,_,_,history in rows:
        assert date<dates[35]
        assert history[-1,0] == np.searchsorted(dates,date)-1


def test_paired_week_bootstrap_constant_relative_gain():
    weeks = np.repeat(np.arange(12),2)
    result = paired_relative_interval(weeks,np.full(24,.2),np.full(24,.15))
    np.testing.assert_allclose(result['interval_95'],[.25,.25])
