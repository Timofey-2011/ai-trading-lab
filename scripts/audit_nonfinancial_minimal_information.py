"""AEAB-6: preregistered minimal-information benchmark on new appliance data.

Candanedo (2017), UCI 374, DOI 10.24432/C5VC8G, CC BY 4.0. Offline
building-meter transition (zero to positive recorded lighting Wh), a measured
binary proxy, without any inference about residents. 10-minute samples, five
bins <=10/20/40/60/>60 minutes. At most one anchor per hour, observed age
of zero state, known local clock and weekday as strong common controls.
Only contiguous rows with complete history and outcome within split;
environmental inputs end one row before the latest state record as conservative
availability assumption. Eight indoor temperature/humidity channels pairs;
exclude aggregate consumption, outside interpolated weather and random columns.
Train Jan-Feb 2016, March development diagnostic, Apr-May confirmation.
Five frozen identical HGB classifiers: A age+clock, B A+last safe sample,
C A+summaries of preceding history excluding that sample, D B+same summaries,
E D+ordered raw history. Primary D vs B relative RPS reduction; 2% equivalence
threshold, paired two-week block bootstrap across test weeks. Secondary E vs D,
probability calibration, log loss. Require >=8 test weeks and >=75 positive
anchors. If upper 95% bound <2%, extra history practically insufficient; if
lower >2%, value confirmed in this task, else uncertain. One test run.
No financial data; no real control of equipment or people.
"""

from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from scripts.audit_nonfinancial_transition_distribution import probability_scores, CLASSES
from scripts.evaluate_walk_forward import save_report

ARCHIVE = Path('.local/appliances-374.zip')
ROOMS = (1,2,3,4,5,7,8,9)
SENSORS = tuple(name for room in ROOMS for name in (f'T{room}',f'RH_{room}'))
HORIZONS = np.asarray((1,2,4,6))
HISTORY = 6
STEP = 600
TRAIN_END = np.datetime64('2016-03-01','s').astype(np.int64)
TEST_START = np.datetime64('2016-04-01','s').astype(np.int64)
SEED = 68432
METHODS = ('A_age_clock','B_latest','C_history','D_latest_history','E_ordered')


def load_source():
    with ZipFile(ARCHIVE) as archive:
        names = [name for name in archive.namelist() if name.endswith('energydata_complete.csv')]
        assert len(names)==1
        with archive.open(names[0]) as stream:
            frame = pd.read_csv(stream,usecols=['date','lights',*SENSORS])
    date = pd.to_datetime(frame['date'],errors='coerce',format='mixed').astype('datetime64[ns]').astype('int64').to_numpy()//10**9
    lights = frame['lights'].to_numpy(dtype=float)
    values = frame[list(SENSORS)].to_numpy(dtype=float)
    # Source timezone and start/end convention are unspecified. Local clock is a
    # common control; no forecast uses a measurement from the forecast interval.
    return date,lights,values


def collect_examples(timestamps,lights,values,train_end=TRAIN_END,test_start=TEST_START):
    valid = (timestamps>0)&np.isfinite(lights)&(lights>=0)&np.isfinite(values).all(axis=1)
    boundary = (np.diff(timestamps)!=STEP)|~valid[:-1]|~valid[1:]
    for cutoff in (train_end,test_start):
        boundary |= (timestamps[:-1]<cutoff)&(timestamps[1:]>=cutoff)
    bounds = np.r_[0,np.flatnonzero(boundary)+1,len(timestamps)]
    rows = []
    for start,end in zip(bounds[:-1],bounds[1:]):
        if end-start <= HISTORY+HORIZONS[-1] or not valid[start]:
            continue
        last_positive = None
        next_anchor = int(start)+HISTORY
        for i in range(int(start),int(end)-int(HORIZONS[-1])):
            if lights[i]>0:
                last_positive = i
                continue
            if i<next_anchor or last_positive is None or i-start<HISTORY:
                continue
            next_anchor = i+int(HORIZONS[-1])
            past = values[i-HISTORY:i]  # latest safe sensor row is i-1
            previous = past[:-1]
            latest = past[-1]
            elapsed = i-last_positive
            day_fraction = (timestamps[i]%86400)/86400
            weekday = (timestamps[i]//86400+3)%7
            age_clock = np.array([elapsed,np.log1p(elapsed),np.sin(2*np.pi*day_fraction),np.cos(2*np.pi*day_fraction),
                                  np.sin(2*np.pi*weekday/7),np.cos(2*np.pi*weekday/7)])
            summaries = np.r_[previous.mean(0),previous.std(0),previous.min(0),previous.max(0)]
            B = np.r_[age_clock,latest]
            C = np.r_[age_clock,summaries]
            D = np.r_[B,summaries]
            E = np.r_[D,previous.ravel()]
            change = np.flatnonzero(lights[i+1:i+1+int(HORIZONS[-1])]>0)
            delay = int(change[0])+1 if len(change) else int(HORIZONS[-1])+1
            label = int(np.searchsorted(HORIZONS,delay,side='left'))
            rows.append((int(timestamps[i]),label,age_clock,B,C,D,E,i))
    if not rows:
        raise ValueError('No eligible observed-state examples')
    times = np.asarray([row[0] for row in rows]); targets = np.asarray([row[1] for row in rows])
    features = {method:np.stack([row[i+2] for row in rows]) for i,method in enumerate(METHODS)}
    indices = np.asarray([row[-1] for row in rows])
    return times,targets,features,indices


def relative_interval(groups,base,candidate):
    base_values = np.array([row[base]['rps'] for row in groups.values()])
    candidate_values = np.array([row[candidate]['rps'] for row in groups.values()])
    if len(base_values)<2:
        raise ValueError('Need two or more weekly groups')
    rng = np.random.default_rng(SEED)
    starts = rng.integers(len(base_values),size=(9999,(len(base_values)+1)//2))
    indices = np.stack((starts,(starts+1)%len(base_values)),axis=-1).reshape(9999,-1)[:,:len(base_values)]
    denominator = base_values[indices].mean(1)
    ratios = 1-candidate_values[indices].mean(1)/np.maximum(denominator,1e-12)
    return {'relative_macro_gain':float(1-candidate_values.mean()/base_values.mean()),'interval_95':np.quantile(ratios,[.025,.975]).tolist()}


def main():
    timestamp,lights,values = load_source()
    times,targets,features,_ = collect_examples(timestamp,lights,values)
    train = times<TRAIN_END
    development = (times>=TRAIN_END)&(times<TEST_START)
    test = times>=TEST_START
    predictions = {}
    with threadpool_limits(limits=2):
        for method,observations in features.items():
            model = HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=40,learning_rate=.08,l2_regularization=1.,random_state=SEED,early_stopping=False)
            model.fit(observations[train],targets[train])
            assert tuple(model.classes_) == tuple(CLASSES)
            predictions[method] = model.predict_proba(observations)
    week = pd.to_datetime(times,unit='s').to_period('W-SUN').astype(str)
    groups = {name:{method:probability_scores(targets[test&(week==name)],p[test&(week==name)]) for method,p in predictions.items()} for name in sorted(set(week[test]))}
    pooled = {method:probability_scores(targets[test],p[test]) for method,p in predictions.items()}
    dev = {method:probability_scores(targets[development],p[development]) for method,p in predictions.items()} if development.any() else {}
    comparisons = {'D_vs_B':relative_interval(groups,'B_latest','D_latest_history'),
                   'E_vs_D':relative_interval(groups,'D_latest_history','E_ordered'),
                   'B_vs_A':relative_interval(groups,'A_age_clock','B_latest')}
    for key,base,candidate in [('D_vs_B','B_latest','D_latest_history'),('E_vs_D','D_latest_history','E_ordered'),('B_vs_A','A_age_clock','B_latest')]:
        comparisons[key]['relative_pooled_gain'] = 1-pooled[candidate]['rps']/pooled[base]['rps']
    counts = {name:{'anchors':int(mask.sum()),'classes':np.bincount(targets[mask],minlength=5).tolist()} for name,mask in [('train',train),('march',development),('test',test)]}
    sufficient = len(groups)>=8 and int((targets[test]<4).sum())>=75
    low,high = comparisons['D_vs_B']['interval_95']
    decision = 'Insufficient sample' if not sufficient else ('Confirmed history benefit' if low>.02 else ('Close extra-history branch' if high<.02 else 'Inconclusive'))
    report = {'design':__doc__,'source_sha256':sha256(ARCHIVE.read_bytes()).hexdigest(),'raw_rows':len(timestamp),'counts':counts,
              'groups':groups,'pooled':pooled,'development':dev,'comparisons':comparisons,'sufficient':sufficient,'decision':decision}
    save_report(report,Path('.local/nonfinancial-minimal-information.json'))
    print('counts',counts,'weeks',len(groups),'sufficient',sufficient,flush=True)
    print('pooled',pooled,'comparisons',comparisons,decision,flush=True)


if __name__ == '__main__':
    main()
