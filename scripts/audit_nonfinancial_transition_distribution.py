"""Preregistered offline transition-time distribution experiment on MetroPT-3.

Davari et al., DOI 10.24432/C5VW3R, CC BY 4.0. Educational sensor benchmark;
target first observed COMP change 1->0 (valve state), not a failure or a
maintenance recommendation. Use raw chronological order, times as supplied
without assuming a timezone; infer normal sample cadence on Feb-Apr only.
Split before 2020-05-01 train, May development diagnostic, June onward
untouched confirmation; no tuning. Independent statistical unit: contiguous
calendar weeks (one equipment source, serial dependence may remain).
At most one anchor per 120 s, with completed 60 s history and fully observed
120 s outcome in same uninterrupted segment and split. Only anchors where
current COMP=1 and preceding state change is observed; no future features.
Five mutually exclusive time bins: <=15, 15-30, 30-60, 60-120, >120 seconds.
Compare prior, age, age+current/statistical five physical sensors, and
age+statistics+temporal-order features, plus matched shuffled-history control.
Exclude digital controls and current motor signal from sensor features.
Identical frozen HistGradientBoosting models. Primary ranked probability
score (mean of Brier at four cumulative horizons); secondary multiclass
log loss, horizon Brier, prediction/observed calibration. Require >=8 test
weeks and >=500 positive anchors. Success: >=5% relative RPS improvement
over age, >=2% over static, log loss improves both, paired 95% weekly-block
bootstrap lower bounds >0, temporal RPS lower than shuffled. One test run.
No financial data; no real-world control or safety decisions.
"""

from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits

from scripts.evaluate_walk_forward import save_report

ARCHIVE = Path('.local/metropt-791.zip')
SENSORS = ('TP2','TP3','H1','Reservoirs','Oil_temperature')
HORIZONS = np.asarray([15,30,60,120])
HISTORY = 60
STRIDE = 120
TRAIN_END = np.datetime64('2020-05-01','ns').astype(np.int64)//10**9
TEST_START = np.datetime64('2020-06-01','ns').astype(np.int64)//10**9
SEED = 41913
CLASSES = np.arange(5)


def load_source():
    with ZipFile(ARCHIVE) as archive:
        names = [name for name in archive.namelist() if name.lower().endswith('.csv')]
        assert len(names)==1
        with archive.open(names[0]) as stream:
            frame = pd.read_csv(stream,usecols=['timestamp','COMP',*SENSORS])
    timestamp = pd.to_datetime(frame['timestamp'],errors='coerce',format='mixed').astype('datetime64[ns]').astype('int64').to_numpy()//10**9
    state = frame['COMP'].to_numpy()
    values = frame[list(SENSORS)].to_numpy(dtype=float)
    return timestamp,state,values


def valid_segments(timestamp,state,values):
    dt = np.diff(timestamp)
    candidate = dt[(timestamp[:-1]<TRAIN_END)&(dt>0)&(dt<=60)]
    cadence = float(np.median(candidate))
    if not 0 < cadence <= 30:
        raise ValueError(f'Unsupported observed cadence {cadence}')
    valid = (timestamp > 0)&np.isin(state,(0,1))&np.isfinite(values).all(axis=1)
    boundary = (dt <= 0)|(dt > 3*cadence)|~valid[:-1]|~valid[1:]
    for cutoff in (TRAIN_END,TEST_START):
        boundary |= (timestamp[:-1]<cutoff)&(timestamp[1:]>=cutoff)
    bounds = np.r_[0,np.flatnonzero(boundary)+1,len(timestamp)]
    runs = [(int(a),int(b)) for a,b in zip(bounds[:-1],bounds[1:]) if b-a>1 and valid[a] and valid[b-1]]
    return runs,cadence


def collect_examples(timestamp,state,values,segments):
    rng = np.random.default_rng(SEED)
    rows = []
    for start,end in segments:
        times = timestamp[start:end]
        status = state[start:end]
        changes = np.flatnonzero(status[1:]!=status[:-1])+1
        boundaries = np.r_[0,changes,len(status)]
        next_time = int(times[0])+HISTORY
        for left,right in zip(boundaries[1:-1],boundaries[2:]):
            if status[left] != 1:
                continue
            while next_time < times[left]:
                next_time += max(STRIDE,((int(times[left])-next_time)//STRIDE)*STRIDE)
            # At the first recorded run, age is left censored and skipped.
            for index in range(int(left),int(right)):
                now = int(times[index])
                if now < next_time or now-times[0]<HISTORY or times[-1]-now<HORIZONS[-1]:
                    continue
                next_time = now+STRIDE
                first = int(np.searchsorted(times,now-HISTORY,side='left'))
                past = values[start+first:start+index+1]
                t = times[first:index+1]-now
                if len(past)<3:
                    continue
                delta = now-int(times[left])
                age = np.array([delta,np.log1p(delta),np.log1p(delta)**2])
                static = np.r_[age,past[-1],past.mean(0),past.std(0),past.min(0),past.max(0)]
                def order_features(sequence):
                    centered = t-t.mean()
                    slope = (centered[:,None]*(sequence-sequence.mean(0))).sum(0)/(np.sum(centered**2)+1e-8)
                    return np.r_[sequence[-1]-sequence[0],slope,np.abs(np.diff(sequence,axis=0)).mean(0)]
                # Preserve the latest sample so the static/current representation
                # is identical while prior temporal order is destroyed.
                shuffled = np.r_[rng.permutation(len(past)-1),len(past)-1]
                temporal = np.r_[static,order_features(past)]
                randomized = np.r_[static,order_features(past[shuffled])]
                remaining = int(times[right])-now if right < len(times) else HORIZONS[-1]+1
                label = int(np.searchsorted(HORIZONS,remaining,side='left'))
                rows.append((now,label,age,static,temporal,randomized))
    if not rows:
        raise ValueError('No eligible observed-state examples')
    dates,labels = (np.asarray(column) for column in zip(*[row[:2] for row in rows]))
    features = {method:np.stack([row[i] for row in rows]) for method,i in (('age',2),('static',3),('temporal',4),('shuffle',5))}
    return dates.astype(np.int64),labels.astype(int),features


def probability_scores(target,prediction):
    if prediction.shape != (len(target),5) or not np.allclose(prediction.sum(1),1) or np.any(prediction<0):
        raise ValueError('Invalid probability distribution')
    observed = target[:,None] <= np.arange(4)[None,:]
    cumulative = np.cumsum(prediction,axis=1)[:,:4]
    horizon_brier = np.mean((cumulative-observed)**2,axis=0)
    return {'rps':float(horizon_brier.mean()),'log_loss':float(log_loss(target,prediction,labels=CLASSES)),
            'horizon_brier':horizon_brier.tolist(),'predicted_cdf':cumulative.mean(0).tolist(),'observed_cdf':observed.mean(0).tolist()}


def compare_groups(groups,control):
    difference = np.array([g[control]['rps']-g['temporal']['rps'] for g in groups.values()])
    # Circular two-week moving block bootstrap to retain adjacent-week correlation.
    rng = np.random.default_rng(SEED+1)
    if len(difference)<2:
        return {'mean_gain':float(difference.mean()),'interval_95':None}
    starts = rng.integers(len(difference),size=(9999,(len(difference)+1)//2))
    indices = np.stack((starts,(starts+1)%len(difference)),axis=-1).reshape(9999,-1)[:,:len(difference)]
    interval = np.quantile(difference[indices].mean(1),[.025,.975])
    return {'mean_gain':float(difference.mean()),'interval_95':interval.tolist()}


def main():
    timestamps,status,values = load_source()
    segments,cadence = valid_segments(timestamps,status,values)
    dates,target,features = collect_examples(timestamps,status,values,segments)
    train = dates<TRAIN_END
    development = (dates>=TRAIN_END)&(dates<TEST_START)
    test = dates>=TEST_START
    if not train.any() or not test.any():
        raise ValueError('Chronological split has no eligible examples')
    probabilities = {'prior':np.tile(np.bincount(target[train],minlength=5)/train.sum(),(len(target),1))}
    with threadpool_limits(limits=2):
        for method,features_one in features.items():
            model = HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=40,learning_rate=.08,l2_regularization=1.,random_state=SEED,early_stopping=False)
            model.fit(features_one[train],target[train])
            assert tuple(model.classes_) == tuple(CLASSES)
            probabilities[method] = model.predict_proba(features_one)
    week = pd.to_datetime(dates,unit='s').to_period('W-SUN').astype(str)
    groups = {name:{method:probability_scores(target[test&(week==name)],p[test&(week==name)]) for method,p in probabilities.items()} for name in sorted(set(week[test]))}
    pooled = {method:probability_scores(target[test],prediction[test]) for method,prediction in probabilities.items()}
    dev = {method:probability_scores(target[development],prediction[development]) for method,prediction in probabilities.items()} if development.any() else {}
    comparisons = {control:compare_groups(groups,control) for control in ('age','static')}
    for control,row in comparisons.items():
        row['relative_pooled_rps_gain'] = 1-pooled['temporal']['rps']/pooled[control]['rps']
    sufficient = len(groups)>=8 and int((target[test]<4).sum())>=500
    success = bool(sufficient and comparisons['age']['relative_pooled_rps_gain']>=.05 and comparisons['static']['relative_pooled_rps_gain']>=.02 and
                   all(row['interval_95'] is not None and row['interval_95'][0]>0 for row in comparisons.values()) and
                   all(pooled['temporal']['log_loss']<pooled[control]['log_loss'] for control in ('age','static')) and pooled['temporal']['rps']<pooled['shuffle']['rps'])
    quality = {'raw_rows':len(timestamps),'normal_cadence_seconds':cadence,'contiguous_segments':len(segments),'eligible_anchors':len(target)}
    counts = {name:{'anchors':int(mask.sum()),'classes':np.bincount(target[mask],minlength=5).tolist()} for name,mask in [('train',train),('may',development),('test',test)]}
    report = {'design':__doc__,'source_sha256':sha256(ARCHIVE.read_bytes()).hexdigest(),'quality':quality,'counts':counts,'groups':groups,'pooled':pooled,'development':dev,'comparisons':comparisons,'sufficient':sufficient,'criterion_met':success}
    save_report(report,Path('.local/nonfinancial-transition-distribution.json'))
    print(quality,counts, 'test weeks',len(groups),flush=True)
    print(pooled,comparisons,'criterion',success,flush=True)


if __name__ == '__main__':
    main()
