"""Preregistered nonfinancial temporal-information benchmark on WISDM v1.1.

Kwapisz, Weiss and Moore (2010), Activity Recognition using Cell Phone
Accelerometers, Fordham WISDM Lab. Subjects 1-16 train; 17-36 confirm.
Only contiguous raw-order runs within participant, timestamp positive and
gap <= 250 ms. Non-overlapping windows: first 100 samples as input, next
40 samples define majority activity. Labels never determine segmentation.
Same frozen logistic estimator, compare marginal prior, DC/dispersion
statistics, statistics + temporal features, and matched shuffled time order.
Primary endpoint participant BA gain of temporal over statistics >1 pp in
>=15/20 groups, positive log-loss gain and superior to shuffled control.
Train-only within-participant label permutation is a negative control.
One confirmation, no selection on held-out subjects. This is classification
of a nearby future activity in a controlled laboratory recording, not an
estimate of an absolute information bound or a financial prediction.
"""

from collections import Counter
from hashlib import sha256
from math import comb, log
from pathlib import Path
import tarfile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.evaluate_walk_forward import save_report

ARCHIVE = Path('.local/wisdm-ar-v1.1.tar.gz')
LABELS = ('Downstairs','Jogging','Sitting','Standing','Upstairs','Walking')
LABEL_MAP = {label:i for i,label in enumerate(LABELS)}
PAST = 100
FUTURE = 40
SEED = 97856
MAX_GAP = 250_000_000


def load_windows():
    windows, targets, subjects, last_labels = [], [], [], []
    stats = Counter()
    samples, labels = [], []
    previous_subject, previous_time = None, None
    with tarfile.open(ARCHIVE,'r:gz') as archive:
        member = next(m for m in archive.getmembers() if m.name.endswith('_raw.txt'))
        with archive.extractfile(member) as stream:
            for line in stream:
                for item in line.decode('utf-8',errors='replace').split(';'):
                    item = item.strip()
                    if not item:
                        continue
                    try:
                        ident, activity, timestamp, x, y, z = item.split(',')
                        subject, timestamp = int(ident), int(timestamp)
                        label = LABEL_MAP[activity]
                        values = tuple(map(float,(x,y,z)))
                        if not np.isfinite(values).all() or timestamp <= 0:
                            raise ValueError
                    except (ValueError, KeyError):
                        stats['invalid_records'] += 1
                        samples,labels = [],[]
                        previous_subject,previous_time = None,None
                        continue
                    stats['valid_records'] += 1
                    if subject != previous_subject or not (0 < timestamp-previous_time <= MAX_GAP):
                        stats['segments'] += 1
                        samples,labels = [],[]
                    previous_subject,previous_time = subject,timestamp
                    samples.append(values)
                    labels.append(label)
                    if len(samples) == PAST+FUTURE:
                        windows.append(samples[:PAST])
                        targets.append(int(np.argmax(np.bincount(labels[PAST:],minlength=len(LABELS)))))
                        last_labels.append(labels[PAST-1])
                        subjects.append(subject)
                        samples,labels = [],[]
    return np.asarray(windows),np.asarray(targets),np.asarray(subjects),np.asarray(last_labels),dict(stats)


def statistical(windows):
    magnitude = np.linalg.norm(windows,axis=2,keepdims=True)
    signals = np.concatenate((windows,magnitude),axis=2)
    return np.concatenate((signals.mean(1),signals.std(1),np.quantile(signals,.1,axis=1),
                           np.quantile(signals,.9,axis=1),np.sqrt(np.mean(signals**2,axis=1))),axis=1)


def temporal(windows):
    magnitude = np.linalg.norm(windows,axis=2,keepdims=True)
    signals = np.concatenate((windows,magnitude),axis=2)
    centered = signals-signals.mean(1,keepdims=True)
    denominator = np.mean(centered**2,axis=1)+1e-8
    correlations = [np.mean(centered[:,:-lag]*centered[:,lag:],axis=1)/denominator for lag in (1,5,10,20)]
    spectrum = np.abs(np.fft.rfft(centered,axis=1))**2
    bands = [spectrum[:,a:b].sum(1)/(spectrum[:,1:].sum(1)+1e-8) for a,b in ((1,5),(5,11),(11,21),(21,51))]
    difference = np.diff(signals,axis=1)
    return np.concatenate((*correlations,*bands,np.mean(np.abs(difference),axis=1),np.std(difference,axis=1)),axis=1)


def balanced_accuracy(y,prediction):
    return float(np.mean([np.mean(prediction[y==label]==label) for label in np.unique(y)]))


def fit(features,labels,train,test):
    model = make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=SEED))
    model.fit(features[train],labels[train])
    assert tuple(model.classes_) == tuple(range(len(LABELS)))
    return model.predict_proba(features[test])


def main():
    windows,labels,subjects,last,quality = load_windows()
    train,test = subjects <= 16,subjects > 16
    assert set(subjects[test]) == set(range(17,37))
    rng = np.random.default_rng(SEED)
    stats = statistical(windows)
    time = temporal(windows)
    shuffled = windows[np.arange(len(windows))[:,None],np.argsort(rng.random((len(windows),PAST)),axis=1)]
    permuted_labels = labels.copy()
    for participant in np.unique(subjects[train]):
        mask = (subjects == participant) & train
        permuted_labels[mask] = rng.permutation(labels[mask])
    frequencies = np.bincount(labels[train],minlength=len(LABELS))/train.sum()
    combined = np.concatenate((stats,time),axis=1)
    probabilities = {'prior':np.tile(frequencies,(test.sum(),1)),
                     'statistics':fit(stats,labels,train,test),
                     'temporal':fit(combined,labels,train,test),
                     'shuffled':fit(np.concatenate((stats,temporal(shuffled)),axis=1),labels,train,test),
                     'permuted_labels':fit(combined,permuted_labels,train,test)}
    groups = {}
    for participant in range(17,37):
        group = subjects[test] == participant
        y = labels[test][group]
        row = {'windows':int(group.sum()),'classes':int(len(np.unique(y))),
               'label_change':int(np.sum(last[test][group] != y)),
               'oracle_last_label_ba':balanced_accuracy(y,last[test][group]),'metrics':{}}
        for name,p in probabilities.items():
            prediction = p[group].argmax(1)
            row['metrics'][name] = {'ba':balanced_accuracy(y,prediction),'macro_f1':float(f1_score(y,prediction,labels=np.unique(y),average='macro',zero_division=0)),
                                    'log_loss':float(log_loss(y,p[group],labels=np.arange(len(LABELS))))}
        groups[str(participant)] = row
    means = {name:{metric:float(np.mean([group['metrics'][name][metric] for group in groups.values()])) for metric in ('ba','macro_f1','log_loss')} for name in probabilities}
    gains = sorted(g['metrics']['temporal']['ba']-g['metrics']['statistics']['ba'] for g in groups.values())
    wins = sum(d > .01 for d in gains)
    success = wins >= 15 and means['temporal']['log_loss'] < means['statistics']['log_loss'] and means['temporal']['ba'] > means['shuffled']['ba']
    report = {'design':__doc__,'source_sha256':sha256(ARCHIVE.read_bytes()).hexdigest(),'quality':quality,'train_windows':int(train.sum()),'test_windows':int(test.sum()),
              'groups':groups,'means':means,'wins_over_1pp':wins,'gain_median_interval_95_9':[gains[5],gains[14]],
              'sign_test_p':sum(comb(20,k) for k in range(wins,21))/2**20,'criterion_met':success,
              'near_future_label_changes':int(np.sum(last[test] != labels[test])),
              'oracle_last_label_mean_ba':float(np.mean([g['oracle_last_label_ba'] for g in groups.values()])),
              'incremental_predictive_bits_per_window':(means['statistics']['log_loss']-means['temporal']['log_loss'])/log(2)}
    save_report(report,Path('.local/nonfinancial-temporal-information.json'))
    print(means,'windows',int(train.sum()),int(test.sum()),'changes',report['near_future_label_changes'],'last label BA',report['oracle_last_label_mean_ba'],'wins',wins,'interval',report['gain_median_interval_95_9'],'criterion',success)


if __name__ == '__main__':
    main()
