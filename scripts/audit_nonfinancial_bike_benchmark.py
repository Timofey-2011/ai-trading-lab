"""One pre-specified nonfinancial benchmark of the lab's existing CNN.

Dataset: UCI Bike Sharing, hourly counts 2011–2012 (Fanaee-T, CC BY 4.0).
Target is an increase in the following source-calendar hour, excluding ties.
Twelve consecutive completed hourly records, log count and cyclic hour/weekday
features. Reject gaps; train Jan–Sep 2011, validate Oct–Dec 2011, test 2012.
Compare constant training prevalence, hour/weekday seasonal frequency,
logistic regression on identical flattened sequences and existing lab CNN
(CPU, fixed existing training configuration). Primary CNN criterion:
balanced accuracy >= .70 and Brier gain >= .03 over the constant, with positive
lower 95% weekly-cluster bootstrap gain bound. Other comparisons descriptive.
No market data or financial predictions.
"""

import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import httpx
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lab.neural_model import fit_neural
from scripts.evaluate_walk_forward import save_report


ROOT = Path('.local/research/nonfinancial-benchmark')
SOURCE = 'https://archive.ics.uci.edu/static/public/275/bike%2Bsharing%2Bdataset.zip'
LOOKBACK = 12


def dataset():
    ROOT.mkdir(parents=True, exist_ok=True)
    file = ROOT / 'uci-bike-sharing.zip'
    if not file.exists():
        response = httpx.get(SOURCE, timeout=60, follow_redirects=True)
        response.raise_for_status()
        temporary = file.with_suffix('.zip.tmp')
        temporary.write_bytes(response.content)
        temporary.replace(file)
    raw = file.read_bytes()
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        frame = pd.read_csv(archive.open('hour.csv'))
    return frame, hashlib.sha256(raw).hexdigest()


def examples(frame):
    # Source gives civil date/hour labels, not documented UTC timestamps.
    stamp = pd.to_datetime(frame['dteday']) + pd.to_timedelta(frame['hr'], unit='h')
    if stamp.duplicated().any() or not stamp.is_monotonic_increasing:
        raise ValueError('Duplicate or unordered source-calendar timestamps')
    counts = frame['cnt'].to_numpy()
    hour = frame['hr'].to_numpy()
    weekday = frame['weekday'].to_numpy()
    features = np.column_stack((np.log1p(counts), np.sin(2*np.pi*hour/24), np.cos(2*np.pi*hour/24),
                                np.sin(2*np.pi*weekday/7), np.cos(2*np.pi*weekday/7))).astype(np.float32)
    rows, target, dates, keys = [], [], [], []
    for end in range(LOOKBACK - 1, len(frame) - 1):
        start = end - LOOKBACK + 1
        if stamp.iloc[end + 1] - stamp.iloc[start] != pd.Timedelta(hours=LOOKBACK):
            continue
        if counts[end + 1] == counts[end]:
            continue
        # The target timestamp determines split membership.
        rows.append(features[start:end + 1])
        target.append(counts[end + 1] > counts[end])
        dates.append(stamp.iloc[end + 1])
        keys.append((int(hour[end + 1]), int(weekday[end + 1])))
    return SimpleNamespace(sequences=np.asarray(rows), target=np.asarray(target, dtype=bool)), pd.DatetimeIndex(dates), keys


def metric(y, p):
    p = np.clip(p, 1e-8, 1-1e-8)
    return {'accuracy': float(np.mean((p >= .5) == y)), 'balanced_accuracy': float(balanced_accuracy_score(y, p >= .5)),
            'brier': float(np.mean((p-y)**2)), 'logloss': float(-np.mean(y*np.log(p)+(~y)*np.log1p(-p)))}


def main():
    frame, digest = dataset()
    samples, dates, keys = examples(frame)
    split = {'train': np.flatnonzero(dates < '2011-10-01'),
             'validation': np.flatnonzero((dates >= '2011-10-01') & (dates < '2012-01-01')),
             'test': np.flatnonzero(dates >= '2012-01-01')}
    train, test = split['train'], split['test']
    y = samples.target
    prior = float(y[train].mean())
    group = {}
    for idx in train:
        total, positive = group.get(keys[idx], (0, 0))
        group[keys[idx]] = total+1, positive+int(y[idx])
    seasonal = np.asarray([(group.get(keys[i], (0, 0))[1]+prior*2)/(group.get(keys[i], (0, 0))[0]+2) for i in test])
    flattened = samples.sequences.reshape(len(y), -1)
    linear = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(flattened[train], y[train])
    cnn, artifact, version, device, _ = fit_neural(samples, split, 'cpu', lambda: None)
    probabilities = {'constant': np.full(len(test), prior), 'calendar': seasonal,
                     'logistic': linear.predict_proba(flattened[test])[:, 1], 'lab_CNN': cnn}
    results = {name: metric(y[test], p) for name, p in probabilities.items()}
    difference = (probabilities['constant'] - y[test])**2 - (cnn - y[test])**2
    week = dates[test].to_period('W')
    weekly = np.asarray([difference[week == w].mean() for w in week.unique()])
    rng = np.random.default_rng(20270210)
    bounds = np.quantile(weekly[rng.integers(len(weekly), size=(4999, len(weekly)))].mean(axis=1), [.025, .975]).tolist()
    success = results['lab_CNN']['balanced_accuracy'] >= .70 and difference.mean() >= .03 and bounds[0] > 0
    report = {'design': __doc__, 'source': SOURCE, 'source_reference': 'https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset',
              'sha256': digest, 'rows': len(frame), 'split_sizes': {k: len(v) for k,v in split.items()},
              'test_weeks': len(weekly), 'results': results, 'CNN_gain_vs_constant': float(difference.mean()),
              'weekly_bootstrap_interval_95': bounds, 'criterion_met': bool(success), 'torch_version': version,
              'device': device, 'CNN_selected_epoch': artifact['epoch'],
              'scope': 'Educational nonfinancial classification benchmark. Source civil calendar labels retained, UTC offset not documented. Weekly bootstrap is descriptive; same dataset across algorithms.'}
    save_report(report, ROOT / 'bike-sharing-lab-architecture.json')
    print(json.dumps({k:v for k,v in report.items() if k != 'design'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
