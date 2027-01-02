"""AEAB-4: preregistered transfer of verified diagnostics to public UCI HAR.

Reyes-Ortiz et al. (2013), DOI 10.24432/C54S4K, CC BY 4.0. Use six total
acceleration/gyro channels from preprocessed 128-sample windows. Subjects
1-10 train; subjects 11-30 are held out. Perturb training only, one sensor
family selected uniformly in 2/3 of windows, corrupt each of its channels
with probability 0.8 (four equally likely corruption mechanisms).
Compare basic interpolation, fixed four interleaved checks, active four
checks prioritizing the sensor family after a verified defect, and clean
source. Fixed and active repair identical verified defects; use no labels
for diagnostics. Primary endpoint paired participant balanced accuracy
gain active vs fixed >1 pp on >=15/20 participants, no false certification,
clean negative-control loss <=0.5 pp. One confirmation run. Synthetic
corruption on real measurements; natural faults and market transfer not tested.
"""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from math import comb
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lab.research_claims import DiagnosticEpisode, DiagnosticRecord, ResearchClaim, ResearchResult, inspect_block
from lab.research_verifier import verify
from scripts.evaluate_walk_forward import save_report

ARCHIVE = Path('.local/uci-har-240.zip')
CHANNELS = tuple(f'{family}_{axis}' for family in ('total_acc','body_gyro') for axis in 'xyz')
FIXED = (0, 3, 1, 4, 2, 5)
BUDGET = 4
SEED = 41302
POWER_AT_80_PERCENT = sum(comb(20,k)*.8**k*.2**(20-k) for k in range(15,21))


def load_data():
    with ZipFile(ARCHIVE) as outer:
        nested = [n for n in outer.namelist() if n.lower().endswith('.zip')]
        source = ZipFile(BytesIO(outer.read(nested[0]))) if nested else outer
        def find(suffix):
            matches = [n for n in source.namelist() if n.endswith(suffix)]
            if len(matches) != 1:
                raise ValueError(f'Expected unique archive member {suffix}: {matches}')
            return np.loadtxt(BytesIO(source.read(matches[0])))
        windows, labels, subjects = [], [], []
        for split in ('train','test'):
            windows.append(np.stack([find(f'{split}/Inertial Signals/{channel}_{split}.txt') for channel in CHANNELS], axis=1))
            labels.append(find(f'{split}/y_{split}.txt').astype(int))
            subjects.append(find(f'{split}/subject_{split}.txt').astype(int))
        if nested:
            source.close()
    return np.concatenate(windows), np.concatenate(labels), np.concatenate(subjects)


def make_episode(window, identifier, rng, corrupt):
    data = window.copy()
    blocks, faults = [], {}
    family = int(rng.integers(2)) if corrupt and rng.random() < 2/3 else -1
    for channel in range(6):
        records = [DiagnosticRecord(i, i, i, i+1, 0, 0) for i in range(8)]
        if channel//3 == family and rng.random() < .8:
            kind = ('chronology','duplicate','replay_agreement','missing_availability')[int(rng.integers(4))]
            at = int(rng.integers(1,8))
            segment = slice(at*16,(at+1)*16)
            previous = slice((at-1)*16,at*16)
            if kind == 'chronology':
                data[channel,segment], data[channel,previous] = data[channel,previous].copy(), data[channel,segment].copy()
                records[at-1], records[at] = records[at], records[at-1]
            elif kind == 'duplicate':
                data[channel,segment] = data[channel,previous]
                records[at] = replace(records[at], source_id=records[at-1].source_id)
            elif kind == 'replay_agreement':
                data[channel,segment] *= 3
                # The reference digest is recorded before the simulated transform.
                reference = int.from_bytes(sha256(window[channel,segment].tobytes()).digest()[:8], 'big')
                observed = int.from_bytes(sha256(data[channel,segment].tobytes()).digest()[:8], 'big')
                records[at] = replace(records[at], transform_left=reference, transform_right=observed)
            else:
                data[channel,segment] = np.nan
                records[at] = replace(records[at], available_utc=None)
            faults[channel] = kind
        blocks.append(tuple(records))
    return data, DiagnosticEpisode(identifier,'synthetic_corruption_real_har',tuple(blocks),(False,)*6), faults


def repair_channel(data, channel, witness, records):
    if witness.predicate == 'chronology':
        chunks = data[channel].reshape(8,16).copy()
        order = np.argsort([r.event_utc for r in records])
        data[channel] = chunks[order].ravel()
    elif witness.predicate in ('duplicate','replay_agreement','missing_availability'):
        at = witness.record_indices[-1]
        start, end = at*16,(at+1)*16
        valid = np.r_[0:start,end:128]
        data[channel,start:end] = np.interp(np.arange(start,end),valid,data[channel,valid])


def repair(data, episode, active):
    data = data.copy()
    claim = ResearchClaim(episode.episode_id,episode.episode_id,max_queries=1)
    remaining = list(FIXED)
    certified = {}
    priority = None
    for _ in range(BUDGET):
        channel = next((q for q in remaining if q//3 == priority),remaining[0]) if active else remaining[0]
        remaining.remove(channel)
        evidence = inspect_block(episode,claim,channel)
        if evidence.outcome not in ('REFUTED','UNIDENTIFIABLE'):
            continue
        result = ResearchResult(claim.claim_id,evidence.outcome,(evidence,))
        if not verify(episode,claim,result).accepted:
            raise RuntimeError('Invalid diagnostic certificate')
        repair_channel(data,channel,evidence,episode.blocks[channel])
        certified[channel] = evidence.predicate
        priority = channel//3
    return data, certified


def feature_matrix(windows):
    # Fixed ordinary time-domain features. No cross-window statistics.
    windows = windows.copy()
    for window,channel in zip(*np.where(np.isnan(windows).any(axis=2))):
        values = windows[window,channel]
        present = np.flatnonzero(np.isfinite(values))
        missing = np.flatnonzero(~np.isfinite(values))
        values[missing] = np.interp(missing,present,values[present])
    difference = np.diff(windows,axis=2)
    return np.concatenate((windows.mean(2),windows.std(2),np.min(windows,2),np.max(windows,2),
                           np.sqrt(np.mean(windows**2,2)),np.mean(np.abs(difference),2),difference.std(2)),axis=1)


def classify(train, y, test):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000,random_state=SEED))
    model.fit(feature_matrix(train), y)
    return model.predict(feature_matrix(test)), model.predict_proba(feature_matrix(test))


def main():
    assert POWER_AT_80_PERCENT >= .80  # planning assumption, per-subject probability of gain >1 pp
    data, labels, subjects = load_data()
    train_mask = subjects <= 10
    test_mask = subjects > 10
    train, test = data[train_mask], data[test_mask]
    y_train,y_test = labels[train_mask],labels[test_mask]
    assert set(subjects[train_mask]) == set(range(1,11)) and set(subjects[test_mask]) == set(range(11,31))
    rng = np.random.default_rng(SEED)
    conditions = {}
    diagnostics = {}
    for corruption in (True,False):
        conditions[corruption] = {m:[] for m in ('standard','fixed','active','clean')}
        counts = {m:Counter() for m in ('fixed','active')}
        for i,window in enumerate(train):
            damaged,episode,faults = make_episode(window,f'{corruption}-{i}',rng,corruption)
            conditions[corruption]['standard'].append(damaged)
            conditions[corruption]['clean'].append(window)
            for mode in ('fixed','active'):
                repaired,found = repair(damaged,episode,mode=='active')
                counts[mode]['actual'] += len(faults)
                counts[mode]['found'] += sum(faults.get(q)==kind for q,kind in found.items())
                counts[mode]['false'] += sum(faults.get(q)!=kind for q,kind in found.items())
                conditions[corruption][mode].append(repaired)
        diagnostics[str(corruption)] = {m:dict(count) for m,count in counts.items()}
    groups = {str(s):{} for s in range(11,31)}
    for corruption, arrays in conditions.items():
        for mode,windows in arrays.items():
            prediction, probabilities = classify(np.asarray(windows),y_train,test)
            for subject in range(11,31):
                mask = subjects[test_mask] == subject
                groups[str(subject)][f'{corruption}-{mode}'] = {'ba':balanced_accuracy_score(y_test[mask],prediction[mask]),
                    'macro_f1':f1_score(y_test[mask],prediction[mask],average='macro'),
                    'log_loss':log_loss(y_test[mask],probabilities[mask],labels=np.arange(1,7)), 'windows': int(mask.sum())}
    means = {m:float(np.mean([g[m]['ba'] for g in groups.values()])) for m in next(iter(groups.values()))}
    gains = sorted(g['True-active']['ba']-g['True-fixed']['ba'] for g in groups.values())
    wins = sum(d > .01 for d in gains)
    clean_loss = means['False-fixed']-means['False-active']
    success = wins >= 15 and clean_loss <= .005 and not any(c['false'] for d in diagnostics.values() for c in d.values())
    report = {'design':__doc__, 'source_sha256':sha256(ARCHIVE.read_bytes()).hexdigest(), 'train_windows':len(train),'test_windows':len(test),
              'groups':groups,'means_ba':means,'diagnostics':diagnostics,'wins_over_1pp':wins,'gain_median_interval_95_9':[gains[5],gains[14]],
              'sign_test_p':sum(comb(20,k) for k in range(wins,21))/2**20,'power_at_80_percent_subject_win_probability':POWER_AT_80_PERCENT,
              'clean_loss':clean_loss,'criterion_met':success}
    save_report(report,Path('.local/nonfinancial-har-transfer.json'))
    print(means,diagnostics,wins,report['gain_median_interval_95_9'],success)


if __name__ == '__main__':
    main()
