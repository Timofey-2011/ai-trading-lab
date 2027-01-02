"""AEAB-5: preregistered early transition prediction on HARTH (UCI 779).

Logacjov et al., DOI 10.24432/C5NC90, CC BY 4.0. Sorted participant IDs:
first 8 train, next 4 threshold calibration, final 10 untouched evaluation.
Standing (label 6) to any distinct activity sustained >=2 s. Five seconds
of past readings, 0.5 s anchor interval, primary warning interval [2,5] s
before annotated transition. Sensitivity [0,3], [1,4], [4,7] and shifting
the annotated event 0.5/1 s earlier with the frozen primary predictions.
Current state and elapsed standing duration are oracle controls for all
models; features use only the completed history. Fixed logistic models:
duration, duration+static, duration+static+temporal, shuffled temporal;
persistence emits no warnings. Thresholds on calibration only, <=2 false
alarm episodes per eligible standing hour, maximize event recall; deterministic
5 s causal cooldown. At most one match per event. Require >=50 train and test
eligible events, >=1 per test participant, >=20 calibration events. Primary
success: temporal improves pooled event recall >=5 pp over both duration
and static, paired participant bootstrap lower bounds >0, held-out false
alarms <=2/h, median lead >=2 s. Stop if both controls rule out 5 pp gain;
otherwise report uncertainty or failure of criteria. One confirmation run.
Physical onset can precede annotation, even with a guard. No finance data.
"""

from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.audit_nonfinancial_temporal_information import statistical, temporal
from scripts.evaluate_walk_forward import save_report

ARCHIVE = Path('.local/harth-779.zip')
COLUMNS = ('back_x','back_y','back_z','thigh_x','thigh_y','thigh_z')
RATE = 50
HISTORY = 250
STEP = 25
MIN_STANDING = HISTORY
PERSIST = 100
GUARDS = (2,0,1,4)
COOLDOWN = 5*RATE
SEED = 89305
METHODS = ('persistence','duration','static','temporal','shuffle')


def segments(timestamps):
    # Timestamp timezone is unspecified by provider; only relative intervals used.
    valid = timestamps != np.iinfo(np.int64).min
    jump = np.diff(timestamps)
    split = np.flatnonzero((jump < 19_000_000) | (jump > 21_000_000) | ~valid[:-1] | ~valid[1:])+1
    bounds = np.r_[0,split,len(timestamps)]
    return [(int(a),int(b)) for a,b in zip(bounds[:-1],bounds[1:]) if b-a >= HISTORY and valid[a] and valid[b-1]]


def select_anchors(labels, contiguous, guard=2):
    records, events = [], []
    total_standing = 0
    horizon = (guard+3)*RATE
    for segment_start,segment_end in contiguous:
        run_boundaries = np.r_[segment_start, np.flatnonzero(labels[segment_start+1:segment_end] != labels[segment_start:segment_end-1])+segment_start+1,segment_end]
        for i,(start,end) in enumerate(zip(run_boundaries[:-1],run_boundaries[1:])):
            if labels[start] != 6:
                continue
            total_standing += int(end-start)
            if end-start < MIN_STANDING:
                continue
            event = int(end) if i+2 < len(run_boundaries) and run_boundaries[i+2]-end >= PERSIST else -1
            # Censor anchors lacking a fully observed outcome/confirmation horizon.
            stop = min(end,segment_end-horizon-PERSIST)
            run_anchors = list(range(int(start)+HISTORY-1,int(stop),STEP))
            if not run_anchors:
                continue
            eligible = event >= 0 and any(guard*RATE <= event-t <= horizon for t in run_anchors)
            if eligible:
                events.append(event)
            for anchor in run_anchors:
                records.append((anchor,(anchor-int(start)+1)/RATE,event if eligible else -1))
    return np.asarray(records,dtype=float).reshape(-1,3), np.asarray(events,dtype=int), total_standing


def sensor_features(values, anchors, rng):
    # Reuse the WISDM feature definitions separately for each three-axis sensor.
    chunks = {'static':[],'temporal':[],'shuffle':[]}
    for start in range(0,len(anchors),256):
        indices = anchors[start:start+256,None]-np.arange(HISTORY-1,-1,-1)[None,:]
        windows = values[indices]
        order = np.argsort(rng.random((len(windows),HISTORY)),axis=1)
        shuffled = windows[np.arange(len(windows))[:,None],order]
        chunks['static'].append(np.concatenate([statistical(windows[:,:,j:j+3]) for j in (0,3)],axis=1))
        # Include the same fixed temporal feature groups using the five-second prefix.
        chunks['temporal'].append(np.concatenate([temporal(windows[:,:,j:j+3]) for j in (0,3)],axis=1))
        chunks['shuffle'].append(np.concatenate([temporal(shuffled[:,:,j:j+3]) for j in (0,3)],axis=1))
    return {name:np.concatenate(parts) for name,parts in chunks.items()}


def load_participant(archive,name):
    with archive.open(name) as stream:
        frame = pd.read_csv(stream,usecols=['timestamp','label',*COLUMNS])
    timestamps = pd.to_datetime(frame['timestamp'],errors='coerce',format='mixed').astype('datetime64[ns]').astype('int64').to_numpy()
    labels = frame['label'].to_numpy(dtype=int)
    values = frame[list(COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f'Non-finite sensor value in {name}')
    contiguous = segments(timestamps)
    # Build all guard-specific anchors before reading the outcomes for modeling.
    sets = {guard:select_anchors(labels,contiguous,guard) for guard in GUARDS}
    union = np.unique(np.concatenate([row[0][:,0].astype(int) for row in sets.values()]))
    features = sensor_features(values,union,np.random.default_rng(SEED)) if len(union) else {}
    result = {}
    for guard,(records,events,standing) in sets.items():
        anchors = records[:,0].astype(int)
        age = records[:,1]
        target_events = records[:,2].astype(int)
        target = (target_events >= 0)&(target_events-anchors >= guard*RATE)&(target_events-anchors <= (guard+3)*RATE)
        duration = np.column_stack((age,np.log1p(age),np.log1p(age)**2))
        if len(anchors):
            idx = np.searchsorted(union,anchors)
            static = np.column_stack((duration,features['static'][idx]))
            temporal_features = np.column_stack((static,features['temporal'][idx]))
            shuffled = np.column_stack((static,features['shuffle'][idx]))
            arrays = {'duration':duration,'static':static,'temporal':temporal_features,'shuffle':shuffled}
        else:
            arrays = {}
        result[guard] = {'anchors':anchors,'events':events,'target':target.astype(int),'features':arrays,
                         'standing_samples':standing,'eligible_hours':len(anchors)*STEP/(RATE*3600),
                         'rows':len(labels),'segments':len(contiguous)}
    return result


def event_scores(anchors,events,probabilities,threshold,guard,shift=0):
    """One event per alert, one credited alert per event, causal cooldown."""
    events = np.asarray(events,dtype=int)-shift
    unmatched = set(map(int,events))
    next_allowed = -COOLDOWN
    alarms = false = 0
    leads = []
    for anchor in anchors[probabilities >= threshold]:
        anchor = int(anchor)
        if anchor < next_allowed:
            continue
        next_allowed = anchor+COOLDOWN
        alarms += 1
        candidate = sorted(event for event in unmatched if guard*RATE <= event-anchor <= (guard+3)*RATE)
        if candidate:
            event = candidate[0]
            unmatched.remove(event)
            leads.append((event-anchor)/RATE)
        else:
            false += 1
    return {'events':len(events),'matched':len(leads),'false':false,'alarms':alarms,'leads':leads}


def combine(rows):
    totals = {key:sum(row[key] for row in rows) for key in ('events','matched','false','alarms','eligible_hours')}
    totals['recall'] = totals['matched']/totals['events'] if totals['events'] else None
    totals['false_per_hour'] = totals['false']/totals['eligible_hours'] if totals['eligible_hours'] else None
    totals['precision'] = totals['matched']/totals['alarms'] if totals['alarms'] else None
    leads = [lead for row in rows for lead in row['leads']]
    totals['median_lead'] = float(np.median(leads)) if leads else None
    return totals


def evaluate(records,probabilities,threshold,guard,shift=0,probability_metrics=True):
    rows = {}
    for subject,record in records.items():
        scores = event_scores(record['anchors'],record['events'],probabilities[subject],threshold,guard,shift)
        scores['eligible_hours'] = record['eligible_hours']
        if probability_metrics and shift == 0 and len(record['target']):
            scores['brier'] = float(brier_score_loss(record['target'],probabilities[subject]))
            scores['pr_auc'] = float(average_precision_score(record['target'],probabilities[subject])) if record['target'].any() else None
        rows[subject] = scores
    return {'groups':rows,'pooled':combine(list(rows.values()))}


def choose_threshold(records,probabilities,guard):
    scores = np.concatenate(list(probabilities.values()))
    # Fixed quantile grid plus no-alert threshold; no test outcomes used.
    thresholds = np.r_[np.unique(np.quantile(scores,np.linspace(0,1,201))),np.nextafter(1.,2.)]
    best = (-1,-np.inf,0.)
    for threshold in thresholds:
        pooled = evaluate(records,probabilities,float(threshold),guard,probability_metrics=False)['pooled']
        if pooled['false_per_hour'] is not None and pooled['false_per_hour'] <= 2:
            candidate = (pooled['recall'] or 0.,-pooled['false_per_hour'],float(threshold))
            best = max(best,candidate)
    return best[2]


def fit_and_evaluate(data,splits,guard):
    train,calibration,test = [{name:data[name][guard] for name in split} for split in splits]
    trained = {}
    for method in METHODS:
        if method == 'persistence':
            calibration_probs = {subject:np.zeros(len(record['target'])) for subject,record in calibration.items()}
            test_probs = {subject:np.zeros(len(record['target'])) for subject,record in test.items()}
            threshold = 2.
        else:
            model = make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=SEED))
            model.fit(np.concatenate([r['features'][method] for r in train.values() if len(r['target'])]), np.concatenate([r['target'] for r in train.values() if len(r['target'])]))
            def predictions(records):
                return {name:model.predict_proba(r['features'][method])[:,1] if len(r['target']) else np.empty(0) for name,r in records.items()}
            calibration_probs,test_probs = predictions(calibration),predictions(test)
            threshold = choose_threshold(calibration,calibration_probs,guard)
        calibrated = evaluate(calibration,calibration_probs,threshold,guard)
        assessed = evaluate(test,test_probs,threshold,guard)
        trained[method] = {'threshold':threshold,'calibration':calibrated,'test':assessed}
        if guard == 2:
            trained[method]['annotation_shift'] = {str(shift/RATE):evaluate(test,test_probs,threshold,guard,shift)['pooled'] for shift in (25,50)}
    return trained


def paired_interval(active,control):
    names = sorted(active)
    differences = np.array([active[name]['matched']/active[name]['events']-control[name]['matched']/control[name]['events'] for name in names if active[name]['events']])
    rng = np.random.default_rng(SEED+1)
    interval = np.quantile(differences[rng.integers(len(differences),size=(9999,len(differences)))].mean(axis=1),[.025,.975])
    return {'mean_gain':float(differences.mean()),'interval_95':interval.tolist(),'groups':len(differences)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exploratory-audit-eligible',action='store_true',help='Post-audit exploratory analysis retaining all subjects for false alerts; not confirmation.')
    args = parser.parse_args()
    with ZipFile(ARCHIVE) as archive:
        names = sorted(n for n in archive.namelist() if n.lower().endswith('.csv'))
        assert len(names) == 22
        splits = (names[:8],names[8:12],names[12:])
        data = {}
        for name in names:
            data[name] = load_participant(archive,name)
            print(Path(name).name,'primary events',len(data[name][2]['events']),flush=True)
    audit = {str(guard):{name:{'events':len(row[guard]['events']),'anchors':len(row[guard]['anchors']),
                 'positive_anchors':int(row[guard]['target'].sum()),'eligible_hours':row[guard]['eligible_hours'],
                 'standing_samples':row[guard]['standing_samples'],'rows':row[guard]['rows'],'segments':row[guard]['segments']} for name,row in data.items()} for guard in GUARDS}
    minimum_counts = all(sum(audit['2'][name]['events'] for name in split) >= minimum for split,minimum in zip(splits,(50,20,50)))
    event_groups = sum(audit['2'][name]['events'] >= 1 for name in splits[2])
    sufficient = minimum_counts and event_groups == 10
    exploratory = args.exploratory_audit_eligible and minimum_counts and event_groups >= 8 and not sufficient
    report = {'design':__doc__,'source_sha256':sha256(ARCHIVE.read_bytes()).hexdigest(),'splits':splits,'audit':audit,'sufficient':sufficient,
              'exploratory':exploratory,'event_groups':event_groups}
    if not sufficient and not exploratory:
        report['criterion_met'] = False
        report['decision'] = 'Insufficient eligible events; no models evaluated.'
    else:
        results = {str(guard):fit_and_evaluate(data,splits,guard) for guard in GUARDS}
        primary = results['2']
        active = primary['temporal']['test']['pooled']
        comparisons = {method:paired_interval(primary['temporal']['test']['groups'],primary[method]['test']['groups']) for method in ('duration','static')}
        for method,row in comparisons.items():
            row['pooled_gain'] = active['recall']-primary[method]['test']['pooled']['recall']
        success = (active['false_per_hour'] <= 2 and (active['median_lead'] or 0) >= 2 and
                   all(row['pooled_gain']>=.05 and row['interval_95'][0]>0 for row in comparisons.values()))
        close = all(row['interval_95'][1]<.05 for row in comparisons.values())
        report.update({'results':results,'comparisons':comparisons,'criterion_met':success and sufficient,
                       'decision':'Exploratory only; insufficient registered groups' if exploratory else ('Confirmed' if success else ('Close branch' if close else 'Inconclusive or failed criteria'))})
    filename = 'nonfinancial-harth-transition-exploratory.json' if args.exploratory_audit_eligible else 'nonfinancial-harth-transition.json'
    save_report(report,Path('.local')/filename)
    print(report.get('decision'),report.get('comparisons'),flush=True)
    if sufficient or exploratory:
        print({m:r['test']['pooled'] for m,r in report['results']['2'].items()},flush=True)


if __name__ == '__main__':
    main()
