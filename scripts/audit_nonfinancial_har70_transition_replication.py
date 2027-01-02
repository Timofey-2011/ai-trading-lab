"""AEAB-5 extension: preregistered external standing-transition replication.

HAR70+ (Logacjov & Ustad, DOI 10.24432/C5CW3D, CC BY 4.0), 18 independent
participants with the same six sensor axes and standing label (6). New source
has a different demographic/protocol, so portability is tested explicitly.
Freeze AEAB-5 features, classifier, 2–5 s guard, causal cooldown and alert
budget. Train on the same first 8 HARTH participants, never the exposed 10.
Secondary: frozen original 4-person calibration on all 18 HAR70+ participants.
Primary: append first 8 HAR70+ participants to the original 4-person threshold
calibration, evaluate only the final 10 HAR70+ participants. No refitting or
hyperparameter changes. Audit before evaluation; require >=50 calibration
and >=50 test eligible transitions, >=1 hour eligible standing each, and
>=8 event-bearing test participants; if unmet, all metrics exploratory.
Primary criterion: >=5 pp pooled event recall gain over age and static,
participant bootstrap lower bounds >0, <=2 false alerts per eligible hour,
median warning >=2 s. Report macro PR-AUC/Brier separately from alarm metrics.
No financial or medical decision task; no inference about individual people.
"""

from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from scripts.audit_nonfinancial_harth_transition import (
    ARCHIVE as HARTH_ARCHIVE, load_participant, fit_and_evaluate, paired_interval,
)
from scripts.evaluate_walk_forward import save_report

ARCHIVE = Path('.local/har70-780.zip')
GUARD = 2


def load_cohort(path, prefix, limit=None):
    with ZipFile(path) as archive:
        names = sorted(n for n in archive.namelist() if n.lower().endswith('.csv'))
        count = len(names)
        selected = names if limit is None else names[:limit]
        cohort = {}
        for name in selected:
            key = prefix+Path(name).stem
            data = load_participant(archive,name)
            cohort[key] = {GUARD:data[GUARD]}
            print(key,'eligible transitions',len(data[GUARD]['events']),flush=True)
    return cohort,count


def summarize_cohort(data,names):
    rows = [data[name][GUARD] for name in names]
    return {'participants':len(rows),'event_groups':sum(len(row['events'])>0 for row in rows),
            'events':sum(len(row['events']) for row in rows),'anchors':sum(len(row['anchors']) for row in rows),
            'eligible_hours':sum(row['eligible_hours'] for row in rows)}


def probability_summary(results):
    summary = {}
    for method,result in results.items():
        groups = list(result['test']['groups'].values())
        summary[method] = {}
        for key in ('pr_auc','brier'):
            scores = [group[key] for group in groups if group.get(key) is not None]
            summary[method][key] = float(np.mean(scores)) if scores else None
            summary[method][key+'_groups'] = len(scores)
    return summary


def main():
    old,old_count = load_cohort(HARTH_ARCHIVE,'harth/',12)
    new,new_count = load_cohort(ARCHIVE,'har70/')
    assert old_count == 22 and new_count == 18
    all_data = {**old,**new}
    old_names,new_names = list(old),list(new)
    train,old_calibration = old_names[:8],old_names[8:12]
    calibration,test = old_calibration+new_names[:8],new_names[8:]
    audit = {name:summarize_cohort(all_data,ids) for name,ids in (('train',train),('original_calibration',old_calibration),('expanded_calibration',calibration),('test',test),('external_all',new_names))}
    sufficient = (audit['expanded_calibration']['events'] >= 50 and audit['test']['events'] >= 50 and
                  audit['expanded_calibration']['eligible_hours'] >= 1 and audit['test']['eligible_hours'] >= 1 and audit['test']['event_groups'] >= 8)
    # Both comparisons are specified before the external data are read. Only the
    # recalibrated final ten participants provide the primary result.
    frozen = fit_and_evaluate(all_data,(train,old_calibration,new_names),GUARD)
    expanded = fit_and_evaluate(all_data,(train,calibration,test),GUARD)
    old_result = frozen['temporal']['test']['pooled']
    active = expanded['temporal']['test']['pooled']
    comparisons = {}
    for name in ('duration','static'):
        row = paired_interval(expanded['temporal']['test']['groups'],expanded[name]['test']['groups'])
        row['pooled_gain'] = active['recall']-expanded[name]['test']['pooled']['recall']
        comparisons[name] = row
    success = bool(sufficient and active['false_per_hour'] <= 2 and (active['median_lead'] or 0) >= 2 and
                   all(row['pooled_gain'] >= .05 and row['interval_95'][0] > 0 for row in comparisons.values()))
    report = {'design':__doc__,'source_sha256':sha256(ARCHIVE.read_bytes()).hexdigest(),'audit':audit,
              'splits':{'train':train,'calibration':calibration,'test':test,'frozen_external':new_names},
              'sufficient':sufficient,'criterion_met':success,'frozen':frozen,'expanded':expanded,'comparisons':comparisons,
              'frozen_probability_summary':probability_summary(frozen),'expanded_probability_summary':probability_summary(expanded)}
    save_report(report,Path('.local/nonfinancial-har70-transition-replication.json'))
    print('audit',audit,'sufficient',sufficient,flush=True)
    print('frozen temporal',old_result,flush=True)
    print('expanded', {name:result['test']['pooled'] for name,result in expanded.items()},flush=True)
    print('probabilities',report['expanded_probability_summary'],'comparisons',comparisons,'success',success,flush=True)


if __name__ == '__main__':
    main()
