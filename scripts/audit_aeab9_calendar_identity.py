"""AEAB-9 observation-contract audit: artificial calendar identity shortcut.
Known schedule auditor reconstructs chamber/time solely from recorded daily and
annual sine/cosine. Two new 40-chamber seeds 741271/741272, fixed original
generator and known offset 52*672h. Enumerate synthetic grid times, hash rounded
public calendar features, compare unique decoded chamber with metadata only in
evaluation. If >=99% of anchors on both sets decode the chamber, declare a
structural identity shortcut under the fixed artificial schedule. Counterfactual
calendar reassignment rotates whole chamber calendars by 7 chambers without
changing latent trajectories, six sensors, age or daily phase; assess sensitivity
of frozen HGB and soft model (previous training) on the same anchors. This is a
measurement/causality audit, not a candidate using decoded identity. Report
paired intervals and outcomes by chamber, never use decoder as model input.
No financial data.
"""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.audit_aeab8_synthetic_ventilation import HOURS
from scripts.audit_aeab9_first_stage import oracle_distributions, bootstrap_indices, train_models
from scripts.audit_aeab9_soft_shift import features,fit_cumulative,predict,evaluate,compare,simulated
from scripts.audit_nonfinancial_sensor_robustness import SEED,transform
from scripts.evaluate_walk_forward import save_report

PERIOD=365.2425*86400
OFFSET=52*HOURS


def calendar(hour):
    dates=np.asarray(hour,dtype=float)*3600
    daily=(dates%86400)/86400
    annual=(dates%PERIOD)/PERIOD
    return np.column_stack((np.sin(2*np.pi*daily),np.cos(2*np.pi*daily),np.sin(2*np.pi*annual),np.cos(2*np.pi*annual)))


def keys(values):
    return [tuple(row) for row in np.round(values,10)]


def decode(base):
    all_hours=np.arange(OFFSET,OFFSET+40*HOURS)
    mapping={};collisions=0
    for key,index in zip(keys(calendar(all_hours)),range(len(all_hours))):
        if key in mapping:collisions+=1;mapping[key]=-1
        else:mapping[key]=index//HOURS
    return np.array([mapping.get(key,-1) for key in keys(base[:,2:6])]),collisions


def run():
    old,scale=train_models()
    train,meta,previous=simulated(741220,40,False,(.60,.85));y=train[1]
    selected=np.sort(np.random.default_rng(741221).choice(len(y),1637,replace=False))
    p,_,_=oracle_distributions(meta,previous,192)
    soft=fit_cumulative(features(train)[selected],np.cumsum(p[selected],axis=1)[:,:4])
    dev,meta,previous=simulated(741270,40,True);truth,_,_=oracle_distributions(meta,previous,192);prior=truth.mean(axis=0)
    report={'design':__doc__,'tests':{}}
    for seed in (741271,741272):
        data,meta,previous=simulated(seed,40,True);groups,y,base,cube=data
        decoded,collisions=decode(base)
        truth,_,_=oracle_distributions(meta,previous,192)
        actual=meta[:,3].astype(int)
        reassigned=base.copy()
        reassigned[:,2:6]=calendar(OFFSET+((actual+7)%40)*HOURS+meta[:,2])
        variant=(groups,y,reassigned,cube)
        preds={'robust':(old['robust'].predict_proba(transform(base,cube,'clean',scale,SEED+4)),
                         old['robust'].predict_proba(transform(reassigned,cube,'clean',scale,SEED+4))),
               'soft':(predict(soft,features(data)),predict(soft,features(variant)))}
        indices=bootstrap_indices(groups)
        report['tests'][str(seed)]={'anchors':len(y),'chambers':len(np.unique(groups)),'grid_collisions':collisions,
            'decoded_fraction':float((decoded>=0).mean()),'chamber_accuracy':float((decoded==actual).mean()),
            'counterfactual':{name:{'original':evaluate(a,y,prior,truth),'calendar_reassigned':evaluate(b,y,prior,truth),
                            'paired':compare(a,b,y,groups,prior,indices),'mean_probability_change':float(np.abs(a-b).mean())} for name,(a,b) in preds.items()}}
        print(seed,len(y),report['tests'][str(seed)]['chamber_accuracy'],{n:v['paired'] for n,v in report['tests'][str(seed)]['counterfactual'].items()},flush=True)
    report['structural_shortcut_confirmed']=all(t['chamber_accuracy']>=.99 for t in report['tests'].values())
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('.local/aeab9-calendar-audit.json'))
    args=parser.parse_args()
    with threadpool_limits(limits=2):report=run()
    save_report(report,args.output)
    print('structural_shortcut_confirmed',report['structural_shortcut_confirmed'])


if __name__=='__main__':main()
