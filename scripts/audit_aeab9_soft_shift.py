"""AEAB-9.6/9.7: fixed educational ventilation soft labels and shift diagnosis.
Fresh tests 741211/741212, forty chambers each; shifted development 741210.
Same four cumulative HGB regressors and fixed parameters for hard labels vs
privileged-conditional soft labels from training only, no hidden input. Oracle
computed independently by 192 state-cell Gaussian integration. Same features,
training generator, random seed, samples and size. Cumulative probabilities
clipped and sorted, class rule weighted by frequencies from dev labels.
Primary soft vs hard: >=3% RPS reduction and >=1 pp observed BA improvement,
both positive paired 95% chamber intervals on each fresh set, separate metrics.
Shift controls same training seed, 40 chambers, same original noise .12 and
identical number of randomly selected anchors (minimum across training sets),
persistence U(.60,.85), U(.72,.91), U(.60,.91). Compare matched/wide vs old;
primary matched vs old, separate RPS and BA criteria >=5% or >=2 pp with
positive paired 95% intervals on both sets. No adaptive test choices.
Report asymptotic expected metrics with oracle truth and independent dev priors,
observed metrics, paired uncertainty, classes and parameter strata descriptively.
Models are confined to the nonfinancial synthetic ventilation benchmark.
"""

import argparse
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from scripts.audit_aeab8_synthetic_ventilation import HOURS, episodes, scores
from scripts.audit_aeab9_first_stage import oracle_distributions, observed_interval, bootstrap_indices, expected_rps
from scripts.audit_nonfinancial_sensor_robustness import SEED, transform, rps_rows
from scripts.evaluate_walk_forward import save_report

SEEDS=(741211,741212)
PERSISTENCE={'old':(.60,.85),'matched':(.72,.91),'wide':(.60,.91)}


def simulated(seed, count, shifted, bounds=None):
    return episodes(seed,count,shifted,52*HOURS if shifted else 0,return_state=True,return_previous=True,persistence_range=bounds)


def features(data):
    _,_,base,cube = data
    return transform(base,cube,'clean',np.ones(cube.shape[-1]),SEED)


def fit_cumulative(x, target):
    return [HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=40,learning_rate=.08,
             l2_regularization=1.,random_state=SEED,early_stopping=False).fit(x,target[:,i]) for i in range(4)]


def predict(models, x):
    cumulative=np.sort(np.clip(np.column_stack([m.predict(x) for m in models]),0,1),axis=1)
    return np.diff(np.column_stack((np.zeros(len(x)),cumulative,np.ones(len(x)))),axis=1)


def evaluate(p, y, prior, truth):
    decision=(p/prior).argmax(axis=1)
    return {**scores(y,np.clip(p,1e-12,1)/np.clip(p,1e-12,1).sum(axis=1,keepdims=True)),
            'decision_ba':float(balanced_accuracy_score(y,decision)),
            'expected_rps':expected_rps(p,truth),'expected_ba_fixed_prior':float(np.mean(truth[np.arange(len(y)),decision]/prior[decision])/5)}


def compare(control, candidate, y, groups, prior, indices):
    base=rps_rows(y,control); changed=rps_rows(y,candidate)
    keys=np.unique(groups)
    base_group=np.array([base[groups==key].sum() for key in keys]); changed_group=np.array([changed[groups==key].sum() for key in keys])
    relative=1-changed_group[indices].sum(axis=1)/base_group[indices].sum(axis=1)
    a=(control/prior).argmax(axis=1); b=(candidate/prior).argmax(axis=1)
    return {'relative_rps_gain':float(1-changed.mean()/base.mean()),'rps_interval_95':np.quantile(relative,[.025,.975]).tolist(),
            'ba_gain':float(balanced_accuracy_score(y,b)-balanced_accuracy_score(y,a)),
            'ba_interval_95':observed_interval(groups,y,a,b,indices)}


def run():
    datasets={name:simulated(741220,40,False,bounds) for name,bounds in PERSISTENCE.items()}
    common=min(len(data[0][1]) for data in datasets.values())
    models={}; counts={}
    for name,(data,meta,previous) in datasets.items():
        x=features(data); y=data[1]
        subset=np.sort(np.random.default_rng(741221).choice(len(y),common,replace=False))
        hard=(y[:,None]<=np.arange(4)[None,:]).astype(float)
        models[name]=fit_cumulative(x[subset],hard[subset])
        counts[name]={'all':len(y),'selected':len(subset),'classes':np.bincount(y[subset],minlength=5).tolist()}
        if name=='old':
            oracle,_,_=oracle_distributions(meta,previous,192)
            models['soft']=fit_cumulative(x[subset],np.cumsum(oracle[subset],axis=1)[:,:4])
    dev,_,_=simulated(741210,40,True)
    prior=np.bincount(dev[1],minlength=5)/len(dev[1])
    report={'design':__doc__,'train_counts':counts,'development':{'anchors':len(dev[1]),'priors':prior.tolist()},'tests':{}}
    for seed in SEEDS:
        data,meta,previous=simulated(seed,40,True)
        groups,y,_,_=data
        truth,_,_=oracle_distributions(meta,previous,192)
        predictions={name:predict(model,features(data)) for name,model in models.items()}
        indices=bootstrap_indices(groups)
        metrics={name:evaluate(p,y,prior,truth) for name,p in predictions.items()}
        comparisons={name:compare(predictions['old'],predictions[name],y,groups,prior,indices) for name in ('soft','matched','wide')}
        strata={}
        for left,right in ((.72,.78),(.78,.85),(.85,.91)):
            mask=(meta[:,1]>=left)&(meta[:,1]<right)
            strata[f'{left:.2f}-{right:.2f}']={'anchors':int(mask.sum()),'chambers':len(np.unique(groups[mask])),
              'rps':{name:float(rps_rows(y[mask],p[mask]).mean()) for name,p in predictions.items()}}
        row={'anchors':len(y),'chambers':len(np.unique(groups)),'classes':np.bincount(y,minlength=5).tolist(),'metrics':metrics,'comparisons':comparisons,'strata':strata}
        report['tests'][str(seed)]=row
        print(seed,len(y),comparisons,flush=True)
    test=list(report['tests'].values())
    for name,rps_cut,ba_cut in [('soft',.03,.01),('matched',.05,.02)]:
        report[name+'_rps_confirmed']=all(t['comparisons'][name]['relative_rps_gain']>=rps_cut and t['comparisons'][name]['rps_interval_95'][0]>0 for t in test)
        report[name+'_ba_confirmed']=all(t['comparisons'][name]['ba_gain']>=ba_cut and t['comparisons'][name]['ba_interval_95'][0]>0 for t in test)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('.local/aeab9-soft-shift.json'))
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        report=run()
    save_report(report,args.output)
    print({k:v for k,v in report.items() if isinstance(v,bool)})


if __name__=='__main__':
    main()
