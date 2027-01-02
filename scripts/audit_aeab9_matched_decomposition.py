"""AEAB-9.4 educational matched decomposition on two new independent sets.
Development 741260, test 741261/741262, 40 chambers each. Reuse frozen original
robust HGB and cumulative hard/soft models as previously preregistered (1637
training anchors, seed 741220 and subset 741221). Common class prior from O0
conditional probabilities on development, no test decisions or parameters fit.
Compare O0, delayed O1, approximate known-parameter O1a (inertia grid nearest,
phase exact), restricted approximate O2, soft and hard HGB, and original robust
HGB. Decompose expected BA and RPS on identical fresh rows using O0 conditional
probabilities; paired chamber bootstrap of differences with frozen prior. Under
approximate O1a/O2 only working-method gaps, not strict Bayes decomposition.
Primary practical gap: approximate O2 vs soft, expected BA gain >=2 pp with
positive 95% lower bound and no RPS worsening >2% on both test sets. Secondary
all adjacent gaps and observed outcomes descriptively; no new model selection.
Nonfinancial synthetic ventilation only.
"""

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from scripts.audit_aeab9_first_stage import oracle_distributions, bootstrap_indices, train_models
from scripts.audit_aeab9_observable_approximation import create_lookup, observe
from scripts.audit_aeab9_soft_shift import features,fit_cumulative,predict,evaluate,simulated
from scripts.audit_nonfinancial_sensor_robustness import SEED,transform
from scripts.evaluate_walk_forward import save_report


def expected_rows(p,truth,prior):
    decision=(p/prior).argmax(axis=1)
    utility=truth[np.arange(len(truth)),decision]/prior[decision]/5
    cumulative=np.cumsum(p,axis=1)[:,:4];target=np.cumsum(truth,axis=1)[:,:4]
    risk=((cumulative-target)**2+target*(1-target)).mean(axis=1)
    return utility,risk


def compare_rows(base,candidate,groups,prior,truth,indices):
    ba0,r0=expected_rows(base,truth,prior);ba1,r1=expected_rows(candidate,truth,prior)
    keys=np.unique(groups)
    size=np.array([(groups==key).sum() for key in keys])
    diff=np.array([(ba1-ba0)[groups==key].sum() for key in keys]);a=np.array([r0[groups==key].sum() for key in keys]);b=np.array([r1[groups==key].sum() for key in keys])
    ba=diff[indices].sum(axis=1)/size[indices].sum(axis=1)
    rps=1-b[indices].sum(axis=1)/a[indices].sum(axis=1)
    return {'expected_ba_gain':float((ba1-ba0).mean()),'ba_interval_95':np.quantile(ba,[.025,.975]).tolist(),
            'expected_relative_rps_gain':float(1-r1.mean()/r0.mean()),'rps_interval_95':np.quantile(rps,[.025,.975]).tolist()}


def run():
    old,scale=train_models()
    data,meta,previous=simulated(741220,40,False,(.60,.85))
    _,y,_,_=data
    selected=np.sort(np.random.default_rng(741221).choice(len(y),1637,replace=False))
    oracle,_,_=oracle_distributions(meta,previous,192)
    x=features(data)[selected]
    hard=fit_cumulative(x,(y[selected,None]<=np.arange(4)[None,:]).astype(float))
    soft=fit_cumulative(x,np.cumsum(oracle[selected],axis=1)[:,:4])
    config=(9,40,96);lookup=create_lookup(config)
    dev,meta,previous=simulated(741260,40,True)
    dev_oracle,_,_=oracle_distributions(meta,previous,384);prior=dev_oracle.mean(axis=0)
    report={'design':__doc__,'development':{'anchors':len(dev[1]),'oracle_priors':prior.tolist()},'tests':{}}
    sequence=('O0','O1','approx_O1a','approx_O2','soft','hard','robust_HGB')
    for seed in (741261,741262):
        data,meta,previous=simulated(seed,40,True);groups,y,base,cube=data
        truth,delayed,_=oracle_distributions(meta,previous,384)
        candidates=observe(data,meta,config,lookup)
        predictions={'O0':truth,'O1':delayed,'approx_O1a':candidates['known_both'],'approx_O2':candidates['approx_O2'],
                     'soft':predict(soft,features(data)),'hard':predict(hard,features(data)),
                     'robust_HGB':old['robust'].predict_proba(transform(base,cube,'clean',scale,SEED+4))}
        metrics={name:evaluate(p,y,prior,truth) for name,p in predictions.items()}
        indices=bootstrap_indices(groups)
        gaps={f'{a}_vs_{b}':compare_rows(predictions[b],predictions[a],groups,prior,truth,indices) for a,b in zip(sequence[:-1],sequence[1:])}
        gaps['soft_vs_robust']=compare_rows(predictions['robust_HGB'],predictions['soft'],groups,prior,truth,indices)
        row={'anchors':len(y),'chambers':len(np.unique(groups)),'classes':np.bincount(y,minlength=5).tolist(),'metrics':metrics,'gaps':gaps}
        report['tests'][str(seed)]=row
        print(seed,len(y),{n:(m['decision_ba'],m['expected_ba_fixed_prior'],m['expected_rps']) for n,m in metrics.items()},flush=True)
    primary=[t['gaps']['approx_O2_vs_soft'] for t in report['tests'].values()]
    report['practical_gap_confirmed']=all(t['expected_ba_gain']>=.02 and t['ba_interval_95'][0]>0 and t['rps_interval_95'][0]>-.02 for t in primary)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('.local/aeab9-matched-decomposition.json'))
    args=parser.parse_args()
    with threadpool_limits(limits=2):report=run()
    save_report(report,args.output)
    print('practical_gap_confirmed',report['practical_gap_confirmed'])


if __name__=='__main__':main()
