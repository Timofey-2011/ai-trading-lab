"""AEAB-9.8/9.9 synthetic information expansion and counterfactual ambiguity.
Two new test seed sets 741241/741242, 40 chambers each, development 741240.
Use the fixed fine approximate observable filter from 9.3 (9/40/96). Compare
same inputs with one additional bit x_t<-.5, or noisy x_t (noise .22 generated
independently). Extra signals explicitly change the educational contract and are
never used in the unchanged baseline. Update truncated Gaussian latent posterior
and parameter mixture with the disclosed signal. Primary bit criterion: remove
>25% of expected BA gap between observable approximation and O0 on both sets;
report observed BA, expected BA with fixed dev prior, RPS, paired chamber CIs.
Because O2 is approximate, this measures the candidate gap, not exact O2 gap.
Counterfactual ambiguity: hold exact past state, phase and inertia fixed, integrate
alternative current innovations conditional on x_t<=0 with 192/384 negative cells.
For each anchor, compute fraction of pairs with different best classes, Jensen
utility loss and RPS conditional variance weighted by analytic truncated normal.
Report chamber-bootstrap intervals and numerical difference. No real-world data.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import log_ndtr, ndtr, softmax
from threadpoolctl import threadpool_limits

from scripts.audit_aeab9_first_stage import HORIZONS, SIGMA, bootstrap_indices, cell_weights, from_survival, oracle_distributions
from scripts.audit_aeab9_observable_approximation import create_lookup, filtered_parameters
from scripts.audit_aeab9_soft_shift import compare, evaluate, simulated
from scripts.evaluate_walk_forward import save_report


def negative_weights(means,variance,edges):
    weights=np.diff(ndtr((edges-means[...,None])/np.sqrt(variance[...,None])),axis=-1)
    return weights/np.maximum(weights.sum(axis=-1,keepdims=True),1e-300)


def expanded(data, truth_state, lookup, noise_seed):
    _,_,base,cube=data
    _,_,coefficients,phases,edges,table=lookup
    hours,means,var,posterior=filtered_parameters(base,cube[:,-6:,:],coefficients,phases)
    centers=(np.maximum(edges[:-1],-12)+edges[1:])/2
    bit=truth_state<-.5
    noisy=truth_state+np.random.default_rng(noise_seed).normal(0,.22,size=len(base))
    results={name:[] for name in ('baseline','one_bit','one_noisy')}
    for first in range(0,len(base),32):
        ids=slice(first,first+32); mu=means[ids]; v=var[ids]; post=posterior[ids]
        lookup_table=table[:,hours[ids],:,:].transpose(1,0,2,3)
        weights=negative_weights(mu,v,edges)
        bit_mask=np.where(bit[ids,None,None],centers[None,None,:]<-.5,centers[None,None,:]>=-.5)
        bit_weights=weights*bit_mask
        bit_likelihood=bit_weights.sum(axis=-1)
        bit_weights/=np.maximum(bit_likelihood[...,None],1e-300)
        bit_post=post*bit_likelihood
        bit_post/=bit_post.sum(axis=1,keepdims=True)
        noise_var=.22**2
        innovation=noisy[ids,None]-mu
        new_mean=mu+v/(v+noise_var)*innovation
        new_var=v*noise_var/(v+noise_var)
        loglike=-.5*(np.log(v+noise_var)+innovation**2/(v+noise_var))
        loglike+=log_ndtr(-new_mean/np.sqrt(new_var))-log_ndtr(-mu/np.sqrt(v))
        noisy_post=softmax(np.log(np.maximum(post,1e-300))+loglike,axis=1)
        for name,w,p in [('baseline',weights,post),('one_bit',bit_weights,bit_post),('one_noisy',negative_weights(new_mean,new_var,edges),noisy_post)]:
            survivals=np.einsum('npb,npbh->nph',w,lookup_table)
            result=from_survival(np.einsum('np,nph->nh',p,survivals))
            if result.min()<-1e-9 or not np.allclose(result.sum(axis=1),1):raise ValueError('Bad augmented probabilities')
            results[name].append(np.clip(result,0,1))
    return {name:np.concatenate(parts) for name,parts in results.items()}


def twins(meta,previous,prior,bins):
    edges=np.linspace(-12,0,bins+1)
    centers=(edges[:-1]+edges[1:])/2; edges[0]=-np.inf
    result=np.empty((len(meta),3)); next_phase=(np.arange(24)+1)%24
    for chamber in np.unique(meta[:,3]):
        mask=meta[:,3]==chamber; rows=meta[mask]; a=rows[0,1]
        phase=rows[:,2].astype(int)%24
        forcing=.36*np.sin(2*np.pi*np.arange(24)/24+chamber)
        transition=cell_weights(a*centers[None,:]+forcing[next_phase,None],edges)
        weights=cell_weights(a*previous[mask]+forcing[phase],edges); weights/=weights.sum(axis=1,keepdims=True)
        survival=np.ones((24,bins)); values=[]
        for step in range(1,13):
            survival=np.einsum('pij,pj->pi',transition,survival[next_phase])
            if step in HORIZONS:values.append(survival.copy())
        stacked=np.stack(values,axis=-1)[phase]
        probabilities=np.concatenate((1-stacked[...,:1],-np.diff(stacked,axis=-1),stacked[...,-1:]),axis=-1)
        weighted=np.einsum('ib,ibk->ik',weights,probabilities)
        decisions=(probabilities/prior).argmax(axis=-1)
        class_mass=np.stack([(weights*(decisions==k)).sum(axis=1) for k in range(5)],axis=1)
        ambiguity=1-(class_mass**2).sum(axis=1)
        utility=((weights*(probabilities/prior).max(axis=-1)).sum(axis=1)-(weighted/prior).max(axis=1))/5
        cumulative=np.cumsum(probabilities,axis=-1)[...,:4]; mean=np.cumsum(weighted,axis=-1)[:,:4]
        rps_variance=np.einsum('ib,ib->i',weights,((cumulative-mean[:,None,:])**2).mean(axis=-1))
        result[mask]=np.column_stack((ambiguity,utility,rps_variance))
    return result


def summarize_twins(values, groups, indices):
    names=('different_optimal_class_probability','expected_ba_information_loss','expected_rps_information_loss')
    keys=np.unique(groups)
    totals=np.stack([values[groups==key].sum(axis=0) for key in keys]); n=np.array([(groups==key).sum() for key in keys])
    bootstrap=totals[indices].sum(axis=1)/n[indices].sum(axis=1)[:,None]
    return {name:{'estimate':float(values[:,i].mean()),'interval_95':np.quantile(bootstrap[:,i],[.025,.975]).tolist()} for i,name in enumerate(names)}


def run():
    lookup=create_lookup((9,40,96))
    dev,_,_=simulated(741240,40,True); prior=np.bincount(dev[1],minlength=5)/len(dev[1])
    report={'design':__doc__,'development':{'anchors':len(dev[1]),'priors':prior.tolist()},'tests':{}}
    for seed in (741241,741242):
        data,meta,previous=simulated(seed,40,True); groups,y,_,_=data
        truth,o1,_=oracle_distributions(meta,previous,384)
        predictions=expanded(data,meta[:,0],lookup,seed+1000)
        allp={**predictions,'O0':truth,'O1':o1}
        metrics={name:evaluate(p,y,prior,truth) for name,p in allp.items()}
        indices=bootstrap_indices(groups)
        comparisons={name:compare(predictions['baseline'],p,y,groups,prior,indices) for name,p in predictions.items() if name!='baseline'}
        gap=metrics['O0']['expected_ba_fixed_prior']-metrics['baseline']['expected_ba_fixed_prior']
        fractions={name:float((m['expected_ba_fixed_prior']-metrics['baseline']['expected_ba_fixed_prior'])/gap) for name,m in metrics.items() if name in ('one_bit','one_noisy')}
        coarse=twins(meta,previous,prior,192); fine=twins(meta,previous,prior,384)
        row={'anchors':len(y),'chambers':len(np.unique(groups)),'classes':np.bincount(y,minlength=5).tolist(),
             'metrics':metrics,'comparisons':comparisons,'candidate_gap_removed':fractions,
             'counterfactual_twins':summarize_twins(fine,groups,indices),'twins_grid_mean_delta':np.abs(fine.mean(axis=0)-coarse.mean(axis=0)).tolist()}
        report['tests'][str(seed)]=row
        print(seed,len(y),{n:(m['decision_ba'],m['rps']) for n,m in metrics.items()},fractions,row['counterfactual_twins'],flush=True)
    report['one_bit_candidate_criterion_met']=all(t['candidate_gap_removed']['one_bit']>.25 for t in report['tests'].values())
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('.local/aeab9-information-twins.json'))
    args=parser.parse_args()
    with threadpool_limits(limits=2):report=run()
    save_report(report,args.output)
    print('one_bit_candidate_criterion_met',report['one_bit_candidate_criterion_met'])


if __name__=='__main__':main()
