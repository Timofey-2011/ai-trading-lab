"""AEAB-9.3 independent numerical diagnostic on synthetic ventilation.
Fresh development 741250 and tests 741251/741252, 40 chambers each. Select four
evenly spaced eligible anchor indices per chamber without viewing outcomes.
Compare the fixed fine assumed-density filter to independent sequential
importance resampling (4096 and 16384 particles, separate streams), using the
same 9-point inertia and 40-point phase prior and the same restricted data
contract: six past readings, age, within-day phase and current sign. Gaussian
proposal uses exact conditional covariance of innovation and measurements; sign
conditioning by inverse CDF and likelihood. Stationary initialization and age
sign constraints approximate the true anchor-history prior; exact cadence and
absolute calendar omitted as in 9.3. Shared deterministic future-survival table
validated previously. Therefore computational cross-check of the restricted
posterior, not observational Bayes proof. Required agreement fine particle vs
assumed-density mean |p-q| <0.005, expected BA delta <0.2 pp and expected RPS
delta <0.0005 on both independent sets; report low vs high particle variation,
actual BA/RPS and per-chamber uncertainty, no tuning. Nonfinancial synthetic data.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import log_ndtr, ndtr, ndtri, softmax
from threadpoolctl import threadpool_limits

from scripts.audit_aeab9_first_stage import SIGMA, bootstrap_indices, from_survival, oracle_distributions
from scripts.audit_aeab9_observable_approximation import OMEGA, create_lookup, measurement_terms, observe
from scripts.audit_aeab9_soft_shift import compare, evaluate, simulated
from scripts.evaluate_walk_forward import save_report


def sample_truncated(mean,var,sign,rng):
    z=sign*mean/np.sqrt(var)
    logp=log_ndtr(z)
    # Draw a standard variate below z, then reflect for lower truncation.
    u=np.clip(rng.random(len(mean))*np.exp(logp),1e-300,1-1e-15)
    x=mean-sign*np.sqrt(var)*ndtri(u)
    return x,logp


def resample(log_weight,rng):
    p=softmax(log_weight)
    cdf=np.cumsum(p);cdf[-1]=1
    points=(rng.random()+np.arange(len(p)))/len(p)
    return np.searchsorted(cdf,points,side='right')


def posterior_particles(base,history,lookup,count,seed):
    _,_,coefficients,phases,edges,table=lookup
    rng=np.random.default_rng(seed)
    param=rng.integers(len(coefficients),size=count)
    age=int(base[0]); hour=int(round((np.arctan2(base[2],base[3])%(2*np.pi))*24/(2*np.pi)))%24
    start=min(-7,-age)
    a=coefficients[param];phi=phases[param]
    mean=np.imag(.36*np.exp(1j*(OMEGA*(hour+start)+phi))/(1-a*np.exp(-1j*OMEGA)))
    variance=SIGMA**2/(1-a*a)
    if age>=7:
        state,ll=sample_truncated(mean,variance,1,rng)
        idx=resample(ll,rng);state=state[idx];param=param[idx]
    else:state=mean+np.sqrt(variance)*rng.standard_normal(count)
    for step in range(start+1,-6):
        a=coefficients[param];phi=phases[param]
        mu=a*state+.36*np.sin(OMEGA*(hour+step)+phi)
        state,ll=sample_truncated(mu,np.full(count,SIGMA**2),-1,rng)
        idx=resample(ll,rng);state=state[idx];param=param[idx]
    inv,h,h_inv,c_inv,hh,ch,cc=measurement_terms()
    v_post=SIGMA**2-cc
    for i,step in enumerate(range(-6,0)):
        a=coefficients[param];phi=phases[param]
        mu=a*state+.36*np.sin(OMEGA*(hour+step)+phi)
        y=history[i]
        loglike=-.5*(y@inv@y-2*mu*(y@h_inv)+mu*mu*hh)
        mean=mu+(y@c_inv)-mu*ch
        if age>=-step:
            sign=1 if age==-step else -1
            state,ll=sample_truncated(mean,np.full(count,v_post),sign,rng)
            loglike+=ll
        else:state=mean+np.sqrt(v_post)*rng.standard_normal(count)
        idx=resample(loglike,rng);state=state[idx];param=param[idx]
    a=coefficients[param];phi=phases[param]
    mu=a*state+.36*np.sin(OMEGA*hour+phi)
    # Rao-Blackwellize current state: integrate the current conditional negative
    # Gaussian exactly on the same negative grid, then average the parameter particles.
    weight=softmax(log_ndtr(-mu/SIGMA))
    survival=np.zeros(4)
    for first in range(0,count,512):
        ids=slice(first,first+512)
        mass=np.diff(ndtr((edges-mu[ids,None])/SIGMA),axis=-1)
        mass/=np.maximum(mass.sum(axis=-1,keepdims=True),1e-300)
        conditional=np.einsum('pb,pbh->ph',mass,table[param[ids],hour,:,:])
        survival+=np.einsum('p,ph->h',weight[ids],conditional)
    return np.clip(from_survival(survival[None,:])[0],0,1)


def select(data):
    groups=data[0];indices=[]
    for key in np.unique(groups):
        available=np.flatnonzero(groups==key)
        indices.extend(available[np.linspace(0,len(available)-1,4,dtype=int)])
    return np.asarray(indices)


def run():
    config=(9,40,96);lookup=create_lookup(config)
    dev,_,_=simulated(741250,40,True);prior=np.bincount(dev[1],minlength=5)/len(dev[1])
    report={'design':__doc__,'development':{'anchors':len(dev[1]),'priors':prior.tolist()},'tests':{}}
    for seed in (741251,741252):
        data,meta,previous=simulated(seed,40,True);idx=select(data)
        data=tuple(part[idx] for part in data);meta=meta[idx];previous=previous[idx]
        groups,y,base,cube=data
        truth,_,_=oracle_distributions(meta,previous,192)
        adf=observe(data,meta,config,lookup)['approx_O2']
        p={}
        for count in (4096,16384):
            p[str(count)]=np.stack([posterior_particles(b,h,lookup,count,seed*100000+count*1000+i) for i,(b,h) in enumerate(zip(base,cube[:,-6:,:]))])
        predictions={'ADF':adf,**p}
        metrics={name:evaluate(prob,y,prior,truth) for name,prob in predictions.items()}
        indices=bootstrap_indices(groups)
        comparisons={name:compare(adf,prob,y,groups,prior,indices) for name,prob in p.items()}
        differences={name:{'probability_mae':float(np.abs(a-b).mean()),
                           'expected_ba_delta':abs(metrics[a_name]['expected_ba_fixed_prior']-metrics[b_name]['expected_ba_fixed_prior']),
                           'expected_rps_delta':abs(metrics[a_name]['expected_rps']-metrics[b_name]['expected_rps'])}
                     for name,a,b,a_name,b_name in [('ADF_vs_high',adf,p['16384'],'ADF','16384'),('low_vs_high',p['4096'],p['16384'],'4096','16384')]}
        report['tests'][str(seed)]={'anchors':len(y),'chambers':len(np.unique(groups)),'classes':np.bincount(y,minlength=5).tolist(),
                                    'metrics':metrics,'comparisons':comparisons,'differences':differences}
        print(seed,len(y),differences,flush=True)
    report['agreement_criterion_met']=all(t['differences']['ADF_vs_high']['probability_mae']<.005 and t['differences']['ADF_vs_high']['expected_ba_delta']<.002 and t['differences']['ADF_vs_high']['expected_rps_delta']<.0005 for t in report['tests'].values())
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('.local/aeab9-particle-verification.json'))
    args=parser.parse_args()
    with threadpool_limits(limits=2):report=run()
    save_report(report,args.output)
    print('agreement_criterion_met',report['agreement_criterion_met'])


if __name__=='__main__':main()
