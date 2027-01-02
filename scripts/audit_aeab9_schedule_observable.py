"""AEAB-9.3 exact-contract discrete-state synthetic observation audit.
Two fresh seeds 741281/741282, each 40 chambers; two anchors per chamber chosen
by fixed evenly spaced indices independent of outcomes. Dev 741280, 40 chambers,
for oracle class prior. The known, original artificial schedule uniquely decodes
hour and phase from the actual calendar features (verified earlier); use that
channel explicitly only in this educational evaluator, never hidden metadata.
Track scalar latent state, 12-step anchor cooldown and whether a previous high
has occurred from chamber start. Enforce known last-positive age, six available
observations, sign x_t<=0 and actual anchor eligibility at t. Integrate correlated
sensor likelihood and state transition exactly for a discrete Gaussian-cell
grid, uniform midpoint prior over inertia [.72,.91]. Compare grids 96 states/5
inertia nodes and 192/9, state range [-12,12], tails assigned to end cells, prior
stored float32 with normalized updates. O0 probabilities from independent
Gaussian-cell method. Primary purpose is closer approximation of the original
contract, not proof: require delta expected BA <0.2 pp, expected RPS <0.0005,
probability MAE <0.005 on both sets. Report all deviations, compare restricted
ADF on same anchors, group uncertainty and observed scores descriptively.
No financial data; calendar decoding is a synthetic information audit only.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

from scripts.audit_aeab9_calendar_identity import OFFSET, calendar, keys
from scripts.audit_aeab8_synthetic_ventilation import HOURS
from scripts.audit_aeab9_first_stage import HORIZONS, SIGMA, bootstrap_indices, from_survival, oracle_distributions
from scripts.audit_aeab9_observable_approximation import OMEGA, create_lookup, measurement_terms, observe
from scripts.audit_aeab9_soft_shift import compare, evaluate, simulated
from scripts.evaluate_walk_forward import save_report


def decode_times(base):
    all_hours=np.arange(OFFSET,OFFSET+40*HOURS)
    mapping=dict(zip(keys(calendar(all_hours)),all_hours-OFFSET))
    decoded=np.array([mapping.get(key,-1) for key in keys(base[:,2:6])])
    if np.any(decoded<0) or len(mapping)!=len(all_hours):raise ValueError('Synthetic calendar ambiguous')
    return decoded//HOURS,decoded%HOURS


def route(raw, sign=0):
    half=raw.shape[-1]//2
    out=np.zeros_like(raw)
    if sign<=0:
        out[:,0,0,:half]=raw[:,0,:2,:half].sum(axis=1)
        out[:,0,1:11,:half]=raw[:,0,2:,:half]
        out[:,1,0,:half]=raw[:,1,1,:half]
        out[:,1,1:11,:half]=raw[:,1,2:,:half]
        out[:,1,11,:half]=raw[:,1,0,:half]
    if sign>=0:
        positive=raw[:,:,:,half:].sum(axis=1)
        out[:,1,0,half:]=positive[:,:2,:].sum(axis=1)
        out[:,1,1:11,half:]=positive[:,2:,:]
    return out


def transition(centers,edges,a,forcing,noise=SIGMA):
    mean=a[:,None]*centers[None,:]+forcing
    return np.diff(ndtr((edges[None,None,:]-mean[:,:,None])/noise),axis=-1)


def advance(density,matrix,sign=0,likelihood=None):
    if likelihood is not None:density=density*likelihood[:,None,None,:]
    count,_,_,n=density.shape
    raw=np.matmul(density.reshape(count,24,n),matrix).reshape(density.shape)
    return route(raw,sign)


def prepare(phase,bins,parameter_count,max_time):
    edges=np.linspace(-12,12,bins+1)
    centers=(edges[:-1]+edges[1:])/2
    edges[0]=-np.inf;edges[-1]=np.inf
    a=.72+.19*(np.arange(parameter_count)+.5)/parameter_count
    forcing=.36*np.sin(OMEGA*np.arange(24)+phase)
    matrices=np.stack([transition(centers,edges,a,f) for f in forcing],axis=1)
    half=bins//2
    prior=np.empty((max_time+1,parameter_count,2,12,bins),dtype=np.float32)
    density=np.zeros((parameter_count,2,12,bins));density[:,0,8,half-1]=1/parameter_count
    prior[0]=density
    # First transition uses the exact zero initial state instead of a cell midpoint.
    raw=np.zeros_like(density)
    raw[:,0,8,:]=np.diff(ndtr((edges-forcing[1])/SIGMA))/parameter_count
    density=route(raw);prior[1]=density
    for hour in range(2,max_time+1):
        density=advance(density,matrices[:,hour%24]);prior[hour]=density
    survival=np.ones((parameter_count,24,half));next_phase=(np.arange(24)+1)%24
    future=[]
    for h in range(1,13):
        survival=np.einsum('apij,apj->api',matrices[:,next_phase,:half,:half],survival[:,next_phase])
        if h in HORIZONS:future.append(survival.copy())
    return a,edges,centers,forcing,matrices,prior,np.stack(future,axis=-1)


def measurement_update(y,centers,edges,a,forcing,terms):
    inv,h,h_inv,c_inv,hh,ch,cc=terms
    mean=a[:,None]*centers[None,:]+forcing
    loglike=-.5*(y@inv@y-2*mean*(y@h_inv)+mean*mean*hh)
    conditional=mean+(y@c_inv)-mean*ch
    matrix=np.diff(ndtr((edges[None,None,:]-conditional[:,:,None])/np.sqrt(SIGMA**2-cc)),axis=-1)
    likelihood=np.exp(loglike-loglike.max())
    return matrix,likelihood


def anchor_probability(base,history,t,prepared):
    a,edges,centers,forcing,matrices,prior,future=prepared
    age=int(base[0]);last_positive=t-age
    start=min(t-7,last_positive-1)
    if start<0:raise ValueError('Invalid anchor age')
    density=prior[start].astype(float)
    terms=measurement_terms()
    for hour in range(start+1,t):
        sign=1 if hour==last_positive else (-1 if hour>last_positive else 0)
        if hour>=t-6:
            y=history[hour-(t-6)]
            matrix,likelihood=measurement_update(y,centers,edges,a,forcing[hour%24],terms)
        else:matrix=matrices[:,hour%24];likelihood=None
        density=advance(density,matrix,sign,likelihood)
        total=density.sum()
        if total<=0:raise ValueError('Empty posterior')
        density/=total
    half=len(centers)//2
    # The current row is an anchor exactly when seen-high and cooldown zero
    # before processing it and x_t is nonpositive (no current measurement).
    current=np.einsum('ai,aij->aj',density[:,1,0,:],matrices[:,t%24,:,:half])
    current/=current.sum()
    survives=np.einsum('ai,aih->h',current,future[:,t%24])
    return np.clip(from_survival(survives[None,:])[0],0,1)


def compute(data,config):
    groups,y,base,cube=data
    decoded,clock=decode_times(base)
    out=np.empty((len(y),5))
    for phase in np.unique(decoded):
        indices=np.flatnonzero(decoded==phase)
        prepared=prepare(phase,*config,int(clock[indices].max()))
        for i in indices:out[i]=anchor_probability(base[i],cube[i,-6:,:],int(clock[i]),prepared)
    return out


def select(data):
    groups=data[0];indices=[]
    for key in np.unique(groups):
        available=np.flatnonzero(groups==key)
        indices.extend(available[np.linspace(0,len(available)-1,2,dtype=int)])
    return np.asarray(indices)


def run(output):
    dev,meta,previous=simulated(741280,40,True);p,_,_=oracle_distributions(meta,previous,192);prior=p.mean(axis=0)
    lookup=create_lookup((9,40,96))
    report={'design':__doc__,'development':{'anchors':len(dev[1]),'oracle_priors':prior.tolist()},'tests':{},'status':'partial'}
    for seed in (741281,741282):
        data,meta,previous=simulated(seed,40,True);idx=select(data)
        data=tuple(part[idx] for part in data);meta=meta[idx];previous=previous[idx]
        groups,y,base,cube=data
        truth,delayed,_=oracle_distributions(meta,previous,192)
        restricted=observe(data,meta,(9,40,96),lookup)['approx_O2']
        coarse=compute(data,(96,5));fine=compute(data,(192,9))
        predictions={'restricted_ADF':restricted,'schedule_O2_coarse':coarse,'schedule_O2_fine':fine,'O0':truth,'O1':delayed}
        metrics={name:evaluate(p,y,prior,truth) for name,p in predictions.items()}
        indices=bootstrap_indices(groups)
        delta={'probability_mae':float(np.abs(coarse-fine).mean()),
               'expected_ba_delta':abs(metrics['schedule_O2_coarse']['expected_ba_fixed_prior']-metrics['schedule_O2_fine']['expected_ba_fixed_prior']),
               'expected_rps_delta':abs(metrics['schedule_O2_coarse']['expected_rps']-metrics['schedule_O2_fine']['expected_rps'])}
        report['tests'][str(seed)]={'anchors':len(y),'chambers':len(np.unique(groups)),'classes':np.bincount(y,minlength=5).tolist(),
           'metrics':metrics,'grid_delta':delta,'comparison_restricted':compare(restricted,fine,y,groups,prior,indices)}
        save_report(report,output)
        print(seed,len(y),{n:(m['decision_ba'],m['expected_ba_fixed_prior']) for n,m in metrics.items()},delta,flush=True)
    report['agreement_criterion_met']=all(t['grid_delta']['probability_mae']<.005 and t['grid_delta']['expected_ba_delta']<.002 and t['grid_delta']['expected_rps_delta']<.0005 for t in report['tests'].values())
    report['status']='complete'
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('.local/aeab9-schedule-observable.json'))
    args=parser.parse_args()
    with threadpool_limits(limits=2):report=run(args.output)
    save_report(report,args.output)
    print('agreement_criterion_met',report['agreement_criterion_met'])


if __name__=='__main__':main()
