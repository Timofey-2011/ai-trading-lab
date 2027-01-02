"""AEAB-9.3/9.5 exploratory synthetic observable-state approximation.
Fresh 40-chamber development 741230 and 40+40 held-out 741231/741232, fixed
ventilation generator. Approximate O2 with an assumed-density Gaussian filter,
known synthetic mechanism, correlated measurement/innovation covariance, six
past readings, time of day, age and current negative sign. No chamber identity,
absolute timestamp, true state/inertia/phase or test labels in regular inference.
Parameter prior U(.72,.91) and uniform over the generator's 40 phase values,
known in the educational mechanism, not fitted on test. Approximate stationary
initial state and conditioning on known last positive sign, ignore exact anchor
cadence; earlier age signs use moment matching. Therefore this is a feasible
approximation for a restricted observation contract, not a Bayes ceiling.
Predefined coarse 5 inertia nodes/20 phase nodes/64 state cells, fine 9/40/96.
Compare two resolutions, O0/O1 calculated by prior exact method, and parameter
ablation with nearest true inertia or exact phase given only to diagnostic
branches. Primary descriptive observable expected BA and RPS; stability cutoff
0.2 pp BA/0.0005 RPS/0.005 mean absolute probability difference. Declare a
parameter disclosure material only with observed BA gain >=1 pp or RPS gain
>=2% and positive paired interval on both sets. No claim exact O2 or financial
transfer, independent numerical particle verification remains deferred.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import log_ndtr, ndtr, softmax
from threadpoolctl import threadpool_limits

from scripts.audit_aeab9_first_stage import (
    HORIZONS, SIGMA, bootstrap_indices, cell_weights, expected_rps, from_survival,
    oracle_distributions, theoretical_ba,
)
from scripts.audit_aeab9_soft_shift import compare, evaluate, simulated
from scripts.evaluate_walk_forward import save_report

OMEGA=2*np.pi/24


def measurement_terms():
    # Latent vector [x, A, W0, W1, W2]. State innovation shares A and W0.
    h=np.array([[1,0,0,0,0],[0,1,0,0,0],[1,0,0,1,0],[0,1,-1,0,0],
                [0,0,1,0,0],[0,0,0,1,0],[0,0,0,0,1]],dtype=float)
    latent=np.array([[.55,.20,0,0],[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],dtype=float)
    factors=h@latent; direction=h[:,0]
    inv=np.linalg.inv(factors@factors.T+.22**2*np.eye(7))
    cross=latent[0]@factors.T
    return inv,direction,inv@direction,inv@cross,float(direction@inv@direction),float(cross@inv@direction),float(cross@inv@cross)


def truncate(mean,var,sign):
    sd=np.sqrt(np.maximum(var,1e-10))
    z=sign*mean/sd
    log_probability=log_ndtr(z)
    ratio=np.exp(-.5*z*z-.5*np.log(2*np.pi)-log_probability)
    return mean+sign*sd*ratio,np.maximum(var*(1-z*ratio-ratio*ratio),1e-10),log_probability


def filtered_parameters(base,history,coefficients,phases):
    hours=np.rint((np.arctan2(base[:,2],base[:,3])%(2*np.pi))*24/(2*np.pi)).astype(int)%24
    age=base[:,0].astype(int)
    a=coefficients[None,:]; phi=phases[None,:]
    start=np.minimum(-7,-age)
    angle=OMEGA*(hours+start)[:,None]+phi
    mean=np.imag(.36*np.exp(1j*angle)/(1-a*np.exp(-1j*OMEGA)))
    var=np.broadcast_to(SIGMA**2/(1-a*a),mean.shape).copy()
    logweight=np.zeros_like(mean)
    old=age>=7
    if old.any():
        mean[old],var[old],logweight[old]=truncate(mean[old],var[old],1)
    for step in range(int(start.min())+1,-6):
        keep=old&(start<step)
        if keep.any():
            mu=a*mean[keep]+.36*np.sin(OMEGA*(hours[keep]+step)[:,None]+phi)
            v=a*a*var[keep]+SIGMA**2
            mean[keep],var[keep],ll=truncate(mu,v,-1)
            logweight[keep]+=ll
    inv,h,h_inv,c_inv,hh,ch,cc=measurement_terms()
    for index,step in enumerate(range(-6,0)):
        y=history[:,index,:]
        mu=a*mean+.36*np.sin(OMEGA*(hours+step)[:,None]+phi)
        g=a*a*var
        denom=1+g*hh
        rh=(y@h_inv)[:,None]-mu*hh
        rc=(y@c_inv)[:,None]-mu*ch
        r2=np.einsum('ni,ij,nj->n',y,inv,y)[:,None]-2*mu*(y@h_inv)[:,None]+mu*mu*hh
        logweight-=.5*(np.log(denom)+r2-g*rh*rh/denom)
        mean=mu+rc+g*(1-ch)*rh/denom
        var=SIGMA**2-cc+g*(1-ch)**2/denom
        for sign,mask in [(1,age==-step),(-1,age>-step)]:
            if mask.any():
                mean[mask],var[mask],ll=truncate(mean[mask],var[mask],sign)
                logweight[mask]+=ll
    mean=a*mean+.36*np.sin(OMEGA*hours[:,None]+phi)
    var=a*a*var+SIGMA**2
    logweight+=log_ndtr(-mean/np.sqrt(var))
    return hours,mean,var,softmax(logweight,axis=1)


def make_table(coefficients,phases,bins):
    edges=np.linspace(-12.,0.,bins+1)
    centers=(edges[:-1]+edges[1:])/2
    edges[0]=-np.inf
    matrix=np.empty((len(coefficients),24,bins,4))
    next_hour=(np.arange(24)+1)%24
    for k,(a,phi) in enumerate(zip(coefficients,phases)):
        forcing=.36*np.sin(OMEGA*next_hour+phi)
        transition=cell_weights(a*centers[None,:]+forcing[:,None],edges)
        survival=np.ones((24,bins))
        out=[]
        for h in range(1,13):
            survival=np.einsum('pij,pj->pi',transition,survival[next_hour])
            if h in HORIZONS:out.append(survival.copy())
        matrix[k]=np.stack(out,axis=-1)
    return edges,matrix


def observe(data, meta, config, lookup):
    _,_,base,cube=data
    a_grid,phi_grid,coefficients,phases,edges,table=lookup
    hours,means,variance,posterior=filtered_parameters(base,cube[:,-6:,:],coefficients,phases)
    outputs={k:[] for k in ('approx_O2','known_inertia','known_phase','known_both')}
    for start in range(0,len(base),32):
        ids=slice(start,start+32)
        means_part=means[ids]; variance_part=variance[ids]
        weights=np.diff(ndtr((edges-means_part[...,None])/np.sqrt(variance_part[...,None])),axis=-1)
        weights/=np.maximum(weights.sum(axis=-1,keepdims=True),1e-300)
        survival=np.einsum('npb,npbh->nph',weights,table[:,hours[ids],:,:].transpose(1,0,2,3))
        # Oracle metadata is used only for the explicit parameter-disclosure counterfactuals.
        nearest=a_grid[np.abs(meta[ids,1,None]-a_grid[None,:]).argmin(axis=1)]
        phase_distance=np.abs(np.angle(np.exp(1j*(meta[ids,3,None]-phi_grid[None,:]))))
        closest=phi_grid[phase_distance.argmin(axis=1)]
        a_mask=coefficients[None,:]==nearest[:,None]
        phi_mask=phases[None,:]==closest[:,None]
        for name,mask in [('approx_O2',np.ones_like(a_mask)),('known_inertia',a_mask),('known_phase',phi_mask),('known_both',a_mask&phi_mask)]:
            post=posterior[ids]*mask
            post/=np.maximum(post.sum(axis=1,keepdims=True),1e-300)
            result=from_survival(np.einsum('np,nph->nh',post,survival))
            if result.min()<-1e-9 or not np.allclose(result.sum(axis=1),1):raise ValueError('Invalid posterior forecast')
            outputs[name].append(np.clip(result,0,1))
    return {name:np.concatenate(parts) for name,parts in outputs.items()}


def create_lookup(config):
    a_count,phi_count,bins=config
    a_grid=.72+.19*(np.arange(a_count)+.5)/a_count
    phi_grid=np.arange(0,40,40//phi_count,dtype=float)
    coefficients=np.repeat(a_grid,len(phi_grid)); phases=np.tile(phi_grid,len(a_grid))
    edges,table=make_table(coefficients,phases,bins)
    return a_grid,phi_grid,coefficients,phases,edges,table


def run():
    coarse=(5,20,64); fine=(9,40,96)
    lookups={str(conf):create_lookup(conf) for conf in (coarse,fine)}
    dev,_,_=simulated(741230,40,True)
    prior=np.bincount(dev[1],minlength=5)/len(dev[1])
    report={'design':__doc__,'development':{'anchors':len(dev[1]),'priors':prior.tolist()},'test':{}}
    for seed in (741231,741232):
        data,meta,previous=simulated(seed,40,True)
        groups,y,_,_=data
        truth,o1,_=oracle_distributions(meta,previous,192)
        low=observe(data,meta,coarse,lookups[str(coarse)])
        high=observe(data,meta,fine,lookups[str(fine)])
        allp={**high,'O0':truth,'O1':o1}
        metrics={name:evaluate(p,y,prior,truth) for name,p in allp.items()}
        indices=bootstrap_indices(groups)
        comparisons={name:compare(high['approx_O2'],p,y,groups,prior,indices) for name,p in high.items() if name!='approx_O2'}
        approximate=high['approx_O2']; lower=low['approx_O2']
        # Compare probability calibration and utility on identical rows, never selecting using labels.
        stability={'mean_absolute_probability_difference':float(np.abs(approximate-lower).mean()),
                   'expected_rps_delta':abs(expected_rps(approximate,truth)-expected_rps(lower,truth)),
                   'expected_ba_delta':abs(evaluate(approximate,y,prior,truth)['expected_ba_fixed_prior']-evaluate(lower,y,prior,truth)['expected_ba_fixed_prior'])}
        row={'anchors':len(y),'chambers':len(np.unique(groups)), 'classes':np.bincount(y,minlength=5).tolist(),
             'metrics':metrics,'comparisons':comparisons,'stability':stability}
        report['test'][str(seed)]=row
        print(seed,len(y),{n:(m['decision_ba'],m['rps']) for n,m in metrics.items()},stability,flush=True)
    for name in ('known_inertia','known_phase','known_both'):
        rows=[t['comparisons'][name] for t in report['test'].values()]
        report[name+'_rps_material']=all(r['relative_rps_gain']>=.02 and r['rps_interval_95'][0]>0 for r in rows)
        report[name+'_ba_material']=all(r['ba_gain']>=.01 and r['ba_interval_95'][0]>0 for r in rows)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('.local/aeab9-observable-approximation.json'))
    args=parser.parse_args()
    with threadpool_limits(limits=2):report=run()
    save_report(report,args.output)
    print({k:v for k,v in report.items() if isinstance(v,bool)})


if __name__=='__main__':main()
