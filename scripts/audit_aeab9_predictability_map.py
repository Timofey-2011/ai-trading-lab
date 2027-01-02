"""AEAB-9.10 descriptive synthetic predictability map: 81 fixed cells.
Inertia .60/.75/.90, innovation scale .5/1/1.5, measurement noise 0/.12/.22,
measurement delay 0/1/2. Independent development and two test replicates of 20
chambers, 504 hours per chamber, for each inertia/innovation pair. Random phase
uniform on 24 hourly phases, calendar start chosen independently to eliminate
identity shortcut. Latent paths shared across noise/delay within a replicate;
noise stream separate. Same eligible anchors and six measurements, except the
explicit delay changes. O0 knows current state and phase, approximate O2 knows
cell's physical coefficients, phase hidden and uses six observations, age and
current sign, with the established Gaussian assumed-density approximation.
M1 is frozen cumulative soft model from AEAB-9.6, no refit across cells. For
zero noise the filter uses fixed .005 numerical regularization (not exact O2).
128 negative state cells [-14,0]; deterministic Gaussian survival; fixed prior
from separate development O0 per inertia/innovation pair. Observed BA, expected
BA/RPS, expected gap and 95% chamber-bootstrap interval; 1999 resamples. Report
all 81 cells separately with two replicates (descriptive, no multiple-testing
promotion). Atomic checkpoint after each cell; no test-based parameter choices.
Model and data confined to synthetic ventilation, no market conclusions.
"""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import log_ndtr, ndtr, softmax
from threadpoolctl import threadpool_limits

from scripts.audit_aeab9_first_stage import HORIZONS, SIGMA, from_survival, oracle_distributions
from scripts.audit_aeab9_observable_approximation import OMEGA, truncate
from scripts.audit_aeab9_soft_shift import features,fit_cumulative,predict,evaluate,simulated
from scripts.audit_nonfinancial_sensor_robustness import collect_site,summarize
from scripts.evaluate_walk_forward import save_report

INERTIAS=(.60,.75,.90)
SCALES=(.5,1.,1.5)
NOISES=(0.,.12,.22)
DELAYS=(0,1,2)
CHAMBERS=20
HOURS=504


def make_survival(a,innovation_scale,bins=128):
    edges=np.linspace(-14.,0.,bins+1);centers=(edges[:-1]+edges[1:])/2;edges[0]=-np.inf
    sigma=SIGMA*innovation_scale
    next_phase=(np.arange(24)+1)%24
    means=a*centers[None,:]+.36*np.sin(OMEGA*next_phase)[:,None]
    transition=np.diff(ndtr((edges-means[...,None])/sigma),axis=-1)
    survival=np.ones((24,bins));all_steps=[survival.copy()]
    for _ in range(12):
        survival=np.einsum('pij,pj->pi',transition,survival[next_phase]);all_steps.append(survival.copy())
    return edges,np.stack(all_steps,axis=-1),sigma


def generate(a,innovation_scale,seed):
    phase_rng=np.random.default_rng(seed+100000);innovations=np.random.default_rng(seed+200000)
    chambers=[]
    for group in range(CHAMBERS):
        phase=int(phase_rng.integers(24));day=int(phase_rng.integers(365*5))
        weather=innovations.normal(size=(HOURS,3));activity=innovations.normal(size=HOURS);state=np.zeros(HOURS)
        for hour in range(1,HOURS):
            state[hour]=a*state[hour-1]+innovation_scale*(.55*activity[hour]+.20*weather[hour,0])+.36*np.sin(OMEGA*(hour+phase))
        sensor=np.column_stack((state,activity,state+weather[:,1],activity-weather[:,0],weather))
        dates=(day*24+np.arange(HOURS))*3600
        rows=collect_site(dates,state,sensor,0,1,0.,train_end=int(dates[0]),test_start=int(dates[-1])+3600,local_offset_hours=0)
        indexes=np.array([(r[0]-dates[0])//3600 for r in rows],dtype=int)
        if len(rows):chambers.append((group,phase,state,sensor,indexes,np.array([r[1] for r in rows]),np.stack([r[2] for r in rows])))
    return chambers


def arrays(chambers,noise,delay,seed):
    rng=np.random.default_rng(seed+300000)
    groups=[];labels=[];base=[];history=[];state=[];phase=[]
    for group,phi,latent,sensors,idx,y,b in chambers:
        measured=sensors+rng.normal(0,noise,sensors.shape)
        window=idx[:,None]+np.arange(-5-delay,1-delay)[None,:]
        groups.append(np.full(len(idx),group));labels.append(y);base.append(b)
        history.append(measured[window]);state.append(latent[idx]);phase.append((idx+phi)%24)
    return tuple(np.concatenate(values) for values in (groups,labels,base,history,state,phase))


def true_oracle(state,phase,lookup,a):
    edges,survival,sigma=lookup
    next_phase=(phase+1)%24
    mean=a*state+.36*np.sin(OMEGA*next_phase)
    weights=np.diff(ndtr((edges-mean[:,None])/sigma),axis=-1)
    result=np.column_stack([np.einsum('ij,ij->i',weights,survival[next_phase,:,h-1]) for h in HORIZONS])
    return np.clip(from_survival(result),0,1)


def measurement_terms(innovation_scale,noise):
    h=np.array([[1,0,0,0,0],[0,1,0,0,0],[1,0,0,1,0],[0,1,-1,0,0],[0,0,1,0,0],[0,0,0,1,0],[0,0,0,0,1]],dtype=float)
    latent=np.array([[.55*innovation_scale,.20*innovation_scale,0,0],[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],dtype=float)
    factors=h@latent;direction=h[:,0]
    covariance=factors@factors.T+max(noise,.005)**2*np.eye(7)
    inv=np.linalg.inv(covariance);cross=latent[0]@factors.T
    return inv,inv@direction,inv@cross,float(direction@inv@direction),float(cross@inv@direction),float(cross@inv@cross)


def condition_sign(mean,var,logweight,age,step):
    for sign,mask in [(1,age==-step),(-1,age>-step)]:
        if mask.any():
            mean[mask],var[mask],ll=truncate(mean[mask],var[mask],sign);logweight[mask]+=ll


def filtered(base,history,a,innovation_scale,noise,delay):
    # Absolute calendar is intentionally excluded; random phase prior is independent.
    hour=np.rint((np.arctan2(base[:,2],base[:,3])%(2*np.pi))*24/(2*np.pi)).astype(int)%24
    age=base[:,0].astype(int);phase=OMEGA*np.arange(24)[None,:];sigma=SIGMA*innovation_scale
    first=-5-delay;start=np.minimum(first-1,-age)
    angle=OMEGA*(hour+start)[:,None]+phase
    mean=np.imag(.36*np.exp(1j*angle)/(1-a*np.exp(-1j*OMEGA)))
    var=np.full_like(mean,sigma**2/(1-a*a));logweight=np.zeros_like(mean)
    old=age>=-first+1
    if old.any():mean[old],var[old],logweight[old]=truncate(mean[old],var[old],1)
    for step in range(int(start.min())+1,first):
        keep=old&(start<step)
        if keep.any():
            mu=a*mean[keep]+.36*np.sin(OMEGA*(hour[keep]+step)[:,None]+phase);v=a*a*var[keep]+sigma**2
            mean[keep],var[keep],ll=truncate(mu,v,-1);logweight[keep]+=ll
    inv,h_inv,c_inv,hh,ch,cc=measurement_terms(innovation_scale,noise)
    for index,step in enumerate(range(first,1)):
        mu=a*mean+.36*np.sin(OMEGA*(hour+step)[:,None]+phase);g=a*a*var;var=g+sigma**2;mean=mu
        if index<6:
            y=history[:,index,:];denom=1+g*hh
            rh=(y@h_inv)[:,None]-mu*hh;rc=(y@c_inv)[:,None]-mu*ch
            r2=np.einsum('ni,ij,nj->n',y,inv,y)[:,None]-2*mu*(y@h_inv)[:,None]+mu*mu*hh
            logweight-=.5*(np.log(denom)+r2-g*rh*rh/denom)
            mean=mu+rc+g*(1-ch)*rh/denom;var=np.maximum(sigma**2-cc+g*(1-ch)**2/denom,1e-10)
        if step==0:logweight+=log_ndtr(-mean/np.sqrt(var))
        else:condition_sign(mean,var,logweight,age,step)
    return hour,mean,var,softmax(logweight,axis=1)


def observed_oracle(base,history,a,innovation_scale,noise,delay,lookup):
    edges,survival,_=lookup
    hours,means,variance,posterior=filtered(base,history,a,innovation_scale,noise,delay)
    output=[]
    for first in range(0,len(base),32):
        ids=slice(first,first+32)
        phase=(hours[ids,None]+np.arange(24)[None,:])%24
        table=survival[phase][:,:,:,HORIZONS]
        mass=np.diff(ndtr((edges-means[ids,...,None])/np.sqrt(variance[ids,...,None])),axis=-1)
        denom=mass.sum(axis=-1,keepdims=True)
        # If the negative conditional mass is extremely small, compute the
        # left-tail bin masses via log-CDF differences, not underflowed values.
        tiny=denom[...,0]<1e-280
        if tiny.any():
            z=(edges-means[ids][tiny,None])/np.sqrt(variance[ids][tiny,None])
            log=log_ndtr(z);relative=np.exp(log-log[:,-1,None]);mass[tiny]=np.diff(relative,axis=-1)
            denom=mass.sum(axis=-1,keepdims=True)
        mass/=np.maximum(denom,1e-300)
        predictions=np.einsum('npb,npbh->nph',mass,table)
        output.append(from_survival(np.einsum('np,nph->nh',posterior[ids],predictions)))
    p=np.concatenate(output)
    if np.min(p)<-1e-8 or not np.allclose(p.sum(axis=1),1) or not np.isfinite(p).all():raise ValueError('Bad synthetic map distribution')
    return np.clip(p,0,1)


def train_frozen():
    data,meta,previous=simulated(741220,40,False,(.60,.85))
    oracle,_,_=oracle_distributions(meta,previous,192)
    selected=np.sort(np.random.default_rng(741221).choice(len(data[1]),1637,replace=False))
    return fit_cumulative(features(data)[selected],np.cumsum(oracle[selected],axis=1)[:,:4])


def expected_utility(p,truth,prior):
    decision=(p/prior).argmax(axis=1)
    return truth[np.arange(len(truth)),decision]/prior[decision]/5


def interval(a,b,groups):
    keys=np.unique(groups);diff=np.array([(a-b)[groups==key].sum() for key in keys]);n=np.array([(groups==key).sum() for key in keys])
    draw=np.random.default_rng(741299).integers(len(keys),size=(1999,len(keys)))
    return {'gap':float((a-b).mean()),'interval_95':np.quantile(diff[draw].sum(axis=1)/n[draw].sum(axis=1),[.025,.975]).tolist()}


def run(output):
    model=train_frozen();report={'design':__doc__,'status':'partial','cells':{}}
    for ai,a in enumerate(INERTIAS):
        for si,scale in enumerate(SCALES):
            salt=(3*ai+si)*1000
            lookup=make_survival(a,scale)
            dev=generate(a,scale,741290+salt)
            _,_,_,_,state,phase=arrays(dev,.22,1,741290+salt)
            prior=true_oracle(state,phase,lookup,a).mean(axis=0)
            worlds={seed:generate(a,scale,seed+salt) for seed in (741291,741292)}
            for noise,delay in product(NOISES,DELAYS):
                cell=f'{a:.2f}/{scale:.1f}/{noise:.2f}/{delay}'
                report['cells'][cell]={'inertia':a,'innovation_scale':scale,'noise':noise,'delay':delay,'development_prior':prior.tolist(),'replicates':{}}
                for seed,chambers in worlds.items():
                    groups,y,base,h,state,phase=arrays(chambers,noise,delay,seed+salt)
                    truth=true_oracle(state,phase,lookup,a)
                    approximation=observed_oracle(base,h,a,scale,noise,delay,lookup)
                    frozen=predict(model,np.concatenate((base,summarize(h)),axis=1))
                    preds={'O0':truth,'approx_O2':approximation,'M1':frozen}
                    metrics={name:evaluate(p,y,prior,truth) for name,p in preds.items()}
                    utility={name:expected_utility(p,truth,prior) for name,p in preds.items()}
                    report['cells'][cell]['replicates'][str(seed)]={'anchors':len(y),'chambers':len(np.unique(groups)),
                        'classes':np.bincount(y,minlength=5).tolist(),'metrics':metrics,'gaps':{
                        'O0_minus_O2':interval(utility['O0'],utility['approx_O2'],groups),
                        'O2_minus_M1':interval(utility['approx_O2'],utility['M1'],groups)}}
                save_report(report,output)
            print('completed',a,scale,len(report['cells']),flush=True)
    report['status']='complete'
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('.local/aeab9-predictability-map.json'))
    args=parser.parse_args()
    with threadpool_limits(limits=2):report=run(args.output)
    save_report(report,args.output)
    print('cells',len(report['cells']))


if __name__=='__main__':main()
