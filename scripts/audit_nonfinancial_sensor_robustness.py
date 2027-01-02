"""AEAB-7: preregistered robustness of informative measurements.

Chen (2017), UCI 501, DOI 10.24432/C5RK5G, CC BY 4.0. Twelve environmental
stations, hourly records. Educational target only: first observed PM2.5
crossing above its station-specific TRAIN median, not a health threshold.
Train 2013-03 through 2014-12, 2015 descriptive development, 2016 through
2017-02 final confirmation. Assume source hours Beijing local (UTC+8),
normalize UTC, use chronological splits. Current below-median state and
observed age, calendar and site are common controls. Predict five time bins
<=1/3/6/12/>12 hours from eligible anchors spaced >=12 h per site. Six past
sensor samples, latest sensor time one hour before anchor; delayed inputs
shifted three more hours. Exclude target PM2.5, related PM10 and wind category.
Natural sensor missingness preserved; require complete target history to
identify state age and fully observed future horizon, no cross-split windows.
Frozen HGB budget, equal training rows: clean full model vs robust model
trained with one randomly selected scenario per row (clean or four stresses).
Stress scenarios: remove pollutant group, remove weather group, independent
Gaussian noise 0.5 training IQR, three-hour delay. Add age/calendar/site and
group-only controls to quantify available information, no adaptive tuning.
Primary: >=5% decrease pooled RPS averaged across four stresses, four-week
paired moving-block bootstrap lower 95% >0, clean relative loss <=2%.
Require >=30 test weeks, >=500 positive anchors; calendar weeks group all
stations together. Report seasonal, per-stress and probability calibration
diagnostics separately. One confirmation run. Not a medical or financial task.
"""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from scripts.audit_nonfinancial_transition_distribution import probability_scores, CLASSES
from scripts.evaluate_walk_forward import save_report

ARCHIVE = Path('.local/airquality-501.zip')
POLLUTANTS = ('SO2','NO2','CO','O3')
WEATHER = ('TEMP','PRES','DEWP','RAIN','WSPM')
SENSORS = POLLUTANTS+WEATHER
HORIZONS = np.asarray((1,3,6,12))
HISTORY = 6
DELAY = 3
STRIDE = 12
TRAIN_END = int(pd.Timestamp('2015-01-01',tz='Asia/Shanghai').timestamp())
TEST_START = int(pd.Timestamp('2016-01-01',tz='Asia/Shanghai').timestamp())
SEED = 72715
SCENARIOS = ('clean','drop_pollutants','drop_weather','noise','delay')


def load_source():
    with ZipFile(ARCHIVE) as outer:
        nested = [name for name in outer.namelist() if name.lower().endswith('.zip')]
        source = ZipFile(BytesIO(outer.read(nested[0]))) if nested else outer
        names = sorted(name for name in source.namelist() if 'PRSA_Data_' in name and name.lower().endswith('.csv'))
        assert len(names)==12
        frames = []
        for name in names:
            with source.open(name) as stream:
                frame = pd.read_csv(stream,usecols=['year','month','day','hour','PM2.5','station',*SENSORS])
            # pandas may use microseconds by default; convert explicitly to seconds.
            dates = pd.to_datetime(frame[['year','month','day','hour']]).dt.tz_localize('Asia/Shanghai').dt.tz_convert('UTC').astype('datetime64[ns, UTC]').astype('int64').to_numpy()//10**9
            frames.append((str(frame['station'].iloc[0]),dates,frame['PM2.5'].to_numpy(dtype=float),frame[list(SENSORS)].to_numpy(dtype=float)))
        if nested:
            source.close()
    assert len({name for name,*_ in frames})==12
    return frames


def collect_site(dates,concentration,measurements,site_index,site_count,threshold,*,train_end=TRAIN_END,test_start=TEST_START,local_offset_hours=8):
    # Missing target values split runs, including when a transition is unknown.
    valid = np.isfinite(concentration)
    boundary = (np.diff(dates)!=3600)|~valid[:-1]|~valid[1:]
    for cutoff in (train_end,test_start):
        boundary |= (dates[:-1]<cutoff)&(dates[1:]>=cutoff)
    bounds = np.r_[0,np.flatnonzero(boundary)+1,len(dates)]
    rows = []
    for left,right in zip(bounds[:-1],bounds[1:]):
        if right-left <= HISTORY+DELAY+HORIZONS[-1] or not valid[left]:
            continue
        next_anchor = int(left)+HISTORY+DELAY
        previous_high = None
        for i in range(int(left),int(right)-int(HORIZONS[-1])):
            if concentration[i]>threshold:
                previous_high = i
                continue
            if i<next_anchor or previous_high is None:
                continue
            next_anchor = i+STRIDE
            elapsed = i-previous_high
            clock = (dates[i]+local_offset_hours*3600)%86400/86400
            annual = (dates[i]+local_offset_hours*3600)%(365.2425*86400)/(365.2425*86400)
            site = np.eye(site_count)[site_index]
            base = np.r_[elapsed,np.log1p(elapsed),np.sin(2*np.pi*clock),np.cos(2*np.pi*clock),np.sin(2*np.pi*annual),np.cos(2*np.pi*annual),site]
            past = measurements[i-HISTORY-DELAY:i].copy()
            events = np.flatnonzero(concentration[i+1:i+1+int(HORIZONS[-1])]>threshold)
            delay = int(events[0])+1 if len(events) else int(HORIZONS[-1])+1
            target = int(np.searchsorted(HORIZONS,delay,side='left'))
            rows.append((int(dates[i]),target,base,past))
    return rows


def summarize(history):
    latest = history[:,-1,:]
    earlier = history[:,:-1,:]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        mean = np.nanmean(earlier,axis=1)
        deviation = np.nanstd(earlier,axis=1)
    missing = np.mean(~np.isfinite(history),axis=1)
    return np.concatenate((latest,mean,deviation,missing),axis=1)


def transform(base,cube,scenario,scale,seed):
    if scenario=='delay':
        history = cube[:,:HISTORY,:].copy()
    else:
        history = cube[:,DELAY:,:].copy()
    if scenario=='drop_pollutants':
        history[:,:,:len(POLLUTANTS)] = np.nan
    elif scenario=='drop_weather':
        history[:,:,len(POLLUTANTS):] = np.nan
    elif scenario=='noise':
        history += np.random.default_rng(seed).normal(size=history.shape)*scale[None,None,:]*.5
    elif scenario not in ('clean','delay'):
        raise ValueError(scenario)
    return np.concatenate((base,summarize(history)),axis=1)


def fit(features,labels):
    model = HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=40,learning_rate=.08,l2_regularization=1.,random_state=SEED,early_stopping=False)
    model.fit(features,labels)
    assert tuple(model.classes_) == tuple(CLASSES)
    return model


def paired_relative_interval(weeks,full,robust):
    # All stations on a calendar week form one cluster; four adjacent weeks
    # are sampled together to retain temporal and cross-station dependence.
    f = np.asarray(full); r = np.asarray(robust)
    base = np.array([f[np.asarray(weeks)==week].mean() for week in sorted(set(weeks))])
    modified = np.array([r[np.asarray(weeks)==week].mean() for week in sorted(set(weeks))])
    rng = np.random.default_rng(SEED+1)
    starts = rng.integers(len(base),size=(9999,(len(base)+3)//4))
    indices = ((starts[:,:,None]+np.arange(4))%len(base)).reshape(9999,-1)[:,:len(base)]
    gain = 1-modified[indices].mean(1)/base[indices].mean(1)
    return {'relative_macro_gain':float(1-modified.mean()/base.mean()),'interval_95':np.quantile(gain,[.025,.975]).tolist(),'groups':len(base)}


def rps_rows(target,probability):
    cumulative = np.cumsum(probability,axis=1)[:,:4]
    observed = target[:,None] <= np.arange(4)
    return np.mean((cumulative-observed)**2,axis=1)


def main():
    frames = load_source()
    rows,thresholds = [],{}
    for i,(name,dates,concentration,measurements) in enumerate(frames):
        threshold = float(np.nanmedian(concentration[dates<TRAIN_END]))
        thresholds[name] = threshold
        rows.extend(collect_site(dates,concentration,measurements,i,len(frames),threshold))
    dates = np.array([row[0] for row in rows]); target = np.array([row[1] for row in rows]); base = np.stack([row[2] for row in rows]); cube = np.stack([row[3] for row in rows])
    train = dates<TRAIN_END; development = (dates>=TRAIN_END)&(dates<TEST_START); test = dates>=TEST_START
    scale = np.nanquantile(cube[train],.75,axis=(0,1))-np.nanquantile(cube[train],.25,axis=(0,1))
    scale = np.where(np.isfinite(scale)&(scale>0),scale,0.)
    train_scenarios = {name:transform(base[train],cube[train],name,scale,SEED+1) for name in SCENARIOS}
    assignment = np.random.default_rng(SEED+2).integers(len(SCENARIOS),size=train.sum())
    augmented = train_scenarios['clean'].copy()
    for i,name in enumerate(SCENARIOS):
        augmented[assignment==i] = train_scenarios[name][assignment==i]
    with threadpool_limits(limits=2):
        models = {'age':fit(base[train],target[train]),'full':fit(train_scenarios['clean'],target[train]),'robust':fit(augmented,target[train]),
                  'weather_only':fit(train_scenarios['drop_pollutants'],target[train]),'pollutants_only':fit(train_scenarios['drop_weather'],target[train])}
        development_clean = transform(base[development],cube[development],'clean',scale,SEED+3)
        dev = {m:probability_scores(target[development],models[m].predict_proba(development_clean)) for m in ('full','robust')}
        evaluation = {name:transform(base[test],cube[test],name,scale,SEED+4) for name in SCENARIOS}
        predictions = {scenario:{m:models[m].predict_proba(features) for m in ('full','robust')} for scenario,features in evaluation.items()}
        controls = {'age':models['age'].predict_proba(base[test]),'weather_only':models['weather_only'].predict_proba(evaluation['drop_pollutants']),
                    'pollutants_only':models['pollutants_only'].predict_proba(evaluation['drop_weather'])}
    target_test = target[test]
    pooled = {scenario:{m:probability_scores(target_test,p) for m,p in methods.items()} for scenario,methods in predictions.items()}
    control_scores = {m:probability_scores(target_test,p) for m,p in controls.items()}
    stressed = {m:np.mean([rps_rows(target_test,predictions[scenario][m]) for scenario in SCENARIOS[1:]],axis=0) for m in ('full','robust')}
    local_dates = pd.to_datetime(dates[test],unit='s',utc=True).tz_convert('Asia/Shanghai').tz_localize(None)
    weeks = np.asarray(local_dates.to_period('W-SUN').astype(str))
    interval = paired_relative_interval(weeks,stressed['full'],stressed['robust'])
    pooled_gain = 1-float(stressed['robust'].mean()/stressed['full'].mean())
    clean_loss = pooled['clean']['robust']['rps']/pooled['clean']['full']['rps']-1
    seasons = {name:{scenario:{m:probability_scores(target_test[mask],p[mask]) for m,p in methods.items()} for scenario,methods in predictions.items()} for name,months in [('DJF',(12,1,2)),('MAM',(3,4,5)),('JJA',(6,7,8)),('SON',(9,10,11))] if (mask:=np.isin(local_dates.month,months)).any()}
    counts = {name:{'anchors':int(mask.sum()),'classes':np.bincount(target[mask],minlength=5).tolist()} for name,mask in [('train',train),('development',development),('test',test)]}
    sufficient = interval['groups']>=30 and int((target_test<4).sum())>=500
    success = bool(sufficient and pooled_gain>=.05 and interval['interval_95'][0]>0 and clean_loss<=.02)
    report = {'design':__doc__,'source_sha256':sha256(ARCHIVE.read_bytes()).hexdigest(),'raw_rows':sum(len(f[1]) for f in frames),'thresholds':thresholds,
              'train_sensor_iqr':scale.tolist(),'counts':counts,'pooled':pooled,'controls':control_scores,'development':dev,'seasons':seasons,
              'stressed_rps':{m:float(values.mean()) for m,values in stressed.items()},'relative_stress_gain':pooled_gain,'relative_clean_loss':clean_loss,
              'comparison':interval,'sufficient':sufficient,'criterion_met':success}
    save_report(report,Path('.local/nonfinancial-sensor-robustness.json'))
    print('counts',counts,'weeks',interval['groups'],'sufficient',sufficient,flush=True)
    print('RPS', {scenario:{m:r['rps'] for m,r in values.items()} for scenario,values in pooled.items()},flush=True)
    print('controls', {m:r['rps'] for m,r in control_scores.items()},'relative stress gain',pooled_gain,'clean loss',clean_loss,'interval',interval,'success',success,flush=True)


if __name__ == '__main__':
    main()
