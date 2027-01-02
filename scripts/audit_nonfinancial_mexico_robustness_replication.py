"""AEAB-8: independent replication of AEAB-7 on public CDMX RAMA/REDMET.

Source: Secretaría del Medio Ambiente, public annual RAMA/REDMET workbooks,
2021–2025. FECHA/HORA 1–24, -99 missing per documentation; use interval-end
local standard UTC-6 as explicit assumption (timezone not specified there).
Exact same station key/hour join, no reconstruction or interpolation. Select
stations using training coverage only: PM25 >=60% in each 2021/22, all 7
predictor channels >=35% over training. Four shared pollutants plus TMP/RH/WSP
weather channels (different weather instrumentation from Beijing, no PM10).
Train 2021–22, 2023 descriptive development, 2024–25 closed test. Same AEAB-7
station TRAIN median PM25 crossing, horizons 1/3/6/12 hours, observed state age,
site/calendar, six safe past observations, 12 h anchor stride, four artificial
stresses and HGB parameters. Three equal-size training variants: ordinary,
one random stress or clean per row, ordinary bootstrap resample with N rows.
Exact same perturbations for all models on test. Require >=6 selected sites,
>=95 test weeks, >=500 positive anchors, complete year calendar grids and
>=50% target coverage each test year (no post-test station selection).
Primary: four-week paired bootstrap lower 95% bound stress gain >5% vs BOTH
controls, upper 95% bound clean loss <2% vs BOTH, positive pooled gain on each
of four stresses, maximum seasonal clean loss <=4% vs BOTH. Close practical
transfer if upper stress bound below 5% or reliable clean loss >2%; otherwise
uncertain if criterion unmet. One opening. Source data local only, no medical
threshold or individual exposure/financial decisions.
"""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import re
import warnings

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.audit_nonfinancial_sensor_robustness import (
    SCENARIOS, SEED, collect_site, fit, paired_relative_interval, rps_rows, transform,
)
from scripts.audit_nonfinancial_transition_distribution import probability_scores
from scripts.evaluate_walk_forward import save_report

YEARS = tuple(range(2021,2026))
POLLUTANTS = ('SO2','NO2','CO','O3')
WEATHER = ('TMP','RH','WSP')
SENSORS = POLLUTANTS+WEATHER
TARGET = 'PM25'
OFFSET = 6*3600
# The last hour of each source year is labeled December 31/hour 24.
def year_origin(year):
    return int(pd.Timestamp(f'{year}-01-01',tz='UTC').timestamp())+OFFSET+3600


TRAIN_END = year_origin(2023)
TEST_START = year_origin(2024)
METHODS = ('ordinary','robust','resampled')


def parse_workbook(raw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        frame = pd.read_excel(BytesIO(raw),engine='xlrd')
    frame.columns = [str(column).strip().upper() for column in frame.columns]
    if not {'FECHA','HORA'} <= set(frame.columns):
        raise ValueError(f'Unexpected workbook header: {list(frame.columns)[:4]}')
    date_values = frame['FECHA']
    dates = pd.to_datetime(date_values,errors='coerce',format='mixed',dayfirst=True)
    hours = pd.to_numeric(frame['HORA'],errors='coerce')
    valid = dates.notna()&hours.between(1,24)&(hours%1==0)
    # Explicit nanosecond conversion, then local standard time -> UTC seconds.
    epoch = dates[valid].dt.normalize().astype('datetime64[ns]').astype('int64').to_numpy()//10**9+hours[valid].to_numpy(dtype=np.int64)*3600+OFFSET
    stations = [column for column in frame.columns if re.fullmatch('[A-Z]{3,4}',column) and column not in ('FECHA','HORA')]
    result = frame.loc[valid,stations].apply(pd.to_numeric,errors='coerce').replace(-99,np.nan)
    result.index = epoch
    duplicates = result.index.duplicated(keep=False)
    counts = {'rows':len(frame),'invalid_clock_rows':int((~valid).sum()),'duplicate_clock_rows':int(duplicates.sum()),'station_columns':len(stations)}
    return result.loc[~duplicates].sort_index(),counts


def read_network():
    matrices,manifest = {},{}
    for year in YEARS:
        grid = pd.Index(np.arange(year_origin(year),year_origin(year+1),3600),name='timestamp')
        channels = {}
        for network,fields in [('RAMA',(TARGET,*POLLUTANTS)),('REDMET',WEATHER)]:
            path = Path(f'.local/mexico-{year%100:02d}{network}.zip')
            manifest[path.name] = {'sha256':sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size,
                    'url':f'https://www.aire.cdmx.gob.mx/descargas/Opendata/Bases_publicas/{network}/{path.name.removeprefix("mexico-")}', 'files':{}}
            with ZipFile(path) as archive:
                for field in fields:
                    name = f'{year}{field}.xls'
                    data,counts = parse_workbook(archive.read(name))
                    counts['on_grid_rows'] = int(data.index.isin(grid).sum())
                    manifest[path.name]['files'][field] = counts
                    channels[field] = data.reindex(grid)
        matrices[year] = channels
        print('parsed',year,flush=True)
    return matrices,manifest


def coverage_audit(matrices):
    train_sites = set.intersection(*(set(matrices[year][field].columns) for year in YEARS[:2] for field in (TARGET,*SENSORS)))
    coverage = {}
    for station in sorted(train_sites):
        coverage[station] = {str(year):{field:float(frame[station].notna().mean()) if station in frame else 0. for field,frame in matrices[year].items()} for year in YEARS}
    selected = [site for site,data in coverage.items() if all(data[str(year)][TARGET]>=.60 for year in YEARS[:2]) and all(np.mean([data[str(year)][field] for year in YEARS[:2]])>=.35 for field in SENSORS)]
    year_summary = {str(year):{'hours':len(matrices[year][TARGET]),'mean_target_coverage':float(np.mean([coverage[site][str(year)][TARGET] for site in selected])) if selected else 0.} for year in YEARS}
    return selected,coverage,year_summary


def collect_all(matrices,stations):
    rows=[]; thresholds={}
    for index,site in enumerate(stations):
        dates = np.concatenate([matrices[year][TARGET].index.to_numpy() for year in YEARS])
        concentration = np.concatenate([matrices[year][TARGET].reindex(columns=[site]).to_numpy()[:,0] for year in YEARS])
        measurements = np.concatenate([np.column_stack([matrices[year][field].reindex(columns=[site]).to_numpy()[:,0] for field in SENSORS]) for year in YEARS])
        threshold = float(np.nanmedian(concentration[dates<TRAIN_END]))
        thresholds[site] = threshold
        site_rows = collect_site(dates,concentration,measurements,index,len(stations),threshold,train_end=TRAIN_END,test_start=TEST_START,local_offset_hours=-6)
        rows.extend(site_rows)
        print(site,len(site_rows),'eligible anchors',flush=True)
    return rows,thresholds


def run_models(rows):
    dates=np.asarray([r[0] for r in rows]); target=np.asarray([r[1] for r in rows]); base=np.stack([r[2] for r in rows]); cube=np.stack([r[3] for r in rows])
    train=dates<TRAIN_END; development=(dates>=TRAIN_END)&(dates<TEST_START); test=dates>=TEST_START
    scale=np.nanquantile(cube[train],.75,axis=(0,1))-np.nanquantile(cube[train],.25,axis=(0,1))
    scale=np.where(np.isfinite(scale)&(scale>0),scale,0.)
    training={name:transform(base[train],cube[train],name,scale,SEED+1) for name in SCENARIOS}
    assignment=np.random.default_rng(SEED+2).integers(len(SCENARIOS),size=train.sum())
    augmented=training['clean'].copy()
    for i,name in enumerate(SCENARIOS):
        augmented[assignment==i]=training[name][assignment==i]
    resample=np.random.default_rng(SEED+10).integers(train.sum(),size=train.sum())
    with threadpool_limits(limits=2):
        models={'ordinary':fit(training['clean'],target[train]),'robust':fit(augmented,target[train]),'resampled':fit(training['clean'][resample],target[train][resample])}
        dev_x=transform(base[development],cube[development],'clean',scale,SEED+3)
        dev={name:probability_scores(target[development],model.predict_proba(dev_x)) for name,model in models.items()}
        evaluation={name:transform(base[test],cube[test],name,scale,SEED+4) for name in SCENARIOS}
        predictions={scenario:{name:model.predict_proba(values) for name,model in models.items()} for scenario,values in evaluation.items()}
    y=target[test]
    local=pd.to_datetime(dates[test]-OFFSET,unit='s')
    weeks=np.asarray(local.to_period('W-SUN').astype(str))
    pooled={scenario:{name:probability_scores(y,p) for name,p in methods.items()} for scenario,methods in predictions.items()}
    stressed={name:np.mean([rps_rows(y,predictions[scenario][name]) for scenario in SCENARIOS[1:]],axis=0) for name in METHODS}
    clean={name:rps_rows(y,predictions['clean'][name]) for name in METHODS}
    comparisons={}
    for name in ('ordinary','resampled'):
        stress=paired_relative_interval(weeks,stressed[name],stressed['robust'])
        clean_gain=paired_relative_interval(weeks,clean[name],clean['robust'])
        comparisons[name]={'stress':stress,'clean_loss_interval_95':[-clean_gain['interval_95'][1],-clean_gain['interval_95'][0]],
                           'pooled_stress_gain':float(1-stressed['robust'].mean()/stressed[name].mean()),'pooled_clean_loss':float(clean['robust'].mean()/clean[name].mean()-1)}
    seasons={season:{scenario:{name:probability_scores(y[mask],p[mask]) for name,p in methods.items()} for scenario,methods in predictions.items()} for season,months in [('DJF',(12,1,2)),('MAM',(3,4,5)),('JJA',(6,7,8)),('SON',(9,10,11))] if (mask:=np.isin(local.month,months)).any()}
    seasonal_loss=max(scores['clean']['robust']['rps']/scores['clean'][name]['rps']-1 for scores in seasons.values() for name in ('ordinary','resampled'))
    all_stresses=all(pooled[scenario]['robust']['rps']<pooled[scenario][name]['rps'] for scenario in SCENARIOS[1:] for name in ('ordinary','resampled'))
    counts={name:{'anchors':int(mask.sum()),'classes':np.bincount(target[mask],minlength=5).tolist()} for name,mask in [('train',train),('development',development),('test',test)]}
    sufficient=len(set(weeks))>=95 and int((y<4).sum())>=500
    success=bool(sufficient and all_stresses and seasonal_loss<=.04 and all(row['stress']['interval_95'][0]>.05 and row['clean_loss_interval_95'][1]<.02 for row in comparisons.values()))
    close=any(row['stress']['interval_95'][1]<.05 or row['clean_loss_interval_95'][0]>.02 for row in comparisons.values())
    return {'counts':counts,'pooled':pooled,'development':dev,'seasons':seasons,'comparisons':comparisons,'max_seasonal_clean_loss':float(seasonal_loss),'all_stresses_positive':all_stresses,'sufficient':sufficient,'criterion_met':success,'decision':'Replicated' if success else ('Close practical-transfer hypothesis' if sufficient and close else 'Inconclusive or failed criterion')}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-only',action='store_true')
    args=parser.parse_args()
    matrices,manifest=read_network()
    sites,coverage,summary=coverage_audit(matrices)
    sufficient=len(sites)>=6 and all(summary[str(year)]['mean_target_coverage']>=.5 for year in YEARS[3:])
    report={'design':__doc__,'source_manifest':manifest,'selected_stations':sites,'coverage':coverage,'year_summary':summary,'network_sufficient':sufficient}
    save_report(report,Path('.local/nonfinancial-mexico-coverage-audit.json'))
    print('station selection',sites,'coverage',summary,'sufficient',sufficient,flush=True)
    if args.audit_only:
        return
    if not sufficient:
        report.update({'criterion_met':False,'decision':'Insufficient network coverage; no models evaluated'})
    else:
        rows,thresholds=collect_all(matrices,sites)
        report['training_medians']=thresholds
        report.update(run_models(rows))
    save_report(report,Path('.local/nonfinancial-mexico-robustness-replication.json'))
    print('decision',report['decision'],flush=True)
    if 'pooled' in report:
        print('counts',report['counts'],'RPS',{scenario:{m:s['rps'] for m,s in values.items()} for scenario,values in report['pooled'].items()},flush=True)
        print('comparisons',report['comparisons'],'seasonal worst',report['max_seasonal_clean_loss'],'success',report['criterion_met'],flush=True)


if __name__ == '__main__':
    main()
