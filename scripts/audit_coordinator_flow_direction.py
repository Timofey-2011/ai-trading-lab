"""Reproduce the frozen hourly direction forecast using public trade-flow observations."""

import argparse
import json
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.audit_coordinator_losses import replay_archives
from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_calibrated_forecast import BASE, Comparison
from scripts.evaluate_coordinator_context_range_combination import intersect_plans
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_forecast_targets import collect_entries
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_range_combination import Comparison as RangeComparison
from scripts.evaluate_coordinator_regime_defense import evaluate
from scripts.evaluate_coordinator_research_hypotheses import load_flow
from scripts.evaluate_coordinator_similar_trades import train_neighbors
from scripts.evaluate_coordinator_trade_flow import FlowFeatures
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_defensive_90h_drawdown import summary
from scripts.evaluate_hybrid_synthetic_years import window_allocations
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_synthetic_year import YEAR, PAIRS
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, JOINT_TREND_MODE, NEIGHBORS_FILTER, REPORT

CUTOFF = 1735689600
LABEL = 'direction_1h'
COLUMNS = (0, 1, 2, 3, 4, 5, 13, 23)
MODES = ('asset', 'asset_and_flow')


def collect(windows, allocations, frozen, context, flow):
    rows = []
    ranges = RangeComparison()

    def capture(data, trend, breakout, first, last):
        cplans, rplans = {}, {}
        context.replays(data, trend, breakout, first, last, selected=(NEIGHBORS_FILTER,), capture_plans=cplans)
        ranges.replays(data, trend, breakout, first, last, selected=('both_veto',), capture_plans=rplans)
        trend_plan = intersect_plans(cplans[NEIGHBORS_FILTER][0], rplans['both_veto'][0])
        breakout_plan = cplans[NEIGHBORS_FILTER][1]
        start = len(rows)
        result = collect_entries(rows, data, trend_plan, breakout_plan, first, last, horizons=(1,))[BASE]
        new = rows[start:]
        if new:
            at = np.searchsorted(data[0].times, [r['utc'] for r in new]) - 1
            pairs = np.asarray([r['pair_index'] for r in new])
            sides = np.asarray([r['direction'] for r in new])
            for row, values in zip(new, flow(data, at, pairs, sides), strict=True):
                row['flow'] = values.tolist()
        return {'joint_trend': result}

    outcomes = evaluate(windows, allocations, frozen, band_transform=partial(exit_bands, settings=SETTINGS['adaptive_slow']),
                        exit_candidates=capture)['joint_trend']
    return rows, summary(outcomes, factor_field='hourly_factors')


def covered(rows):
    return [r for r in rows if LABEL in r['labels'] and 'flow' in r and np.isfinite(r['flow']).all()]


def features(rows, mode):
    base = np.asarray([r['features'] for r in rows])[:, COLUMNS]
    return base if mode == 'asset' else np.column_stack((base, [r['flow'] for r in rows]))


def fit(rows):
    models = {}
    for leg in ('trend', 'breakout'):
        fitting = rows if leg == 'trend' else [r for r in rows if r['leg'] == leg]
        y = np.asarray([r['labels'][LABEL][1] for r in fitting])
        models[leg] = {}
        for mode in MODES:
            classifier = LogisticRegression(max_iter=400)
            if 'alpha' in classifier.get_params():
                classifier.set_params(alpha=20.)
            else:
                classifier.set_params(C=.05)
            models[leg][mode] = make_pipeline(StandardScaler(), classifier).fit(features(fitting, mode), y)
    return models


def metrics(rows, models):
    result = {}
    for leg in ('trend', 'breakout'):
        items = [r for r in covered(rows) if r['leg'] == leg]
        y = np.asarray([r['labels'][LABEL][1] for r in items])
        scores = {}
        for mode, model in models[leg].items():
            p = model.predict_proba(features(items, mode))[:, 1]
            scores[mode] = {'accuracy': float(np.mean((p >= .5) == y)),
                            'balanced_accuracy': float(balanced_accuracy_score(y, p >= .5)),
                            'brier': float(np.mean((p - y)**2)), 'auc': float(roc_auc_score(y, p))}
        result[leg] = {'count': len(items), 'models': scores}
    return result


def portfolio_diagnostic(windows, allocations, frozen, previous_result):
    """Publish the parallel forecast evaluation without changing virtual fills."""
    flow = load_flow()
    if not any(flow.index.values()):
        return {'mode': 'virtual_trend_hourly_flow', 'status': 'unavailable'}
    trainer = partial(train_neighbors, neighbors=20, context=True)
    context = Comparison(pooled=True, reliability_gate=True, trainer=trainer)
    archive, control = collect(windows, allocations, frozen, context, flow)
    if not np.isclose(control['compounded_pct'], previous_result, atol=1e-8, rtol=0):
        raise ValueError('Historical forecast opportunities differ from the frozen reference.')
    development = [r for r in covered(archive) if r['utc'] < CUTOFF and r['labels'][LABEL][0] < CUTOFF]
    later = [r for r in covered(archive) if r['utc'] >= CUTOFF]
    if len(development) < 70 or any(len({r['labels'][LABEL][1] for r in part if r['leg'] == leg}) < 2
                                     for part in (development, later) for leg in ('trend', 'breakout')):
        return {'mode': 'virtual_trend_hourly_flow', 'status': 'unavailable'}
    report = {'mode': 'virtual_trend_hourly_flow', 'status': 'shadow',
              'archive_holdout': metrics(later, fit(development))}
    confirmed = Path('.local/coordinator-flow-direction-published-audit.json')
    if confirmed.is_file():
        saved = json.loads(confirmed.read_bytes())
        if saved.get('archive_holdout') == report['archive_holdout']:
            for group in ('virtual_group_1', 'virtual_group_2'):
                if group in saved:
                    report[group] = saved[group]
    return report


def source_blocks():
    result = []
    for contracts, years in replay_archives():
        times = np.asarray([bar['time'] for bar in contracts[PAIRS[0]]['trades']])
        for year, first_month, last_month in years:
            if year < 2025:
                continue
            first = int(datetime(year, first_month, 1, tzinfo=timezone.utc).timestamp())
            end = int(datetime(year + (last_month == 12), last_month % 12 + 1, 1, tzinfo=timezone.utc).timestamp())
            result.append((contracts, times, max(1, int(np.searchsorted(times, first))),
                           min(len(times), int(np.searchsorted(times, end)))))
    return result


def virtual_year(sources, flow, seed, days):
    rng = np.random.default_rng(seed)
    block = 24 * days
    pool = [(i, at) for i, (_, times, left, right) in enumerate(sources)
            for at in range(left, right - block + 1, 24) if times[at] % 86400 == 0]
    clock = int(datetime(YEAR, 1, 1, tzinfo=timezone.utc).timestamp()) - 45 * 86400
    end = int(datetime(YEAR + 1, 1, 1, tzinfo=timezone.utc).timestamp())
    remaining = (end - clock) // 3600 + 1
    output = {pair: {'trades': [], 'marks': [], 'funding': []} for pair in PAIRS}
    index = {pair: {} for pair in PAIRS}
    previous = dict(zip(PAIRS, (45000., 2500., 105.), strict=True))
    while remaining:
        source, at = pool[int(rng.integers(len(pool)))]
        contracts, times, _, _ = sources[source]
        count = min(block, remaining)
        start = int(times[at])
        for pair in PAIRS:
            record = contracts[pair]
            ratio = previous[pair] / record['trades'][at - 1]['close']
            for group in ('trades', 'marks'):
                for offset, bar in enumerate(record[group][at:at + count]):
                    stamp = clock + offset * 3600
                    new = {**bar, 'time': stamp, **{key: float(bar[key] * ratio) for key in ('open', 'high', 'low', 'close') if key in bar}}
                    output[pair][group].append(new)
                    if group == 'trades':
                        orig = flow.index[pair].get(start + offset * 3600)
                        if orig is not None:
                            close, quote, buy, transactions = orig
                            scale = new['close'] / close
                            index[pair][stamp] = [new['close'], quote * scale, buy * scale, transactions]
            for item in record['funding']:
                if start * 1000 <= item['time_ms'] < (start + count * 3600) * 1000:
                    output[pair]['funding'].append({**item, 'time_ms': clock * 1000 + item['time_ms'] - start * 1000,
                                                    'mark': float(item['mark'] * ratio)})
            previous[pair] = output[pair]['trades'][-1]['close']
        remaining -= count
        clock += count * 3600
    return output, FlowFeatures(index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--virtual', action='store_true', help='Repeat both groups of 18 archived-block scenarios.')
    args = parser.parse_args()
    published = json.loads(REPORT.read_bytes())
    rule = Rule(**json.loads(ORIGINAL.read_bytes())['winner']['rule'])
    trainer = partial(train_neighbors, neighbors=20, context=True)
    flow = load_flow()
    windows = list(historical_windows())
    allocations = published[ADAPTIVE_SHORT_MODE]['monthly']
    context = Comparison(pooled=True, reliability_gate=True, trainer=trainer)
    archive, control = collect(windows, allocations, rule, context, flow)
    if not np.isclose(control['compounded_pct'], published[JOINT_TREND_MODE]['full']['compounded_pct'], atol=1e-8, rtol=0):
        raise ValueError('Historical forecast opportunities differ from the frozen reference.')
    development = [r for r in covered(archive) if r['utc'] < CUTOFF and r['labels'][LABEL][0] < CUTOFF]
    later = [r for r in covered(archive) if r['utc'] >= CUTOFF]
    models = fit(development)
    report = {'mode': 'virtual_trend_hourly_flow', 'archive_holdout': metrics(later, models),
              'archive_coverage': {'entries': len(archive), 'covered': len(covered(archive))}}
    if args.virtual:
        limited = Comparison(pooled=True, reliability_gate=True, trainer=trainer)
        selected = [(w, a) for w, a in zip(windows, allocations, strict=True) if w[2] < '2025-01']
        collect([w for w, _ in selected], [a for _, a in selected], rule, limited, flow)
        sources = source_blocks()
        for group, seed_base in ((1, 1895101), (2, 1907101)):
            all_rows = []
            for days in (7, 14, 28):
                for seed in range(seed_base + days * 100, seed_base + days * 100 + 6):
                    contracts, virtual_flow = virtual_year(sources, flow, seed, days)
                    data = study_data(contracts)
                    volumes = np.asarray([[bar['volume'] for bar in c['trades']] for c in contracts.values()]).T
                    virtual_windows = [(data, volumes, *m) for m in periods(data[0], YEAR)]
                    trial = Comparison(limited.history, initial_audit=limited.audit, pooled=True, reliability_gate=True, trainer=trainer)
                    rows, _ = collect(virtual_windows, window_allocations(virtual_windows, rule), rule, trial, virtual_flow)
                    all_rows.extend(rows)
                print('completed', group, days, flush=True)
            report[f'virtual_group_{group}'] = metrics(all_rows, models)
    save_report(report, Path('.local/coordinator-flow-direction-published-audit.json'))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
