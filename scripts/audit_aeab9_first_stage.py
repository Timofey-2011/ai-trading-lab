"""AEAB-9.1/9.2: preregistered first-stage educational ventilation diagnostics.
Frozen generator, ordinary/robust HGB and feature transform (train 741101).
Separate shifted development 741200, 40 chambers; two sealed independent tests
741201/741202, 40 each. No test labels used to choose class rule or temperature.
On clean observations compare raw/temperature-scaled probabilities with argmax
or inverse frequencies (from development labels). 9.1 primary robust adjusted
raw vs raw argmax, observed balanced accuracy paired chamber bootstrap: gain
>=1 pp and lower 95% bound >0 on each test to adopt; upper bound <1 pp both
closes. Other rules exploratory; RPS/log loss separate.
9.2 O1 observes noiseless x(t-1), inertia, phase and current sign, not x(t).
Given these and causal anchor selection, x(t) is a normal innovation truncated
at zero; integrate the full distribution. O0 observes true current state.
Compute survival by Gaussian cell integration at 192 and 384 bins over [-12,0],
absorbing above zero; use fixed deterministic grid, and compare O0 with
independent Monte Carlo on first 100 anchors. Report theoretical plug-in expected
BA for each oracle using its average conditional class probabilities as priors,
with chamber bootstrap recomputing priors (no realized labels in theoretical
calculation). Also report actual decisions using frozen dev expected O0 priors.
One-sided 95% upper O1 bound plus absolute 192/384 difference <44% on both tests
closes 44% under old delayed contract; require grid delta <0.2 pp, mean RPS
delta <0.0005, MC mean absolute probability error <0.005. Otherwise inconclusive.
Separate O0-O1 difference, no claim O2 yet. Nonfinancial synthetic study only.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ndtr, softmax
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from scripts.audit_aeab8_synthetic_ventilation import HOURS, TRAIN_SEED, episodes, scores
from scripts.audit_aeab8_synthetic_oracle import probabilities
from scripts.audit_nonfinancial_sensor_robustness import SCENARIOS, SEED, fit, transform
from scripts.evaluate_walk_forward import save_report

DEV_SEED = 741200
TEST_SEEDS = (741201, 741202)
SIGMA = np.hypot(.55, .20)
HORIZONS = (1, 3, 6, 12)


def cell_weights(mean, edges):
    return np.diff(ndtr((edges - np.asarray(mean)[..., None]) / SIGMA), axis=-1)


def from_survival(survival):
    return np.column_stack((1 - survival[:, 0], -np.diff(survival, axis=1), survival[:, -1]))


def oracle_distributions(meta, previous, bins):
    edges = np.linspace(-12., 0., bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    edges[0] = -np.inf
    o0 = np.zeros((len(meta), 5))
    o1 = np.zeros_like(o0)
    max_tail = 0.
    for chamber in np.unique(meta[:, 3]):
        mask = meta[:, 3] == chamber
        rows = meta[mask]
        a = rows[0, 1]
        phase = rows[:, 2].astype(int) % 24
        forcing = .36 * np.sin(2 * np.pi * np.arange(24) / 24 + chamber)
        next_phase = (np.arange(24) + 1) % 24
        transition = cell_weights(a * centers[None, :] + forcing[next_phase, None], edges)
        current_weights = cell_weights(a * previous[mask] + forcing[phase], edges)
        current_weights /= current_weights.sum(axis=1, keepdims=True)
        future_weights = cell_weights(a * rows[:, 0] + forcing[(phase + 1) % 24], edges)
        max_tail = max(max_tail, float(current_weights[:, 0].max()), float(future_weights[:, 0].max()))
        survival = np.ones((24, bins))
        exact = []
        delayed = []
        for h in range(1, 13):
            if h in HORIZONS:
                exact.append(np.einsum('ij,ij->i', future_weights, survival[(phase + 1) % 24]))
            survival = np.einsum('pij,pj->pi', transition, survival[next_phase])
            if h in HORIZONS:
                delayed.append(np.einsum('ij,ij->i', current_weights, survival[phase]))
        o0[mask] = from_survival(np.column_stack(exact))
        o1[mask] = from_survival(np.column_stack(delayed))
    for matrix in (o0, o1):
        if matrix.min() < -1e-10 or not np.allclose(matrix.sum(axis=1), 1):
            raise ValueError('Invalid oracle distribution')
    return np.clip(o0, 0, 1), np.clip(o1, 0, 1), max_tail


def temperature(p, value):
    return softmax(np.log(np.clip(p, 1e-15, 1)) / value, axis=1)


def train_models():
    _, y, base, cube = episodes(TRAIN_SEED, 40, False, 0)
    scale = np.quantile(cube, .75, axis=(0, 1)) - np.quantile(cube, .25, axis=(0, 1))
    features = {s: transform(base, cube, s, scale, SEED + 1) for s in SCENARIOS}
    assignment = np.random.default_rng(SEED + 2).integers(len(SCENARIOS), size=len(y))
    augmented = features['clean'].copy()
    for index, scenario in enumerate(SCENARIOS):
        augmented[assignment == index] = features[scenario][assignment == index]
    return {'ordinary': fit(features['clean'], y), 'robust': fit(augmented, y)}, scale


def data(seed):
    return episodes(seed, 40, True, 52 * HOURS, return_state=True, return_previous=True)


def bootstrap_indices(groups):
    count = len(np.unique(groups))
    return np.random.default_rng(741203).integers(count, size=(9999, count))


def observed_interval(groups, labels, a, b, indices):
    keys = np.unique(groups)
    total = np.array([np.bincount(labels[groups == key], minlength=5) for key in keys])
    def correct(pred):
        return np.array([np.bincount(labels[(groups == key) & (pred == labels)], minlength=5) for key in keys])
    n = total[indices].sum(axis=1)
    # Balanced accuracy for five classes requires every class in the resample.
    valid = (n > 0).all(axis=1)
    if not valid.any():
        raise ValueError('No bootstrap resamples contain every class')
    numerator = correct(b)[indices].sum(axis=1) - correct(a)[indices].sum(axis=1)
    values = (numerator[valid] / n[valid]).mean(axis=1)
    return np.quantile(values, [.025, .975]).tolist()


def theoretical_ba(prob):
    return float((prob / prob.mean(axis=0)).max(axis=1).mean() / 5)


def ceiling_interval(prob, groups, indices):
    keys = np.unique(groups)
    # Chunk bootstrap repetitions; resample chambers and recalculate weighted priors.
    n = np.array([(groups == key).sum() for key in keys])
    totals = np.array([prob[groups == key].sum(axis=0) for key in keys])
    values = []
    for i in range(0, len(indices), 128):
        draw = indices[i:i+128]
        weights = np.stack([(draw == j).sum(axis=1) for j in range(len(keys))], axis=1)
        sizes = weights @ n
        priors = (weights @ totals) / sizes[:, None]
        utility = (prob[None, :, :] / priors[:, None, :]).max(axis=2) / 5
        values.extend((utility * weights[:, groups]).sum(axis=1) / sizes)
    return np.quantile(values, [.025, .95, .975]).tolist()


def expected_rps(prob, truth):
    q = np.cumsum(prob, axis=1)[:, :4]
    p = np.cumsum(truth, axis=1)[:, :4]
    return float(np.mean((q-p)**2 + p*(1-p)))


def evaluate_model(model, x, y, groups, empirical_prior, oracle_prior, temp, truth, indices):
    raw = model.predict_proba(x)
    calibrated = temperature(raw, temp)
    variants = {'raw': (raw, raw.argmax(axis=1)), 'adjusted': (raw, (raw/empirical_prior).argmax(axis=1)),
                'calibrated': (calibrated, calibrated.argmax(axis=1)), 'calibrated_adjusted': (calibrated, (calibrated/empirical_prior).argmax(axis=1))}
    result = {}
    for name,(p,decision) in variants.items():
        ba = balanced_accuracy_score(y, decision)
        result[name] = {**scores(y,p), 'decision_ba': float(ba),
                        'expected_ba_fixed_prior': float(np.mean(truth[np.arange(len(y)),decision]/oracle_prior[decision])/5),
                        'changed_decisions': int(np.sum(decision != variants['raw'][1])),
                        'gain_vs_raw': float(ba-balanced_accuracy_score(y,variants['raw'][1])),
                        'gain_interval_95': observed_interval(groups,y,variants['raw'][1],decision,indices)}
    return result


def run():
    with threadpool_limits(limits=2):
        models, scale = train_models()
        (groups, y, base, cube), meta, prev = data(DEV_SEED)
        dev_x = transform(base,cube,'clean',scale,SEED+3)
        empirical_prior = np.bincount(y,minlength=5)/len(y)
        dev_o0, _, _ = oracle_distributions(meta,prev,384)
        oracle_prior = dev_o0.mean(axis=0)
        temps = {}
        for name,model in models.items():
            p = model.predict_proba(dev_x)
            objective = lambda t: -np.log(temperature(p,t)[np.arange(len(y)),y]).mean()
            temps[name] = float(minimize_scalar(objective,bounds=(.25,8),method='bounded').x)
        report = {'design': __doc__, 'development': {'anchors':len(y),'episodes':len(np.unique(groups)),
                  'empirical_prior':empirical_prior.tolist(),'oracle_prior':oracle_prior.tolist(),'temperatures':temps}, 'tests':{}}
        for seed in TEST_SEEDS:
            (groups,y,base,cube),meta,prev = data(seed)
            indices = bootstrap_indices(groups)
            low0,low1,_ = oracle_distributions(meta,prev,192)
            o0,o1,tail = oracle_distributions(meta,prev,384)
            mc = probabilities(meta[:100],seed+1000)
            x = transform(base,cube,'clean',scale,SEED+4)
            row = {'anchors': len(y), 'episodes':len(np.unique(groups)), 'classes':np.bincount(y,minlength=5).tolist(),
                   'grid_max_first_cell_mass':tail, 'mc_mean_abs_error':float(np.abs(mc-o0[:100]).mean()), 'oracles':{}, 'models':{}}
            for name,p,low in [('O0',o0,low0),('O1',o1,low1)]:
                decision = (p/oracle_prior).argmax(axis=1)
                ci = ceiling_interval(p,groups,indices)
                delta = abs(theoretical_ba(p)-theoretical_ba(low))
                row['oracles'][name] = {'observed_ba_fixed_prior': float(balanced_accuracy_score(y,decision)),
                   'expected_ba_theoretical':theoretical_ba(p), 'expected_ba_interval_95': [ci[0],ci[2]],
                   'one_sided_upper_95':ci[1], 'upper_with_grid_delta':ci[1]+delta, 'grid_ba_delta':delta,
                   'grid_rps_delta':abs(expected_rps(p,o0)-expected_rps(low,o0)),
                   'expected_rps':expected_rps(p,o0),'observed_scores':scores(y,np.clip(p,1e-15,1)/np.clip(p,1e-15,1).sum(axis=1,keepdims=True))}
            for name,model in models.items():
                row['models'][name] = evaluate_model(model,x,y,groups,empirical_prior,oracle_prior,temps[name],o0,indices)
            row['numerically_eligible'] = bool(row['mc_mean_abs_error'] < .005 and all(v['grid_ba_delta']<.002 and v['grid_rps_delta']<.0005 for v in row['oracles'].values()))
            report['tests'][str(seed)] = row
            print(seed,len(y),'O0/O1',theoretical_ba(o0),theoretical_ba(o1),'O1 upper',row['oracles']['O1']['upper_with_grid_delta'],flush=True)
    results = list(report['tests'].values())
    report['close_44_delayed'] = all(r['numerically_eligible'] and r['oracles']['O1']['upper_with_grid_delta'] < .44 for r in results)
    report['adjusted_adopt'] = all(r['models']['robust']['adjusted']['gain_vs_raw']>=.01 and r['models']['robust']['adjusted']['gain_interval_95'][0]>0 for r in results)
    report['adjusted_close'] = all(r['models']['robust']['adjusted']['gain_interval_95'][1]<.01 for r in results)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('.local/aeab9-first-stage.json'))
    args = parser.parse_args()
    result = run()
    save_report(result,args.output)
    print({k:v for k,v in result.items() if isinstance(v,bool)})


if __name__ == '__main__':
    main()
