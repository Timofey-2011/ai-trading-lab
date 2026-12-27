"""Measure how much fixed virtual portfolio results depend on a few months."""

import json
from functools import partial
from pathlib import Path

import numpy as np

from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_calibrated_forecast import BASE, Comparison
from scripts.evaluate_coordinator_context_neighbors import comparison_results
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import evaluate
from scripts.evaluate_coordinator_similar_trades import train_neighbors
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-result-concentration.json")


def annualized(log_returns):
    return 100*np.expm1(12*np.mean(log_returns, axis=-1))


def moving_block_sample(length, block, trials=5000):
    rng = np.random.default_rng(1104201+block)
    starts = rng.integers(0, length, size=(trials, int(np.ceil(length/block))))
    return ((starts[:, :, None]+np.arange(block)) % length).reshape(trials, -1)[:, :length]


def concentration(series):
    dates = [r["month"] for r in series]
    returns = np.log1p(np.asarray([r["return_pct"] for r in series])/100)
    ordered = np.argsort(returns)
    positive = returns[returns > 0].sum()
    return {"months": len(returns), "annualized_pct": float(annualized(returns)),
            "top_months": [{"month": dates[i], "return_pct": float(100*np.expm1(returns[i]))} for i in ordered[-6:][::-1]],
            "top_six_share_of_positive_log_return": float(returns[ordered[-6:]].sum()/positive),
            "without_best_months_annualized_pct": {str(n): float(annualized(returns[ordered[:-n]])) for n in (1, 3, 6)},
            "without_worst_months_annualized_pct": {str(n): float(annualized(returns[ordered[n:]])) for n in (1, 3, 6)},
            "bootstrap_annualized_pct": {str(block): np.quantile(annualized(returns[moving_block_sample(len(returns), block)]),
                                                                   [.025, .5, .975]).tolist() for block in (3, 6, 12)}}


def paired(candidate, reference):
    if [r["month"] for r in candidate] != [r["month"] for r in reference]:
        raise ValueError("Month alignment mismatch")
    a = np.log1p(np.asarray([r["return_pct"] for r in candidate])/100)
    b = np.log1p(np.asarray([r["return_pct"] for r in reference])/100)
    difference = a-b
    best = np.argsort(difference)[::-1]
    intervals = {}
    for block in (3, 6, 12):
        indices = moving_block_sample(len(a), block)
        changes = annualized(a[indices])-annualized(b[indices])
        intervals[str(block)] = np.quantile(changes, [.025, .5, .975]).tolist()
    return {"positive_months": int((difference > 1e-10).sum()), "negative_months": int((difference < -1e-10).sum()),
            "equal_months": int((abs(difference) <= 1e-10).sum()),
            "annualized_difference_pp": float(annualized(a)-annualized(b)),
            "largest_positive_contributions": [{"month": candidate[i]["month"], "log_return_difference_pp": float(100*difference[i])}
                                               for i in best[:5]],
            "without_best_differences_annualized_pp": {str(n): float(annualized(np.delete(a, best[:n]))-
                                                                      annualized(np.delete(b, best[:n]))) for n in (1, 3, 6)},
            "bootstrap_paired_difference_pp": intervals}


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    allocations = json.loads(PRIMARY_REPORT.read_bytes())[ADAPTIVE_SHORT_MODE]["monthly"]
    models = {name: Comparison(pooled=True, reliability_gate=True,
                               trainer=partial(train_neighbors, neighbors=20, context=context))
              for name, context in (("previous_neighbors", False), ("context_neighbors", True))}
    rows = evaluate(historical_windows(), allocations, frozen, historical=True,
                    band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]),
                    exit_candidates=partial(comparison_results, models))
    results = {name: concentration(series) for name, series in rows.items()}
    comparisons = {name: paired(series, rows[BASE]) for name, series in rows.items() if name != BASE}
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "concentration": results, "paired": comparisons,
                 "monthly_returns": {name: [{"month": r["month"], "return_pct": r["return_pct"]} for r in series]
                                     for name, series in rows.items()}}, REPORT)
    for name, result in results.items():
        print(name, result, flush=True)
    for name, result in comparisons.items():
        print(name, result, flush=True)


if __name__ == "__main__":
    main()
