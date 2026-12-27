"""Check virtual forecast horizon quality across four sampling offsets and instruments."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from scripts.audit_virtual_range_direction import directional_forecasts, measure
from scripts.audit_virtual_range_forecasts import stressed_moves
from scripts.audit_virtual_range_reversion import REVERSION
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_range_forecast import predictors
from scripts.evaluate_range_forecast_robustness import SCENARIOS, irregular_moves
from scripts.evaluate_range_stability_gate import stable
from scripts.evaluate_synthetic_year import PAIRS, YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report


HORIZONS = (12, 48)
OFFSETS = (0, 12, 24, 36)


def phase_indices(first, last):
    indices = np.arange(first-1, last-max(HORIZONS), 12)
    return indices, (indices-(first-1)) % 48


def observations(windows):
    result = []
    previous_market = None
    for data, _, month, first, last in windows:
        market = data[0]
        if market is not previous_market:
            prices, features, range_ok = predictors(data)
            range_ok &= stable(prices, market, settings=(168, .35))
            previous_market = market
        indices, offsets = phase_indices(first, last)
        if not len(indices) or len(np.arange(max(168, first-24*90), first-max(HORIZONS), 6)) < 70:
            continue
        eligible = range_ok[indices]
        row = {"month": month, "horizons": {}}
        for horizon in HORIZONS:
            prior = np.arange(max(168, first-24*90), first-horizon, 6)
            probability, _ = directional_forecasts(indices, prior, features, prices, market.daily_vol, horizon=horizon)
            actual = prices[indices+horizon]-prices[indices]
            phases = {}
            for offset in OFFSETS:
                mask = eligible & (offsets[:, None] == offset)
                phases[str(offset)] = {name: measure(probability, actual, mask & (np.arange(len(PAIRS)) == pair))
                                       for pair, name in enumerate(PAIRS)}
                phases[str(offset)]["all"] = measure(probability, actual, mask)
            row["horizons"][str(horizon)] = phases
        result.append(row)
    return result


def summarize_rows(rows):
    result = {}
    for horizon in map(str, HORIZONS):
        result[horizon] = {}
        offsets = [str(offset) for offset in OFFSETS]
        # All shorter-horizon offsets are disjoint, whereas the longer-horizon offsets overlap.
        keys = offsets+["combined_nonoverlap"] if horizon == "12" else offsets
        for key in keys:
            selected = offsets if key == "combined_nonoverlap" else [key]
            result[horizon][key] = {}
            for name in (*PAIRS, "all"):
                entries = [row["horizons"][horizon][offset][name] for row in rows for offset in selected]
                count = sum(entry["count"] for entry in entries)
                stats = {"count": count}
                for method in ("logistic", "logistic_half", "frequency", "ridge_direction"):
                    values = [entry["methods"][method] for entry in entries]
                    direction_count = sum(value["count"] for value in values)
                    stats[method] = {"accuracy": sum(value["correct"] for value in values)/direction_count if direction_count else None,
                                     "brier": sum(value["brier_sum"] for value in values)/count if count and method != "ridge_direction" else None}
                result[horizon][key][name] = stats
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Use a new independent seed group.")
    args = parser.parse_args()
    history = observations(historical_windows())
    report = {"source": "archived and artificial virtual forecast observations", "horizons": HORIZONS, "offsets": OFFSETS,
              "historical": {"early": summarize_rows([row for row in history if row["month"] < "2024-01"]),
                             "later": summarize_rows([row for row in history if row["month"] >= "2024-01"])},
              "historical_months": history, "artificial": {}, "runs": {}}
    start = 1278501 if args.fresh else 1276501
    for label, bounds in REVERSION.items():
        runs = []
        for index, scenario in enumerate(SCENARIOS):
            generator = partial(stressed_moves, generator=partial(irregular_moves, scenario=scenario, reversion_bounds=bounds))
            for seed in range(start+index*100, start+index*100+4):
                contracts = fictional_contracts(seed=seed, regimes=[(scenario, 0., .0022, 0.)]*12,
                                               generate_moves=generator, warmup_days=45)
                data = study_data(contracts)
                runs.append({"scenario": scenario, "seed": seed,
                             "months": observations([(data, None, *month) for month in periods(data[0], YEAR)])})
        report["runs"][label] = runs
        report["artificial"][label] = summarize_rows([row for run in runs for row in run["months"]])
        print(label, report["artificial"][label]["12"]["combined_nonoverlap"]["all"], flush=True)
    path = Path(".local/virtual-range-horizon-phases-fresh.json" if args.fresh else ".local/virtual-range-horizon-phases.json")
    save_report(report, path)


if __name__ == "__main__":
    main()
