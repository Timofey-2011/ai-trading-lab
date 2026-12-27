"""Check whether filtering for stable range centers survives regime shifts."""

from functools import partial
from pathlib import Path

import numpy as np

from lab.intraday_evolution import lag, rolling_mean
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_range_edge import metrics
from scripts.evaluate_range_forecast import evaluate_ranges
from scripts.evaluate_range_forecast_robustness import SCENARIOS, irregular_moves
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/range-stability-gate.json")
RULE = "48h_65bp"
GATES = {"control": None, "stable_7d": (168, .55), "strict_7d": (168, .35), "stable_14d": (336, .55)}


def stable(prices, market, *, settings):
    hours, limit = settings
    center = rolling_mean(prices, hours)
    dispersion = np.sqrt(np.maximum(rolling_mean(prices**2, hours)-center**2, 1e-10))
    movement = abs(center-lag(center, hours//2))/dispersion
    mask = (movement <= limit) & (movement[:, :1] <= limit)
    mask[:hours+hours//2] = False
    return mask


def main():
    cases = {}
    for index, scenario in enumerate(SCENARIOS):
        windows_by_year = []
        for seed in range(1006601+100*index, 1006607+100*index):
            generator = partial(irregular_moves, scenario=scenario)
            data = study_data(fictional_contracts(seed=seed, regimes=[(scenario, 0., .0022, 0.)]*12,
                                                 generate_moves=generator, warmup_days=45))
            windows_by_year.append([(data, None, *month) for month in periods(data[0], YEAR)])
        cases[scenario] = {}
        for key, setting in GATES.items():
            gate = partial(stable, settings=setting) if setting else None
            outcomes = [metrics(evaluate_ranges(windows, selected=(RULE,), regime_gate=gate)[RULE])
                        for windows in windows_by_year]
            cases[scenario][key] = outcomes
            print(scenario, key, round(float(np.median([row["compounded_pct"] for row in outcomes])), 2), flush=True)
    history = {}
    windows = list(historical_windows())
    for key, settings in GATES.items():
        gate = partial(stable, settings=settings) if settings else None
        rows = evaluate_ranges(windows, selected=(RULE,), regime_gate=gate)[RULE]
        history[key] = {label: metrics([row for row in rows if (row["month"] >= "2025-01") == later])
                        for label, later in (("through_2024", False), ("from_2025", True))}
    save_report({"strategy": RULE, "gates": GATES, "synthetic": cases, "historical": history}, REPORT)


if __name__ == "__main__":
    main()
