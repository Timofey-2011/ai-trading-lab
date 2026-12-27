"""Replay the primary BTC trend confirmation strategy on distinct fictional years."""

import json
from functools import partial
from math import prod
from pathlib import Path
from statistics import median

import numpy as np

from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_defensive_fictional_years import fictional_moves
from scripts.evaluate_filtered_trend_forecast import BEST_RULE, synthetic_check
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts, monthly_market_moves
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ACTIVE_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/primary-synthetic-years.json")
SEEDS = tuple(range(762611, 762616))
# Monthly BTC log drift by quarter, hourly noise, and relative monthly drift of ETH/SOL.
SCENARIOS = {
    "uptrend": ((.030, .024, .022, .026), .0014, (.004, .008)),
    "bear_market": ((-.034, -.021, -.029, -.026), .0019, (-.006, -.011)),
    "choppy_range": ((.001, -.003, .002, 0), .0024, (0, 0)),
    "rally_then_selloff": ((.044, .030, -.048, -.029), .0020, (0, 0)),
    "selloff_then_rally": ((-.046, -.027, .031, .047), .0020, (0, 0)),
    "btc_up_alts_down": ((.023, .017, .015, .020), .0020, (-.023, -.036)),
    "violent_rebounds": ((-.014, -.019, -.009, -.013), .0023, (0, 0)),
}


def moves(rng, hours, month, drift, noise, *, scenario, relative):
    pattern = "sideways_rotations" if scenario == "choppy_range" else scenario
    change, gaps = fictional_moves(rng, hours, month, drift, noise, scenario=pattern, relative=relative)
    if scenario == "violent_rebounds" and month in (2, 4, 6, 8, 10, 12):
        shock = int(rng.integers(210, 420))
        change[shock-72:shock] -= rng.uniform(.045, .065)/72
        gaps[shock] += rng.uniform(.035, .055)*np.array([1., 1.15, 1.35])
        change[shock:shock+30] += rng.uniform(.018, .035)/30
    return change, gaps


def main():
    active = json.loads(PRIMARY_REPORT.read_text(encoding="utf-8"))["primary_allocation"]
    if active["mode"] != ACTIVE_MODE or ACTIVE_MODE != "coordinator_filtered_trend":
        raise ValueError("This experiment is configured for the confirmed BTC trend strategy")
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    scenarios = {}
    for index, (name, (quarters, noise, relative)) in enumerate(SCENARIOS.items()):
        btc_returns = {}
        regimes = [(name, drift/730, noise, .00006*np.sign(drift)) for drift in quarters for _ in range(3)]
        generator = partial(moves, scenario=name, relative=relative)

        def years():
            for base_seed in SEEDS:
                seed = base_seed + 100*index
                contracts = fictional_contracts(seed=seed, regimes=regimes, generate_moves=generator, warmup_days=45)
                btc_returns[seed] = 100*(prod(1+row["BTCUSDT"]/100 for row in monthly_market_moves(contracts))-1)
                yield name, seed, contracts

        report = synthetic_check(frozen, market_years=years())
        runs = report["runs"]
        for row in runs:
            row["bitcoin_pct"] = btc_returns[row["seed"]]
        scenarios[name] = {"bitcoin_median_pct": median(btc_returns.values()), **report}
        print(name, round(scenarios[name]["bitcoin_median_pct"], 2), report["summary"], flush=True)

    all_runs = [row for result in scenarios.values() for row in result["runs"]]
    returns = [row["summary"][BEST_RULE]["compounded_pct"] for row in all_runs]
    save_report({"source": "synthetic", "strategy": active["mode"], "calendar_year": YEAR,
                 "parameters": SCENARIOS, "base_seeds": SEEDS, "runs": len(all_runs),
                 "negative_years": sum(value < 0 for value in returns),
                 "median_pct": median(returns), "scenarios": scenarios}, REPORT)


if __name__ == "__main__":
    main()
