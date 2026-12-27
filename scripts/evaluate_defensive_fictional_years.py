"""Test the frozen primary defensive hybrid on new fictional trajectories."""

import json
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np

from lab.intraday_evolution import replay_month
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_chop import diagnostics
from scripts.evaluate_coordinator_hybrid import CONTROLS, REFINEMENT, REFINEMENTS, exit_and_entry_levels, simulate
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_hybrid_signal_losses import ADAPTIVE_RULES, HALF_PERCENT, breakout_signals, defensive_entry_gates, guarded_trend
from scripts.evaluate_hybrid_synthetic_years import aggregate, window_allocations
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import STRESS
from scripts.evaluate_synthetic_year import YEAR, fictional_contracts, monthly_market_moves
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/defensive-fictional-years.json")
CONTROLS_FOR_TEST = {"coordinator": CONTROLS["primary"], "previous_hybrid": REFINEMENTS[REFINEMENT]}
# Monthly BTC log drift in each quarter, hourly noise, monthly relative movement of ETH and SOL.
SCENARIOS = {
    "steady_growth": ((.025, .018, .027, .020), .0015, (0, 0)),
    "slow_selloff": ((-.025, -.018, -.029, -.015), .0019, (0, 0)),
    "sideways_rotations": ((.004, -.004, .003, -.003), .0017, (0, 0)),
    "drop_and_recovery": ((-.034, -.021, .034, .032), .0019, (0, 0)),
    "uneven_growth": ((.020, .014, .021, .018), .0018, (-.020, -.026)),
    "decline_with_rebounds": ((-.017, -.020, -.014, -.014), .0019, (0, 0)),
}
SEEDS = tuple(range(824513, 824519))


def fictional_moves(rng, hours, month, drift, noise, *, scenario, relative):
    random_part = rng.normal(0, noise, hours)
    common = drift + random_part - .55*random_part.mean()
    # Multi-day movements with random lengths and direction, without gaps between candles.
    cursor = 0
    while cursor < hours:
        length = int(rng.integers(48, 121))
        common[cursor:cursor+length] += rng.normal(0, .00018)
        cursor += length
    if 1 <= month <= 12 and scenario == "sideways_rotations":
        phase = np.arange(hours) * (2*np.pi / rng.integers(144, 217))
        common += np.sin(phase + rng.uniform(0, 2*np.pi))*.00055
    if month in (2, 4, 6, 8, 10, 12) and scenario == "decline_with_rebounds":
        start = int(rng.integers(192, 420))
        common[start-72:start] -= rng.uniform(.03, .047)/72
        common[start:start+36] += rng.uniform(.027, .045)/36
    changes = common[:, None]*np.array([1., 1.12, 1.28])
    changes += rng.normal(0, noise, changes.shape)*np.array([.15, .45, .68])
    if 1 <= month <= 12:
        changes[:, 1:] += np.array(relative)/hours
    return changes, np.zeros_like(changes)


def run_year(contracts, rule):
    data = study_data(contracts)
    market = data[0]
    calendar = periods(market, YEAR)
    windows = [(data, None, *month) for month in calendar]
    allocations = window_allocations(windows, rule)
    bands = exit_and_entry_levels(data, {REFINEMENT: REFINEMENTS[REFINEMENT]})[REFINEMENT]
    gate, adverse_move, review_until = ADAPTIVE_RULES[HALF_PERCENT]
    entry_allowed = defensive_entry_gates(market)[gate]
    rows = simulate(windows, allocations, CONTROLS_FOR_TEST)
    rows["defensive"] = []

    def settle(signal, first, last):
        return replay_month(market, signal, first, last, 1, STRESS, BUDGET,
                            forced_close=True, margin_share=1, vol_target=.025)

    for (month, first, last), allocation, reference in zip(calendar, allocations, rows["coordinator"], strict=True):
        if month != allocation["month"] or not np.isclose(reference["return_pct"], allocation["return_pct"],
                                                          rtol=0, atol=1e-10):
            raise ValueError(f"Unmatched virtual coordinator allocation in {month}")
        trend = guarded_trend(data, rule, bands, first, last, entry_allowed)
        breakout = breakout_signals(data, bands, first, last, failed_break=True, require_btc=True,
                                    adverse_move=adverse_move, review_until=review_until)
        trend_result, breakout_result = settle(trend, first, last), settle(breakout, first, last)
        weight = allocation["trend_weight"]
        result = allocation["invested_share"]*(weight*trend_result["return_pct"]
                                                 + (1-weight)*breakout_result["return_pct"])
        rows["defensive"].append({"month": month, "return_pct": result,
                                  "trades": trend_result["trades"]+breakout_result["trades"]})
    market_moves = monthly_market_moves(contracts)
    btc = 100*(np.prod([1+r["BTCUSDT"]/100 for r in market_moves])-1)
    return {"bitcoin_pct": btc, "monthly": rows, "summary": {name: diagnostics(leg) for name, leg in rows.items()}}


def scenario_years(seeds=SEEDS):
    for index, (name, (quarters, noise, relative)) in enumerate(SCENARIOS.items()):
        regimes = [(name, drift/730, noise, .00006*np.sign(drift)) for drift in quarters for _ in range(3)]
        generator = partial(fictional_moves, scenario=name, relative=relative)
        for base_seed in seeds:
            seed = base_seed + 100*index
            yield name, seed, fictional_contracts(seed=seed, regimes=regimes, generate_moves=generator, warmup_days=45)


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    scenarios = {}
    strategies = ("defensive", "previous_hybrid", "coordinator")
    by_scenario = {name: [] for name in SCENARIOS}
    for name, seed, contracts in scenario_years():
        by_scenario[name].append({"seed": seed, **run_year(contracts, frozen)})
    for name, runs in by_scenario.items():
        btc = median(run["bitcoin_pct"] for run in runs)
        summary = aggregate(runs, strategies)
        scenarios[name] = {"bitcoin_median_pct": btc, "summary": summary, "runs": runs}
        print(name, round(btc, 2), {key: round(row["median_pct"], 2) for key, row in summary.items()}, flush=True)

    runs = [run for scenario in scenarios.values() for run in scenario["runs"]]
    pooled = aggregate(runs, strategies)
    paired = {key: {
        "wins": sum(run["summary"]["defensive"]["compounded_pct"] > run["summary"][key]["compounded_pct"] + 1e-10
                    for run in runs),
        "months_changed": sum(abs(a["return_pct"] - b["return_pct"]) > 1e-10 for run in runs
                              for a, b in zip(run["monthly"]["defensive"], run["monthly"][key], strict=True)),
    } for key in ("previous_hybrid", "coordinator")}
    report = {"source": "synthetic", "strategy": HALF_PERCENT, "parameters": SCENARIOS,
              "scenarios": scenarios, "pooled": pooled, "paired": paired}
    save_report(report, REPORT)
    print("Pooled:", pooled)
    print("Paired:", paired)


if __name__ == "__main__":
    main()
