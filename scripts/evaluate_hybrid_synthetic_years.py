"""Replay frozen coordinators on ordinary fictional markets with several paths per scenario."""

import json
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np

from lab.intraday_evolution import replay_month
from scripts.evaluate_bounded_coordinator import PRIMARY_LOOKBACK, PRIMARY_ORIENTATION, simulate as allocate
from scripts.evaluate_channel_breakouts import study_data, targets as breakout_targets
from scripts.evaluate_coordinator_chop import diagnostics
from scripts.evaluate_coordinator_hybrid import CONTROLS, HYBRID, REFINEMENTS, simulate
from scripts.evaluate_coordinator_netting import CHANNEL_RULE, ORIGINAL, Rule
from scripts.evaluate_intraday_evolution import periods
from scripts.evaluate_primary_allocation import MODES, PRIMARY_MODE, replay
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import STRESS
from scripts.evaluate_synthetic_year import PAIRS, YEAR, fictional_contracts, monthly_market_moves
from scripts.evaluate_trend_agreement import targets as trend_targets
from scripts.evaluate_walk_forward import save_report
from scripts.export_coordinator_replay import source_signals


REPORT = Path(".local/hybrid-synthetic-ordinary-years.json")
RULES = {**CONTROLS, "hybrid": HYBRID, "new_hybrid": REFINEMENTS["daily_exit_with_2pct_buffer"]}
# Quarter-by-quarter monthly BTC log drift, hourly common noise, altcoin monthly relative drift.
SCENARIOS = {
    "rise_with_pullbacks": ((.025, .015, .023, .017), .0021, (0, 0)),
    "gradual_decline": ((-.019, -.027, -.010, -.017), .0025, (0, 0)),
    "sideways": ((.004, -.006, .006, -.004), .0023, (0, 0)),
    "fall_then_recover": ((-.030, -.023, .035, .030), .0024, (0, 0)),
    "btc_altcoin_divergence": ((.018, .008, .016, .012), .0023, (-.021, -.034)),
    "low_volatility_rise": ((.024, .019, .025, .018), .0011, (0, 0)),
    "decline_with_rebounds": ((-.019, -.027, -.010, -.017), .0025, (0, 0)),
}
SEEDS = tuple(range(492801, 492807))


def moves(rng, hours, month, drift, noise, *, relative, rebounds=False):
    hourly = rng.normal(0, noise, hours)
    phase = np.arange(hours) * (2*np.pi / (7*24))
    cycle = np.sin(phase + rng.uniform(0, 2*np.pi)) * noise*.12
    systemic = drift + hourly - .75*hourly.mean() + cycle
    systemic += rng.normal(0, .015)/hours
    if rebounds and month in (2, 4, 6, 8, 10, 12):
        begin = int(rng.integers(180, 400))
        systemic[begin-72:begin] -= .045/72
        systemic[begin:begin+30] += rng.uniform(.03, .05)/30
    change = systemic[:, None] * np.array([1.0, 1.15, 1.32])
    change += rng.normal(0, noise, change.shape) * np.array([.15, .45, .68])
    if 1 <= month <= 12:
        change[:, 1:] += np.array(relative)/hours
    return change, np.zeros_like(change)


def window_allocations(windows, rule):
    shadow, legs = [], []
    for data, _, month, first, last in windows:
        market, closes, bands, btc_trend = data

        def settle(signal):
            return replay_month(market, signal, first, last, 1, STRESS, BUDGET,
                                forced_close=True, margin_share=1, vol_target=.025)

        plain_trend = trend_targets(market.trends[rule.fast_hours], market.trends[168], first, last, rule)
        plain_breakout = breakout_targets(closes, bands, btc_trend, first, last, CHANNEL_RULE)
        shadow.append(({**settle(plain_trend), "month": month}, {**settle(plain_breakout), "month": month}))
        trend, breakout = source_signals(data, rule, first, last)
        legs.append((settle(trend)["return_pct"], settle(breakout)["return_pct"]))
    decisions = allocate(shadow, shadow, PRIMARY_LOOKBACK, PRIMARY_ORIENTATION)
    raw = []
    for decision, (trend, breakout) in zip(decisions, legs, strict=True):
        weight = decision["trend_weight"]
        trend_contribution = weight*trend
        raw.append({**decision, "trend_contribution_pp": trend_contribution,
                    "return_pct": trend_contribution+(1-weight)*breakout})
    return replay(raw, *MODES[PRIMARY_MODE])


def run_windows(windows, rule, rules=RULES):
    reference = window_allocations(windows, rule)
    results = simulate(windows, reference, rules)
    if not np.allclose([r["return_pct"] for r in results["primary"]], [r["return_pct"] for r in reference],
                       rtol=0, atol=1e-10):
        raise ValueError("Primary doesn't reconcile with its allocation")
    return results


def run_year(contracts, rule, rules=RULES):
    data = study_data(contracts)
    windows = [(data, None, *month) for month in periods(data[0], YEAR)]
    results = run_windows(windows, rule, rules)
    market_returns = monthly_market_moves(contracts)
    return {"market_monthly": market_returns,
            "market_year_pct": {pair: 100*(np.prod([1+row[pair]/100 for row in market_returns])-1) for pair in PAIRS},
            "monthly": results, "summary": {name: diagnostics(rows) for name, rows in results.items()}}


def aggregate(runs, rules=RULES):
    result = {}
    for key in rules:
        scores = [run["summary"][key] for run in runs]
        returns = [row["compounded_pct"] for row in scores]
        result[key] = {"median_pct": median(returns), "worst_pct": min(returns), "best_pct": max(returns),
                       "negative_years": sum(r < 0 for r in returns),
                       "median_drawdown_pct": median(row["month_end_drawdown_pct"] for row in scores)}
    return result


def main():
    rule = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    scenarios = {}
    for index, (name, (quarters, noise, relative)) in enumerate(SCENARIOS.items()):
        regimes = [(name, quarters[quarter]/730, noise, .00006*np.sign(quarters[quarter]))
                   for quarter in range(4) for _ in range(3)]
        runs = []
        for base_seed in SEEDS:
            seed = base_seed+100*index
            generate = partial(moves, relative=relative, rebounds=name == "decline_with_rebounds")
            contracts = fictional_contracts(seed=seed, regimes=regimes, generate_moves=generate, warmup_days=45)
            runs.append({"seed": seed, **run_year(contracts, rule)})
        summary = aggregate(runs)
        market_medians = {pair: float(median(run["market_year_pct"][pair] for run in runs)) for pair in PAIRS}
        paired = [new["return_pct"]-old["return_pct"] for run in runs for new, old in
                  zip(run["monthly"]["new_hybrid"], run["monthly"]["hybrid"], strict=True)]
        scenarios[name] = {"market_median_pct": market_medians, "summary": summary,
                           "months_changed_vs_hybrid": sum(abs(delta) > 1e-10 for delta in paired), "runs": runs}
        print(name, round(market_medians["BTCUSDT"], 2),
              {key: round(t["median_pct"], 2) for key, t in summary.items()}, flush=True)
    save_report({"source": "synthetic", "scenarios": scenarios, "rules": RULES, "parameters": SCENARIOS,
                 "pooled": aggregate([run for scenario in scenarios.values() for run in scenario["runs"]])}, REPORT)


if __name__ == "__main__":
    main()
