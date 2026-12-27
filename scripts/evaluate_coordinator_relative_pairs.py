"""Compare standalone relative-price portfolios with the directional coordinator."""

import json
from functools import partial
from itertools import combinations, product
from pathlib import Path
from statistics import median

import numpy as np

from lab.intraday_evolution import lag, replay_month, rolling_mean
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_failed_entries import WINDOWS, score
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import BASE, evaluate as evaluate_control, simulated
from scripts.evaluate_defensive_90h_drawdown import summary
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import STRESS
from scripts.evaluate_walk_forward import save_report
from scripts.filtered_coordinator_signals import settle
from scripts.publish_primary_coordinator import ACTIVE_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-relative-pairs.json")
SEEDS = tuple(range(874201, 874206))
SETTINGS = {
    f"{mode}_{lookback}h_hold{hold}h_z{threshold}": (mode, lookback, hold, threshold/10)
    for mode, lookback, hold, threshold in product(("continuation", "reversion"), (48, 168, 336), (48, 96), (12, 20))
}


def spreads(closes, pairs):
    log_price = np.log(closes)
    relative = np.column_stack([log_price[:, a]-log_price[:, b] for a, b in pairs])
    differences = relative-lag(relative, 1)
    noise = np.sqrt(np.maximum(rolling_mean(differences**2, 336), 1e-12))
    horizons = {settings[1] for settings in SETTINGS.values()}
    return {hours: (relative-lag(relative, hours))/(noise*np.sqrt(hours)) for hours in horizons}


def schedule(features, first, last, settings):
    """Choose one spread from a closed candle and hold both legs to the same exit."""
    mode, hours, hold, threshold = settings
    available = max(first, 337)
    for entry in range(first, last-23, 24):
        if entry < available:
            continue
        scores = features[hours][entry-1]
        pair = int(np.argmax(abs(scores)))
        strength = scores[pair]
        if abs(strength) < threshold:
            continue
        direction = int(np.sign(strength))
        if mode == "reversion":
            direction = -direction
        exit_at = min(entry+hold, last)
        yield entry, exit_at, pair, direction
        available = exit_at


def evaluate_pairs(windows, *, selected=SETTINGS):
    rows = {name: [] for name in selected}
    previous_market = None
    for data, _, month, first, last in windows:
        market, closes = data[:2]
        if market is not previous_market:
            pairs = list(combinations(range(closes.shape[1]), 2))
            predictors = spreads(closes, pairs)
            targets = np.zeros_like(closes, dtype=np.int8)
            previous_market = market
        cache = {}

        def replay(entry, exit_at, index, direction):
            key = (entry, exit_at, index, direction)
            if key not in cache:
                a, b = pairs[index]
                targets[entry-1:exit_at-1, a] = direction
                targets[entry-1:exit_at-1, b] = -direction
                result = replay_month(market, targets, entry, exit_at, 1, STRESS, BUDGET, forced_close=True,
                                      include_equity=True, details=True, margin_share=1)
                targets[entry-1:exit_at-1] = 0
                cache[key] = result
            return cache[key]

        for key in selected:
            wealth, trades, costs, forced = 1., 0, 0., 0
            equity = np.ones(last-first+1)
            for entry, exit_at, index, direction in schedule(predictors, first, last, SETTINGS[key]):
                result = replay(entry, exit_at, index, direction)
                mark = np.array(result["equity_cents"])/BUDGET
                costs += wealth*(result["fees_cents"]+result["friction_cents"])
                equity[entry-first:exit_at-first] = wealth*mark[:-1]
                wealth *= float(mark[-1])
                equity[exit_at-first:] = wealth
                trades += result["trades"]
                forced += len(result["forced_closes"])
            rows[key].append({"month": month, "return_pct": 100*(wealth-1), "hourly_factors": equity.tolist(),
                              "trades": trades, "cost_cents": costs, "forced_exits": forced})
    return rows


def compact(rows):
    result = summary(rows, factor_field="hourly_factors")
    if "cost_cents" in rows[0]:
        result.update(cost_cents=sum(row["cost_cents"] for row in rows),
                      forced_exits=sum(row["forced_exits"] for row in rows))
    return result


def control_replays(data, trend, breakout, first, last):
    market = data[0]
    return {BASE: (settle(market, trend, first, last), settle(market, breakout, first, last))}


def synthetic_windows(windows, allocations, frozen, *, selected):
    control = evaluate_control(windows, allocations, frozen, exit_candidates=control_replays)
    rows = evaluate_pairs(windows, selected=selected)
    return {**control, **rows}


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    published = json.loads(PRIMARY_REPORT.read_text(encoding="utf-8"))
    archive = list(historical_windows())
    monthly = evaluate_pairs(archive)
    scores = {
        key: {period: score(rows, first, last)
              for period, (first, last) in WINDOWS.items()} for key, rows in monthly.items()
    }
    control = evaluate_control(archive, published[ACTIVE_MODE]["monthly"], frozen, historical=True,
                               exit_candidates=control_replays)[BASE]
    baseline = {period: score(control, *bounds) for period, bounds in WINDOWS.items()}
    finalists = [max((key for key, values in SETTINGS.items() if values[0] == mode),
                     key=lambda key: scores[key]["development"]["annualized_pct"])
                 for mode in ("continuation", "reversion")]
    print("Selected by pre-2025 annualized result:", finalists, flush=True)
    for key in finalists:
        print(key, [(period, round(s["annualized_pct"], 2), round(s["hourly_drawdown_pct"], 2), s["negative"])
                    for period, s in scores[key].items()], flush=True)
    synthetic = simulated(frozen, SEEDS, evaluator=partial(synthetic_windows, selected=finalists),
                          summarize_rows=compact)
    for key in (BASE, *finalists):
        print("Synthetic", key, round(median(row["scores"][key]["compounded_pct"] for row in synthetic), 2), flush=True)
    monthly = {key: [{column: value for column, value in row.items() if column != "hourly_factors"}
                     for row in monthly[key]] for key in finalists}
    save_report({"strategy": ACTIVE_MODE, "settings": SETTINGS, "windows": WINDOWS, "finalists": finalists,
                 "scores": scores, "baseline": baseline, "monthly": monthly, "synthetic_runs": synthetic,
                 "costs_bps": vars(STRESS), "gross_entry_allocation": 2/3}, REPORT)


if __name__ == "__main__":
    main()
