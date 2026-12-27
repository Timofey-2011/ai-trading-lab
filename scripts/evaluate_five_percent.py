"""Compare separate monthly virtual portfolios against a 5% net return target."""

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from lab import carry_research
from lab.daily_rotation import DAY
from scripts.carry_market_data import PATH as FUTURE_PATH, fetch
from scripts.evaluate_carry import align
from scripts.evaluate_daily_rotation import market_data as daily_archive, window
from scripts.evaluate_futures_direction import replay as futures_replay
from scripts.evaluate_monthly_rotation import Variant, full_months, run as spot_replay, summarize
from scripts.evaluate_slow_trend import BUDGET, COSTS, DATA, PAIRS, STRESS, market_data as hourly_archive
from scripts.evaluate_spot_vs_futures import FUTURES, STRESS as FUTURES_STRESS, result_cents
from scripts.evaluate_walk_forward import save_report


TARGET = 5
REPORT = Path(".local/five-percent-monthly.json")
SPOT_RULES = {"previous": Variant(42, 3, 2), "spot_8": Variant(42, 3, 8), "spot_uncapped": Variant(42, 3)}


@dataclass(frozen=True)
class ContractRule:
    family: str
    lookback_days: int
    review_days: int

    @property
    def name(self):
        return f"{self.family}_{self.lookback_days}_{self.review_days}"


RULES = [ContractRule(*args) for args in product(("breadth", "spread", "spread_reversal"), (7, 28), (3, 7))]


def directions(candles, index, lookback, family):
    """Rank spot returns through yesterday's close, before the next futures open."""
    returns = {p: bars[index - 1]["close"] / bars[index - 1 - lookback]["close"] - 1 for p, bars in candles.items()}
    if family == "breadth":
        side = 1 if sum(value > 0 for value in returns.values()) >= 2 else -1
        picks = {p: side for p, value in returns.items() if side * value > 0}
        return picks if len(picks) >= 2 else {}
    ranked = sorted(returns, key=lambda p: (returns[p], p))
    if returns[ranked[0]] == returns[ranked[-1]]:
        return {}
    side = 1 if family == "spread" else -1
    return {ranked[-1]: side, ranked[0]: -side}


def contract_month(daily, first, contracts, rule, costs):
    # Bar zero is the final closed hour before month start. Last fill is at or before the final day's open.
    count = len(contracts[PAIRS[0]]["trades"])
    horizon = 24 * (rule.review_days - 1)
    votes = [{} for _ in range(count)]
    snapshots = {p: {"bars": c["trades"], "funding": c["funding"]} for p, c in contracts.items()}
    for i in range(0, count - 1 - horizon, 24 * rule.review_days):
        picks = directions(daily, first + i // 24, rule.lookback_days, rule.family)
        for pair, sign in picks.items():
            votes[i][pair] = {"vote": "up" if sign > 0 else "down", "strength": 1,
                              "up": int(sign > 0), "down": int(sign < 0)}
            if sign < 0:
                # Check that the isolated short stays above the buffer even at the worst mark
                # and after all adverse funding in its holding interval. Never use marks for signals.
                c = contracts[pair]
                entry, end = c["trades"][i+1], c["trades"][i+1+horizon]
                price = entry["open"] * (1 - float(costs.edge))
                worst = max(r["high"] for r in c["marks"][i+1:i+1+horizon])
                worst = max(worst, end["open"])
                debits = sum(min(0, r["rate"]) * r["mark"] for r in c["funding"]
                             if entry["time"] * 1000 < r["time_ms"] <= end["time"] * 1000)
                if 2 * price - worst + debits <= carry_research.FUTURES_BUFFER * worst:
                    raise ValueError(f"{pair}: short exceeds collateral buffer, replay needs forced-close modeling")
    day = datetime.fromtimestamp(contracts[PAIRS[0]]["trades"][1]["time"], UTC).date()
    return result_cents(futures_replay(day, snapshots, votes, ("up", "down"), costs, horizon=horizon,
                                       entry_cutoff=count - 1 - horizon, warmup=0))


def span_for(bars, left, right):
    # align() accepts UTC dates; the final day's remaining hours are trimmed by the caller.
    start = datetime.fromtimestamp(bars[left]["time"], UTC).date().isoformat()
    end = datetime.fromtimestamp(bars[right-1]["time"] + DAY, UTC).date().isoformat()
    return start, end


def components(daily, hourly, contracts, period, stress, names):
    label, left, right = period
    rows = {}
    costs = STRESS if stress else COSTS
    for name in sorted(names & SPOT_RULES.keys()):
        out = spot_replay(daily, left, right, SPOT_RULES[name], costs)
        rows[name] = {key: out[key] for key in ("net_cents", "trades", "fees_cents", "friction_cents", "drawdown_pct")}
    spot, future = align(hourly, contracts, span_for(daily[PAIRS[0]], left, right))
    # Same forced terminal open as the daily spot simulator.
    for p in PAIRS:
        spot[p] = spot[p][:-23]
        for key in ("trades", "marks"):
            future[p][key] = future[p][key][:-23]
        assert future[p]["trades"][-1]["time"] == daily[p][right-1]["time"]
    if "hedge" in names:
        rows["hedge"] = carry_research.simulate(spot, future, None, BUDGET, stress=stress)
    for rule in RULES:
        if rule.name in names:
            rows[rule.name] = contract_month(daily, left, future, rule, FUTURES_STRESS if stress else FUTURES)
    return {"month": label, "components": rows}


def portfolios():
    weights = {name: {name: 1.0} for name in [*SPOT_RULES, "hedge", *(r.name for r in RULES)]}
    for rule in RULES:
        for other in ("previous", "hedge"):
            weights[f"{other}+{rule.name}"] = {other: .5, rule.name: .5}
    weights["previous+hedge"] = {"previous": .5, "hedge": .5}
    return weights


def portfolio_series(months, weights):
    result = []
    for month in months:
        net = sum(weight * month["components"][name]["net_cents"] for name, weight in weights.items())
        result.append({"month": month["month"], "net_cents": net, "return_pct": 100 * net / BUDGET})
    return result


def metrics(series):
    return {**summarize(series), "at_target": sum(r["return_pct"] >= TARGET for r in series)}


def selection(months, weights):
    table = []
    for name, allocation in weights.items():
        series = portfolio_series(months, allocation)
        halves = [mean(r["return_pct"] for r in part) for part in (series[:6], series[6:])]
        table.append({"name": name, "half_means_pct": halves, "summary": metrics(series)})
    winner = max(table, key=lambda r: (min(r["half_means_pct"]), r["summary"]["mean_pct"]))
    return winner["name"], table


def main():
    day_data = daily_archive()
    hourly = hourly_archive()
    contracts = fetch()
    daily = day_data["candles"]
    periods = list(full_months(daily[PAIRS[0]], window(2025)[0], window(2026)[1]))
    weights = portfolios()
    all_names = {name for parts in weights.values() for name in parts}
    train = [components(daily, hourly["candles"], contracts["pairs"], m, True, all_names) for m in periods[:12]]
    winner, table = selection(train, weights)
    # Fix all controls before replaying the later months. The two futures family representatives
    # are chosen on the same training score, independently of the overall portfolio.
    families = {}
    for label, allowed in (("directional", {"breadth"}), ("relative", {"spread", "spread_reversal"})):
        names = {r.name for r in RULES if r.family in allowed}
        families[label] = selection(train, {n: weights[n] for n in weights if n in names})[0]
    comparison = {"selected": winner, "previous": "previous", "hedge": "hedge", **families}
    comparison["mixed"] = selection(train, {n: parts for n, parts in weights.items() if len(parts) > 1})[0]
    needed = {n for key in comparison.values() for n in weights[key]}
    print("Frozen:", winner, families, flush=True)
    tests = {}
    for case, stress in (("normal", False), ("stress", True)):
        months = [components(daily, hourly["candles"], contracts["pairs"], m, stress, needed) for m in periods[12:]]
        tests[case] = {"months": months, "portfolios": {}}
        for label, key in comparison.items():
            series = portfolio_series(months, weights[key])
            tests[case]["portfolios"][label] = {"series": series, "summary": metrics(series)}
    row = tests["normal"]["portfolios"]["selected"]
    values = np.array([m["return_pct"] for m in row["series"]])
    n = len(values)
    rng = np.random.default_rng(42)
    blocks = rng.integers(n, size=(4000, (n+2)//3))
    indices = ((blocks[:, :, None] + np.arange(3)) % n).reshape(4000, -1)[:, :n]
    ci = np.quantile(values[indices].mean(axis=1), [.025, .975]).tolist()
    report = {"target_mean_pct": TARGET, "budget_cents": BUDGET, "pairs": PAIRS, "winner": winner,
              "sources": [day_data["source"], hourly["source"], contracts["source"]],
              "sha256": [day_data["sha256"], sha256(DATA.read_bytes()).hexdigest(), sha256(FUTURE_PATH.read_bytes()).hexdigest()],
              "costs": {"spot": asdict(COSTS), "spot_stress": asdict(STRESS), "futures": asdict(FUTURES),
                        "futures_stress": asdict(FUTURES_STRESS), "carry_future_stress": asdict(carry_research.STRESS_PERPETUAL)},
              "weights": weights, "futures_rules": {r.name: asdict(r) for r in RULES},
              "selection_rule": "maximum worst half-year mean stressed monthly net return, then annual mean",
              "selection_period_utc": [periods[0][0], periods[11][0]], "test_period_utc": [periods[12][0], periods[-1][0]],
              "carry_stress_positive_funding_fraction": .75, "selection": table, "train_months": train, "comparison": comparison,
              "test": tests, "mean_ci95_pct": ci, "mean_target_met": row["summary"]["mean_pct"] >= TARGET}
    save_report(report, REPORT)
    print("Test:", row["summary"], "CI:", ci)


if __name__ == "__main__":
    main()
