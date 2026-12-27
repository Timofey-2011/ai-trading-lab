"""Compare evolutionary and budget-matched random searches for hourly agent coordination."""

import json
import random
from dataclasses import asdict, fields, replace
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np

from lab.intraday_evolution import HOUR, HourlyMarket, Policy, replay_month
from scripts.carry_market_data import PATH, fetch
from scripts.check_five_percent_history import DATA as EARLY
from scripts.evaluate_five_percent import REPORT as PREVIOUS, TARGET, main as previous_study, metrics
from scripts.evaluate_monthly_rotation import intervals
from scripts.evaluate_rotation_agents import TRANSFER
from scripts.evaluate_slow_trend import BUDGET, PAIRS, timestamp
from scripts.evaluate_spot_vs_futures import FUTURES, STRESS
from scripts.evaluate_walk_forward import save_report


ROOT = Path(".local")
REPORT = ROOT / "intraday-evolution.json"
CHECKPOINT = ROOT / "intraday-evolution-search.json"
OTHER = ROOT / "intraday-evolution-transfer.json"
CONFIRMATION = ROOT / "intraday-confirmation-transfer.json"
EXTRA_PAIRS = ("LTCUSDT", "LINKUSDT", "DOGEUSDT")
POPULATION, GENERATIONS, SHORTLIST, SEED = 24, 8, 6, 417
GENES = {"review": (1, 4, 12, 24), "fast": (6, 12, 24), "slow": (48, 96, 168),
         "trend_weight": (0, 1, 2), "fast_weight": (0, 1, 2), "pullback_weight": (0, 1, 2),
         "volume_weight": (0, 1, 2), "threshold": (.2, .4, .6), "breadth": (False, True)}
EQUAL = Policy(4, 12, 96, 1, 1, 1, 1, .4, True)


def periods(market, year, first_month=1, last_month=12):
    rows = []
    for m in range(first_month, last_month + 1):
        begin = datetime(year, m, 1, tzinfo=UTC)
        end = datetime(year + (m == 12), m % 12 + 1, 1, tzinfo=UTC)
        first, last = int(begin.timestamp()), int(end.timestamp()) - 24 * HOUR
        indices = np.searchsorted(market.times, [first, last])
        if not np.array_equal(market.times[indices], [first, last]):
            raise ValueError("Missing UTC monthly boundary")
        rows.append((begin.strftime("%Y-%m"), *indices))
    return rows


def results(market, months, policy, costs, *, details=False, confirm=False, forced_close=False):
    signals = market.signals(policy)
    return [{"month": label, **replay_month(market, signals, start, end, policy.review, costs, BUDGET,
                                            details=details, confirm=confirm, forced_close=forced_close)}
            for label, start, end in months]


def score(rows):
    values = sorted(r["return_pct"] for r in rows)
    return (sum(v >= TARGET for v in values), mean(values[:(len(values)+3)//4]), metrics(rows)["geometric_pct"])


def next_population(rng, n, seen, parents=()):
    population = []
    while len(population) < n:
        family = rng.choices(parents, k=2) if parents else ()
        genome = {name: (getattr(rng.choice(family), name) if family and rng.random() >= .25 else rng.choice(domain))
                  for name, domain in GENES.items()}
        policy = Policy(**genome)
        if policy in seen or not any(genome[k] for k in GENES if k.endswith("_weight")):
            continue
        seen.add(policy)
        population.append(policy)
    return population


def search(market, train, fingerprint):
    saved = {"fingerprint": fingerprint, "evolution": [], "random": []}
    if CHECKPOINT.exists():
        existing = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
        if existing["fingerprint"] == fingerprint:
            saved = existing
    for method in ("evolution", "random"):
        history = saved[method]
        seen = {Policy(**r["policy"]) for r in history}
        for generation in range(len(history)//POPULATION, GENERATIONS):
            rng = random.Random(SEED + generation + (1000 if method == "random" else 0))
            parents = []
            if generation and method == "evolution":
                parents = [Policy(**r["policy"]) for r in sorted(history, key=lambda x: x["score"], reverse=True)[:8]]
            batch = next_population(rng, POPULATION, seen, parents)
            for policy in batch:
                monthly = results(market, train, policy, STRESS)
                history.append({"policy": asdict(policy), "score": list(score(monthly))})
            save_report(saved, CHECKPOINT)
    return saved


def freeze(history, market, validation):
    candidates = []
    for r in sorted(history, key=lambda x: x["score"], reverse=True)[:SHORTLIST]:
        monthly = results(market, validation, Policy(**r["policy"]), STRESS)
        candidates.append({**r, "validation_score": score(monthly), "validation": metrics(monthly)})
    best = max(candidates, key=lambda r: r["validation_score"])
    return Policy(**best["policy"]), candidates


def describe(rows):
    costs = sum(r["fees_cents"] + r["friction_cents"] for r in rows)
    return {"series": rows, "summary": metrics(rows), "trades": sum(r["trades"] for r in rows),
            "execution_cost_cents": costs, "mean_cost_pct": 100 * costs / (len(rows)*BUDGET),
            "missed_target": sum(r["return_pct"] < TARGET for r in rows)}


def compare(market, months, selected, random_choice, *, confirmation_test=False):
    variants = {"evolution": selected, "confirmed": selected, "random": random_choice, "equal": EQUAL}
    variants.update({f"review_{h}h": replace(selected, review=h) for h in (1, 4, 12, 24, 168)})
    for f in fields(selected):
        if f.name.endswith("_weight") and getattr(selected, f.name):
            variants[f"without_{f.name}"] = replace(selected, **{f.name: 0})
    if selected.breadth:
        variants["without_breadth"] = replace(selected, breadth=False)
    if confirmation_test:
        variants = {k: variants[k] for k in ("evolution", "confirmed", "random", "equal")}
    return {key: {case: describe(results(market, months, rule, costs, details=True, confirm=(key == "confirmed")))
                  for case, costs in (("normal", FUTURES), ("stress", STRESS))}
            for key, rule in variants.items()}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    early = fetch(EARLY, first=timestamp("2023-01-01")-HOUR, end=timestamp("2025-01-01"), allow_estimate=True)
    early_market = HourlyMarket(early["pairs"])
    del early
    train = periods(early_market, 2023, 2) + periods(early_market, 2024)
    signature = {str(path): digest(path) for path in (EARLY, Path(__file__), Path("lab/intraday_evolution.py"))}
    trained = search(early_market, train, signature)
    del early_market
    primary = HourlyMarket(fetch()["pairs"])
    validation = periods(primary, 2025)
    selected, finalists = freeze(trained["evolution"], primary, validation)
    random_choice, alternatives = freeze(trained["random"], primary, validation)
    print("Frozen:", selected, "random control:", random_choice, flush=True)
    primary_test = compare(primary, periods(primary, 2026, last_month=11), selected, random_choice)
    del primary
    transfer_data = fetch(OTHER, first=timestamp("2025-12-15"), end=timestamp("2026-12-01"), pairs=TRANSFER)
    other = HourlyMarket(transfer_data["pairs"])
    del transfer_data
    transfer_test = compare(other, periods(other, 2026, last_month=11), selected, random_choice)
    del other
    extra = HourlyMarket(fetch(CONFIRMATION, first=timestamp("2025-12-15"), end=timestamp("2026-12-01"),
                               pairs=EXTRA_PAIRS)["pairs"])
    confirmation_test = compare(extra, periods(extra, 2026, last_month=11), selected, random_choice,
                                confirmation_test=True)
    if not PREVIOUS.exists():
        previous_study()
    previous = json.loads(PREVIOUS.read_text(encoding="utf-8"))
    if previous["winner"] != "breadth_7_7":
        raise ValueError("Expected the frozen weekly reference")
    weekly = {case: previous["test"][case]["portfolios"]["selected"] for case in ("normal", "stress")}
    if [r["month"] for r in weekly["normal"]["series"]] != [r["month"] for r in primary_test["evolution"]["normal"]["series"]]:
        raise ValueError("Weekly reference months differ")
    report = {"evolution_policy": asdict(selected), "random_policy": asdict(random_choice), "pairs": PAIRS,
              "transfer_pairs": TRANSFER, "budget_cents": BUDGET, "monthly_target_pct": TARGET,
              "seed": SEED, "population": POPULATION, "generations": GENERATIONS, "train": ["2023-02", "2024-12"],
              "validation": ["2025-01", "2025-12"], "test": ["2026-01", "2026-11"],
              "costs": asdict(FUTURES), "stress_costs": asdict(STRESS), "equal_policy": asdict(EQUAL),
              "source": "binance-usdm-perpetual", "sha256": {p.name: digest(p) for p in (EARLY, PATH, OTHER, CONFIRMATION, PREVIOUS)},
              "finalists": {"evolution": finalists, "random": alternatives}, "primary": primary_test,
              "transfer": transfer_test, "confirmation_test": confirmation_test, "extra_pairs": EXTRA_PAIRS,
              "paired_ci95_vs_weekly": {
                  k: intervals(primary_test[k]["normal"]["series"], weekly["normal"]["series"])
                  for k in ("evolution", "random")},
              "weekly_reference": weekly}
    save_report(report, REPORT)
    for universe in ("primary", "transfer"):
        print(universe, report[universe]["evolution"]["normal"]["summary"])


if __name__ == "__main__":
    main()
