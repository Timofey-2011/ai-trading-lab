"""Stress the frozen coordinator on a fictional bear year with repeated squeezes."""

import gzip
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import median

import numpy as np

from scripts.evaluate_synthetic_year import (
    CASES, ORIGINAL, PAIRS, YEAR, Rule, fictional_contracts, full_months, monthly_market_moves,
    replay_basket, report_case, save_report,
)


DATA = Path(".local/synthetic-bear-year.json.gz")
REPORT = Path(".local/synthetic-bear-report.json")
SEEDS = tuple(range(73101, 73113))
REGIMES = (
    ("Давление продавцов", -.00022, .0031, -.00010),
    ("Резкие отскоки", -.00014, .0037, -.00015),
    ("Ложные пробои", -.00013, .0040, -.00020),
    ("Ускорение распродажи", -.00026, .0041, -.00015),
    ("Каскад падений", -.00032, .0053, -.00035),
    ("Устойчивое снижение", -.00034, .0035, -.00020),
    ("Медвежье ралли", .00012, .0049, -.00025),
    ("Срыв медвежьего ралли", -.00023, .0047, -.00035),
    ("Боковик под давлением", -.00008, .0035, -.00025),
    ("Повторные сжатия шортов", -.00013, .0051, -.00040),
    ("Разрыв ликвидности", -.00027, .0060, -.00045),
    ("Волатильное снижение", -.00021, .0041, -.00020),
)


def bear_moves(rng, hours, month, drift, noise):
    common = rng.normal(drift, noise, hours)
    moves = common[:, None]*np.array([1.0, 1.18, 1.40])
    moves += rng.normal(0, noise, (hours, len(PAIRS)))*np.array([.18, .45, .70])
    gaps = np.zeros_like(moves)
    if month not in range(1, 13):
        return moves, gaps
    sensitivity = np.array([1.0, 1.16, 1.34])
    # Multi-day selloffs followed by abrupt squeezes and a shorter selloff.
    # Shift event times independently of market signals and the review schedule.
    cycles = 1 if month in (1, 6) else 3 if month in (3, 10) else 2
    for window in np.array_split(np.arange(hours), cycles):
        hour = int(rng.integers(window[0]+74, window[-1]-46))
        moves[hour-60:hour] -= .00072*sensitivity
        gaps[hour] = rng.uniform(.045, .087)*sensitivity
        moves[hour:hour+10] += .00155*sensitivity
        moves[hour+10:hour+42] -= .0010*sensitivity
    if month in (5, 8, 11):
        hour = int(rng.integers(10*24, 19*24))
        gaps[hour] -= rng.uniform(.075, .14)*sensitivity
    return moves, gaps


def distribution(results):
    values = [r["summary"]["compounded_pct"] for r in results]
    return {
        "negative_years": sum(value < 0 for value in values),
        "median_pct": median(values),
        "min_pct": min(values),
        "max_pct": max(values),
        "legacy_negative_years": sum(r["legacy_summary"]["compounded_pct"] < 0 for r in results),
        "equal_negative_years": sum(r["equal_summary"]["compounded_pct"] < 0 for r in results),
    }


def main():
    rule = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    runs = []
    for seed in SEEDS:
        contracts = fictional_contracts(seed=seed, regimes=REGIMES, generate_moves=bear_moves)
        if seed == SEEDS[0]:
            payload = {"source": "synthetic_bear", "year": YEAR, "seed": seed, "contracts": contracts}
            raw = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
            DATA.parent.mkdir(parents=True, exist_ok=True)
            DATA.write_bytes(gzip.compress(raw, mtime=0))
            example_hash = sha256(raw).hexdigest()
        cases = replay_basket(((contracts, [(YEAR, 1, 12)]),), rule, month_windows=full_months)
        moves = monthly_market_moves(contracts)
        runs.append({"seed": seed, "cases": {name: report_case(variants, moves, REGIMES)
                                            for name, variants in cases.items()}})
    report = {
        "source": "synthetic_bear", "year": YEAR, "seeds": SEEDS, "example_dataset": str(DATA),
        "example_uncompressed_sha256": example_hash, "regime_parameters": REGIMES,
        "trend_rule": asdict(rule), "cost_settings_bps": {name: asdict(cost) for name, cost in CASES.items()},
        "distribution": {name: distribution([run["cases"][name] for run in runs]) for name in CASES},
        "runs": runs,
    }
    save_report(report, REPORT)
    print(json.dumps(report["distribution"], indent=2))


if __name__ == "__main__":
    main()
