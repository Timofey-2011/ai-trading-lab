"""Generate one fictional market year and replay the published coordinator rules."""

import gzip
import json
from calendar import monthrange
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path

import numpy as np

from scripts.evaluate_coordinator_chop import diagnostics
from scripts.evaluate_trend_exit_guard import CASES, ORIGINAL, Rule, replay_basket
from scripts.evaluate_walk_forward import save_report


YEAR = 2031
SEED = 28519
HOUR = 3600
PAIRS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
DATA = Path(".local/synthetic-market-year.json.gz")
REPORT = Path(".local/synthetic-market-report.json")
PRIMARY = "shock_weak_fast_6h_with_short_reentry"
GUARD_ONLY = "shock_weak_fast_6h"

# Parameters provide scenarios, not a fit to historical prices.
# Each entry gives the name, hourly log drift, hourly common noise, and 8h funding.
REGIMES = (
    ("Устойчивый рост", .00038, .0020, .0001),
    ("Тихий боковик", 0, .0010, 0),
    ("Падение и отскок", 0, .0031, 0),
    ("Ложные пробои", 0, .0019, .0001),
    ("Устойчивое снижение", -.00043, .0027, -.0001),
    ("Сжатие шортов", -.00020, .0030, -.00025),
    ("V-образный разворот", 0, .0034, 0),
    ("Низкая волатильность", .00002, .00055, .0001),
    ("Шумный рынок", 0, .0070, 0),
    ("BTC растёт, альткоины расходятся", .00022, .0024, .0002),
    ("Обвал с ценовым разрывом", .00015, .0032, -.0001),
    ("Еженедельные смены направления", 0, .0023, 0),
)


def month_timestamp(year, month):
    month_zero = month-1
    return int(datetime(year+month_zero//12, month_zero%12+1, 1, tzinfo=UTC).timestamp())


def full_months(market, year, first_month, last_month):
    """Include the final day and close at the next month's opening price."""
    for month in range(first_month, last_month+1):
        bounds = [month_timestamp(year, month), month_timestamp(year, month+1)]
        indices = np.searchsorted(market.times, bounds)
        if not np.array_equal(market.times[indices], bounds):
            raise ValueError(f"Incomplete synthetic month: {month}")
        yield f"{year}-{month:02d}", *indices


def price_moves(rng, hours, month, drift, noise):
    common = rng.normal(drift, noise, hours)
    if month == 3:
        common[:hours//2] -= .00065
        common[hours//2:] += .00065
    elif month == 4:
        phase = np.arange(hours) % 120
        common += np.where(phase < 60, .00075, -.00075)
    elif month == 7:
        common[:hours//3] -= .00095
        common[hours//3:] += .00048
    elif month == 12:
        common += np.where((np.arange(hours)//168) % 2, -.00055, .00055)
    moves = common[:, None]*np.array([1.0, 1.16, 1.36])
    moves += rng.normal(0, noise, (hours, len(PAIRS)))*np.array([.15, .45, .70])
    gaps = np.zeros_like(moves)
    if month == 6:
        gaps[11*24+9] = [.10, .12, .17]
    elif month == 10:
        moves[:, 1:] += [-.00050, -.00063]
    elif month == 11:
        gaps[12*24+5] = [-.12, -.16, -.22]
        moves[12*24+6:15*24] -= .00035
    return moves, gaps


def fictional_contracts(*, seed=SEED, regimes=REGIMES, generate_moves=price_moves, warmup_days=21, year=YEAR):
    rng = np.random.default_rng(seed)
    contracts = {pair: {"trades": [], "marks": [], "funding": []} for pair in PAIRS}
    previous_close = np.array([45_000.0, 2_500.0, 105.0])
    warmup = datetime(year, 1, 1, tzinfo=UTC)-timedelta(days=warmup_days)
    clock = int(warmup.timestamp())
    segments = [(0, warmup_days*24, 0, .0025, 0)]
    segments += [(month, monthrange(year, month)[1]*24, drift, noise, funding)
                 for month, (_, drift, noise, funding) in enumerate(regimes, 1)]
    # One final opening price is required to settle December.
    segments.append((13, 1, 0, 0, 0))
    for month, hours, drift, noise, funding in segments:
        moves, gaps = generate_moves(rng, hours, month, drift, noise)
        wicks = rng.exponential(noise/3, (hours, len(PAIRS), 2))
        for move, gap, wick in zip(moves, gaps, wicks, strict=True):
            opens = previous_close*np.exp(gap)
            closes = opens*np.exp(move)
            for index, pair in enumerate(PAIRS):
                candles = contracts[pair]
                open_price, close = float(opens[index]), float(closes[index])
                high = max(open_price, close)*float(np.exp(wick[index, 0]))
                low = min(open_price, close)*float(np.exp(-wick[index, 1]))
                bar = {"time": clock, "open": open_price, "high": high, "low": low,
                       "close": close, "volume": 1000*(1+abs(float(move[index]))*100)}
                candles["trades"].append(bar)
                candles["marks"].append(bar.copy())
                if clock % (8*HOUR) == 0:
                    candles["funding"].append({"time_ms": clock*1000, "rate": funding, "mark": open_price})
            previous_close = closes
            clock += HOUR
    return contracts


def report_case(variants, market_moves, regimes=REGIMES):
    primary = variants[PRIMARY]
    legacy = variants["control"]
    guard = variants[GUARD_ONLY]
    rows = []
    for month, (result, baseline, early_exit) in enumerate(zip(primary, legacy, guard, strict=True)):
        weight = result["trend_weight"]
        trend = result["trend_result"]["return_pct"]
        breakout = result["breakout_result"]["return_pct"]
        equal = (trend+breakout)/2
        rows.append({
            "month": result["month"], "regime": regimes[month][0], "market_returns_pct": market_moves[month],
            "return_pct": result["return_pct"], "legacy_return_pct": baseline["return_pct"],
            "equal_return_pct": equal, "trend_weight": weight, "trades": result["trades"],
            "trend_contribution_pp": weight*trend, "breakout_contribution_pp": (1-weight)*breakout,
            "allocator_delta_pp": result["return_pct"]-equal,
            "early_exit_delta_pp": early_exit["return_pct"]-baseline["return_pct"],
            "short_reentry_delta_pp": result["return_pct"]-early_exit["return_pct"],
        })
    return {"summary": diagnostics(primary), "legacy_summary": diagnostics(legacy),
            "without_first_month": diagnostics(primary[1:]),
            "equal_summary": diagnostics([{**row, "return_pct": row["equal_return_pct"]} for row in rows]),
            "monthly": rows}


def monthly_market_moves(contracts):
    market_moves = [{} for _ in REGIMES]
    start = contracts[PAIRS[0]]["trades"][0]["time"]
    for month, moves in enumerate(market_moves, 1):
        first = (month_timestamp(YEAR, month)-start)//HOUR
        last = (month_timestamp(YEAR, month+1)-start)//HOUR
        for pair in PAIRS:
            bars = contracts[pair]["trades"]
            moves[pair] = 100*(bars[last]["open"]/bars[first]["open"]-1)
    return market_moves


def main():
    rule = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    contracts = fictional_contracts()
    payload = {"source": "synthetic", "year": YEAR, "seed": SEED, "contracts": contracts}
    raw = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_bytes(gzip.compress(raw, mtime=0))
    cases = replay_basket(((contracts, [(YEAR, 1, 12)]),), rule, month_windows=full_months)
    market_moves = monthly_market_moves(contracts)
    report = {
        "source": "synthetic", "seed": SEED, "year": YEAR, "dataset": str(DATA),
        "dataset_uncompressed_sha256": sha256(raw).hexdigest(),
        "strategy": PRIMARY, "trend_rule": asdict(rule), "regime_parameters": REGIMES,
        "cost_settings_bps": {name: asdict(costs) for name, costs in CASES.items()},
        "cases": {name: report_case(variants, market_moves) for name, variants in cases.items()},
    }
    save_report(report, REPORT)
    print(f"{REPORT} | {DATA}")


if __name__ == "__main__":
    main()
