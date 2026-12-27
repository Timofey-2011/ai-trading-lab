"""Check quarterly-contract basis with two matched virtual legs and no funding assumption."""

import csv
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO, TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

import httpx

from lab.carry_research import PERPETUAL, SPOT, STRESS_PERPETUAL, STRESS_SPOT, simulate
from lab.trend_research import HOUR
from scripts.evaluate_slow_trend import BUDGET, market_data
from scripts.evaluate_walk_forward import save_report


ORIGIN = "https://data.binance.vision"
ARCHIVE = Path(".local/research/delivery-v1")
OUTPUT = Path(".local/delivery-basis.json")
PAIRS = ("BTCUSDT", "ETHUSDT")
VALIDATION = ("250328", "250627", "250926", "251226")
HOLDOUT = ("260327", "260626", "260925")
LOOKBACK_HOURS = 35 * 24
NO_NEW_ENTRY_HOURS = 7 * 24
EXIT_BEFORE_HOURS = 24
MIN_EDGE_BPS = 25
MIN_TURNOVER = 10_000


def expiry_at(code):
    return int(datetime.strptime(code, "%y%m%d").replace(hour=8, tzinfo=timezone.utc).timestamp())


def fetch_zip(client, symbol, month, kind):
    name = f"{symbol}-1h-{month}.zip"
    url = f"{ORIGIN}/data/futures/um/monthly/{kind}/{symbol}/1h/{name}"
    path = ARCHIVE / kind / name
    if not path.exists():
        response = client.get(url)
        response.raise_for_status()
        checksum = client.get(f"{url}.CHECKSUM")
        checksum.raise_for_status()
        expected = checksum.text.split()[0].lower()
        if not re.fullmatch(r"[a-f0-9]{64}", expected) or sha256(response.content).hexdigest() != expected:
            raise ValueError(f"{name}: Binance archive checksum mismatch.")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(response.content)
        temporary.replace(path)
    blob = path.read_bytes()
    with ZipFile(BytesIO(blob)) as archive:
        [member] = archive.namelist()
        with archive.open(member) as csv_file:
            rows = []
            for row in csv.reader(TextIOWrapper(csv_file, encoding="utf-8-sig", newline="")):
                if not row[0].isdigit():
                    continue
                rows.append({"time": int(row[0]) // 1000, "open": float(row[1]), "high": float(row[2]),
                             "close": float(row[4]), "volume": float(row[5]) if kind == "klines" else 0})
    return rows, {"url": url, "sha256": sha256(blob).hexdigest()}


def contract(client, pair, code):
    expiry = expiry_at(code)
    start = expiry - (LOOKBACK_HOURS + 1) * HOUR
    end = expiry - EXIT_BEFORE_HOURS * HOUR
    months = sorted({datetime.fromtimestamp(at, timezone.utc).strftime("%Y-%m")
                     for at in range(start, end + HOUR, HOUR)})
    symbol = f"{pair}_{code}"
    series, inputs = {}, []
    for kind in ("klines", "markPriceKlines"):
        combined = []
        for month in months:
            rows, recorded = fetch_zip(client, symbol, month, kind)
            combined.extend(row for row in rows if start <= row["time"] <= end)
            inputs.append(recorded)
        if [row["time"] for row in combined] != list(range(start, end + HOUR, HOUR)):
            raise ValueError(f"{symbol}: missing dated futures candles in {kind}.")
        if any(not 0 < row["open"] <= row["high"] or not 0 < row["close"] <= row["high"]
               or row["volume"] < 0 for row in combined):
            raise ValueError(f"{symbol}: invalid price or volume in {kind}.")
        series[kind] = combined
    return {"code": code, "pair": pair, "start": start, "expiry": expiry, "end": end,
            "trades": series["klines"], "marks": series["markPriceKlines"], "input": inputs, "funding": []}


def choose_entry(spot, future, expiry):
    roundtrip = 2 * float(STRESS_SPOT.fee_rate + STRESS_SPOT.edge + STRESS_PERPETUAL.fee_rate + STRESS_PERPETUAL.edge)
    for index in range(1, len(spot) - 1):
        closed_spot, closed_future = spot[index - 1], future[index - 1]
        at = spot[index]["time"]
        if at > expiry - NO_NEW_ENTRY_HOURS * HOUR:
            break
        if at % (24 * HOUR):
            continue
        basis = closed_future["close"] / closed_spot["close"] - 1
        if basis >= roundtrip + MIN_EDGE_BPS / 10_000 and closed_future["close"] * closed_future["volume"] >= MIN_TURNOVER:
            return index, basis * 10_000
    return None


def replay(spot, contract):
    pair, start, end = (contract[key] for key in ("pair", "start", "end"))
    spot_start = (start - spot[pair][0]["time"]) // HOUR
    bars = spot[pair][spot_start:spot_start + (end - start) // HOUR + 1]
    assert [row["time"] for row in bars] == [row["time"] for row in contract["trades"]]
    case = {"symbol": f"{pair}_{contract['code']}", "input": contract["input"], "trade": None}
    entry = choose_entry(bars, contract["trades"], contract["expiry"])
    if entry is None:
        return case
    index, basis = entry
    # A zero-volume hour never opens a virtual position. The timed exit must have a traded price.
    if contract["trades"][index]["volume"] == 0:
        return case | {"unfilled": True}
    if contract["trades"][-1]["volume"] == 0:
        raise ValueError(f"{case['symbol']}: no dated futures trades at the scheduled exit.")
    first = index - 1
    paired_spot = {pair: bars[first:]}
    paired_contract = {pair: {"trades": contract["trades"][first:], "marks": contract["marks"][first:], "funding": []}}
    return case | {"entry_basis_bps": basis, "entry_at": bars[index]["time"], "exit_at": bars[-1]["time"],
                   "trade": simulate(paired_spot, paired_contract, None, BUDGET),
                   "stress": simulate(paired_spot, paired_contract, None, BUDGET, stress=True)}


def group(rows, phase):
    result = []
    for code in (VALIDATION if phase == "validation" else HOLDOUT):
        members = [row for row in rows if row["symbol"].endswith(code)]
        standard = [row["trade"] for row in members if row["trade"] is not None]
        stress = [row["stress"] for row in members if row["trade"] is not None]
        result.append({"expiry": code, "contracts": members, "trades": sum(row["trades"] for row in standard),
                       "wins": sum(row["wins"] for row in standard), "forced": sum(row["forced_closes"] for row in stress),
                       "net_cents": sum(row["net_cents"] for row in standard),
                       "stress_cents": sum(row["net_cents"] for row in stress)})
    return result


def main():
    spot = market_data()["candles"]
    jobs = [(pair, code) for code in (*VALIDATION, *HOLDOUT) for pair in PAIRS]
    rows = []
    with httpx.Client(timeout=20, transport=httpx.HTTPTransport(retries=2)) as client, ThreadPoolExecutor(max_workers=3) as pool:
        for data in pool.map(lambda job: contract(client, *job), jobs):
            row = replay(spot, data)
            rows.append(row)
            print(row["symbol"], row.get("entry_basis_bps"), (row["trade"] or {}).get("net_cents"), flush=True)
    development, testing = group(rows, "validation"), group(rows, "holdout")
    passed = all(row["stress_cents"] > 0 and not row["forced"] for row in testing)
    report = {"source": ORIGIN, "pairs": PAIRS, "budget_cents": BUDGET, "min_edge_bps": MIN_EDGE_BPS,
              "n_test_quarters": len(testing), "positive_all_test_quarters": passed, "approved": False,
              "validation": development, "holdout": testing, "status": "completed", "exit_hours_before_expiry": EXIT_BEFORE_HOURS}
    save_report(report, OUTPUT)
    print("holdout", [(row["expiry"], row["trades"], row["net_cents"], row["stress_cents"]) for row in testing], flush=True)


if __name__ == "__main__":
    main()
