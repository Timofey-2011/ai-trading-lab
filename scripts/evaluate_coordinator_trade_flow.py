"""Test public hourly trade-flow features in virtual replay."""

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
from io import BytesIO, TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

import httpx
import numpy as np

from lab.intraday_evolution import rolling_mean
from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_calibrated_forecast import BASE, RULES, Comparison, calibration
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_failed_entries import WINDOWS, score
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import evaluate
from scripts.evaluate_slow_trend import PAIRS
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, REPORT as PRIMARY_REPORT


ROOT = Path(".local/research/coordinator-hourly-flow")
REPORT = Path(".local/coordinator-trade-flow.json")


def fetch(client, pair, month):
    filename = ROOT / f"{pair}-{month}.json"
    url = f"https://data.binance.vision/data/futures/um/monthly/klines/{pair}/1h/{pair}-1h-{month}.zip"
    if filename.exists():
        return json.loads(filename.read_bytes())
    for attempt in range(3):
        try:
            response = client.get(url)
            if response.status_code == 404:
                return {"source": url, "rows": []}
            response.raise_for_status()
            with ZipFile(BytesIO(response.content)) as archive:
                with TextIOWrapper(archive.open(archive.namelist()[0]), encoding="utf-8") as file:
                    rows = [[int(r[0])//1000, float(r[4]), float(r[7]), float(r[10]), int(r[8])]
                            for r in csv.reader(file) if r and r[0].isdigit()]
            result = {"source": url, "rows": rows}
            save_report(result, filename)
            return result
        except httpx.HTTPError:
            if attempt == 2:
                return {"source": url, "rows": []}


def acquire(windows):
    periods = set()
    for data, _, _, _, _ in windows:
        for timestamp in data[0].times[::24]:
            periods.add(datetime.fromtimestamp(int(timestamp), timezone.utc).strftime("%Y-%m"))
        periods.add(datetime.fromtimestamp(int(data[0].times[-1]), timezone.utc).strftime("%Y-%m"))
    keys = [(pair, month) for pair in PAIRS for month in sorted(periods)]
    index = {pair: {} for pair in PAIRS}
    downloaded = 0
    with httpx.Client(timeout=12, limits=httpx.Limits(max_connections=12)) as client:
        with ThreadPoolExecutor(max_workers=12) as pool:
            results = pool.map(lambda key: fetch(client, *key), keys)
            for count, ((pair, _), result) in enumerate(zip(keys, results, strict=True), 1):
                if result["rows"]:
                    downloaded += 1
                    index[pair].update({row[0]: row[1:] for row in result["rows"]})
                if count % 50 == 0:
                    print(f"{count}/{len(keys)} monthly archives checked", flush=True)
    return index, {"archives": len(keys), "received": downloaded}


class FlowFeatures:
    def __init__(self, index):
        self.index = index
        self.market = None
        self.covered = 0
        self.total = 0

    def __call__(self, data, at, pairs, direction):
        market, closes = data[:2]
        if market is not self.market:
            self.market = market
            values = np.asarray([[self.index[pair].get(int(t), (np.nan,)*4)
                                  for pair in PAIRS] for t in market.times])
            valid = np.isfinite(values).all(axis=2) & np.isclose(values[:, :, 0], closes, rtol=1e-8, atol=1e-8)
            quote = np.where(valid, values[:, :, 1], 0.)
            buyer = np.where(valid, values[:, :, 2], 0.)
            flow = np.where(quote > 0, (2*buyer-quote)/np.maximum(quote, 1e-10), 0.)
            volume_average = rolling_mean(quote, 48)
            coverage = rolling_mean(valid.astype(float), 48) > .999
            self.features = np.stack((flow, rolling_mean(flow, 6), rolling_mean(flow, 24),
                                      flow[:, 0:1]+np.zeros_like(flow),
                                      np.log1p(quote/np.maximum(volume_average, 1e-10))), axis=-1)
            self.valid = coverage & coverage[:, :1]
        extra = self.features[at, pairs].copy()
        extra[:, :4] *= direction[:, None]
        valid = self.valid[at, pairs]
        extra[~valid] = np.nan
        self.covered += int(valid.sum())
        self.total += len(at)
        return extra


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    allocations = json.loads(PRIMARY_REPORT.read_bytes())[ADAPTIVE_SHORT_MODE]["monthly"]
    windows = list(historical_windows())
    index, coverage = acquire(windows)
    features = FlowFeatures(index)
    comparison = Comparison(extra_features=features)
    monthly = evaluate(windows, allocations, frozen, historical=True,
                       band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]),
                       exit_candidates=comparison.replays)
    history = {key: {label: score(series, *span) for label, span in WINDOWS.items()} for key, series in monthly.items()}
    shortlist = sorted(RULES, key=lambda rule: history[rule]["development"]["annualized_pct"], reverse=True)[:3]
    for key in (BASE, *shortlist):
        print(key, [(label, round(result["annualized_pct"], 2), round(result["hourly_drawdown_pct"], 2))
                    for label, result in history[key].items()], flush=True)
    coverage.update(entries=features.total, entries_with_flow=features.covered)
    quality = calibration(comparison.audit, 1735689600)
    print("Coverage", coverage, "calibration", quality, flush=True)
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "source": "Binance public USD-M hourly klines",
                 "coverage": coverage, "shortlisted": shortlist, "history": history, "calibration_later": quality,
                 "historical_predictions": comparison.audit}, REPORT)


if __name__ == "__main__":
    main()
