"""Replay the frozen spot ensemble and RL policy on USDⓈ-M perpetuals."""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time
from hashlib import sha256
from pathlib import Path

import httpx
import numpy as np
from fastapi.testclient import TestClient
from scipy.special import expit
from threadpoolctl import threadpool_limits

from lab import day_rl
from lab.main import create_app
from lab.market_day import Moscow
from scripts import evaluate_rl_ensemble_precision as spot
from scripts.evaluate_futures_direction import BUDGET, ORIGIN, WARMUP, load_pair, replay
from scripts.evaluate_spot_vs_futures import FUTURES, STRESS, result_cents, summarize
from scripts.evaluate_walk_forward import save_report


ROOT = Path(".local")
SPOT_REPORT = ROOT / "rl-ensemble-precision.json"
CHECKPOINT = ROOT / "futures-ensemble-rl-checkpoint.json"
OUTPUT = ROOT / "futures-ensemble-rl.json"
WINDOWS = (spot.dates(11, (4, 9, 12, 17, 24, 28)), spot.dates(12, (3, 5, 7, 9, 10, 12)))
HORIZON = 12
COUNT = 288
MODES = ("ensemble", "fitted", "rl", "fitted_rl", "cash")


def scores(snapshot, fit):
    if not snapshot.features:
        return []
    features = [item["name"] for item in snapshot.votes[0][spot.PAIRS[0]]["specialists"]]
    if features + ["trend_adx", "sell_share_centered"] != fit["features"]:
        raise ValueError("Ensemble feature order differs from the saved model.")
    return expit(np.asarray(snapshot.features) @ fit["coefficients"] + fit["intercept"][0])


def recover_checkpoint(reference, reference_hash):
    fit = reference["fit"]
    threshold = fit["thresholds"][str(reference["diagnostic_coverage"])]
    plain = fitted = None
    with TestClient(create_app(ROOT / "research/market-cache.sqlite3", serve_ui=False)) as client:
        market = client.app.state.market

        def verified_day(day):
            row = spot.snapshot(market, date.fromisoformat(day))
            if row.digest != reference["snapshots"][day]:
                raise ValueError(f"{day}: spot candles differ from the original experiment.")
            return row

        for day in reference["rl_days"]:
            row = verified_day(day)
            filtered = spot.select_entries(row, scores(row, fit), threshold)
            plain = spot.run(row, row.votes, "rl_flow", plain)[0]["rl"]
            fitted = spot.run(row, filtered, "rl_flow", fitted)[0]["rl"]
            print("Spot checkpoint", day, fitted["updates"], flush=True)

        for window in reference["windows"]:
            outcomes = {"rl": [], "filtered_rl": []}
            for day in window["dates"]:
                row = verified_day(day)
                filtered = spot.select_entries(row, scores(row, fit), threshold)
                outcomes["rl"].append(spot.run(row, row.votes, "rl_flow_frozen", plain)[1])
                outcomes["filtered_rl"].append(spot.run(row, filtered, "rl_flow_frozen", fitted)[1])
            if any(spot.summarize(rows) != window["standard"][mode] for mode, rows in outcomes.items()):
                raise ValueError("Reconstructed policies did not reproduce the original spot results.")
        print("Reproduced both spot test windows", flush=True)

    return {"spot_report_sha256": reference_hash, "spot_check_reproduced": True,
            "rl_version": day_rl.VERSION, "fit": fit, "threshold": threshold,
            "policies": {"rl": plain, "fitted_rl": fitted}}


def futures_day(day, contracts):
    candles = {pair: snapshot["bars"] for pair, snapshot in contracts.items()}
    start = int(datetime.combine(day, time(), Moscow).timestamp())
    expected = list(range(start - WARMUP * 300, start + COUNT * 300, 300))
    for pair, snapshot in contracts.items():
        if (snapshot["source"], snapshot["origin"], snapshot["pair"], snapshot["day"], snapshot["interval"]) != (
            "binance-usdm-perpetual", ORIGIN, pair, day.isoformat(), "5m"
        ) or [bar["time"] for bar in candles[pair]] != expected or any(
            not bar["closed"] or bar["close_time"] != bar["time"] + 300 for bar in candles[pair]
        ):
            raise ValueError(f"{day} {pair}: invalid USDⓈ-M snapshot.")
    setup = {"count": COUNT, "warmup": WARMUP, "interval": "5m", "horizon": HORIZON}
    return spot.snapshot_from_candles(setup, candles, label_entries=False)


def compare(day, contracts, row, filtered, policies, costs):
    results = {}
    for mode in MODES:
        votes = filtered if mode in ("fitted", "fitted_rl") else row.votes
        directions = () if mode == "cash" else ("up",)
        outcome = replay(day, contracts, votes, directions, costs, horizon=HORIZON,
                         entry_cutoff=COUNT - 1 - HORIZON, frozen_policy=policies.get(mode), signal_exits=True)
        results[mode] = result_cents(outcome)
        if mode in policies:
            results[mode].update(rl_updates=outcome["rl_updates"], rl_actions=outcome["rl_actions"])
    return results


def totals(daily):
    result = {}
    for case in ("standard", "stress"):
        result[case] = {}
        for mode in MODES:
            rows = [day[case][mode] for day in daily]
            row = summarize(rows)
            row["win_rate"] = row["wins"] / row["trades"] if row["trades"] else None
            row["rl_updates"] = sum(row_.get("rl_updates", 0) for row_ in rows)
            result[case][mode] = row
    return result


def main():
    reference_raw = SPOT_REPORT.read_bytes()
    reference = json.loads(reference_raw)
    if max(reference["validation_days"]) >= WINDOWS[0][0].isoformat():
        raise ValueError("Futures test dates must follow spot validation.")
    reference_hash = sha256(reference_raw).hexdigest()
    with threadpool_limits(limits=1):
        checkpoint = recover_checkpoint(reference, reference_hash)
        save_report(checkpoint, CHECKPOINT)
        report = {"source": "binance-usdm-perpetual", "origin": ORIGIN, "pairs": spot.PAIRS,
                  "interval": "5m", "direction": "long", "horizon_minutes": HORIZON * 5,
                  "daily_budget_cents": BUDGET * 100, "entry_allocation_pct": 20,
                  "candles_per_pair_per_day": COUNT, "warmup_bars": WARMUP,
                  "costs": vars(FUTURES), "stress_costs": vars(STRESS),
                  "checkpoint_sha256": sha256(CHECKPOINT.read_bytes()).hexdigest(),
                  "spot_report_sha256": reference_hash, "spot_fit_dates": reference["fit_days"],
                  "spot_rl_dates": reference["rl_days"], "spot_validation_dates": reference["validation_days"],
                  "spot_validation_eligible": reference["eligible_on_validation"],
                  "threshold": checkpoint["threshold"], "windows": []}
        with httpx.Client(base_url=ORIGIN, timeout=16, transport=httpx.HTTPTransport(retries=2)) as client, \
                ThreadPoolExecutor(max_workers=3) as pool:
            for dates in WINDOWS:
                daily = {}
                for day in dates:
                    jobs = pool.map(lambda pair: load_pair(client, day, pair, "5m", require_flow=True), spot.PAIRS)
                    contracts = dict(zip(spot.PAIRS, jobs, strict=True))
                    row = futures_day(day, contracts)
                    filtered = spot.select_entries(row, scores(row, checkpoint["fit"]), checkpoint["threshold"])
                    daily[day.isoformat()] = {
                        "snapshot_sha256": sha256(json.dumps(contracts, sort_keys=True).encode()).hexdigest(),
                        "ensemble_candidates": len(row.candidates),
                        "fitted_candidates": sum(vote["vote"] == "up" for votes in filtered for vote in votes.values()),
                        "standard": compare(day, contracts, row, filtered, checkpoint["policies"], FUTURES),
                        "stress": compare(day, contracts, row, filtered, checkpoint["policies"], STRESS),
                    }
                    print("Futures", day, daily[day.isoformat()]["standard"]["fitted_rl"], flush=True)
                report["windows"].append({"daily": daily, "totals": totals(daily.values())})
        report["combined"] = totals([row for window in report["windows"] for row in window["daily"].values()])
        save_report(report, OUTPUT)
        print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
