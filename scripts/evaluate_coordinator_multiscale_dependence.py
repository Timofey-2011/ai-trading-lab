"""Validate a multiple-horizon dependence diagnostic on non-overlapping artificial returns."""

import json
from functools import partial
from pathlib import Path

import numpy as np

from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_forecast_targets import collect_entries
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import evaluate
from scripts.evaluate_coordinator_signal_detection import dependence_scores, synthetic_returns
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-multiscale-dependence.json")
HOURS = 1440
BLOCKS = (1, 6, 24)
CUTOFF = 1735689600
CALIBRATION_COUNT = 1024
VALIDATION_COUNT = 400


def block_sums(returns, hours):
    count = len(returns)//hours
    return np.asarray(returns)[-count*hours:].reshape(count, hours).sum(axis=1)


def scores(returns):
    return {str(hours): dependence_scores(block_sums(returns, hours))["robust_product"] for hours in BLOCKS}


def generate(seed, kind, hours=HOURS):
    if kind == "null":
        return synthetic_returns(seed, hours, 0.)
    if kind == "null_clustered":
        return synthetic_returns(seed, hours, 0., clustered=True)
    scale, phi = {"hourly_positive": (1, .35), "six_hour_positive": (6, .35),
                  "daily_positive": (24, .35), "daily_negative": (24, -.35)}[kind]
    rng = np.random.default_rng(seed+100000)
    latent = synthetic_returns(seed, hours//scale, phi)
    noise = rng.normal(size=(len(latent), scale))
    # A known dependent block component plus independent within-block variation.
    return (noise+2*latent[:, None]/np.sqrt(scale)).reshape(-1)


def null_threshold():
    maxima = []
    for kind, offset in (("null", 0), ("null_clustered", 10000)):
        for seed in range(1117101+offset, 1117101+offset+CALIBRATION_COUNT):
            maxima.append(max(abs(value) for value in scores(generate(seed, kind)).values()))
    return float(np.quantile(maxima, .99, method="higher"))


def validate(threshold):
    result = {}
    for index, kind in enumerate(("null", "null_clustered", "hourly_positive", "six_hour_positive", "daily_positive", "daily_negative")):
        samples = [scores(generate(seed, kind)) for seed in range(1137101+index*1000, 1137101+index*1000+VALIDATION_COUNT)]
        result[kind] = {"count": len(samples), "family_detection_uncorrected": float(np.mean([
            max(map(abs, sample.values())) >= 2.576 for sample in samples])),
                        "family_detection_corrected": float(np.mean([
            max(map(abs, sample.values())) >= threshold for sample in samples])),
                        "corrected_by_horizon": {str(hours): float(np.mean([abs(sample[str(hours)]) >= threshold for sample in samples]))
                                                 for hours in BLOCKS}}
    return result


def collect(rows, threshold, data, trend, breakout, first, last):
    start = len(rows)
    result = collect_entries(rows, data, trend, breakout, first, last)
    market, closes = data[:2]
    log_price = np.log(closes[:, 0])
    for row in rows[start:]:
        at = int(np.searchsorted(market.times, row["utc"]))
        if at <= HOURS:
            continue
        values = scores(np.diff(log_price[at-HOURS-1:at]))
        row["dependence_scores"] = values
        row["detected"] = any(abs(value) >= threshold for value in values.values())
    return result


def main():
    threshold = null_threshold()
    controls = validate(threshold)
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    allocations = json.loads(PRIMARY_REPORT.read_bytes())[ADAPTIVE_SHORT_MODE]["monthly"]
    rows = []
    evaluate(historical_windows(), allocations, frozen, historical=True,
             band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]),
             exit_candidates=partial(collect, rows, threshold))
    historical = {}
    for leg in ("trend", "breakout"):
        late = [r for r in rows if r["leg"] == leg and r["utc"] >= CUTOFF]
        complete = [r for r in late if "detected" in r]
        detected = [r for r in complete if r["detected"]]
        historical[leg] = {"entries": len(late), "complete": len(complete), "flagged": len(detected),
                           "flagged_by_horizon": {str(hours): sum(abs(r["dependence_scores"][str(hours)]) >= threshold for r in complete)
                                                  for hours in BLOCKS}}
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "lookback_hours": HOURS, "nonoverlapping_blocks_hours": BLOCKS,
                 "threshold": threshold, "calibration_windows": 2*CALIBRATION_COUNT,
                 "validation": controls, "historical": historical}, REPORT)
    print("Corrected threshold", threshold, flush=True)
    print(controls, flush=True)
    print("Historical", historical, flush=True)


if __name__ == "__main__":
    main()
