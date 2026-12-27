"""Compare fixed and signal-dependent channel exits for coordinator shorts."""

import json
from functools import partial
from pathlib import Path

import numpy as np

from scripts.evaluate_channel_breakouts import channels
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_failed_entries import WINDOWS, score
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import BASE, aggregate, evaluate, simulated
from scripts.evaluate_coordinator_relative_pairs import control_replays
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ACTIVE_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-adaptive-short-exit.json")
SETTINGS = {"48h": (48, 48, 0), "72h": (72, 72, 0), "120h": (120, 120, 0),
            "144h": (144, 144, 0), "adaptive_mild": (72, 120, -.5),
            "adaptive_fast": (48, 120, -.5), "adaptive_slow": (72, 144, -.75)}


def exit_bands(data, bands, settings):
    fast, slow, threshold = settings
    market, closes, original, _ = data
    limits = channels(closes, {fast, slow})
    strong_decline = market.trends[168][:, :1] < threshold
    high = np.where(strong_decline, limits[slow][0], limits[fast][0])
    return {**bands, 24: (np.minimum(high, original[24][0]*1.02), bands[24][1])}


def compare(windows, allocations, frozen, *, selected=SETTINGS, historical=False):
    result = {BASE: evaluate(windows, allocations, frozen, historical=historical, exit_candidates=control_replays)[BASE]}
    for key in selected:
        transform = partial(exit_bands, settings=SETTINGS[key])
        result[key] = evaluate(windows, allocations, frozen, exit_candidates=control_replays,
                               band_transform=transform)[BASE]
    return result


def main():
    allocations = json.loads(PRIMARY_REPORT.read_text(encoding="utf-8"))[ACTIVE_MODE]["monthly"]
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    rows = compare(list(historical_windows()), allocations, frozen, historical=True)
    history = {key: {period: score(months, *span) for period, span in WINDOWS.items()} for key, months in rows.items()}
    chosen = [max(group, key=lambda key: history[key]["development"]["annualized_pct"])
              for group in (("48h", "72h", "120h", "144h"), ("adaptive_mild", "adaptive_fast", "adaptive_slow"))]
    for key, windows in history.items():
        print(key, [(period, round(s["annualized_pct"], 2), round(s["hourly_drawdown_pct"], 2))
                    for period, s in windows.items()], flush=True)
    synthetic = simulated(frozen, tuple(range(943501, 943506)), evaluator=partial(compare, selected=chosen))
    save_report({"strategy": ACTIVE_MODE, "settings": SETTINGS, "chosen_before_2025": chosen,
                 "historical": history, "synthetic": aggregate(synthetic), "synthetic_runs": synthetic}, REPORT)


if __name__ == "__main__":
    main()
