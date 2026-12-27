"""Compare pooled and recency-weighted training on published virtual entries."""

import json
from functools import partial
from pathlib import Path

from scripts.evaluate_coordinator_adaptive_short_exit import SETTINGS, exit_bands
from scripts.evaluate_coordinator_calibrated_forecast import BASE, RULES, Comparison, calibration
from scripts.evaluate_coordinator_entry_quality import historical_windows
from scripts.evaluate_coordinator_failed_entries import WINDOWS, score
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import aggregate, evaluate, simulated
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-pooled-learning.json")
SETTINGS_BY_MODEL = {"pooled": (True, None), "recent180": (True, 180), "recent540": (True, 540),
                     "separate_recent540": (False, 540)}


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    allocations = json.loads(PRIMARY_REPORT.read_bytes())[ADAPTIVE_SHORT_MODE]["monthly"]
    windows = list(historical_windows())
    evaluator = partial(evaluate, band_transform=partial(exit_bands, settings=SETTINGS["adaptive_slow"]))
    experiments, models = {}, {}
    for label, (pooled, half_life) in SETTINGS_BY_MODEL.items():
        model = Comparison(pooled=pooled, half_life_days=half_life, reliability_gate=True)
        rows = evaluator(windows, allocations, frozen, historical=True, exit_candidates=model.replays)
        history = {rule: {period: score(series, *span) for period, span in WINDOWS.items()} for rule, series in rows.items()}
        selected = max(RULES, key=lambda rule: history[rule]["development"]["annualized_pct"])
        experiments[label] = {"selected": selected, "history": history, "calibration": calibration(model.audit, 1735689600)}
        models[label] = model
        print(label, selected, [(period, round(result["annualized_pct"], 2), round(result["hourly_drawdown_pct"], 2))
                                for period, result in history[selected].items()], flush=True)
    chosen = sorted(experiments, key=lambda name: experiments[name]["history"][experiments[name]["selected"]]
                    ["development"]["annualized_pct"], reverse=True)[:2]
    for label in chosen:
        model = models[label]
        selected = experiments[label]["selected"]
        replay = Comparison(model.history, initial_audit=model.audit, reliability_gate=True,
                            pooled=model.pooled, half_life_days=model.half_life_days)
        runs = simulated(frozen, tuple(range(1070101,1070107)),
                         evaluator=partial(evaluator, exit_candidates=partial(replay.replays, selected=(selected,))))
        experiments[label].update(synthetic=aggregate(runs), synthetic_runs=runs)
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "settings": SETTINGS_BY_MODEL,
                 "chosen": chosen, "experiments": experiments}, REPORT)


if __name__ == "__main__":
    main()
