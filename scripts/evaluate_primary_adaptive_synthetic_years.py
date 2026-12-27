"""Replay the published adaptive short strategy on fresh fictional years."""

import json
from functools import partial
from pathlib import Path

from scripts.evaluate_coordinator_adaptive_short_exit import compare
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_coordinator_regime_defense import aggregate, simulated
from scripts.evaluate_spot_vs_futures import STRESS
from scripts.evaluate_walk_forward import save_report
from scripts.publish_primary_coordinator import ADAPTIVE_SHORT_MODE, REPORT as PRIMARY_REPORT


REPORT = Path(".local/coordinator-adaptive-short-fresh-years.json")
SEEDS = tuple(range(976201, 976207))


def main():
    published = json.loads(PRIMARY_REPORT.read_bytes())
    if published["primary_allocation"]["mode"] != ADAPTIVE_SHORT_MODE:
        raise ValueError("The published primary strategy differs from this experiment")
    frozen = Rule(**json.loads(ORIGINAL.read_bytes())["winner"]["rule"])
    years = simulated(frozen, SEEDS, evaluator=partial(compare, selected=("adaptive_slow",)))
    scores = aggregate(years)
    save_report({"strategy": ADAPTIVE_SHORT_MODE, "source": "synthetic", "costs_bps": vars(STRESS),
                 "seeds": SEEDS, "primary_result_key": "adaptive_slow", "scores": scores, "years": years}, REPORT)
    print(scores)


if __name__ == "__main__":
    main()
