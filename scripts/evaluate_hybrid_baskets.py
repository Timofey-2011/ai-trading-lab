"""Compare the updated hybrid across three synchronized historical baskets."""

import json
from pathlib import Path

from scripts.audit_adaptive_returns import load_baskets
from scripts.audit_coordinator_losses import replay_archives
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_chop import diagnostics
from scripts.evaluate_coordinator_hybrid import CONTROLS, HYBRID, REFINEMENTS
from scripts.evaluate_coordinator_netting import ORIGINAL, Rule
from scripts.evaluate_hybrid_synthetic_years import run_windows
from scripts.evaluate_intraday_evolution import EXTRA_PAIRS, periods
from scripts.evaluate_rotation_agents import TRANSFER
from scripts.evaluate_synthetic_year import PAIRS
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/hybrid-basket-comparison.json")
BASKETS = {"3": PAIRS, "6": (*PAIRS, *TRANSFER), "9": (*PAIRS, *TRANSFER, *EXTRA_PAIRS)}
RULES = {"primary": CONTROLS["primary"], "hybrid": HYBRID, "new_hybrid": REFINEMENTS["daily_exit_with_2pct_buffer"]}


def aligned(pairs):
    start = max(series["trades"][0]["time"] for series in pairs.values())
    end = min(series["trades"][-1]["time"] for series in pairs.values())
    return {
        pair: {
            key: [row for row in rows if start <= row["time"] <= end] if key != "funding" else
            [row for row in rows if start*1000 <= row["time_ms"] < (end+3600)*1000]
            for key, rows in series.items()
        }
        for pair, series in pairs.items()
    }


def historical_baskets():
    archives = replay_archives()
    recent = load_baskets()[1]
    segments = []
    for core, years in archives[1:3]:
        year = years[0][0]
        extra = json.loads(Path(f".local/full-{year}-expanded-futures.json").read_text(encoding="utf-8"))["pairs"]
        segments.append((aligned({**core, **extra}), years))
    segments.append((recent, archives[-1][1]))
    return segments


def main():
    frozen = Rule(**json.loads(ORIGINAL.read_text(encoding="utf-8"))["winner"]["rule"])
    segments = historical_baskets()
    report = {}
    for label, pairs in BASKETS.items():
        windows = []
        for contracts, years in segments:
            data = study_data({pair: contracts[pair] for pair in pairs})
            for year, first, last in years:
                windows.extend((data, None, *month) for month in periods(data[0], year, first, last))
        monthly = run_windows(windows, frozen, RULES)
        summary = {key: {"full": diagnostics(rows), "years": {
            str(year): diagnostics([row for row in rows if row["month"].startswith(str(year))])
            for year in range(2023, 2027)},
            "recent": diagnostics([row for row in rows if row["month"] >= "2025-01"])}
            for key, rows in monthly.items()}
        report[label] = {"pairs": pairs, "summary": summary, "monthly": monthly}
        print(label, {key: round(view["full"]["compounded_pct"], 2) for key, view in summary.items()}, flush=True)
    save_report({"source": "historical", "baskets": report}, REPORT)


if __name__ == "__main__":
    main()
