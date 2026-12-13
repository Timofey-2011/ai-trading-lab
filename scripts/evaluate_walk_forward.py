"""Run a reproducible walk-forward study entirely on local virtual portfolios."""

import argparse
import json
import os
from dataclasses import asdict
from datetime import date
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import sklearn
from fastapi.testclient import TestClient
from threadpoolctl import threadpool_limits

from lab.execution import ExecutionCosts
from lab.main import create_app
from lab.market import FEATURED, SYMBOL
from lab.research_archive import ROOT, read_minutes, write_minutes
from lab.research_data import FEATURES, TIMEFRAMES, load_minutes, prepare_day
from lab.walk_forward import SEED, evaluate_window, folds
from scripts.track_research import tracked_run


DEFAULT_DAYS = tuple(date(2026, 1, day) for day in (3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25))


def save_report(report, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, encoding="utf-8", mode="w", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(report, handle, ensure_ascii=False, allow_nan=False, indent=2)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_snapshot(market, day, pairs, costs):
    stored = read_minutes(ROOT, day, pairs)
    if stored is None:
        minutes, provenance = load_minutes(market, day, pairs)
        write_minutes(ROOT, day, minutes, provenance)
    else:
        minutes, provenance = stored
    snapshot = prepare_day(day, minutes, provenance, costs, budget=250_000)
    return snapshot, len(next(iter(minutes.values())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", nargs="+", type=date.fromisoformat, default=DEFAULT_DAYS)
    parser.add_argument("--pairs", nargs="+", default=FEATURED)
    parser.add_argument("--train-days", type=int, default=4)
    parser.add_argument("--validation-days", type=int, default=2)
    parser.add_argument("--test-days", type=int, default=2)
    parser.add_argument("--holdout-days", type=int, default=2)
    parser.add_argument("--spread-bps", type=int, default=4)
    parser.add_argument("--slippage-bps", type=int, default=3)
    parser.add_argument("--random-runs", type=int, default=20)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", choices=("logistic", "lightgbm"), default="logistic")
    parser.add_argument("--track", action="store_true", help="Log to local MLflow.")
    args = parser.parse_args()
    if args.output is None:
        filename = "walk-forward.json" if args.model == "logistic" else "walk-forward-lightgbm.json"
        args.output = ROOT.parent / filename
    if not 2 <= len(set(args.pairs)) == len(args.pairs) <= 8 or any(
        pair != pair.upper() or not SYMBOL.fullmatch(pair) for pair in args.pairs
    ):
        parser.error("Provide 2–8 distinct uppercase USDT pairs.")
    if not 1 <= args.random_runs <= 100 or any(not 0 <= value <= 100 for value in (args.spread_bps, args.slippage_bps)):
        parser.error("Random runs must be 1–100 and cost parameters 0–100 bps.")
    if len(args.days) > 40:
        parser.error("Provide no more than 40 days per run.")
    try:
        windows = list(folds(sorted(args.days), args.train_days, args.validation_days,
                             args.test_days, args.holdout_days))
    except ValueError as error:
        parser.error(str(error))

    costs = ExecutionCosts(10, args.spread_bps, args.slippage_bps)
    report = {"version": 1, "seed": SEED, "model": args.model, "scikit_learn": sklearn.__version__, "status": "running",
              "numpy": np.__version__, "pairs": list(args.pairs), "timeframes": list(TIMEFRAMES), "features": FEATURES,
              "costs": asdict(costs), "snapshots": {}, "windows": []}
    if args.model == "lightgbm":
        report["lightgbm"] = version("lightgbm")
    snapshots = {}
    tracking_params = {"model": args.model, "seed": SEED, "pairs": ",".join(args.pairs),
                       "train_days": args.train_days, "validation_days": args.validation_days,
                       "test_days": args.test_days, "holdout_days": args.holdout_days, **asdict(costs)}
    with (TestClient(create_app(ROOT / "market-cache.sqlite3", serve_ui=False)) as client, threadpool_limits(limits=1),
          tracked_run(ROOT, args.track, tracking_params) as tracked):
        if tracked:
            import mlflow

            report["mlflow_run_id"] = tracked.info.run_id
        for step, (phase, train, validation, test) in enumerate(windows):
            for day in (*train, *validation, *test):
                if day in snapshots:
                    continue
                snapshot, size = load_snapshot(client.app.state.market, day, args.pairs, costs)
                snapshots[day] = snapshot
                correlations = [[float(value) if np.isfinite(value) else None for value in row]
                                for row in snapshot.correlation]
                report["snapshots"][day.isoformat()] = {**snapshot.provenance, "minutes_per_pair": size,
                                                       "correlation_last_48_returns": correlations}
                print("snapshot", day, snapshot.provenance["minutes_sha256"], flush=True)
            metrics = evaluate_window(*(list(map(snapshots.__getitem__, group)) for group in (train, validation, test)),
                                      args.random_runs, args.model)
            report["windows"].append({
                "phase": phase,
                **{name: [day.isoformat() for day in group] for name, group in
                   zip(("train", "validation", "test"), (train, validation, test), strict=True)},
                **metrics,
            })
            save_report(report, args.output)
            net = sum(day["meta"]["net_cents"] for day in metrics["days"])
            if tracked:
                mlflow.log_metrics({f"{phase}_meta_net_cents": net, f"{phase}_entry_brier": metrics["entry_test"]["brier"]},
                                   step=step)
            print(phase, test[0], test[-1], "brier", round(metrics["entry_test"]["brier"], 4),
                  "net_cents", net, flush=True)
        report["status"] = "completed"
        save_report(report, args.output)
        if tracked:
            mlflow.log_artifact(str(args.output))
    print(args.output.resolve())


if __name__ == "__main__":
    main()
