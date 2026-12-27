"""Audit chronological selection and concentration of virtual forecast scores."""

import json
from pathlib import Path

import numpy as np

from scripts.audit_virtual_range_horizon_phases import HORIZONS, OFFSETS
from scripts.evaluate_walk_forward import save_report


CANDIDATES = tuple((str(horizon), str(offset), method) for horizon in HORIZONS for offset in OFFSETS
                   for method in ("logistic", "logistic_half")) + tuple(("12", "combined_nonoverlap", method)
                                                                         for method in ("logistic", "logistic_half"))


def block_score(row, candidate):
    horizon, offset, method = candidate
    offsets = map(str, OFFSETS) if offset == "combined_nonoverlap" else (offset,)
    values = [row["horizons"][horizon][key]["all"] for key in offsets]
    return np.array([sum(value["methods"][method]["brier_sum"] for value in values),
                     sum(value["count"] for value in values)], dtype=float)


def score(rows, candidate):
    sums = np.sum([block_score(row, candidate) for row in rows], axis=0)
    return float(sums[0]/sums[1]) if sums[1] else None


def select(rows):
    scores = {candidate: score(rows, candidate) for candidate in CANDIDATES}
    return min((candidate for candidate in scores if scores[candidate] is not None), key=scores.get)


def diagnostics(blocks, candidate, *, trials=5000):
    values = np.asarray([np.sum([block_score(row, candidate) for row in block], axis=0) for block in blocks])
    values = values[values[:, 1] > 0]
    if not len(values):
        return {"count": 0}
    total = values.sum(axis=0)
    rng = np.random.default_rng(1280101)
    picks = rng.integers(len(values), size=(trials, len(values)))
    boot = values[picks].sum(axis=1)
    advantage = .25*values[:, 1]-values[:, 0]
    remove = np.argsort(advantage)[-min(3, len(values)-1):] if len(values) > 1 else np.empty(0, dtype=int)
    remaining = np.delete(values, remove, axis=0).sum(axis=0)
    return {"count": int(total[1]), "blocks": len(values), "brier": float(total[0]/total[1]),
            "brier_minus_neutral_95": np.quantile(boot[:, 0]/boot[:, 1]-.25, [.025, .975]).tolist(),
            "blocks_better_than_neutral": int(np.count_nonzero(advantage > 0)),
            "brier_after_removing_three_best_blocks": float(remaining[0]/remaining[1]) if remaining[1] else None}


def main():
    first = json.loads(Path(".local/virtual-range-horizon-phases.json").read_bytes())
    second = json.loads(Path(".local/virtual-range-horizon-phases-fresh.json").read_bytes())
    history = first["historical_months"]
    early = [row for row in history if row["month"] < "2024-01"]
    late = [row for row in history if row["month"] >= "2024-01"]
    chosen = select(early)
    fixed = ("12", "combined_nonoverlap", "logistic")
    report = {"source": "saved virtual forecast observations", "historical": {
        "selected_on_early": chosen, "early": diagnostics([[row] for row in early], chosen),
        "later": diagnostics([[row] for row in late], chosen),
        "fixed_12h_later": diagnostics([[row] for row in late], fixed), "forward_years": {}}, "artificial": {}}
    for year in range(2021, 2027):
        prefix = [row for row in history if int(row["month"][:4]) < year]
        future = [row for row in history if int(row["month"][:4]) == year]
        if not prefix or not future:
            continue
        candidate = select(prefix)
        report["historical"]["forward_years"][str(year)] = {"candidate": candidate, "result": diagnostics([[row] for row in future], candidate)}
    for name in first["runs"]:
        train = [run["months"] for run in first["runs"][name]]
        test = [run["months"] for run in second["runs"][name]]
        chosen = select([row for block in train for row in block])
        report["artificial"][name] = {"selected_on_first": chosen, "first": diagnostics(train, chosen),
                                     "independent": diagnostics(test, chosen), "fixed_12h_independent": diagnostics(test, fixed)}
    save_report(report, Path(".local/virtual-range-selection-audit.json"))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
