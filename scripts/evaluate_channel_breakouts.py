"""Compare range breakouts with the earlier fixed-hold momentum portfolio."""

from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from lab.intraday_evolution import HOUR, HourlyMarket, replay_month
from scripts.audit_adaptive_returns import HISTORY, audit, load_baskets
from scripts.check_five_percent_history import DATA as EARLY
from scripts.evaluate_adaptive_entries import CONFIRMATION, OTHER, PAIRS, PATH, Rule, digest, fetch, periods, play, timestamp
from scripts.evaluate_five_percent import metrics
from scripts.evaluate_monthly_rotation import measured
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import FUTURES, STRESS
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/channel-breakouts.json")
REVIEW_HOURS = 6


@dataclass(frozen=True)
class Breakout:
    entry_hours: int
    exit_hours: int
    market_filter: bool
    vol_target: float | None


def channels(closes, windows):
    result = {}
    for hours in sorted(windows):
        windows_before_close = sliding_window_view(closes[:-1], hours, axis=0)
        upper = np.full_like(closes, np.inf)
        lower = np.full_like(closes, -np.inf)
        upper[hours:] = windows_before_close.max(axis=-1)
        lower[hours:] = windows_before_close.min(axis=-1)
        result[hours] = upper, lower
    return result


class ReentryConfirmation:
    """Track failed breaks and freeze the level of a fresh attempt per side and coin."""

    def __init__(self, pairs, reviews, side, failure_depth, expiry_hours, fast_break):
        self.reviews = reviews
        self.side = side
        self.failure_depth = failure_depth
        self.expiry_hours = expiry_hours
        self.fast_break = fast_break
        self.entry_level = np.zeros(pairs)
        self.blocked = np.zeros((2, pairs), dtype=bool)
        self.level = np.zeros((2, pairs))
        self.count = np.zeros((2, pairs), dtype=int)
        self.failed_at = np.zeros((2, pairs), dtype=int)

    def review(self, hour, price, high, low, held, exit_now, proposed, allowed):
        entries = np.zeros_like(held)
        for index, direction, boundary in ((0, 1, high), (1, -1, low)):
            if self.expiry_hours:
                self.blocked[index] &= hour-self.failed_at[index] < self.expiry_hours
            if self.side in (0, direction):
                breach = direction*(self.entry_level-price)
                failed = exit_now & (held == direction) & (breach >= self.entry_level*self.failure_depth)
                self.blocked[index] |= failed
                self.failed_at[index, failed] = hour
            fresh_break = (held == 0) & (proposed == direction)
            tracking = (held == 0) & self.blocked[index] & allowed(direction)
            continues = tracking & (self.count[index] > 0) & (direction*(price-self.level[index]) > 0)
            starts = tracking & ~continues & fresh_break
            self.level[index, starts] = boundary[starts]
            self.count[index] = np.where(continues, self.count[index]+1, starts.astype(int))
            confirmed = ((self.count[index] >= self.reviews) & (entries == 0)
                         & ((proposed == 0) | (proposed == direction)))
            direct = fresh_break & ~self.blocked[index]
            if self.fast_break:
                # A decisive new break can satisfy the stricter entry by itself.
                excess = direction*(price-boundary)
                direct |= fresh_break & (excess >= boundary*self.fast_break)
            opens = confirmed | direct
            entries[opens] = direction
            self.entry_level[direct] = boundary[direct]
            self.entry_level[confirmed] = self.level[index, confirmed]
            self.blocked[index, opens] = False
            self.count[index, opens] = 0
        return entries


def targets(closes, bands, trend, start, stop, rule, *, review=REVIEW_HOURS, side=0, entry_direction=None,
            reentry_wait_hours=0, reentry_confirm_reviews=0, reentry_confirm_side=0, reentry_failure_depth=0.0,
            reentry_confirm_expiry=0, reentry_fast_break=0.0):
    """Observe the range on completed candles and emit an order for the next open."""
    signals = np.zeros_like(closes, dtype=np.int8)
    held = np.zeros(closes.shape[1], dtype=np.int8)
    last_exit = np.full(closes.shape[1], -reentry_wait_hours-1, dtype=int)
    if reentry_wait_hours and reentry_confirm_reviews:
        raise ValueError("Choose either a waiting time or reentry confirmation")
    confirmation = (ReentryConfirmation(closes.shape[1], reentry_confirm_reviews, reentry_confirm_side,
                                        reentry_failure_depth, reentry_confirm_expiry, reentry_fast_break)
                    if reentry_confirm_reviews else None)
    entry_high, entry_low = bands[rule.entry_hours]
    exit_high, exit_low = bands[rule.exit_hours]
    for i in range(start-1, stop-1, review):
        proposed = np.where(closes[i] > entry_high[i], 1, np.where(closes[i] < entry_low[i], -1, 0))
        if rule.market_filter:
            proposed = np.where(proposed == np.sign(trend[i]), proposed, 0)
        if side:
            proposed = np.where(proposed == side, proposed, 0)
        if entry_direction is not None:
            eligible = (entry_direction[i] == 2) | (entry_direction[i] == proposed)
            proposed = np.where(eligible, proposed, 0)
        invalid = ((held > 0) & (closes[i] < exit_low[i])) | ((held < 0) & (closes[i] > exit_high[i]))
        if reentry_wait_hours:
            proposed = np.where(i-last_exit >= reentry_wait_hours, proposed, 0)
            last_exit[invalid] = i
        if confirmation is not None:
            def allowed(direction):
                eligible = (not side or direction == side) and (not rule.market_filter or direction == np.sign(trend[i]))
                if entry_direction is not None:
                    return eligible & ((entry_direction[i] == 2) | (entry_direction[i] == direction))
                return eligible

            proposed = confirmation.review(i, closes[i], entry_high[i], entry_low[i], held, invalid, proposed, allowed)
        held = np.where(held == 0, proposed, np.where(invalid, 0, held))
        signals[i:min(i+review, stop-1)] = held
    return signals


def study_data(contracts):
    market = HourlyMarket(contracts)
    closes = np.array([[bar["close"] for bar in c["trades"]] for c in contracts.values()]).T
    return market, closes, channels(closes, {24, 72, 96, 168, 336}), market.trends[168][:, 0]


def run(data, months, rule, costs, *, details=False, weights=None, margin_share=.60, side=0, trade_details=False):
    market, closes, bands, trend = data
    rows = []
    for label, start, stop in months:
        positions = targets(closes, bands, trend, start, stop, rule, side=side)
        outcome = replay_month(market, positions, start, stop, 1, costs, BUDGET,
                               forced_close=True, vol_target=rule.vol_target, details=details,
                               weights=weights, margin_share=margin_share, trade_details=trade_details)
        rows.append({"month": label, **outcome})
    return {"series": rows, "summary": metrics(rows)}


def score(run):
    values = sorted(r["return_pct"] for r in run["series"])
    summary = run["summary"]
    return (summary["geometric_pct"] > 0, summary["at_target"], mean(values[:(len(values)+3)//4]),
            summary["geometric_pct"])


def compare_calendar_close(data, rule, costs):
    market, closes, bands, trend = data
    months = periods(market, 2026, last_month=11)
    start, stop = months[0][1], months[-1][2]
    positions = targets(closes, bands, trend, start, stop, rule)
    outcome = replay_month(market, positions, start, stop, 1, costs, BUDGET, forced_close=True,
                           vol_target=rule.vol_target, include_equity=True)
    equity = outcome.pop("equity_cents")
    # November supplies the boundary for October. Terminal cash in November is excluded.
    rows = [measured(label, equity[left-start-1] if left > start else BUDGET, equity[right-start-1])
            for (label, left, _), (_, right, _) in zip(months, months[1:])]
    independent = run(data, months[:-1], rule, costs)
    return {"continuous": {"series": rows, "summary": metrics(rows)}, "monthly_reset": independent}


def main():
    history = study_data(fetch(EARLY, first=timestamp("2023-01-01")-HOUR, end=timestamp("2025-01-01"),
                               allow_estimate=True)["pairs"])
    primary, wide, _ = load_baskets()
    core, expanded = study_data(primary), study_data(wide)
    train = periods(history[0], 2023, 2) + periods(history[0], 2024)
    validation = periods(core[0], 2025)
    candidates = []
    for args in product((96, 168, 336), (24, 72), (False, True), (None, .025)):
        rule = Breakout(*args)
        outcome = run(history, train, rule, STRESS)
        candidates.append({"rule": asdict(rule), "score": score(outcome), "summary": outcome["summary"]})
    finalists = sorted(candidates, key=lambda row: row["score"], reverse=True)[:6]
    for row in finalists:
        outcome = run(core, validation, Breakout(**row["rule"]), STRESS)
        row.update(validation=outcome["summary"], validation_score=score(outcome))
    winner = max(finalists, key=lambda row: row["validation_score"])
    rule = Breakout(**winner["rule"])
    print("Frozen:", winner, flush=True)
    report = {"source": "binance-usdm-perpetual", "budget_cents": BUDGET,
              "snapshot_sha256": {p.name: digest(p) for p in (EARLY, PATH, HISTORY, OTHER, CONFIRMATION)},
              "train": ["2023-02", "2024-12"], "validation": ["2025-01", "2025-12"],
              "test": ["2026-01", "2026-11"], "winner": winner, "candidates": candidates, "results": {}}
    for label, data, pairs, year, last in (
            ("validation_core", core, PAIRS, 2025, 12), ("test_core", core, PAIRS, 2026, 11),
            ("test_expanded", expanded, tuple(wide), 2026, 11)):
        months = periods(data[0], year, last_month=last)
        cases = {}
        for case, costs in (("normal", FUTURES), ("stress", STRESS)):
            cases[case] = {"breakout": audit(run(data, months, rule, costs, details=True)),
                           "previous": audit(play(data[0], months, pairs, Rule(.4, 72), 1, None, costs,
                                                  details=True, forced_close=True))}
            print(label, case, {k: (round(r["summary"]["mean_pct"], 2), r["summary"]["at_target"],
                                    round(r["summary"]["worst_pct"], 2), r["uncompounded"]["trades"])
                                for k, r in cases[case].items()}, flush=True)
        report["results"][label] = {"pairs": pairs, **cases}
    report["calendar_comparison_2026"] = {
        case: compare_calendar_close(core, rule, costs) for case, costs in (("normal", FUTURES), ("stress", STRESS))}
    for case, comparison in report["calendar_comparison_2026"].items():
        print("calendar", case, {k: round(v["summary"]["mean_pct"], 2) for k, v in comparison.items()})
    save_report(report, REPORT)


if __name__ == "__main__":
    main()
