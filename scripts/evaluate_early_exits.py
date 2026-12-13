"""Compare exits on fixed virtual entries with causal next-open execution."""

from collections import defaultdict

import numpy as np
from fastapi.testclient import TestClient

from lab.main import create_app
from scripts.evaluate_day_research import snapshot
from scripts.evaluate_matched_entries import HORIZON


DAYS = ("05-03", "05-06", "05-09", "05-12", "05-15", "05-18", "05-22", "05-25")
BUFFERS_BPS = (0, 5)


def exit_outcomes(bars, entry, fee):
    final = entry + HORIZON
    cost = bars[entry]["open"] * (1 + fee)

    def net(price):
        return price * (1 - fee) / cost - 1

    outcomes = {"timer": (net(bars[final]["open"]), HORIZON)}
    for buffer in BUFFERS_BPS:
        exit_index = next((index + 1 for index in range(entry, final)
                           if net(bars[index]["close"]) > buffer / 10_000), final)
        outcomes[buffer] = (net(bars[exit_index]["open"]), exit_index - entry)
    peak = max(net(bar["high"]) for bar in bars[entry:final])
    trough = min(net(bar["low"]) for bar in bars[entry:final])
    open_peak = max(net(bars[index]["open"]) for index in range(entry + 1, final + 1))
    return outcomes, peak, trough, open_peak


def fixed_entries(day):
    setup, _, _, candidates = day
    free_at = defaultdict(lambda: -1)
    for cursor, pair, _, _ in candidates:
        entry = setup["warmup"] + cursor + 1
        if entry >= free_at[pair]:
            yield entry, pair
            free_at[pair] = entry + HORIZON


def main():
    rows = defaultdict(list)
    diagnostics = []
    with TestClient(create_app()) as client:
        for date in DAYS:
            day = snapshot(client.app.state.market, date, horizons=(HORIZON,))
            setup, candles, _, _ = day
            daily = defaultdict(list)
            for entry, pair in fixed_entries(day):
                outcomes, peak, trough, open_peak = exit_outcomes(candles[pair], entry, setup["fee_bps"] / 10_000)
                diagnostics.append((outcomes["timer"][0], peak, trough, open_peak))
                for policy, outcome in outcomes.items():
                    rows[policy].append(outcome)
                    daily[policy].append(outcome[0])
            print("day", date, "count", len(daily["timer"]),
                  "mean_bps", {key: round(10_000 * np.mean(values), 2) for key, values in daily.items()}, flush=True)

    baseline = np.asarray(rows["timer"])[:, 0]
    for policy, outcomes in rows.items():
        returns, holds = np.asarray(outcomes).T
        print("policy", policy, "count", len(returns), "wins", int((returns > 0).sum()),
              "mean_bps", 10_000 * returns.mean(), "early", int((holds < HORIZON).sum()),
              "early_losses", int(((holds < HORIZON) & (returns <= 0)).sum()),
              "better", int((returns > baseline).sum()), "worse", int((returns < baseline).sum()))
    timer, peak, trough, open_peak = np.asarray(diagnostics).T
    lost = timer <= 0
    print("diagnostics", "losing_or_even_timer", int(lost.sum()),
          "intrabar_positive", int((lost & (peak > 0)).sum()),
          "next_open_positive", int((lost & (open_peak > 0)).sum()),
          "peak_mean_bps", 10_000 * peak.mean(), "trough_mean_bps", 10_000 * trough.mean())


if __name__ == "__main__":
    main()
