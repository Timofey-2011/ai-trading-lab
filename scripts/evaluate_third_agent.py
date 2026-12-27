"""Test a relative-reversal agent alongside the two frozen virtual sleeves."""

import json
from pathlib import Path
from statistics import median

import numpy as np

from lab.intraday_evolution import replay_month
from scripts.audit_coordinator_losses import replay_archives
from scripts.evaluate_adaptive_entries import periods
from scripts.evaluate_channel_breakouts import study_data
from scripts.evaluate_coordinator_chop import diagnostics
from scripts.evaluate_coordinator_risk_limits import BEAR_REPORT, HISTORICAL_REPORT, read
from scripts.evaluate_slow_trend import BUDGET
from scripts.evaluate_spot_vs_futures import STRESS
from scripts.evaluate_synthetic_bear_year import REGIMES, bear_moves
from scripts.evaluate_synthetic_year import PAIRS, PRIMARY, YEAR, fictional_contracts, full_months
from scripts.evaluate_walk_forward import save_report


REPORT = Path(".local/third-agent.json")
REVIEW = 6
HORIZON = 24
FIT = 14*24
ENTRY = 2.0
EXIT = .75


def relative_scores(closes):
    log_price = np.log(closes)
    each_return = log_price[HORIZON:] - log_price[:-HORIZON]
    relative = (len(PAIRS)*each_return - each_return.sum(axis=1, keepdims=True))/(len(PAIRS)-1)
    # The reference sample ends before the 24-hour price move being scored.
    prefix = np.vstack((np.zeros((1, len(PAIRS))), np.cumsum(relative, axis=0)))
    squares = np.vstack((np.zeros((1, len(PAIRS))), np.cumsum(relative**2, axis=0)))
    indices = np.arange(FIT+HORIZON, len(relative))
    right = indices-HORIZON+1
    left = right-FIT
    mean = (prefix[right]-prefix[left])/FIT
    variance = (squares[right]-squares[left])/FIT-mean**2
    score = np.zeros_like(closes)
    volatility = np.sqrt(np.maximum(variance, 0))
    score[indices+HORIZON] = np.divide(relative[indices]-mean, volatility,
                                      out=np.zeros_like(volatility), where=volatility > 1e-8)
    btc_move = np.r_[np.zeros(HORIZON), each_return[:, 0]]
    return score, btc_move


def reversal_signals(score, btc_move, start, stop, *, market_filter):
    signals = np.zeros_like(score, dtype=np.int8)
    positions = np.zeros(score.shape[1], dtype=np.int8)
    opened = np.zeros(score.shape[1], dtype=int)
    for i in range(start-1, stop-1, REVIEW):
        z = score[i]
        holding = positions != 0
        closing = holding & ((z*positions >= -EXIT) | (i-opened >= HORIZON))
        allowed = not market_filter or abs(btc_move[i]) < .02
        opening = ~holding & (abs(z) >= ENTRY) & allowed
        positions[closing] = 0
        positions[opening] = -np.sign(z[opening]).astype(np.int8)
        opened[opening] = i
        signals[i:min(i+REVIEW, stop-1)] = positions
    return signals


def rebound_signals(closes, btc_move, start, stop):
    """Test a short holding period after a broad fall and an observed bounce."""
    bounce = np.zeros_like(closes, dtype=bool)
    bounce[REVIEW:] = closes[REVIEW:] >= 1.008*closes[:-REVIEW]
    signals = np.zeros_like(bounce, dtype=np.int8)
    held_until = np.zeros(closes.shape[1], dtype=int)
    for i in range(start-1, stop-1, REVIEW):
        holding = i < held_until
        opening = ~holding & (btc_move[i] < -.04) & bounce[i, 0] & bounce[i]
        held_until[opening] = i+HORIZON
        signals[i:min(i+REVIEW, stop-1)] = holding | opening
    return signals


def third_leg(archives, windows):
    output = {"reversion": [], "reversion_quiet_btc": [], "market_rebound": []}
    for contracts, years in archives:
        market, closes, _, _ = study_data(contracts)
        score, btc_move = relative_scores(closes)
        for year, first_month, last_month in years:
            for month, start, stop in windows(market, year, first_month, last_month):
                for name in output:
                    if name == "market_rebound":
                        signals = rebound_signals(closes, btc_move, start, stop)
                    else:
                        signals = reversal_signals(score, btc_move, start, stop,
                                                   market_filter=name == "reversion_quiet_btc")
                    result = replay_month(market, signals, start, stop, 1, STRESS, BUDGET,
                                          forced_close=True, margin_share=1, vol_target=.025)
                    output[name].append({"month": month, "return_pct": result["return_pct"], "trades": result["trades"]})
    return output


def compare(base, variants):
    rows = {"main": base}
    for share in (.10, .20):
        rows[f"cash_{share:.0%}"] = [{**r, "return_pct": r["return_pct"]*(1-share)} for r in base]
        for name, expert in variants.items():
            blended = []
            for core, third in zip(base, expert, strict=True):
                if core["month"] != third["month"]:
                    raise ValueError(f"Unmatched month {core['month']}")
                blended.append({**core, "return_pct": (1-share)*core["return_pct"]+share*third["return_pct"],
                                "trades": core["trades"]+third["trades"], "third_return_pct": third["return_pct"]})
            rows[f"{name}_{share:.0%}"] = blended
    return rows


def main():
    history = read(HISTORICAL_REPORT)["primary"]["monthly"]["stress"][PRIMARY]
    historical = compare(history, third_leg(replay_archives(), periods))
    stress_results = []
    for run in read(BEAR_REPORT)["runs"]:
        seed = run["seed"]
        contracts = fictional_contracts(seed=seed, regimes=REGIMES, generate_moves=bear_moves)
        legs = third_leg(((contracts, [(YEAR, 1, 12)]),), full_months)
        stress_results.append(compare(run["cases"]["stress"]["monthly"], legs))
    report = {}
    for mode, rows in historical.items():
        annual = [diagnostics(run[mode])["compounded_pct"] for run in stress_results]
        report[mode] = {
            "historical_full": diagnostics(rows),
            "historical_2022": diagnostics([r for r in rows if r["month"].startswith("2022-")]),
            "historical_recent": diagnostics([r for r in rows if r["month"] >= "2025-01"]),
            "synthetic_bear_median_pct": median(annual), "synthetic_bear_worst_pct": min(annual),
            "synthetic_bear_negative": sum(value < 0 for value in annual),
            "historical_monthly": rows, "synthetic_bear_years": annual,
        }
    save_report(report, REPORT)
    for mode, stats in report.items():
        print(mode, *(round(stats[key]["compounded_pct"], 2) for key in
                      ("historical_full", "historical_2022", "historical_recent")),
              round(stats["synthetic_bear_median_pct"], 2), round(stats["synthetic_bear_worst_pct"], 2),
              stats["synthetic_bear_negative"])


if __name__ == "__main__":
    main()
