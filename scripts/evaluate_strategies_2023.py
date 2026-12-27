"""Replay the published monthly study families on 2023 using their frozen settings."""

import json
from dataclasses import replace
from pathlib import Path

from lab import carry_research
from lab.daily_rotation import Rotation, replay, rotation_targets
from lab.intraday_evolution import HOUR, Policy
from lab.residual_reversal import Reversal, observations, schedule
from scripts.check_five_percent_history import month_contracts
from scripts.evaluate_adaptive_entries import EXTRA_PAIRS, Rule, digest, play
from scripts.evaluate_basket_confirmation import simulate
from scripts.evaluate_carry import align
from scripts.evaluate_channel_breakouts import Breakout, run as breakout, study_data
from scripts.evaluate_daily_rotation import market_data as daily_archive, window
from scripts.evaluate_five_percent import RULES, contract_month, metrics, portfolio_series, portfolios, span_for
from scripts.evaluate_intraday_evolution import EQUAL, results as evolution, periods
from scripts.evaluate_monthly_coordinator import Allocator, compare as coordinator
from scripts.evaluate_monthly_coordinator import replay_experts, weight_month
from scripts.evaluate_monthly_rotation import Variant, fresh, full_months, measured
from scripts.evaluate_rotation_agents import TRANSFER
from scripts.evaluate_slow_trend import BUDGET, COSTS, PAIRS, STRESS as SPOT_STRESS, market_data as spot_archive, timestamp
from scripts.evaluate_spot_vs_futures import FUTURES, STRESS
from scripts.carry_market_data import fetch
from scripts.evaluate_walk_forward import save_report


ROOT = Path(".local")
REPORT = ROOT / "strategy-comparison-2023.json"
CORE = ROOT / "full-2023-core-futures.json"
EXPANDED = ROOT / "full-2023-expanded-futures.json"


def published(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def summarize_rows(rows):
    return {"series": rows, "summary": metrics(rows), "compounded_pct": audit_summary(rows)}


def audit_summary(rows):
    factor = 1.0
    for row in rows:
        factor *= 1 + row["return_pct"] / 100
    return 100 * (factor - 1)


def spot_families(daily, months, costs):
    out = {name: fresh(daily, months, variant, costs) for name, variant in {
        "spot_monthly": Variant(42, 3, 2), "spot_goal_only": Variant(42, 7, 2),
        "spot_8": Variant(42, 3, 8), "spot_uncapped": Variant(42, 3),
        "rotation_agents": Variant(), "spot_faster_only": Variant(42, 3)}.items()}
    out.update(original_rotation=[], reversal=[], passive_spot=[])
    reversal = Reversal(4, 1, 10)
    observed = observations(daily, reversal.shock_days)
    for label, left, right in months:
        rules = Rotation(42, 50, 7)
        original = replay(daily, left, rotation_targets(daily, left, right, rules), costs, BUDGET)
        targets, fractions, _ = schedule(daily, observed, left, right, reversal)
        mean_reversion = replay(daily, left, targets, costs, BUDGET, entry_fractions=fractions)
        passive = sum(replay(daily, left, [p]*(right-left-1)+[None], costs, BUDGET)["equity_cents"][-1]
                      for p in PAIRS) / len(PAIRS)
        out["original_rotation"].append(measured(label, BUDGET, original["equity_cents"][-1]))
        out["reversal"].append(measured(label, BUDGET, mean_reversion["equity_cents"][-1]))
        out["passive_spot"].append(measured(label, BUDGET, passive))
    return out


def contract_families(daily, months, futures, hourly, costs, spot_costs, stress):
    out, unavailable = {}, {}
    spot = spot_families(daily, months, spot_costs)
    for label, left, right in months:
        start, stop = daily[PAIRS[0]][left]["time"], daily[PAIRS[0]][right-1]["time"]
        contracts = month_contracts(futures, start, stop)
        for rule in RULES:
            try:
                row = contract_month(daily, left, contracts, rule, costs)
            except ValueError as exc:
                if "collateral" not in str(exc):
                    raise
                unavailable.setdefault(rule.name, {})[label] = str(exc)
                continue
            out.setdefault(rule.name, {})[label] = row
        if label == "2023-03":
            unavailable.setdefault("hedge", {})[label] = "Public spot archive lacks the 13:00 UTC candle on March 24."
        else:
            spot_hourly, future = align(hourly[label < "2023-03"], futures, span_for(daily[PAIRS[0]], left, right))
            for pair in PAIRS:
                spot_hourly[pair] = spot_hourly[pair][:-23]
                for key in ("trades", "marks"):
                    future[pair][key] = future[pair][key][:-23]
            out.setdefault("hedge", {})[label] = carry_research.simulate(spot_hourly, future, None, BUDGET, stress=stress)
    for e in ("previous", "spot_8", "spot_uncapped"):
        key = "spot_monthly" if e == "previous" else e
        out[e] = {r["month"]: r for r in spot[key]}
    results = {}
    for name, weights in portfolios().items():
        available = [label for label, _, _ in months if all(label in out.get(e, {}) for e in weights)]
        if available:
            rows = portfolio_series([{"month": label, "components": {e: out[e][label] for e in weights}}
                                     for label in available], weights)
            results[name] = summarize_rows(rows)
    return {"results": {**results, **{k: summarize_rows(v) for k, v in spot.items()}},
            "unavailable_components": unavailable}


def hourly_families(data, pairs, months, case, costs, stressed_experts):
    market = data[0]
    evolved = published("intraday-evolution.json")
    channel = published("channel-breakouts.json")
    portfolios_2026 = published("monthly-coordinator.json")
    liquidation = published("adaptive-forced-audit.json")
    allocation = published("basket-confirmation.json")
    runs = {}
    for mode, rule in (("evolution", Policy(**evolved["evolution_policy"])),
                       ("random_search", Policy(**evolved["random_policy"])), ("equal_agents", EQUAL)):
        runs[mode] = summarize_rows(evolution(market, months, rule, costs, details=True, forced_close=True))
    runs["evolution_confirmed"] = summarize_rows(evolution(market, months, Policy(**evolved["evolution_policy"]),
                                                           costs, details=True, confirm=True, forced_close=True))
    for hours in (1, 4, 12, 24, 168):
        faster = replace(Policy(**evolved["evolution_policy"]), review=hours)
        runs[f"evolution_{hours}h"] = summarize_rows(evolution(market, months, faster, costs, forced_close=True))
    for review, cap, name in ((1, None, "adaptive"), (1, 5, "adaptive_week_cap"), (24, 5, "adaptive_daily_cap"),
                              (1, 5, "adaptive_reserve_cap")):
        runs[name] = summarize_rows(play(market, months, pairs, Rule(.4, 72), review, cap,
                                         costs, details=True, forced_close=True,
                                         reserve_slots=(name == "adaptive_reserve_cap"))["series"])
    choice = liquidation["search"][str(len(pairs))]["winner"]
    runs["risk_sized"] = summarize_rows(play(market, months, pairs, Rule(choice["threshold"], choice["hours"]),
                                              1, None, costs, details=True, forced_close=True,
                                              vol_target=choice["vol_target"])["series"])
    runs["channel"] = summarize_rows(breakout(data, months, Breakout(**channel["winner"]["rule"]), costs)["series"])
    for name in (("early_exit",) if len(pairs) == 3 else ("core_vote", "core_weight", "confirmation", "early_exit", "selected")):
        runs["basket_"+name] = summarize_rows(simulate(market, pairs, months, costs, allocation["controls"][name])["series"])
    experts = stressed_experts if case == "stress" else replay_experts(data, pairs, months, costs)
    policy = Allocator(**portfolios_2026["winner"]["policy"])
    # A full six-month history is needed for a comparable live-style replay.
    skip = policy.lookback
    allocated = coordinator(stressed_experts[:skip], experts[skip:], stressed_experts[skip:],
                             policy, portfolios_2026["fixed"]["weights"])
    runs["coordinator"] = allocated["variants"]["coordinator"]
    for name, weights in (("equal_strategies", dict.fromkeys(("momentum", "slow_trend", "breakout"), 1/3)),
                          ("fixed_strategies", portfolios_2026["fixed"]["weights"]),
                          ("mix_50_50", {"momentum": .5, "slow_trend": .5})):
        runs[name] = summarize_rows([weight_month(m, weights) for m in experts])
    return runs


def main():
    first, end = map(timestamp, ("2022-12-15", "2024-01-01"))
    core = fetch(CORE, first=first, end=end, allow_estimate=True)["pairs"]
    extra = fetch(EXPANDED, first=first, end=end, pairs=(*TRANSFER, *EXTRA_PAIRS), allow_estimate=True)["pairs"]
    daily = daily_archive()["candles"]
    months = list(full_months(daily[PAIRS[0]], *window(2023)))
    hourly = {start < "2023-03-01": spot_archive(ROOT / f"spot-hourly-{start}.json",
                                                   first=timestamp(start)-HOUR, end=timestamp(stop))["candles"]
              for start, stop in (("2023-01-01", "2023-03-01"), ("2023-04-01", "2024-01-01"))}
    out = {"source": ["binance-spot", "binance-usdm-perpetual"], "budget_cents": BUDGET,
           "futures_snapshots_sha256": {p.name: digest(p) for p in (CORE, EXPANDED)},
           "estimated_funding_marks": {p: sum("mark_source" in r for r in s["funding"]) for p, s in {**core, **extra}.items()},
           "cases": {}, "notes": {"selection_includes_2023": ["evolution", "evolution_confirmed", "random_search", "channel"],
                                 "coordinator_first_six_months": "warmup"}}
    data_sets = {str(len(c)): (study_data(c), tuple(c)) for c in (core, {**core, **extra})}
    stress_experts = {key: replay_experts(data, pairs, periods(data[0], 2023), STRESS)
                      for key, (data, pairs) in data_sets.items()}
    for case, costs, spot_costs in (("normal", FUTURES, COSTS), ("stress", STRESS, SPOT_STRESS)):
        fixed = contract_families(daily, months, core, hourly, costs, spot_costs, case == "stress")
        simulated = {key: hourly_families(data, pairs, periods(data[0], 2023), case, costs, stress_experts[key])
                     for key, (data, pairs) in data_sets.items()}
        out["cases"][case] = {"fixed_and_spot": fixed, "hourly": simulated}
        print(case, [(key, len(values)) for key, values in simulated.items()],
              "fixed and spot:", len(fixed["results"]), flush=True)
    save_report(out, REPORT)


if __name__ == "__main__":
    main()
