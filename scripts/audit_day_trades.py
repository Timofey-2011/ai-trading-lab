"""Reconcile saved day trades and measure their executable opening-price paths."""

import argparse
import json
import math
import sqlite3
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import mean

from lab.agents import cents
from lab.execution import ExecutionCosts
from scripts.evaluate_walk_forward import save_report


HORIZONS = (3, 6, 12, 24)


def audit_fills(setup, candles, fills):
    costs = ExecutionCosts.from_setup(setup)
    positions = {}
    indexes = {pair: {bar["time"]: index for index, bar in enumerate(bars)}
               for pair, bars in candles.items()}
    for fill in fills:
        pair = fill["pair"]
        if fill["side"] == "buy":
            positions[pair] = fill
            continue
        buy = positions.pop(pair)
        bars = candles[pair]
        start, end = (indexes[pair][point["at"]] for point in (buy, fill))
        reference = Decimal(str(bars[setup["warmup"]]["open"]))
        entry_price = costs.price(Decimal(str(bars[start]["open"])) / reference, "buy")
        buy_cost = buy["amount"] + buy["fee"]
        units = Decimal(buy["amount"]) / entry_price

        def net_at(index):
            price = costs.price(Decimal(str(bars[index]["open"])) / reference, "sell")
            gross = cents(units * price)
            return gross - cents(gross * costs.fee_rate) - buy_cost

        path = [net_at(index) for index in range(start + 1, end + 1)]
        if path[-1] != fill["result"]:
            raise ValueError(f"{pair}: price and fee reconstruction does not match the saved sale.")
        fees = buy["fee"] + fill["fee"]
        friction = buy.get("friction", 0) + fill.get("friction", 0)
        yield {
            "pair": pair, "buy_at": buy["at"], "sell_at": fill["at"], "exit_reason": fill["reason"],
            "entry_cost_cents": buy_cost, "net_cents": fill["result"], "fees_cents": fees,
            "execution_cost_cents": friction, "gross_cents": fill["result"] + fees + friction,
            "holding_bars": end - start, "best_open_net_cents": max(path),
            "worst_open_net_cents": min(path),
            "fixed_exit_net_bps": {
                str(horizon): 10_000 * net_at(start + horizon) / buy_cost
                for horizon in HORIZONS if start + horizon < len(bars)
            },
        }
    if positions:
        raise ValueError("The audit requires a completed day with all positions closed.")


def summary(rows):
    profits = [row["net_cents"] for row in rows if row["net_cents"] > 0]
    losses = sorted(-row["net_cents"] for row in rows if row["net_cents"] < 0)
    win = mean(profits) if profits else None
    loss = mean(losses) if losses else None
    keys = ("net_cents", "gross_cents", "fees_cents", "execution_cost_cents")
    totals = {key: sum(row[key] for row in rows) for key in keys}
    complete = [row for row in rows if len(row["fixed_exit_net_bps"]) == len(HORIZONS)]
    return {
        **totals, "trades": len(rows), "wins": len(profits), "losses": len(losses),
        "win_pct": 100 * len(profits) / len(rows) if rows else None,
        "avg_win_cents": win, "avg_loss_cents": loss,
        "break_even_win_pct_excluding_flat": 100 * loss / (win + loss) if win is not None and loss is not None else None,
        "profit_factor": sum(profits) / sum(losses) if losses else None,
        "worst_decile_loss_cents": sum(losses[len(losses) - math.ceil(len(losses) / 10):]),
        "total_loss_cents": sum(losses),
        "losers_with_profitable_open": sum(row["net_cents"] < 0 < row["best_open_net_cents"] for row in rows),
        "losers_without_profitable_open": sum(row["net_cents"] < 0 and row["best_open_net_cents"] <= 0 for row in rows),
        "fixed_exit_common_entries": len(complete),
        "fixed_exit_mean_bps": {str(horizon): mean(row["fixed_exit_net_bps"][str(horizon)] for row in complete)
                                for horizon in HORIZONS} if complete else {},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="+", type=int)
    parser.add_argument("--db", type=Path, default=Path(".local/lab.sqlite3"))
    parser.add_argument("--output", type=Path, default=Path(".local/day-trade-audit.json"))
    args = parser.parse_args()
    all_trades, metadata = [], []
    with sqlite3.connect(f"{args.db.resolve().as_uri()}?mode=ro", uri=True) as db:
        for day_id in dict.fromkeys(args.ids):
            db_row = db.execute("SELECT setup, candles, state, cursor FROM market_days WHERE id = ?", (day_id,)).fetchone()
            if db_row is None:
                parser.error(f"Day #{day_id} not found.")
            setup, candles, state = map(json.loads, db_row[:3])
            if db_row[3] != setup["count"]:
                parser.error(f"Day #{day_id} is incomplete.")
            rows = list(audit_fills(setup, candles, state["fills"]))
            if sum(row["net_cents"] for row in rows) != state["equity"] - setup["budget"]:
                raise ValueError(f"Day #{day_id}: trade total does not reconcile with the portfolio.")
            metadata.append({"id": day_id, "day": setup["day"], "source": setup["source"],
                             "exit_policy": setup.get("exit_policy"), "costs": vars(ExecutionCosts.from_setup(setup)),
                             "interval": setup["interval"], "budget_cents": setup["budget"], "summary": summary(rows)})
            all_trades.extend(dict(row, day_id=day_id) for row in rows)
    groups = {key: defaultdict(list) for key in ("pair", "exit_reason")}
    for trade in all_trades:
        for key, group in groups.items():
            group[trade[key]].append(trade)
    result = {"days": metadata, "total": summary(all_trades),
              **{f"by_{key}": {name: summary(rows) for name, rows in group.items()} for key, group in groups.items()},
              "trades": all_trades}
    save_report(result, args.output)
    print(json.dumps(result["total"], ensure_ascii=False))


if __name__ == "__main__":
    main()
