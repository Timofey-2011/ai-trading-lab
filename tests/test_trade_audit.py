from scripts.audit_day_trades import audit_fills, summary


def test_trade_audit_reconciles_realized_loss_and_distinguishes_profitable_open():
    candles = {"BTCUSDT": [
        {"time": time, "open": price, "high": 150}
        for time, price in enumerate((100, 105, 95, 90))
    ]}
    fills = [
        {"pair": "BTCUSDT", "side": "buy", "at": 0, "amount": 1000, "fee": 1},
        {"pair": "BTCUSDT", "side": "sell", "at": 2, "amount": 950, "fee": 1,
         "result": -52, "reason": "timer"},
    ]
    [trade] = audit_fills({"fee_bps": 10, "warmup": 0}, candles, fills)
    assert trade["gross_cents"] == -50
    assert trade["best_open_net_cents"] == 48
    assert trade["worst_open_net_cents"] == -52
    assert summary([trade])["losers_with_profitable_open"] == 1
