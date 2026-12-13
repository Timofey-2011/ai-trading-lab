from scripts.evaluate_late_entries import prior_move_bucket


def test_prior_move_classification_uses_closed_prices_only():
    bars = [{"close": close} for close in (100, 100, 100, 99.9, 100.15, 100.55, 500)]
    assert prior_move_bucket(bars, 3) == "falling"
    assert prior_move_bucket(bars, 4) == "small_rise"
    assert prior_move_bucket(bars, 5) == "sharp_rise"
    assert prior_move_bucket(bars[:6], 5) == prior_move_bucket(bars, 5)
