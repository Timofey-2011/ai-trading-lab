import numpy as np

from lab.shock_replay import schedule_shock_trades, shocks_and_confirmation


def test_shock_is_separate_from_confirmation():
    price = np.ones((17, 1))
    price[8:14] = .9
    before_vol = np.full_like(price, .10)
    original, confirmation = shocks_and_confirmation(price, before_vol)
    price[14] = 1.05
    changed, later_confirmation = shocks_and_confirmation(price, before_vol)
    np.testing.assert_array_equal(original[:15], changed[:15])
    assert changed[14, 0] < -1.5
    assert confirmation[14, 0] > 0
    assert later_confirmation[14, 0] > confirmation[14, 0]


def test_entry_uses_prior_hour_and_distinguishes_reversal_from_continuation():
    shock, confirmation = np.zeros((24, 1)), np.zeros((24, 1))
    shock[3:9, 0] = -2
    confirmation[3, 0] = .3
    confirmation[7, 0] = -.3
    reversal = schedule_shock_trades(shock, confirmation, 4, 20, threshold=1.5, holding_hours=4, follow=False)
    trend = schedule_shock_trades(shock, confirmation, 4, 20, threshold=1.5, holding_hours=4, follow=True)
    assert np.flatnonzero(reversal[:, 0]).tolist() == [3, 4, 5, 6]
    assert trend[7:11, 0].tolist() == [-1] * 4
    assert not trend[:7, 0].any()
