import numpy as np
from types import SimpleNamespace
from scripts.audit_coordinator_regime_classifier import observations as regime_observations
from scripts.evaluate_virtual_regime_detection import block_statistics, statistics
from scripts.evaluate_virtual_sequence_forecasts import forecasts as sequence_forecasts
from scripts.evaluate_virtual_latent_state import combined_forecasts
from scripts.evaluate_virtual_expert_mixture import forecasts as expert_forecasts
from scripts.evaluate_coordinator_cold_start import forecast_comparison
from scripts.evaluate_coordinator_memory_cutoff import archive_before
from scripts.audit_coordinator_component_contribution import attribution
from scripts.audit_virtual_range_forecasts import evaluation_indices, errors as range_errors, combine as range_combine, normalized_forecast, reliability_scale, uncertainty_scale
from scripts.audit_virtual_range_instrument_transfer import transfer_forecasts
from scripts.audit_virtual_range_direction import directional_forecasts
from scripts.audit_virtual_range_horizons import paired_brier_intervals
from scripts.audit_virtual_range_horizon_phases import phase_indices
from scripts.audit_virtual_range_selection import diagnostics as selection_diagnostics, select as select_range_forecast
from scripts.audit_virtual_range_block_training import training_blocks, forecasts as block_forecasts
from scripts.audit_virtual_range_feature_groups import forecasts as group_forecasts, alternative_features
from scripts.audit_virtual_range_learning_design import history_forecasts, nonlinear_forecasts, training_indices
from scripts.audit_virtual_range_uncertainty import bounds as uncertainty_bounds, conformal_radius, measure_interval, interval_blend, robust_volatility, online_radii
from scripts.audit_virtual_uncertainty_transitions import phases as uncertainty_phases
from scripts.audit_virtual_uncertainty_repeated import paired_score_interval
from scripts.audit_virtual_uncertainty_clusters import measure_runs
from scripts.audit_virtual_joint_uncertainty import joint_radius, joint_measure

from scripts.evaluate_coordinator_calibrated_forecast import recent_completed_forecasts
from scripts.evaluate_coordinator_forecast_targets import eligible_history
from scripts.evaluate_coordinator_forecast_intervals import calibration_radius
from scripts.evaluate_coordinator_tail_intervals import asymmetric_bounds
from scripts.audit_coordinator_result_concentration import paired
from scripts.evaluate_coordinator_online_calibration import adaptive_weight
from scripts.audit_coordinator_causality import audit_case, Rule
from scripts.evaluate_coordinator_clustered_learning import cluster_weights
from scripts.evaluate_coordinator_instrument_transfer import fitting_rows, features
from scripts.evaluate_coordinator_negative_control import null_moves
from scripts.evaluate_coordinator_signal_detection import dependence_scores, synthetic_returns
from scripts.evaluate_coordinator_multiscale_dependence import block_sums
from scripts.audit_coordinator_historical_attribution import trade_costs
from scripts.audit_coordinator_primary_forecasts import metrics
from scripts.evaluate_coordinator_specialist_analogues import make_models
from scripts import evaluate_coordinator_specialist_analogues as specialist_analogues
from scripts.evaluate_coordinator_similar_trades import train_neighbors
from scripts.audit_coordinator_joint_calibration import errors, paired_intervals, recalibrate, transition_phases


def test_regime_classifier_observations_exclude_the_current_and_future_candles():
    rng = np.random.default_rng(42)
    closes = np.exp(np.cumsum(rng.normal(0, .002, (1000, 3)), axis=0))
    market = SimpleNamespace(times=np.arange(1000) * 3600)
    first = regime_observations([((market, closes), None, "2031-01", 800, 801)])
    changed = closes.copy()
    changed[800:] *= 10
    second = regime_observations([((market, changed), None, "2031-01", 800, 801)])
    assert first == second


def test_virtual_regime_statistics_use_only_the_two_completed_windows():
    series = np.array([0, 0, 1, 1, 0, 1])
    original = statistics(series, 2)
    modified = statistics(np.array([0, 0, 1, 1, 1, 0]), 2)
    assert original[0] == modified[0] == 2.
    assert statistics(series[:4], 2)[0] == original[0]


def test_virtual_block_statistics_are_aligned_with_completed_windows():
    series = np.array([0]*20+[1]*20+[0]*10)
    original = block_statistics(series, 20)
    assert len(original) == 11
    assert original[0] == block_statistics(series[:40], 20)[0]
    assert original[0] == block_statistics(np.r_[series[:40], np.ones(10)], 20)[0]
    assert original[0] > 0


def test_virtual_sequence_forecasts_exclude_unrevealed_observations():
    outcomes = np.array([[0, 1, 0, 1, 1, 0, 0, 1]])
    changed = outcomes.copy()
    changed[:, 3:] = 1-changed[:, 3:]
    for delay in (1, 3):
        original = sequence_forecasts(outcomes, delay=delay)
        modified = sequence_forecasts(changed, delay=delay)
        np.testing.assert_array_equal(original[:, :3+delay], modified[:, :3+delay])
        np.testing.assert_array_equal(original[:, :delay], .5*np.ones((1, delay, 4)))
        assert not np.array_equal(original[:, 3+delay], modified[:, 3+delay])


def test_virtual_latent_state_forecasts_exclude_unrevealed_observations():
    outcomes = np.array([[0, 1, 0, 1, 1, 0, 0, 1]])
    changed = outcomes.copy()
    changed[:, 3:] = 1-changed[:, 3:]
    for delay in (1, 3):
        original = combined_forecasts(outcomes, delay=delay)
        modified = combined_forecasts(changed, delay=delay)
        np.testing.assert_array_equal(original[:, :3+delay], modified[:, :3+delay])
        assert not np.array_equal(original[:, 3+delay], modified[:, 3+delay])
        assert np.all((original > 0) & (original < 1))


def test_virtual_expert_mixtures_exclude_unrevealed_observations():
    outcomes = np.array([[0, 1, 0, 1, 1, 0, 0, 1]])
    changed = outcomes.copy()
    changed[:, 3:] = 1-changed[:, 3:]
    for delay in (1, 3):
        original = expert_forecasts(outcomes, delay=delay)
        modified = expert_forecasts(changed, delay=delay)
        np.testing.assert_array_equal(original[:, :3+delay], modified[:, :3+delay])
        assert not np.array_equal(original[:, 3+delay, -2:], modified[:, 3+delay, -2:])


def test_virtual_cold_start_forecasts_compare_only_shared_shadow_observations():
    from datetime import UTC, datetime

    row = {"leg": "trend", "utc": int(datetime(2031, 4, 1, tzinfo=UTC).timestamp()),
           "pair_index": 0, "win": True, "probability": .5, "filter_enabled": True}
    warm = [row, {**row, "pair_index": 1}]
    cold = [{**row, "pair_index": 1, "probability": .75, "filter_enabled": False}]
    match = forecast_comparison(warm, cold)["trend"]["2"]
    assert match["warm_count"] == 2 and match["cold_count"] == 1
    assert match["warm_brier_sum"] == .25 and match["cold_brier_sum"] == .0625
    assert match["cold_enabled"] == 0


def test_virtual_training_archive_uses_requested_calendar_year():
    from datetime import UTC, datetime
    from scripts.evaluate_synthetic_year import fictional_contracts

    def zero_moves(rng, hours, month, drift, noise):
        return np.zeros((hours, 3)), np.zeros((hours, 3))

    contracts = fictional_contracts(year=2028, warmup_days=1, generate_moves=zero_moves)
    bars = contracts["BTCUSDT"]["trades"]
    assert len(bars) == (366+1)*24+1
    assert bars[0]["time"] == int(datetime(2027, 12, 31, tzinfo=UTC).timestamp())
    assert bars[-1]["time"] == int(datetime(2029, 1, 1, tzinfo=UTC).timestamp())


def test_virtual_memory_cutoff_excludes_unfinished_outcomes_and_preserves_source():
    from types import SimpleNamespace

    model = SimpleNamespace(history={"trend": [(9, [1.], 2.), (10, [2.], -1.)], "breakout": []},
                            audit=[{"utc": 8, "exit_utc": 9}, {"utc": 8, "exit_utc": 10}])
    history, audit = archive_before(model, 10)
    assert history["trend"] == [(9, [1.], 2.)]
    assert audit == [{"utc": 8, "exit_utc": 9}]
    assert len(model.history["trend"]) == len(model.audit) == 2


def test_virtual_component_attribution_reconciles_shared_and_interaction_effects():
    series = {name: [{"month": "2031-01", "return_pct": value}] for name, value in
              (("current", 1.), ("context", 2.), ("range", 3.), ("joint", 2.5))}
    assert attribution(series)["total"] == {"context_pp": 1., "range_pp": 2., "interaction_pp": -1.5, "joint_pp": 1.5}


def test_virtual_range_audit_uses_nonoverlapping_complete_horizons_and_zero_direction_is_unknown():
    indices = evaluation_indices(100, 250)
    assert np.array_equal(indices, [99, 147, 195])
    assert indices[-1]+48 < 250
    observed = np.array([.01, -.01])
    expected = {"zero": np.zeros(2), "historical_mean": np.array([.01, .01]), "ridge": observed}
    measured = range_errors(expected, observed, np.array([True, True]))
    grouped = range_combine([{name: measured for name in ("all", "stable_range", "outside_range", "large_prediction")}])
    assert grouped["all"]["zero"]["direction_accuracy"] is None
    assert grouped["all"]["ridge"]["direction_accuracy"] == 1.


def test_virtual_range_reversal_comparison_uses_only_nonzero_movements():
    actual = np.array([.01, -.01, .02])
    expected = {"zero": np.zeros(3), "historical_mean": actual, "ridge": actual}
    measured = range_errors(expected, actual, np.ones(3, dtype=bool), past=np.array([-.02, -.02, 0.]))
    assert measured["reversal_count"] == 2 and measured["reversals"] == 1
    grouped = range_combine([{name: measured for name in ("all", "stable_range", "outside_range", "large_prediction")}])
    assert grouped["all"]["reversal_fraction"] == .5


def test_virtual_range_reliability_uses_recent_completed_pairs():
    aligned = np.tile([1., 1.], (12, 1))
    opposed = np.tile([1., -1.], (12, 1))
    assert reliability_scale([]) == 0.
    assert reliability_scale([aligned]) == 12/13
    assert reliability_scale([aligned, opposed, opposed, opposed]) == 0.


def test_virtual_range_uncertainty_requires_consistent_completed_months():
    aligned = np.tile([1., 1.], (12, 1))
    opposed = np.tile([1., -1.], (12, 1))
    assert uncertainty_scale([aligned]*5) == 0.
    assert uncertainty_scale([aligned]*6) == 72/73
    assert uncertainty_scale([aligned, opposed]*3) == 0.


def test_virtual_range_transfer_excludes_target_instrument_labels():
    rng = np.random.default_rng(42)
    prices = np.cumsum(rng.normal(0, .003, (200, 3)), axis=0)
    features = rng.normal(size=(200, 3, 4))
    volatility = np.full((200, 3), .02)
    prior, indices = np.arange(10, 52), np.array([100, 106])
    original = transfer_forecasts(indices, prior, features, prices, volatility)
    changed = prices.copy()
    changed[58:100, 0] += .02
    updated = transfer_forecasts(indices, prior, features, changed, volatility)
    np.testing.assert_array_equal(original["held_out"][:, 0], updated["held_out"][:, 0])
    assert not np.array_equal(original["single"][:, 0], updated["single"][:, 0])


def test_virtual_range_partial_pooling_does_not_change_frozen_controls_or_use_future_labels():
    rng = np.random.default_rng(42)
    prices = np.cumsum(rng.normal(0, .003, (200, 3)), axis=0)
    features = rng.normal(size=(200, 3, 4))
    volatility = np.full((200, 3), .02)
    prior, indices = np.arange(10, 52), np.array([100, 106])
    baseline = transfer_forecasts(indices, prior, features, prices, volatility)
    expanded = transfer_forecasts(indices, prior, features, prices, volatility, partial_pool=True)
    for name in baseline:
        np.testing.assert_array_equal(baseline[name], expanded[name])
    changed = prices.copy()
    changed[100:] += .3
    updated = transfer_forecasts(indices, prior, features, changed, volatility, partial_pool=True)
    np.testing.assert_array_equal(expanded["partial_pool"], updated["partial_pool"])


def test_virtual_range_directional_model_never_trains_on_future_prices():
    rng = np.random.default_rng(42)
    prices = np.cumsum(rng.normal(0, .003, (200, 3)), axis=0)
    features = rng.normal(size=(200, 3, 4))
    volatility = np.full((200, 3), .02)
    prior, indices = np.arange(10, 52), np.array([100, 106])
    original, _ = directional_forecasts(indices, prior, features, prices, volatility)
    changed = prices.copy()
    changed[100:] += .3
    updated, _ = directional_forecasts(indices, prior, features, changed, volatility)
    np.testing.assert_array_equal(original["logistic"], updated["logistic"])
    assert np.all((original["logistic"] > 0) & (original["logistic"] < 1))


def test_virtual_range_short_horizons_use_only_their_completed_labels():
    rng = np.random.default_rng(42)
    prices = np.cumsum(rng.normal(0, .003, (200, 3)), axis=0)
    features = rng.normal(size=(200, 3, 4))
    volatility = np.full((200, 3), .02)
    indices = np.array([100, 148])
    changed = prices.copy()
    changed[100:] += .3
    for horizon in (12, 24, 48):
        prior = np.arange(10, 100-horizon)
        original, _ = directional_forecasts(indices, prior, features, prices, volatility, horizon=horizon)
        updated, _ = directional_forecasts(indices, prior, features, changed, volatility, horizon=horizon)
        np.testing.assert_array_equal(original["logistic"], updated["logistic"])


def test_virtual_range_horizon_intervals_compare_paired_blocks():
    def row(error):
        return {"stable_range": {"count": 4, "methods": {"logistic": {"brier_sum": error}, "neutral": {"brier_sum": 1.}}}}
    block = {"12": [row(.5)], "24": [row(1.)], "48": [row(1.5)]}
    result = paired_brier_intervals([[block, block]], trials=20)
    assert result["12_vs_neutral"] == [-.125, -.125]
    assert result["12_vs_48"] == [-.25, -.25]


def test_virtual_range_phase_indices_partition_common_forecast_times():
    indices, offsets = phase_indices(100, 250)
    np.testing.assert_array_equal(indices, np.arange(99, 202, 12))
    np.testing.assert_array_equal(offsets[:4], [0, 12, 24, 36])
    assert np.all(np.diff(indices) == 12)
    assert indices[-1]+48 < 250


def test_virtual_range_selection_is_based_only_on_supplied_training_rows():
    def row(best_horizon, best_offset):
        return {"horizons": {h: {o: {"all": {"count": 4, "methods": {"logistic": {"brier_sum": .5 if (h, o) == (best_horizon, best_offset) else 1.5},
                                                                    "logistic_half": {"brier_sum": 1.}}}}
                                  for o in ("0", "12", "24", "36")} for h in ("12", "48")}}
    early = [row("12", "0")]
    late = [row("48", "24")]
    chosen = select_range_forecast(early)
    assert chosen == ("12", "0", "logistic")
    assert selection_diagnostics([late], chosen, trials=20)["brier"] == .375
    assert select_range_forecast(late) == ("48", "24", "logistic")


def test_virtual_block_training_partitions_overlapping_labels_without_future_outcomes():
    rng = np.random.default_rng(42)
    prices = np.cumsum(rng.normal(0, .003, (360, 3)), axis=0)
    features = rng.normal(size=(360, 3, 4))
    indices = np.array([300, 312])
    changed = prices.copy()
    changed[300:] += .3
    for horizon in (12, 48):
        prior = np.arange(6, 300-horizon, 6)
        blocks = training_blocks(prior, horizon)
        np.testing.assert_array_equal(np.sort(np.concatenate(blocks)), prior)
        assert all(np.all(np.diff(block) == horizon) for block in blocks)
        original = block_forecasts(indices, prior, features, prices, horizon)
        updated = block_forecasts(indices, prior, features, changed, horizon)
        for name in original:
            np.testing.assert_array_equal(original[name], updated[name])


def test_virtual_range_feature_removal_and_permutation_are_causal():
    rng = np.random.default_rng(42)
    prices = np.cumsum(rng.normal(0, .003, (360, 3)), axis=0)
    features = rng.normal(size=(360, 3, 10))
    indices = np.array([300, 312])
    prior = np.arange(6, 288, 12)
    original = group_forecasts(indices, prior, features, prices, seed=7)
    future = prices.copy()
    future[300:] += .3
    updated = group_forecasts(indices, prior, features, future, seed=7)
    for name in original:
        np.testing.assert_array_equal(original[name], updated[name])
    changed = features.copy()
    changed[..., 9] += rng.normal(size=changed[..., 9].shape)
    excluded = group_forecasts(indices, prior, changed, prices, seed=7)
    np.testing.assert_array_equal(original["without_pressure"], excluded["without_pressure"])


def test_virtual_relative_features_use_only_observed_prefix_and_remove_common_component():
    rng = np.random.default_rng(42)
    prices = np.cumsum(rng.normal(0, .003, (360, 3)), axis=0)
    features = rng.normal(size=(360, 3, 10))
    original = alternative_features(features, prices)
    future = prices.copy()
    future[300:] += .3
    updated = alternative_features(features, future)
    for label in original:
        np.testing.assert_array_equal(original[label][:300], updated[label][:300])
    common = features.copy()
    common[..., :5] += 2.
    common[..., 5:9] += 2.
    residuals = alternative_features(common, prices)
    np.testing.assert_allclose(original["relative_market"][..., 6:], residuals["relative_market"][..., 6:])
    np.testing.assert_allclose(original["relative_peer"][..., 6:], residuals["relative_peer"][..., 6:])


def test_virtual_range_learning_design_uses_completed_labels_for_every_candidate():
    from threadpoolctl import threadpool_limits

    rng = np.random.default_rng(42)
    prices = np.cumsum(rng.normal(0, .003, (1600, 3)), axis=0)
    features = rng.normal(size=(1600, 3, 6))
    eligible = rng.random((1600, 3)) > .5
    indices = np.array([1400, 1412])
    changed = prices.copy()
    changed[1400:] += .3
    for days in (30, 90, 180):
        prior = training_indices(1400, days)
        assert prior[-1]+12 < 1400 and np.all(np.diff(prior) == 12)
    first, count = history_forecasts(features, prices, indices, 1400, eligible)
    second, updated_count = history_forecasts(features, changed, indices, 1400, eligible)
    assert count == updated_count
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])
    with threadpool_limits(limits=1):
        first = nonlinear_forecasts(features, prices, indices, 1400)
        second = nonlinear_forecasts(features, changed, indices, 1400)
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])


def test_virtual_range_uncertainty_uses_completed_labels_and_scores_misses():
    rng = np.random.default_rng(42)
    prices = np.cumsum(rng.normal(0, .003, (360, 3)), axis=0)
    features = rng.normal(size=(360, 3, 10))
    volatility = np.full((360, 3), .02)
    indices = np.array([300, 312])
    prior = np.arange(6, 288, 12)
    original, _ = uncertainty_bounds(indices, prior, prices, features, volatility, [])
    changed = prices.copy()
    changed[300:] += .3
    updated, _ = uncertainty_bounds(indices, prior, changed, features, volatility, [])
    for level in original:
        for name in original[level]:
            np.testing.assert_array_equal(original[level][name], updated[level][name])
    assert conformal_radius([1., 2., 3., 4.], .8) == 4.
    measured = measure_interval(np.array([0., 0.]), np.array([1., 1.]), np.array([.5, 2.]), np.ones(2, dtype=bool), .8)
    assert measured["covered"] == 1 and measured["width_sum"] == 2.
    assert measured["lower_misses"] == 0 and measured["upper_misses"] == 1
    assert np.isclose(measured["score_sum"], 12.)


def test_virtual_uncertainty_transition_phases_and_fast_intervals():
    rows = [{"month": month} for month in ("2031-06", "2031-07", "2031-08")]
    assert uncertainty_phases(rows) == {"before": rows[:1], "transition": rows[1:2], "after": rows[2:]}
    rng = np.random.default_rng(42)
    prices = np.cumsum(rng.normal(0, .003, (360, 3)), axis=0)
    features = rng.normal(size=(360, 3, 10))
    volatility = np.full((360, 3), .02)
    indices, prior = np.array([300, 312]), np.arange(6, 288, 12)
    estimates, _ = uncertainty_bounds(indices, prior, prices, features, volatility, [], fast_scale=volatility)
    assert np.all(estimates["0.9"]["fast_volatility"][0] <= estimates["0.8"]["fast_volatility"][0])
    extremes, _ = uncertainty_bounds(indices, prior, prices, features, volatility, [], fast_scale=volatility,
                                    robust_scale=volatility, levels=(.95, .99))
    assert np.all(extremes["0.99"]["robust_fast"][0] <= extremes["0.95"]["robust_fast"][0])
    assert np.all(extremes["0.99"]["robust_fast"][1] >= extremes["0.95"]["robust_fast"][1])


def test_virtual_interval_blend_reacts_to_current_scale_and_preserves_order():
    slow = (np.array([-2., -2., -2.]), np.array([2., 2., 2.]))
    fast = (np.array([-4., -4., -1.]), np.array([4., 4., 1.]))
    lo, hi = interval_blend(slow, fast, np.ones(3), np.array([1., 2., .5]))
    np.testing.assert_array_equal(lo, [-2., -4., -1.])
    np.testing.assert_array_equal(hi, [2., 4., 1.])


def test_virtual_interval_score_difference_uses_paired_year_blocks():
    row = {"levels": {"0.9": {"all": {"candidate": {"score_sum": .3, "count": 2},
                                      "reference": {"score_sum": .5, "count": 2}}}}}
    interval = paired_score_interval([[row], [row, row]], "candidate", "reference", trials=20)
    np.testing.assert_allclose(interval, [-1000., -1000.])


def test_virtual_interval_miss_runs_never_join_different_instruments():
    result = measure_runs([[1, 0], [1, 1], [1, 0], [0, 1]])
    assert result == {"observations": 8, "misses": 5, "following_miss": 4, "consecutive_misses": 2, "longest_run": 3}


def test_virtual_joint_interval_uses_cross_instrument_maximum_and_simultaneous_coverage():
    actual = np.array([[.2, .8, -.3], [1.2, -1.3, .1]])
    assert joint_radius(actual, .9) == 1.3
    result = joint_measure(-np.ones_like(actual), np.ones_like(actual), actual)
    assert result == {"count": 2, "all_inside": 1, "multiple_misses": 1, "width_sum": 4.}


def test_virtual_online_intervals_wait_until_after_the_outcome_boundary():
    prices = np.zeros((100, 2))
    scale = np.ones_like(prices)
    indices = np.array([48, 60, 72])
    prior = np.array([0, 12, 24])
    original = online_radii(indices, prior, prices, scale, [], horizon=12, level=.99, limit=120)
    changed = prices.copy()
    changed[60:] = 10.
    updated = online_radii(indices, prior, changed, scale, [], horizon=12, level=.99, limit=120)
    np.testing.assert_array_equal(original[:2], updated[:2])
    assert updated[2, 0] > original[2, 0]


def test_virtual_robust_volatility_is_causal_and_uses_absolute_changes():
    prices = np.cumsum(np.full((100, 2), .01), axis=0)
    original = robust_volatility(prices)
    changed = prices.copy()
    changed[70:] += .3
    updated = robust_volatility(changed)
    np.testing.assert_array_equal(original[:70], updated[:70])
    assert updated[70, 0] > original[70, 0]
    assert np.all(original >= .004)


def test_virtual_asset_intervals_use_separate_completed_residual_columns():
    rng = np.random.default_rng(42)
    prices = np.cumsum(rng.normal(0, .003, (360, 3)), axis=0)
    features = rng.normal(size=(360, 3, 10))
    scale = np.full((360, 3), .02)
    robust = np.full((360, 3), .04)
    recent = np.ones((180, 4))
    recent[2::3, 3] = 4.
    estimates, _ = uncertainty_bounds(np.array([300, 312]), np.arange(6, 288, 12), prices, features,
                                      scale, [recent], fast_scale=scale, mix=True, robust_scale=robust, per_asset=True)
    upper = estimates["0.9"]["asset_blend"][1]
    assert np.all(upper[:, 2] > upper[:, 0])


def test_virtual_normalized_range_forecast_excludes_future_price_outcomes():
    rng = np.random.default_rng(42)
    prices = np.cumsum(rng.normal(0, .003, (200, 2)), axis=0)
    features = rng.normal(size=(200, 2, 3))
    volatility = np.full((200, 2), .02)
    prior, indices = np.arange(10, 52), np.array([100])
    original = normalized_forecast(indices, prior, features, prices, volatility)
    changed = prices.copy()
    changed[100:] += .3
    np.testing.assert_array_equal(original, normalized_forecast(indices, prior, features, changed, volatility))


def test_joint_calibration_uses_only_outcomes_completed_before_fit():
    prior = [{"leg": "trend", "exit_utc": 10, "win": True, "recent": .5, "raw": .8} for _ in range(30)]
    boundary = {"leg": "trend", "exit_utc": 20, "win": False, "recent": .5, "raw": .8}
    query = {"leg": "trend", "forecast_utc": 20, "utc": 21, "exit_utc": 22,
             "baseline_probability": .4, "probability": .7, "win": False}
    original = recalibrate([query], initial=prior)
    with_boundary = recalibrate([query, {**query, "utc": 23, "win": True}], initial=[*prior, boundary])
    assert original[0] == with_boundary[0]
    assert original[0]["recent"] == .7
    assert with_boundary[0]["adaptive"] == with_boundary[1]["adaptive"]
    assert with_boundary[0]["fast"] == with_boundary[1]["fast"]
    assert with_boundary[0]["residual"] == with_boundary[1]["residual"]
    assert original[0]["fast"] > original[0]["recent"]
    assert len(prior) == 30


def test_joint_calibration_bootstrap_pairs_losses_on_each_virtual_year():
    row = {"leg": "trend", "win": True, "baseline": .5, "raw": .5, "recent": .75,
           "half": .625, "adaptive": .75, "fast": .75, "residual": .75}
    runs = [{"scenario": name, "errors": errors([row]*count)} for name, count in (("range", 1), ("trend", 3))]
    result = paired_intervals(runs, trials=20)
    assert result["trend"]["raw"] == [0., 0.]
    assert result["trend"]["recent"] == [-.1875, -.1875]
    assert result["breakout"] == {}


def test_transition_phases_use_forecast_time_in_utc():
    from datetime import UTC, datetime

    row = {"leg": "trend", "win": True, "baseline": .5, "raw": .5, "recent": .75,
           "half": .625, "adaptive": .75, "fast": .75, "residual": .75}
    records = [{**row, "forecast_utc": int(datetime(2031, month, 1, tzinfo=UTC).timestamp())}
               for month in (6, 7, 9, 10)]
    phases = transition_phases(records)
    assert [phases[phase]["trend"]["count"] for phase in ("before", "early_after", "late_after")] == [1, 2, 1]


def test_recent_forecasts_are_ordered_by_completed_exit():
    audit = [
        {"leg": "trend", "exit_utc": 40},
        {"leg": "trend", "exit_utc": 10},
        {"leg": "breakout", "exit_utc": 45},
        {"leg": "trend", "exit_utc": 30},
        {"leg": "trend", "exit_utc": 50},
        {"leg": "trend", "exit_utc": 60},
    ]
    recent = recent_completed_forecasts(audit, "trend", now=50, limit=2)
    assert [row["exit_utc"] for row in recent] == [30, 40]


def test_target_training_excludes_labels_unavailable_at_forecast_time():
    known = {"utc": 10, "labels": {"net": (30, True), "direction_72h": (60, False)}}
    boundary = {"utc": 20, "labels": {"net": (40, False)}}
    future = {"utc": 45, "labels": {"net": (50, True)}}
    rows = [known, boundary, future]
    assert eligible_history(rows, "net", 40) == [known]
    assert eligible_history(rows, "direction_72h", 40) == []


def test_interval_calibration_uses_only_completed_predictions():
    records = [{"exit_utc": i, "prediction": 0., "actual": 1.} for i in range(40)]
    records.append({"exit_utc": 40, "prediction": 0., "actual": 100.})
    assert calibration_radius(records, 40) == 1.
    assert calibration_radius(records, 39) is None
    assert asymmetric_bounds(records, 40) == (1., 1.)
    assert asymmetric_bounds(records, 39) is None


def test_paired_concentration_removes_matching_months_from_both_paths():
    reference = [{"month": str(i), "return_pct": 1.} for i in range(12)]
    candidate = [dict(row) for row in reference]
    candidate[4]["return_pct"] = 2.
    report = paired(candidate, reference)
    assert report["positive_months"] == 1
    assert report["equal_months"] == 11
    assert report["without_best_differences_annualized_pp"]["1"] == 0.


def test_adaptive_weight_excludes_unfinished_outcomes_and_other_agent():
    audit = [{"leg": "trend", "exit_utc": i, "recent": .5, "historical": .9, "raw": 1., "win": True}
             for i in range(30)]
    audit.append({"leg": "trend", "exit_utc": 30, "recent": 0., "raw": 1., "win": False})
    audit.append({"leg": "breakout", "exit_utc": 1, "recent": 0., "raw": 1., "win": False})
    assert adaptive_weight(audit, "trend", 29) == 0.
    assert adaptive_weight(audit, "trend", 30) > .95
    assert 0. < adaptive_weight(audit, "trend", 30, anchor="historical") < .6


def test_future_price_and_funding_changes_do_not_change_earlier_decisions():
    case = audit_case(1107301, 1, Rule(48, 24, .4, True, True))
    assert case["tested_feature_rows"] > 900
    assert not any(case["mismatches"].values())


def test_cluster_weights_equalize_total_weight_per_day():
    weights = cluster_weights([{"utc": 0}, {"utc": 3600}, {"utc": 86400}], days=1)
    assert weights[0] == weights[1]
    assert weights[0]+weights[1] == weights[2]
    assert weights.mean() == 1.


def test_instrument_holdout_excludes_labels_and_identity_features():
    rows = [{"pair_index": 0, "features": [4., 0., 0., 1.]},
            {"pair_index": 1, "features": [5., 1., 0., 0.]}]
    remaining = fitting_rows(rows, instrument=1)
    assert remaining == rows[:1]
    assert features(remaining, identity=False).tolist() == [[4., 1.]]


def test_negative_control_has_near_zero_arithmetic_drift():
    for shocks in (False, True):
        changes, gaps = null_moves(np.random.default_rng(42), 100_000, 1, 0., .0022, shocks=shocks)
        assert changes.shape == (100_000, 3)
        assert np.all(gaps == 0)
        assert np.all(np.abs(np.expm1(changes).mean(axis=0)) < .00005)


def test_dependence_detector_distinguishes_strong_positive_and_negative_controls():
    positive = dependence_scores(synthetic_returns(12, 720, .6))
    negative = dependence_scores(synthetic_returns(12, 720, -.6))
    assert positive["robust_product"] > 2.576
    assert negative["robust_product"] < -2.576
    assert dependence_scores(np.ones(720))["robust_product"] == 0.


def test_multiscale_returns_use_nonoverlapping_complete_blocks():
    result = block_sums(np.arange(1, 8), 3)
    assert result.tolist() == [9, 18]


def test_attribution_reconciles_fee_spread_and_slippage():
    trade = {"quantity": 2., "direction": 1, "entry_reference": 100., "exit_reference": 110., "cost_cents": .83998}
    assert np.allclose(trade_costs(trade), (.41998, .168, .252))


def test_primary_forecast_audit_distinguishes_simultaneous_instrument_entries():
    audit = [{"leg": "trend", "utc": 100, "pair_index": 0, "filter_enabled": True,
              "probability": .2, "baseline_probability": .4, "win": False}]
    trades = [{"leg": "trend", "utc": 100, "pair_index": i, "skipped": i == 0,
               "win": i == 1, "adverse_direction": i == 0} for i in (0, 1)]
    result = metrics(audit, trades, 100)["trend"]
    assert result["shadow_entries"] == 2
    assert result["predictions"] == 1
    assert result["skipped_losers"] == 1


def test_specialist_analogue_models_use_separate_histories_without_mutating_sources():
    models = make_models()
    assert models["primary"].pooled
    assert not models["specialists"].pooled
    models["specialists"].history["trend"].append((1, np.zeros(2), 1.))
    clone = make_models(models)
    clone["specialists"].history["trend"].append((2, np.zeros(2), 0.))
    assert len(models["specialists"].history["trend"]) == 1


def test_mixed_analogue_routing_uses_only_trend_labels_for_the_trend_specialist(monkeypatch):
    calls = []

    def trainer(history, now, examples, **settings):
        calls.append((history, examples, settings))
        return {}, len(history), None

    monkeypatch.setattr(specialist_analogues, "train_neighbors", trainer)
    history = [(1, np.array([3., 0.]), 1.), (2, np.array([4., 1.]), -1.)]
    specialist_analogues.train_mixed(history, 3, np.array([[5., 0.]]), pooled=True)
    assert len(calls[0][0]) == 1
    assert calls[0][1].tolist() == [[5.]]
    specialist_analogues.train_mixed(history, 3, np.array([[5., 1.]]), pooled=True)
    assert len(calls[1][0]) == 2
    assert calls[1][2]["context"]


def test_analogue_expected_return_baseline_excludes_unfinished_outcomes():
    history = [(i, np.array([float(i)]), 1.) for i in range(70)]
    history.append((70, np.array([70.]), 100.))
    forecasts, count, _ = train_neighbors(history, 70, np.array([[70.]]), neighbors=20)
    assert count == 70
    assert forecasts["baseline_return"][1].tolist() == [1.]
    assert forecasts["return"][1].tolist() == [1.]


def test_joint_virtual_filters_keep_only_common_signal_segments():
    from scripts.evaluate_coordinator_context_range_combination import intersect_plans

    first = np.array([[1, 0, -1], [1, -1, 0]])
    second = np.array([[1, 1, 0], [0, -1, 1]])
    assert intersect_plans(first, second).tolist() == [[1, 0, 0], [0, -1, 0]]


def test_joint_virtual_filter_keeps_earlier_equity_when_future_data_changes():
    from functools import partial

    from scripts.audit_coordinator_causality import perturb_future, plans
    from scripts.evaluate_channel_breakouts import study_data
    from scripts.evaluate_coordinator_calibrated_forecast import Comparison
    from scripts.evaluate_coordinator_context_range_combination import replays
    from scripts.evaluate_coordinator_range_combination import Comparison as RangeComparison
    from scripts.evaluate_hybrid_synthetic_years import window_allocations
    from scripts.evaluate_intraday_evolution import periods
    from scripts.evaluate_synthetic_year import YEAR, fictional_contracts

    rule = Rule(48, 24, .4, True, True)
    trainer = partial(train_neighbors, neighbors=20, context=True)
    contracts = fictional_contracts(seed=1152001, warmup_days=45)
    original = study_data(contracts)
    windows = [(original, None, *month) for month in periods(original[0], YEAR)]
    month_index = 8
    _, _, _, first, last = windows[month_index]
    boundary = first+(last-first)//2
    changed = study_data(perturb_future(contracts, int(original[0].times[boundary])))
    allocations = window_allocations(windows, rule)
    context = Comparison(pooled=True, reliability_gate=True, trainer=trainer)
    for window, allocation in zip(windows[:month_index], allocations[:month_index], strict=True):
        data, _, _, start, stop = window
        context.replays(data, *plans(data, allocation, rule, start, stop), start, stop)

    def candidate(data):
        model = Comparison(context.history, initial_audit=context.audit, pooled=True, reliability_gate=True, trainer=trainer)
        return replays(model, RangeComparison(), data, *plans(data, allocations[month_index], rule, first, last), first, last,
                       trend_study=True)

    before, after = candidate(original), candidate(changed)
    for mode in ("joint_both", "joint_breakout", "joint_trend"):
        for a, b in zip(before[mode], after[mode], strict=True):
            assert np.allclose(a["equity_cents"][:boundary-first], b["equity_cents"][:boundary-first], atol=1e-8, rtol=0)


def test_joint_filter_attribution_reconciles_omissions_and_shared_changes():
    from scripts.audit_coordinator_joint_filter import attribution
    from scripts.evaluate_slow_trend import BUDGET

    def trade(utc, net):
        return {"entry_utc": utc, "pair_index": 0, "direction": 1, "net_cents": net}

    reference = {"trade_log": [trade(1, 5.), trade(2, -7.), trade(3, 2.)], "net_cents": 0.}
    candidate = {"trade_log": [trade(3, 3.)], "net_cents": 3.}
    result = attribution(reference, candidate, weight=1.)
    assert result["omitted_winners"] == result["omitted_losers"] == 1
    assert np.isclose(result["omitted_net_pp"], -200/BUDGET)
    assert np.isclose(result["shared_change_pp"], 100/BUDGET)
    assert np.isclose(result["difference_pp"], 300/BUDGET)


def test_joint_analogue_ensemble_averages_aligned_forecasts(monkeypatch):
    from scripts import evaluate_coordinator_joint_neighbor_count as neighbor_count

    def trainer(history, now, examples, *, neighbors, context, **options):
        assert context
        return {"probability": (np.array([neighbors/100.]), np.array([neighbors/200.]))}, 100, .4

    monkeypatch.setattr(neighbor_count, "train_neighbors", trainer)
    predictions, trained, baseline = neighbor_count.train_ensemble([], 1, np.array([[0.]]), pooled=True)
    assert trained == 100 and baseline == .4
    assert np.allclose(predictions["probability"][0], [.4])
    assert np.allclose(predictions["probability"][1], [.2])
