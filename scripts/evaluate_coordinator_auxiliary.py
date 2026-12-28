"""Frozen auxiliary forecast for the virtual coordinator's candidate B."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.evaluate_coordinator_calibrated_forecast import BASE, describe
from scripts.evaluate_coordinator_context_range_combination import intersect_plans
from scripts.evaluate_coordinator_forecast_targets import collect_entries
from scripts.evaluate_defensive_90h_drawdown import keep_confirmed_entries
from scripts.filtered_coordinator_signals import settle


class AuxiliaryComparison:
    def __init__(self):
        self.history = []

    def compare(self, data, trend, breakout, first, last):
        market = data[0]
        now = int(market.times[first])
        label = 'direction_1h'
        columns = (0, 1, 2, 3, 4, 5, 13, 23)
        base = collect_entries(self.history, data, trend, breakout, first, last, horizons=(1,))[BASE]
        known = [row for row in self.history if row['leg'] == 'breakout' and row['utc'] < now
                 and label in row['labels'] and row['labels'][label][0] < now]
        offsets, pairs, raw = describe(data, breakout, trend, first, last)
        if len(known) < 70 or not len(offsets):
            return base
        x = np.asarray([row['features'] for row in known])[:, columns]
        y = np.asarray([row['labels'][label][1] for row in known])
        if np.unique(y).size < 2:
            return base
        classifier = LogisticRegression(max_iter=400)
        if 'alpha' in classifier.get_params():
            classifier.set_params(alpha=10.)
        else:
            classifier.set_params(C=.1)
        model = make_pipeline(StandardScaler(), classifier).fit(x, y)
        query = np.column_stack((raw, np.ones(len(raw))))[:, columns]
        valid = np.isfinite(query).all(axis=1)
        if not valid.any():
            return base
        train_probability = model.predict_proba(x)[:, 1]
        probability = model.predict_proba(query[valid])[:, 1]
        allowed = np.ones_like(breakout[first - 1:last - 1], dtype=bool)
        allowed[offsets[valid], pairs[valid]] = probability >= np.quantile(train_probability, .20)
        plan = keep_confirmed_entries(breakout, allowed, first, last)
        return base[0], settle(market, plan, first, last, fill_details=True)


def replays(context, ranges, auxiliary, data, trend, breakout, first, last):
    from scripts.publish_primary_coordinator import AUXILIARY_MODE, NEIGHBORS_FILTER

    context_plans, range_plans = {}, {}
    context.replays(data, trend, breakout, first, last, selected=(NEIGHBORS_FILTER,),
                    capture_plans=context_plans)
    ranges.replays(data, trend, breakout, first, last, selected=('both_veto',), capture_plans=range_plans)
    primary_trend = intersect_plans(context_plans[NEIGHBORS_FILTER][0], range_plans['both_veto'][0])
    primary_breakout = context_plans[NEIGHBORS_FILTER][1]
    return {AUXILIARY_MODE: auxiliary.compare(data, primary_trend, primary_breakout, first, last)}
