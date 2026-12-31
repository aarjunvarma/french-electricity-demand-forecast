import unittest
from datetime import date

import pandas as pd

from demand_forecast.features import french_holidays, make_features


def series(start, hours):
    index = pd.date_range(start, periods=hours, freq="h", tz="UTC")
    return pd.Series(range(hours), index=index, dtype=float)


class FeatureTests(unittest.TestCase):
    def test_features_ignore_everything_after_the_forecast_start(self):
        demand = series("2026-01-01", 600)
        changed = demand.where(demand.index <= demand.index[400], -1.0)
        next_day = demand.index[401:425]
        pd.testing.assert_frame_equal(make_features(demand).loc[next_day], make_features(changed).loc[next_day])

    def test_rte_forecast_is_not_a_feature(self):
        self.assertFalse([c for c in make_features(series("2026-01-01", 48)).columns if "rte" in c.lower()])

    def test_lags_stay_in_hours_across_a_clock_change_and_a_gap(self):
        demand = series("2026-03-20", 400)
        demand = demand.drop(demand.index[100])
        target = demand.index[300]
        features = make_features(demand)
        self.assertEqual(features.loc[target, "lag_24h"], demand[target] - 24)
        self.assertEqual(features.loc[target, "lag_168h"], demand[target] - 168)

    def test_french_holidays(self):
        days = french_holidays(2026)
        for day in [date(2026, 4, 6), date(2026, 5, 14), date(2026, 5, 25), date(2026, 7, 14)]:
            self.assertIn(day, days)
        self.assertEqual(len(days), 11)
