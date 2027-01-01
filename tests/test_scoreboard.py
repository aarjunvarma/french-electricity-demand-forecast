import tempfile
import unittest
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from demand_forecast import scoreboard
from demand_forecast.features import day_ahead_features

DAY = date(2027, 1, 10)


def paris(text):
    return pd.Timestamp(text, tz="Europe/Paris")


def series(start, end, value=50000.0):
    index = pd.date_range(paris(start), paris(end), freq="h", inclusive="left").tz_convert("UTC")
    return pd.Series(value, index=index)


class Flat:
    def predict(self, features):
        return np.full(len(features), 50000.0)


def data(until, rte_until="2027-01-20"):
    """Hourly demand measured up to `until`, and RTE's forecast up to `rte_until`."""
    demand = series("2026-12-20", until)
    return pd.concat({"demand": demand, "rte": series("2026-12-20", rte_until, 51000.0)}, axis=1)


class FeatureTests(unittest.TestCase):
    def test_nothing_measured_after_19h_the_day_before_is_used(self):
        demand = series("2026-12-20", "2027-01-11")
        demand[:] = np.arange(len(demand), dtype=float)
        changed = demand.copy()
        changed[changed.index >= paris("2027-01-09 19:00")] = -1.0
        hours = scoreboard.day_hours(DAY)
        pd.testing.assert_frame_equal(day_ahead_features(demand).loc[hours], day_ahead_features(changed).loc[hours])


class DayTests(unittest.TestCase):
    def test_clock_change_days_have_23_and_25_hours(self):
        self.assertEqual(len(scoreboard.day_hours(date(2027, 3, 28))), 23)
        self.assertEqual(len(scoreboard.day_hours(date(2027, 10, 31))), 25)

    def test_no_forecast_once_the_day_has_started(self):
        with self.assertRaises(scoreboard.TooLate):
            scoreboard.forecast_day(Flat(), data("2027-01-09 19:00").demand, DAY, paris("2027-01-10 00:00"))

    def test_no_forecast_until_the_18h_reading_is_in(self):
        with self.assertRaises(scoreboard.NotReady):
            scoreboard.forecast_day(Flat(), data("2027-01-09 18:00").demand, DAY, paris("2027-01-09 20:00"))

    def test_a_missing_hour_leaves_the_day_unscored(self):
        full = series("2027-01-10", "2027-01-11")
        self.assertIsNone(scoreboard.score_day(full, full.iloc[:-1], full))
        self.assertIsNone(scoreboard.score_day(full, full, full.iloc[1:]))

    def test_lower_error_wins_and_equal_errors_tie(self):
        actual = series("2027-01-10", "2027-01-11")
        self.assertEqual(scoreboard.score_day(actual, actual, actual * 1.1)["winner"], "model")
        self.assertEqual(scoreboard.score_day(actual * 1.1, actual, actual)["winner"], "rte")
        self.assertEqual(scoreboard.score_day(actual * 1.1, actual, actual * 0.9)["winner"], "tie")


class RunTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def run_at(self, now, until):
        scoreboard.run(self.folder, data(until), paris(now), Flat())

    def files(self):
        return sorted(p.name for p in (self.folder / "forecasts").glob("*.csv"))

    def test_midnight_and_midday_runs_write_nothing(self):
        self.run_at("2027-01-10 00:05", "2027-01-09 23:00")
        self.run_at("2027-01-10 12:00", "2027-01-10 11:00")
        self.assertEqual(self.files(), [])
        self.assertFalse((self.folder / "scores.csv").exists())  # nothing is "missed" before the first forecast

    def test_an_evening_run_saves_tomorrow_once_with_rte(self):
        self.run_at("2027-01-09 20:30", "2027-01-09 19:00")
        path = self.folder / "forecasts" / "2027-01-10.csv"
        first = path.read_text()
        self.assertEqual(list(pd.read_csv(path).columns), ["hour_utc", "forecast_mw", "rte_mw"])
        self.run_at("2027-01-09 22:47", "2027-01-09 22:00")
        self.assertEqual(path.read_text(), first)

    def test_past_days_are_scored_and_gaps_are_marked_missed_once(self):
        self.run_at("2027-01-09 20:30", "2027-01-09 19:00")
        self.run_at("2027-01-12 20:30", "2027-01-12 19:00")
        self.run_at("2027-01-12 22:47", "2027-01-12 22:00")
        scores = pd.read_csv(self.folder / "scores.csv")
        self.assertEqual(list(scores.day), ["2027-01-10", "2027-01-11", "2027-01-12"])
        self.assertEqual(list(scores.winner), ["model", "missed", "missed"])
        self.assertEqual(self.files(), ["2027-01-10.csv", "2027-01-13.csv"])
        self.assertEqual(scoreboard.tally(scores), {"won": 1, "lost": 0, "tied": 0, "missed": 2,
                                                    "model_mape": 0.0, "rte_mape": 2.0})


if __name__ == "__main__":
    unittest.main()
