"""The app is tested without the network: the RTE site is replaced by fake responses."""
import io
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from demand_forecast.live import recent_demand

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def fake_site(url, **_kwargs):
    """Twelve days of 15-minute readings, the last hour incomplete. No scoreboard files."""
    if "scoreboard-data" in url:
        raise OSError("not found")
    index = pd.date_range("2026-12-01", periods=12 * 24 * 4 - 1, freq="15min", tz="UTC")
    rows = "\n".join(f"{t.isoformat()};50000" for t in index)
    return io.BytesIO(f"date_heure;consommation\n{rows}".encode())


SCORES = """day,hours,model_mape,rte_mape,winner
2027-01-02,24,2.0,3.0,model
2027-01-03,24,2.5,3.0,model
2027-01-04,24,4.0,3.0,rte
"""


def with_scores(url, **_kwargs):
    if "scoreboard-data/scores.csv" in url:
        return io.BytesIO(SCORES.encode())
    if "scoreboard-data" in url:
        raise OSError("not found")
    return fake_site(url)


class AppTests(unittest.TestCase):
    def setUp(self):
        st.cache_data.clear()

    def run_app(self, site):
        with patch("urllib.request.urlopen", side_effect=site):
            app = AppTest.from_file(APP, default_timeout=120).run()
        self.assertEqual(list(app.exception), [])
        return app

    def test_incomplete_hours_are_dropped(self):
        with patch("urllib.request.urlopen", side_effect=fake_site):
            hours = recent_demand()
        self.assertEqual(len(hours), 12 * 24 - 1)

    def test_app_runs_on_live_data(self):
        self.assertEqual(len(self.run_app(fake_site).warning), 0)

    def test_scoreboard_shows_days_won_and_lost(self):
        metrics = {m.label: m.value for m in self.run_app(with_scores).metric}
        self.assertEqual((metrics["Days won"], metrics["Days lost"]), ("2", "1"))

    def test_app_works_before_any_score_is_published(self):
        app = self.run_app(fake_site)
        self.assertIn("No scored days yet.", [i.value for i in app.info])

    def test_app_falls_back_to_the_snapshot_when_the_site_is_down(self):
        app = self.run_app(OSError("offline"))
        self.assertIn("saved snapshot", app.warning[0].value)
