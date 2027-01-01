"""Streamlit app: forecast French electricity demand for the next 24 hours."""
import json
import urllib.request
from datetime import timedelta

import joblib
import pandas as pd
import streamlit as st

from demand_forecast.features import next_24_hours
from demand_forecast.live import MODEL_DIR, load_history
from demand_forecast.scoreboard import PARIS, tally

PUBLIC = "https://raw.githubusercontent.com/aarjunvarma/french-electricity-demand-forecast/scoreboard-data"


@st.cache_data(ttl=900)
def read_public(name):
    """A file written by the daily job, or None while it does not exist or cannot be fetched."""
    try:
        with urllib.request.urlopen(f"{PUBLIC}/{name}", timeout=20) as response:
            return pd.read_csv(response)
    except (OSError, ValueError):
        return None


def scoreboard():
    st.header("This model vs France's grid operator")
    st.write(
        "Each evening the next day is forecast and saved before it starts, next to RTE's own day-ahead "
        "forecast. The one with the lower average error wins the day."
    )
    today = pd.Timestamp.now(PARIS).date()
    for day in (today + timedelta(days=1), today):
        saved = read_public(f"forecasts/{day}.csv")
        if saved is not None:
            saved.index = pd.to_datetime(saved.pop("hour_utc"), utc=True).dt.tz_convert(PARIS).dt.tz_localize(None)
            st.caption(f"Saved forecast for {day:%d %B %Y} (Paris time).")
            st.line_chart(saved.rename(columns={"forecast_mw": "This model (MW)", "rte_mw": "RTE (MW)"}))
            break

    scores = read_public("scores.csv")
    if scores is None:
        st.info("No scored days yet.")
    else:
        totals = tally(scores)
        labels = {"won": "Days won", "lost": "Days lost", "tied": "Tied", "missed": "Missed"}
        for column, (key, label) in zip(st.columns(len(labels)), labels.items(), strict=True):
            column.metric(label, totals[key])
        if totals["model_mape"] is not None:
            st.write(f"Average error so far: {totals['model_mape']:.2f}% against RTE's {totals['rte_mape']:.2f}%.")
        st.dataframe(scores.sort_values("day", ascending=False), hide_index=True)

    past = json.loads((MODEL_DIR / "day_ahead_metrics.json").read_text(encoding="utf-8"))
    st.caption(
        f"Backtest on {past['test_days']} days of 2026: average error {past['model_mape']:.2f}% against RTE's "
        f"{past['rte_mape']:.2f}%, closer than RTE on {past['model_wins']} days and further on {past['rte_wins']}. "
        "The model sees demand up to 19:00 the day before. RTE may make its forecast earlier, with older data."
    )

st.set_page_config(page_title="French electricity demand forecast")
st.title("French electricity demand forecast")
scoreboard()
st.header("Next 24 hours from the latest reading")

history, live = st.cache_data(ttl=900)(load_history)()
if not live:
    st.warning("Live data is unavailable. This forecast starts from a saved snapshot.")

forecast = next_24_hours(joblib.load(MODEL_DIR / "model.joblib"), history)
last = history.index[-1].tz_convert("Europe/Paris")
st.caption(f"Forecast for the 24 hours after {last:%d %B %Y, %H:%M} (Paris time).")

chart = pd.DataFrame({"Measured (MW)": history.tail(72), "Forecast (MW)": forecast})
chart.index = chart.index.tz_convert("Europe/Paris").tz_localize(None)
st.line_chart(chart)

table = forecast.round().astype(int).rename("Forecast (MW)").to_frame()
table.index = table.index.tz_convert("Europe/Paris").strftime("%a %H:%M")
st.dataframe(table)

scores = json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
st.subheader("How accurate is it?")
st.caption("This is the next-24-hours model, not the evening model used in the scoreboard.")
st.write(f"Average percentage error on {scores['test_hours']:,} hours, {scores['test_from']} to {scores['test_to']}:")
st.table(
    pd.DataFrame(
        {"Average error (%)": [scores[k]["mape_pct"] for k in ["baseline", "model", "rte"]]},
        index=["Same hour one week earlier", "This model", "RTE day-ahead forecast"],
    ).style.format("{:.2f}")
)
st.caption("Data: RTE eCO2mix, ODRE open data. The model uses no weather data.")
