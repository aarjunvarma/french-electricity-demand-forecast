"""Streamlit app: forecast French electricity demand for the next 24 hours."""
import json

import joblib
import pandas as pd
import streamlit as st

from demand_forecast.features import next_24_hours
from demand_forecast.live import MODEL_DIR, load_history

st.set_page_config(page_title="French electricity demand forecast")
st.title("French electricity demand: next 24 hours")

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
st.write(f"Average percentage error on {scores['test_hours']:,} hours, {scores['test_from']} to {scores['test_to']}:")
st.table(
    pd.DataFrame(
        {"Average error (%)": [scores[k]["mape_pct"] for k in ["baseline", "model", "rte"]]},
        index=["Same hour one week earlier", "This model", "RTE day-ahead forecast"],
    ).style.format("{:.2f}")
)
st.caption("Data: RTE eCO2mix, ODRE open data. The model uses no weather data.")
