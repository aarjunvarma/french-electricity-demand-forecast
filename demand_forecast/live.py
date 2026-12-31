"""Latest demand from RTE's real-time dataset, with a saved snapshot as fallback."""
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

MODEL_DIR = Path(__file__).resolve().parents[1] / "model"
API = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets/eco2mix-national-tr/exports/csv"


def recent_demand():
    """Last 12 days of 15-minute readings, as hourly means of complete hours."""
    since = (datetime.now(timezone.utc) - timedelta(days=12)).strftime("%Y-%m-%d")
    query = urllib.parse.urlencode(
        {"select": "date_heure,consommation", "where": f"consommation is not null and date_heure>='{since}'"}
    )
    with urllib.request.urlopen(f"{API}?{query}", timeout=20) as response:
        data = pd.read_csv(response, sep=";", encoding="utf-8-sig")
    values = data.set_index(pd.to_datetime(data["date_heure"], utc=True))["consommation"].sort_index()
    hours = values.resample("h")
    complete = hours.mean().where(hours.count() == 4)
    complete = complete.loc[: complete.last_valid_index()]
    if complete.count() < 200:
        raise ValueError("not enough recent data")
    return complete


def saved_demand():
    saved = pd.read_csv(MODEL_DIR / "snapshot.csv")
    return saved.set_index(pd.to_datetime(saved["hour_utc"], utc=True))["consumption_mw"].asfreq("h")


def load_history():
    """Return (hourly demand, is_live)."""
    try:
        return recent_demand(), True
    except (OSError, ValueError, KeyError):  # site down, or its format changed
        return saved_demand(), False
