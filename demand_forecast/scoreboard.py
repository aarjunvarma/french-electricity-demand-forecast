"""Save tomorrow's forecast, score past days against RTE: python -m demand_forecast.scoreboard <data-folder>"""
import sys
from datetime import date, timedelta
from pathlib import Path

import joblib
import pandas as pd

from demand_forecast.features import CUTOFF_HOUR, HOUR, day_ahead_features
from demand_forecast.live import MODEL_DIR, recent_data

PARIS = "Europe/Paris"
COLUMNS = ["day", "hours", "model_mape", "rte_mape", "winner"]


class TooLate(Exception):
    """The day has started, so a forecast for it would not be a forecast."""


class NotReady(Exception):
    """The demand the model needs is not published yet."""


def midnight(day):
    return pd.Timestamp(day).tz_localize(PARIS)


def day_hours(day):
    """The UTC hours of one Paris day: 24, or 23 and 25 when the clocks change."""
    hours = pd.date_range(midnight(day), midnight(day + timedelta(days=1)), freq="h", inclusive="left")
    return hours.tz_convert("UTC")


def forecast_day(model, demand, day, now):
    if now >= midnight(day):
        raise TooLate(f"{day} has already started")
    needed = (pd.Timestamp(day - timedelta(days=1)) + pd.Timedelta(hours=CUTOFF_HOUR)).tz_localize(PARIS) - HOUR
    if demand.last_valid_index() is None or demand.last_valid_index() < needed:
        raise NotReady(f"waiting for demand up to {needed}")
    hours = day_hours(day)
    features = day_ahead_features(demand.reindex(demand.index.union(hours))).loc[hours]
    return pd.Series(model.predict(features), index=hours)


def score_day(forecast, actual, rte):
    """Compare both forecasts on every hour of the day, or return None while an hour is missing."""
    hours = forecast.index
    table = pd.DataFrame({"model": forecast, "actual": actual.reindex(hours), "rte": rte.reindex(hours)})
    if table.isna().any().any():
        return None
    errors = {name: round(float(100 * ((table["actual"] - table[name]).abs() / table["actual"]).mean()), 2)
              for name in ("model", "rte")}
    winner = "tie" if errors["model"] == errors["rte"] else min(errors, key=errors.get)
    return {"hours": len(table), "model_mape": errors["model"], "rte_mape": errors["rte"], "winner": winner}


def tally(scores):
    counts = scores["winner"].value_counts()
    scored = scores[scores["winner"] != "missed"]
    return {
        "won": int(counts.get("model", 0)),
        "lost": int(counts.get("rte", 0)),
        "tied": int(counts.get("tie", 0)),
        "missed": int(counts.get("missed", 0)),
        **{c: round(float(scored[c].mean()), 2) if len(scored) else None for c in ("model_mape", "rte_mape")},
    }


def save_forecast(folder, data, now, model):
    """Write tomorrow's forecast and RTE's. An existing file is never touched."""
    day = now.tz_convert(PARIS).date() + timedelta(days=1)
    path = folder / "forecasts" / f"{day}.csv"
    if path.exists():
        return
    try:
        forecast = forecast_day(model, data["demand"], day, now)
    except NotReady as reason:
        print(reason)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame({"forecast_mw": forecast.round(), "rte_mw": data["rte"].reindex(forecast.index).round()})
    table.to_csv(path, index_label="hour_utc")


def update_scores(folder, data, now):
    """Score finished days and mark the ones that started without a forecast."""
    path = folder / "scores.csv"
    scores = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=COLUMNS)
    done = set(scores["day"])
    today = now.tz_convert(PARIS).date()
    saved = {date.fromisoformat(p.stem): p for p in (folder / "forecasts").glob("*.csv")}
    if not saved:
        return  # the record starts with the first saved forecast
    rows = []
    day = min(saved)
    while day <= today:
        if str(day) not in done:
            if day not in saved:
                rows.append({"day": str(day), "winner": "missed"})
            elif day < today:
                table = pd.read_csv(saved[day])
                forecast = pd.Series(table["forecast_mw"].to_numpy(), index=pd.to_datetime(table["hour_utc"], utc=True))
                result = score_day(forecast, data["demand"], data["rte"])
                if result:
                    rows.append({"day": str(day), **result})
        day += timedelta(days=1)
    if rows:
        new = pd.DataFrame(rows, columns=COLUMNS)
        scores = new if scores.empty else pd.concat([scores, new])
        scores.sort_values("day").astype({"hours": "Int64"}).to_csv(path, index=False)


def run(folder, data, now, model):
    save_forecast(folder, data, now, model)
    update_scores(folder, data, now)


def main():
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    run(folder, recent_data(), pd.Timestamp.now("UTC"), joblib.load(MODEL_DIR / "day_ahead.joblib"))


if __name__ == "__main__":
    main()
